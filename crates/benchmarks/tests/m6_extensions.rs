//! M6 End-to-End Higher-Order Elements, Selective B-bar, Mesh Convergence (Kirsch &
//! Cantilever Beam), Per-Property Smoothing, Bidirectional `.bdf <-> .inp` Equivalence,
//! and Distributed `MockMultiRank` / DAG Comm Serialization Benchmarks (§3.6, §5.1–5.2, §7.1–7.2).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use deck::{
    export_deck_string, import_deck_str, DeckFormat, ExportOptions, ImportOptions,
};
use kernel::comm::{
    global_dot_f64, global_norm_inf_f64, global_norm_l2_f64, CommBackend, MockMultiRank,
    PartitionedIndexMap,
};
use kernel::dag::{DagEdgeKind, DagGraph, DagNodeSpec};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::{CommSideEffect, ThreadSafety};
use kernel::telemetry::ErrorCode;
use kits::continuum::{AnalysisMode, ConstitutiveModel, Stress};
use kits::diagnostics::LocationKind;
use kits::variational::builtin::{
    generate_distorted_quad4_patch_2x2, generate_hex8_grid, generate_quad4_grid,
};
use kits::variational::{
    compute_equilibrium_metrics, linear_backward_error, AnalysisSequence, CaseIR, CellType,
    ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock, ExternalIdMap, FrameId, GroupId,
    IndependentLoadCase, LoadSet, LocalFrame, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId,
    PhysicalGroup, PropertyId, PropertySpec, RecoveryStack, SectionSpec, StepInheritance,
    SurfaceTraction, SystemPass, SystemSolution,
};
use plugin_fem::{
    hex20_gauss_points, quad4_edge_traction_linear, quad4_gauss_points, quad4_strain_at,
    quad8_edge_traction_quadratic, quad8_gauss_points, quad8_strain_at, smooth_nodal_stresses,
    tet10_gauss_points, tri3_gauss_point, FemAssembler, FemAssemblyConfig, SmoothingConfig,
    SmoothingMethod, QUAD4_GAUSS_WEIGHTS, QUAD8_GAUSS_WEIGHTS,
};
use plugin_materials::{Elastic, ELASTIC_PLUGIN_ID};
use plugin_solvers::{
    EliminationConstraintPass, FaerLltConfig, FaerLltSolver, SpcEliminationPass,
};

// ============================================================================
// Common SOL 101 helpers
// ============================================================================

fn make_case(
    name: &str,
    mesh: MeshIR,
    e: f64,
    nu: f64,
    section: SectionSpec,
    load_set: Option<LoadSet>,
    cset: ConstraintSet,
) -> CaseIR {
    let mat_id = MaterialId(1);
    let prop_id = PropertyId(1);
    let (load_sets, load_set_id) = match load_set {
        Some(ls) => {
            let id = ls.id;
            (BTreeMap::from([(id, ls)]), Some(id))
        }
        None => (BTreeMap::new(), None),
    };
    let cid = cset.id;
    CaseIR {
        name: name.to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(
            mat_id,
            MaterialSpec {
                id: mat_id,
                name: "elastic".to_string(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            prop_id,
            PropertySpec {
                id: prop_id,
                name: "sec".to_string(),
                material_id: mat_id,
                section,
                aliases: vec![],
            },
        )]),
        load_sets,
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(cid, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
            load_set_id,
            constraint_set_id: Some(cid),
            temp_load_set_id: None,
            temp_init_set_id: None,
method_id: None,
statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    }
}

fn solve_spc_llt(
    case: &CaseIR,
    use_bbar: bool,
    extra_f_ext: Option<&[f64]>,
) -> (
    kits::variational::PhysicalSystem,
    Vec<f64>,
    plugin_fem::InternalForceRecovery,
    Vec<f64>,
    Vec<bool>,
    f64,
) {
    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_bbar(use_bbar);
    for (&mid, spec) in &case.materials {
        let model = Arc::new(Elastic::from_spec(spec).unwrap()) as Arc<dyn ConstitutiveModel>;
        asm.register_material(mid, model);
    }

    let mut phys = asm
        .assemble_linear_subcase(case, 1, VersionChain::new())
        .unwrap();
    if let Some(extra) = extra_f_ext {
        for (dst, &val) in phys.f_ext.iter_mut().zip(extra.iter()) {
            *dst += val;
        }
    }

    let (c_s, g_s) = phys.constraints_support.as_ref().unwrap();
    let spc = Arc::new(SpcEliminationPass::from_support_matrix(c_s, g_s).unwrap());
    let mut mask = vec![false; phys.dof_layout.num_dofs()];
    for &(d, _) in spc.prescribed() {
        mask[d] = true;
    }

    let (red, tok) = spc.forward(phys.into_initial_reduced()).unwrap();
    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym = llt
        .analyze_typed(&red.matrix.pattern(), red.versions.pattern)
        .unwrap();
    let fac = llt
        .factorize_typed(&sym, &red.matrix, red.versions.numeric)
        .unwrap();
    let mut u_free = vec![0.0; red.active_dof_count];
    let st = fac.solve_with_stats(&red.rhs, &mut u_free).unwrap();
    let berr = linear_backward_error(&red.matrix, &u_free, &red.rhs).unwrap();
    assert!((st.backward_error - berr).abs() <= 1e-14);

    let mut stack = RecoveryStack::new();
    stack.push(spc, tok);
    let sol = stack
        .recover(SystemSolution {
            versions: red.versions,
            subcase_id: 1,
            u: u_free,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    let rec = asm.compute_internal_forces(case, &phys, &sol.u).unwrap();
    let r = rec.support_reactions(&phys, None).unwrap();
    (phys, sol.u, rec, r, mask, berr)
}

fn check_equilibrium(
    mesh: &MeshIR,
    layout: &kits::variational::DofLayout,
    f_ext: &[f64],
    r_sup: &[f64],
    mask: &[bool],
    f0: f64,
    l0: f64,
) {
    let mut actions = Vec::new();
    for nid in 0..mesh.num_nodes() {
        let node = NodeId(nid);
        let pos = mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut fr = [0.0; 3];
        let mut has_e = false;
        let mut has_r = false;
        for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    fe[k] = f_ext[d];
                    has_e = true;
                }
                if mask[d] {
                    fr[k] = r_sup[d];
                    has_r = true;
                }
            }
        }
        if has_e {
            actions.push((pos, fe, [0.0; 3]));
        }
        if has_r {
            actions.push((pos, fr, [0.0; 3]));
        }
    }
    let eq = compute_equilibrium_metrics([0.3, -0.2, 0.5], &actions, f0, l0).unwrap();
    assert!(
        eq.force_error.max(eq.moment_error) < 1e-11,
        "Equilibrium failed: e_F={}, e_M={}",
        eq.force_error,
        eq.moment_error
    );
}

fn error_stress(actual: &[Stress], exact: Stress, q0: f64) -> f64 {
    let ref_norm = exact.0.iter().map(|v| v * v).sum::<f64>().sqrt().max(q0);
    let max_err = actual
        .iter()
        .map(|s| {
            s.0.iter()
                .zip(exact.0.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0_f64, f64::max);
    max_err / ref_norm
}

// ============================================================================
// Gate 1: Higher-Order & Simplex Patch Tests + Selective B-bar (nu = 0.4999)
// ============================================================================

/// Builds a 2x2 distorted & curved `Quad8` patch on `[0, L]^2` with shifted center corner
/// AND curved interior midside edges.
fn build_curved_quad8_patch_2x2(length: f64) -> MeshIR {
    let mut coords = Vec::new();
    let mut node_map = BTreeMap::<(usize, usize), NodeId>::new();
    // 5x5 grid of potential Quad8 positions (even,even)=corners, (odd,even)/(even,odd)=midsides.
    for j in 0..=4usize {
        for i in 0..=4usize {
            if i % 2 == 1 && j % 2 == 1 {
                continue; // center of each Quad8 has no node
            }
            let mut x = length * (i as f64) / 4.0;
            let mut y = length * (j as f64) / 4.0;
            // Shift interior center corner (2, 2)
            if i == 2 && j == 2 {
                x += 0.08 * length;
                y -= 0.05 * length;
            }
            // Curve interior midside edges slightly while staying strictly convex/positive Jacobian
            if i == 2 && (j == 1 || j == 3) {
                x += 0.03 * length;
            }
            if j == 2 && (i == 1 || i == 3) {
                y -= 0.025 * length;
            }
            let nid = NodeId(coords.len());
            coords.push([x, y, 0.0]);
            node_map.insert((i, j), nid);
        }
    }

    let mut block = ElementBlock::new(CellType::Quad8, PropertyId(1));
    let mut eid = 0usize;
    for ey in 0..2usize {
        for ex in 0..2usize {
            let i0 = 2 * ex;
            let j0 = 2 * ey;
            // Canonical VTK Quad8 order: [n00, n20, n22, n02, n10, n21, n12, n01]
            let nodes = [
                node_map[&(i0, j0)],
                node_map[&(i0 + 2, j0)],
                node_map[&(i0 + 2, j0 + 2)],
                node_map[&(i0, j0 + 2)],
                node_map[&(i0 + 1, j0)],
                node_map[&(i0 + 2, j0 + 1)],
                node_map[&(i0 + 1, j0 + 2)],
                node_map[&(i0, j0 + 1)],
            ];
            block.push_element(ElemId(eid), &nodes).unwrap();
            eid += 1;
        }
    }

    let mut boundary = Vec::new();
    let mut interior = Vec::new();
    for (&(i, j), &nid) in &node_map {
        if i == 0 || i == 4 || j == 0 || j == 4 {
            boundary.push(nid);
        } else {
            interior.push(nid);
        }
    }

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mesh = MeshIR {
        external_ids: ExternalIdMap::one_based(coords.len(), block.num_elems()),
        coords,
        blocks: vec![block],
        groups: vec![
            PhysicalGroup {
                id: GroupId(1),
                name: "boundary".into(),
                aliases: vec![],
                nodes: boundary,
                elements: vec![],
            },
            PhysicalGroup {
                id: GroupId(2),
                name: "interior".into(),
                aliases: vec![],
                nodes: interior,
                elements: vec![],
            },
        ],
        frames,
        node_frames: BTreeMap::new(),
        units_tag: None,
    };
    mesh.validate().unwrap();
    mesh
}

/// Builds a 6-element conforming distorted `Tet10` patch on `[0, L]^3` with the shared interior
/// main-diagonal mid-edge node shifted and left free.
fn build_distorted_tet10_patch(length: f64) -> MeshIR {
    let corners = [
        [0.0, 0.0, 0.0],
        [length, 0.0, 0.0],
        [length, length, 0.0],
        [0.0, length, 0.0],
        [0.0, 0.0, length],
        [length, 0.0, length],
        [length, length, length],
        [0.0, length, length],
    ];
    let mut coords: Vec<[f64; 3]> = corners.to_vec();
    let mut edge_mid: BTreeMap<(usize, usize), NodeId> = BTreeMap::new();

    let mut get_mid = |a: usize, b: usize, coords: &mut Vec<[f64; 3]>| -> NodeId {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&id) = edge_mid.get(&key) {
            return id;
        }
        let mut mid = [
            0.5 * (coords[a][0] + coords[b][0]),
            0.5 * (coords[a][1] + coords[b][1]),
            0.5 * (coords[a][2] + coords[b][2]),
        ];
        // Shift the strictly interior main-diagonal mid-edge (0, 6)
        if key == (0, 6) {
            mid[0] += 0.06 * length;
            mid[1] -= 0.04 * length;
            mid[2] += 0.05 * length;
        }
        let nid = NodeId(coords.len());
        coords.push(mid);
        edge_mid.insert(key, nid);
        nid
    };

    const KUHN: [[usize; 4]; 6] = [
        [0, 1, 2, 6],
        [0, 1, 6, 5],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];

    let mut block = ElementBlock::new(CellType::Tet10, PropertyId(1));
    for (eid, t) in KUHN.iter().enumerate() {
        // VTK Tet10 order: [n0, n1, n2, n3, m01, m12, m20, m03, m13, m23]
        let m01 = get_mid(t[0], t[1], &mut coords);
        let m12 = get_mid(t[1], t[2], &mut coords);
        let m20 = get_mid(t[2], t[0], &mut coords);
        let m03 = get_mid(t[0], t[3], &mut coords);
        let m13 = get_mid(t[1], t[3], &mut coords);
        let m23 = get_mid(t[2], t[3], &mut coords);
        let nodes = [
            NodeId(t[0]),
            NodeId(t[1]),
            NodeId(t[2]),
            NodeId(t[3]),
            m01,
            m12,
            m20,
            m03,
            m13,
            m23,
        ];
        block.push_element(ElemId(eid), &nodes).unwrap();
    }

    let interior_mid = edge_mid[&(0, 6)];
    let boundary: Vec<NodeId> = (0..coords.len())
        .map(NodeId)
        .filter(|&n| n != interior_mid)
        .collect();
    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mesh = MeshIR {
        external_ids: ExternalIdMap::one_based(coords.len(), block.num_elems()),
        coords,
        blocks: vec![block],
        groups: vec![
            PhysicalGroup {
                id: GroupId(1),
                name: "boundary".into(),
                aliases: vec![],
                nodes: boundary,
                elements: vec![],
            },
            PhysicalGroup {
                id: GroupId(2),
                name: "interior".into(),
                aliases: vec![],
                nodes: vec![interior_mid],
                elements: vec![],
            },
        ],
        frames,
        node_frames: BTreeMap::new(),
        units_tag: None,
    };
    mesh.validate().unwrap();
    mesh
}

/// Builds a distorted 2x2x2 `Hex20` patch on `[0, L]^3` with shifted interior center node and
/// 7 free interior nodes (1 center corner + 6 interior edge midsides).
fn build_distorted_hex20_patch_2x2x2(length: f64) -> MeshIR {
    let mut coords = Vec::new();
    let mut node_map = BTreeMap::<(usize, usize, usize), NodeId>::new();
    for k in 0..=4usize {
        for j in 0..=4usize {
            for i in 0..=4usize {
                // Keep corners (all even) and edge midpoints (exactly one odd).
                let odd_count = (i % 2) + (j % 2) + (k % 2);
                if odd_count > 1 {
                    continue;
                }
                let mut x = length * (i as f64) / 4.0;
                let mut y = length * (j as f64) / 4.0;
                let mut z = length * (k as f64) / 4.0;
                if i == 2 && j == 2 && k == 2 {
                    x += 0.07 * length;
                    y -= 0.05 * length;
                    z += 0.06 * length;
                }
                let nid = NodeId(coords.len());
                coords.push([x, y, z]);
                node_map.insert((i, j, k), nid);
            }
        }
    }

    let mut block = ElementBlock::new(CellType::Hex20, PropertyId(1));
    let mut eid = 0usize;
    for ez in 0..2usize {
        for ey in 0..2usize {
            for ex in 0..2usize {
                let (i0, j0, k0) = (2 * ex, 2 * ey, 2 * ez);
                // Canonical VTK Hex20 order:
                // 0..8 corners, 8..12 bottom edges, 12..16 top edges, 16..20 vertical edges
                let nodes = [
                    node_map[&(i0, j0, k0)],
                    node_map[&(i0 + 2, j0, k0)],
                    node_map[&(i0 + 2, j0 + 2, k0)],
                    node_map[&(i0, j0 + 2, k0)],
                    node_map[&(i0, j0, k0 + 2)],
                    node_map[&(i0 + 2, j0, k0 + 2)],
                    node_map[&(i0 + 2, j0 + 2, k0 + 2)],
                    node_map[&(i0, j0 + 2, k0 + 2)],
                    // bottom midsides (0-1, 1-2, 2-3, 3-0)
                    node_map[&(i0 + 1, j0, k0)],
                    node_map[&(i0 + 2, j0 + 1, k0)],
                    node_map[&(i0 + 1, j0 + 2, k0)],
                    node_map[&(i0, j0 + 1, k0)],
                    // top midsides (4-5, 5-6, 6-7, 7-4)
                    node_map[&(i0 + 1, j0, k0 + 2)],
                    node_map[&(i0 + 2, j0 + 1, k0 + 2)],
                    node_map[&(i0 + 1, j0 + 2, k0 + 2)],
                    node_map[&(i0, j0 + 1, k0 + 2)],
                    // vertical midsides (0-4, 1-5, 2-6, 3-7)
                    node_map[&(i0, j0, k0 + 1)],
                    node_map[&(i0 + 2, j0, k0 + 1)],
                    node_map[&(i0 + 2, j0 + 2, k0 + 1)],
                    node_map[&(i0, j0 + 2, k0 + 1)],
                ];
                block.push_element(ElemId(eid), &nodes).unwrap();
                eid += 1;
            }
        }
    }

    let mut boundary = Vec::new();
    let mut interior = Vec::new();
    for (&(i, j, k), &nid) in &node_map {
        if i == 0 || i == 4 || j == 0 || j == 4 || k == 0 || k == 4 {
            boundary.push(nid);
        } else {
            interior.push(nid);
        }
    }
    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mesh = MeshIR {
        external_ids: ExternalIdMap::one_based(coords.len(), block.num_elems()),
        coords,
        blocks: vec![block],
        groups: vec![
            PhysicalGroup {
                id: GroupId(1),
                name: "boundary".into(),
                aliases: vec![],
                nodes: boundary,
                elements: vec![],
            },
            PhysicalGroup {
                id: GroupId(2),
                name: "interior".into(),
                aliases: vec![],
                nodes: interior,
                elements: vec![],
            },
        ],
        frames,
        node_frames: BTreeMap::new(),
        units_tag: None,
    };
    mesh.validate().unwrap();
    mesh
}

#[test]
fn m6_gate1_higher_order_patch_tests_and_bbar_near_incompressible() {
    let e = 210_000.0;
    let nu = 0.3;
    let length = 2.0;

    // --- 1a. Distorted 2D Tri3 Patch Test ---
    let q_patch = generate_distorted_quad4_patch_2x2(length, [0.1 * length, -0.05 * length], PropertyId(1)).unwrap();
    let mut tri_block = ElementBlock::new(CellType::Tri3, PropertyId(1));
    let mut eid = 0usize;
    for qe in 0..q_patch.blocks[0].num_elems() {
        let qn = q_patch.blocks[0].nodes_of(qe);
        tri_block.push_element(ElemId(eid), &[qn[0], qn[1], qn[2]]).unwrap();
        eid += 1;
        tri_block.push_element(ElemId(eid), &[qn[0], qn[2], qn[3]]).unwrap();
        eid += 1;
    }
    let mut tri_mesh = q_patch.clone();
    tri_mesh.blocks = vec![tri_block];
    tri_mesh.external_ids = ExternalIdMap::one_based(tri_mesh.num_nodes(), tri_mesh.num_elements());
    for te in 0..tri_mesh.blocks[0].num_elems() {
        let n = tri_mesh.blocks[0].nodes_of(te);
        let c = [
            [tri_mesh.coords[n[0].0][0], tri_mesh.coords[n[0].0][1]],
            [tri_mesh.coords[n[1].0][0], tri_mesh.coords[n[1].0][1]],
            [tri_mesh.coords[n[2].0][0], tri_mesh.coords[n[2].0][1]],
        ];
        assert!(tri3_gauss_point(&c, Some(ElemId(te)), None).unwrap().det_j > 0.0);
    }

    // --- 1b. Curved Distorted 2D Quad8 Patch Test ---
    let q8_mesh = build_curved_quad8_patch_2x2(length);
    for qe in 0..q8_mesh.blocks[0].num_elems() {
        let n = q8_mesh.blocks[0].nodes_of(qe);
        let mut c = [[0.0; 2]; 8];
        for a in 0..8 {
            c[a] = [q8_mesh.coords[n[a].0][0], q8_mesh.coords[n[a].0][1]];
        }
        let gps = quad8_gauss_points(&c, Some(ElemId(qe)), None).unwrap();
        assert!(gps.iter().all(|g| g.det_j > 0.0));
    }

    // Run 2D affine normal + shear patch test on BOTH Tri3 and curved Quad8!
    let a2 = [[1.5e-3, -0.9e-3], [0.6e-3, -1.1e-3]];
    let b2 = [0.04, -0.02];
    let g_mod = e / (2.0 * (1.0 + nu));
    let c_ps = e / (1.0 - nu * nu);
    let exact_s2 = Stress::from_components(
        c_ps * (a2[0][0] + nu * a2[1][1]),
        c_ps * (nu * a2[0][0] + a2[1][1]),
        0.0,
        g_mod * (a2[0][1] + a2[1][0]),
        0.0,
        0.0,
    );
    for (tag, mesh) in [("tri3", &tri_mesh), ("quad8_curved", &q8_mesh)] {
        let mut cset = ConstraintSet::new(1, format!("{tag}_patch"));
        let mut cid = 1u32;
        for &nid in &mesh.group_by_name("boundary").unwrap().nodes {
            let [x, y, _] = mesh.coords[nid.0];
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, a2[0][0] * x + a2[0][1] * y + b2[0]);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, a2[1][0] * x + a2[1][1] * y + b2[1]);
            cid += 1;
        }
        let case = make_case(
            tag,
            mesh.clone(),
            e,
            nu,
            SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            None,
            cset,
        );
        let (phys, u, rec, r, mask, berr) = solve_spc_llt(&case, false, None);
        assert!(berr < 1e-12, "{tag} berr={berr}");
        let mut max_eu = 0.0_f64;
        let mut max_ref = 1e-3 * length;
        for nid in 0..mesh.num_nodes() {
            let [x, y, _] = mesh.coords[nid];
            let ex = a2[0][0] * x + a2[0][1] * y + b2[0];
            let ey = a2[1][0] * x + a2[1][1] * y + b2[1];
            let ax = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
            let ay = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
            max_eu = max_eu.max(((ax - ex).powi(2) + (ay - ey).powi(2)).sqrt());
            max_ref = max_ref.max((ex * ex + ey * ey).sqrt());
        }
        assert!(max_eu / max_ref < 1e-12, "{tag} e_u = {}", max_eu / max_ref);
        let e_sig = error_stress(&rec.blocks[0].stresses, exact_s2, 1e-3 * e);
        assert!(e_sig < 1e-12, "{tag} e_sigma = {e_sig}");
        check_equilibrium(mesh, &phys.dof_layout, &phys.f_ext, &r, &mask, 1e-3 * e * length, length);
    }

    // --- 1c & 1d. Distorted 3D Tet10 and Hex20 Patch Tests ---
    let tet10_mesh = build_distorted_tet10_patch(length);
    for te in 0..tet10_mesh.blocks[0].num_elems() {
        let n = tet10_mesh.blocks[0].nodes_of(te);
        let mut c = [[0.0; 3]; 10];
        for a in 0..10 {
            c[a] = tet10_mesh.coords[n[a].0];
        }
        assert!(tet10_gauss_points(&c, Some(ElemId(te)), None).unwrap().iter().all(|g| g.det_j > 0.0));
    }

    let hex20_mesh = build_distorted_hex20_patch_2x2x2(length);
    for he in 0..hex20_mesh.blocks[0].num_elems() {
        let n = hex20_mesh.blocks[0].nodes_of(he);
        let mut c = [[0.0; 3]; 20];
        for a in 0..20 {
            c[a] = hex20_mesh.coords[n[a].0];
        }
        assert!(hex20_gauss_points(&c, Some(ElemId(he)), None).unwrap().iter().all(|g| g.det_j > 0.0));
    }

    let a3 = [
        [1.4e-3, -0.7e-3, 0.5e-3],
        [0.4e-3, -1.0e-3, -0.6e-3],
        [-0.3e-3, 0.8e-3, 0.9e-3],
    ];
    let b3 = [0.03, -0.02, 0.05];
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let tr3 = a3[0][0] + a3[1][1] + a3[2][2];
    let exact_s3 = Stress::from_components(
        lam * tr3 + 2.0 * g_mod * a3[0][0],
        lam * tr3 + 2.0 * g_mod * a3[1][1],
        lam * tr3 + 2.0 * g_mod * a3[2][2],
        g_mod * (a3[0][1] + a3[1][0]),
        g_mod * (a3[1][2] + a3[2][1]),
        g_mod * (a3[2][0] + a3[0][2]),
    );
    for (tag, mesh) in [("tet10", &tet10_mesh), ("hex20", &hex20_mesh)] {
        let mut cset = ConstraintSet::new(1, format!("{tag}_patch"));
        let mut cid = 1u32;
        for &nid in &mesh.group_by_name("boundary").unwrap().nodes {
            let [x, y, z] = mesh.coords[nid.0];
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, a3[0][0] * x + a3[0][1] * y + a3[0][2] * z + b3[0]);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, a3[1][0] * x + a3[1][1] * y + a3[1][2] * z + b3[1]);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tz, a3[2][0] * x + a3[2][1] * y + a3[2][2] * z + b3[2]);
            cid += 1;
        }
        let case = make_case(tag, mesh.clone(), e, nu, SectionSpec::Solid3D, None, cset);
        let (phys, u, rec, r, mask, berr) = solve_spc_llt(&case, false, None);
        assert!(berr < 1e-12, "{tag} berr={berr}");
        let mut max_eu = 0.0_f64;
        let mut max_ref = 1e-3 * length;
        for nid in 0..mesh.num_nodes() {
            let [x, y, z] = mesh.coords[nid];
            let ex = a3[0][0] * x + a3[0][1] * y + a3[0][2] * z + b3[0];
            let ey = a3[1][0] * x + a3[1][1] * y + a3[1][2] * z + b3[1];
            let ez = a3[2][0] * x + a3[2][1] * y + a3[2][2] * z + b3[2];
            let ax = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
            let ay = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
            let az = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()];
            max_eu = max_eu.max(((ax - ex).powi(2) + (ay - ey).powi(2) + (az - ez).powi(2)).sqrt());
            max_ref = max_ref.max((ex * ex + ey * ey + ez * ez).sqrt());
        }
        assert!(max_eu / max_ref < 1e-12, "{tag} e_u = {}", max_eu / max_ref);
        let e_sig = error_stress(&rec.blocks[0].stresses, exact_s3, 1e-3 * e);
        assert!(e_sig < 1e-12, "{tag} e_sigma = {e_sig}");
        check_equilibrium(mesh, &phys.dof_layout, &phys.f_ext, &r, &mask, 1e-3 * e * length * length, length);
    }

    // --- 2. Selective B-bar Locking Prevention at nu = 0.4999 (Quad4 PlaneStrain & Hex8 Solid3D) ---
    let nu_inc = 0.4999_f64;
    let e_inc = 1000.0_f64;
    let l_beam = 4.0_f64;
    let h_beam = 2.0_f64;
    let p_tip = 10.0_f64;
    // Plane-strain beam bending analytical tip deflection: w = P L^3 / (3 E' I), E' = E / (1 - nu^2)
    let e_prime = e_inc / (1.0 - nu_inc * nu_inc);
    let i_beam = h_beam.powi(3) / 12.0;
    let w_eb = p_tip * l_beam.powi(3) / (3.0 * e_prime * i_beam);

    // 2a. Quad4 PlaneStrain cantilever (4 x 2 mesh)
    let m_q4 = generate_quad4_grid(l_beam, h_beam, 4, 2, PropertyId(1)).unwrap();
    let mut cs_q4 = ConstraintSet::new(1, "clamp_left");
    let mut cid = 1u32;
    for &nid in &m_q4.group_by_name("left").unwrap().nodes {
        cs_q4.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
        cs_q4.add_spc(ConstraintId(cid), nid, DofKind::Ty, 0.0);
        cid += 1;
    }
    let tip_q4 = m_q4.group_by_name("right").unwrap().nodes.clone();
    let ls_q4 = LoadSet {
        id: 1,
        name: "tip_shear".into(),
        nodal_loads: vec![
            NodalLoad { node: tip_q4[0], dof: DofKind::Ty, value: 0.25 * p_tip },
            NodalLoad { node: tip_q4[1], dof: DofKind::Ty, value: 0.50 * p_tip },
            NodalLoad { node: tip_q4[2], dof: DofKind::Ty, value: 0.25 * p_tip },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case_q4 = make_case("bbar_q4", m_q4.clone(), e_inc, nu_inc, SectionSpec::Solid2DPlaneStrain, Some(ls_q4), cs_q4);
    let (p_std4, u_std4, _, _, _, _) = solve_spc_llt(&case_q4, false, None);
    let (p_bb4, u_bb4, _, r_bb4, mask_bb4, _) = solve_spc_llt(&case_q4, true, None);
    let w_std4 = u_std4[p_std4.dof_layout.node_dof(tip_q4[1], DofKind::Ty).unwrap()];
    let w_bb4 = u_bb4[p_bb4.dof_layout.node_dof(tip_q4[1], DofKind::Ty).unwrap()];
    assert!(
        w_std4 / w_eb < 0.30,
        "Standard Quad4 should severely lock at nu=0.4999, got ratio {}",
        w_std4 / w_eb
    );
    assert!(
        w_bb4 / w_eb > 0.90 && w_bb4 > 4.0 * w_std4,
        "B-bar Quad4 must unlock bending at nu=0.4999: w_bb={w_bb4}, w_std={w_std4}, w_eb={w_eb}"
    );
    check_equilibrium(&m_q4, &p_bb4.dof_layout, &p_bb4.f_ext, &r_bb4, &mask_bb4, p_tip, l_beam);

    // 2b. Hex8 Solid3D cantilever (4 x 2 x 1 mesh)
    let m_h8 = generate_hex8_grid(l_beam, h_beam, 1.0, 4, 2, 1, PropertyId(1)).unwrap();
    let mut cs_h8 = ConstraintSet::new(1, "clamp_left_h8");
    let mut cid = 1u32;
    for &nid in &m_h8.group_by_name("x_min").unwrap().nodes {
        cs_h8.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
        cs_h8.add_spc(ConstraintId(cid), nid, DofKind::Ty, 0.0);
        cid += 1;
        cs_h8.add_spc(ConstraintId(cid), nid, DofKind::Tz, 0.0);
        cid += 1;
    }
    let tip_h8 = m_h8.group_by_name("x_max").unwrap().nodes.clone();
    let per_node_ty = p_tip / (tip_h8.len() as f64);
    let ls_h8 = LoadSet {
        id: 1,
        name: "tip_shear_3d".into(),
        nodal_loads: tip_h8
            .iter()
            .map(|&n| NodalLoad { node: n, dof: DofKind::Ty, value: per_node_ty })
            .collect(),
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case_h8 = make_case("bbar_h8", m_h8.clone(), e_inc, nu_inc, SectionSpec::Solid3D, Some(ls_h8), cs_h8);
    let (p_std8, u_std8, _, _, _, _) = solve_spc_llt(&case_h8, false, None);
    let (p_bb8, u_bb8, _, r_bb8, mask_bb8, _) = solve_spc_llt(&case_h8, true, None);
    let w_std8 = u_std8[p_std8.dof_layout.node_dof(tip_h8[1], DofKind::Ty).unwrap()];
    let w_bb8 = u_bb8[p_bb8.dof_layout.node_dof(tip_h8[1], DofKind::Ty).unwrap()];
    assert!(
        w_bb8 > 4.0 * w_std8 && w_bb8 / w_eb > 0.75,
        "B-bar Hex8 must unlock bending at nu=0.4999: w_bb={w_bb8}, w_std={w_std8}, w_eb={w_eb}"
    );
    check_equilibrium(&m_h8, &p_bb8.dof_layout, &p_bb8.f_ext, &r_bb8, &mask_bb8, p_tip, l_beam);
}

// ============================================================================
// Gate 2a: Kirsch Quarter-Annulus Curved Isoparametric Mesh Convergence (§7.2)
// ============================================================================

/// Exact plane-stress Kirsch solution (hole radius `a`, far-field uniaxial x-tension `s_inf`).
/// Returns `(u_xy, eps_in_plane [exx, eyy, gxy], sigma_in_plane [sxx, syy, txy])`.
fn kirsch_exact(x: f64, y: f64, a: f64, s_inf: f64, e: f64, nu: f64) -> ([f64; 2], [f64; 3], [f64; 3]) {
    let r = (x * x + y * y).sqrt();
    let theta = y.atan2(x);
    let (st, ct) = theta.sin_cos();
    let (s2, c2) = (2.0 * theta).sin_cos();

    let k = a / r;
    let k2 = k * k;
    let k4 = k2 * k2;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = (3.0 - nu) / (1.0 + nu);

    let s_rr = 0.5 * s_inf * (1.0 - k2) + 0.5 * s_inf * (1.0 - 4.0 * k2 + 3.0 * k4) * c2;
    let s_tt = 0.5 * s_inf * (1.0 + k2) - 0.5 * s_inf * (1.0 + 3.0 * k4) * c2;
    let t_rt = -0.5 * s_inf * (1.0 + 2.0 * k2 - 3.0 * k4) * s2;

    let s_xx = s_rr * ct * ct + s_tt * st * st - 2.0 * t_rt * st * ct;
    let s_yy = s_rr * st * st + s_tt * ct * ct + 2.0 * t_rt * st * ct;
    let t_xy = (s_rr - s_tt) * st * ct + t_rt * (ct * ct - st * st);

    let e_xx = (s_xx - nu * s_yy) / e;
    let e_yy = (s_yy - nu * s_xx) / e;
    let g_xy = t_xy / g;

    let ra = r / a;
    let u_r = (s_inf * a / (8.0 * g))
        * (ra * (kappa - 1.0) + 2.0 * k + 2.0 * (ra + k * (kappa + 1.0) - k * k2) * c2);
    let u_t = -(s_inf * a / (8.0 * g)) * (2.0 * (ra + k * (kappa - 1.0) + k * k2) * s2);

    let u_x = u_r * ct - u_t * st;
    let u_y = u_r * st + u_t * ct;
    ([u_x, u_y], [e_xx, e_yy, g_xy], [s_xx, s_yy, t_xy])
}

/// Exact outer-arc Kirsch Cartesian traction vector `[t_x, t_y]` on `r = R_outer`.
fn kirsch_outer_traction(x: f64, y: f64, a: f64, s_inf: f64, e: f64, nu: f64) -> [f64; 2] {
    let r = (x * x + y * y).sqrt();
    let nx = x / r;
    let ny = y / r;
    let (_, _, [sxx, syy, txy]) = kirsch_exact(x, y, a, s_inf, e, nu);
    [sxx * nx + txy * ny, txy * nx + syy * ny]
}

/// Polar-structured exponential-radial mapping `r(s) = a * (r_out / a)^s`, `theta(t) = (pi/2) * t`
/// keeping aspect ratios near 1 and asymptotically parallelogram under refinement (§7.2).
fn polar_point(s: f64, t: f64, a: f64, r_out: f64) -> [f64; 3] {
    let r = a * (r_out / a).powf(s);
    let theta = std::f64::consts::FRAC_PI_2 * t;
    [r * theta.cos(), r * theta.sin(), 0.0]
}

/// Builds a polar-structured quarter-annulus mesh (`Quad4` or curved `Quad8`) with `nr x nt` elements.
fn build_kirsch_mesh(nr: usize, nt: usize, a: f64, r_out: f64, quadratic: bool) -> (MeshIR, Vec<(ElemId, usize)>) {
    let mut coords = Vec::new();
    let mut outer_edges = Vec::new();
    let mut sym_y0 = Vec::new();
    let mut sym_x0 = Vec::new();

    let block = if !quadratic {
        let mut grid = vec![vec![NodeId(0); nr + 1]; nt + 1];
        for j in 0..=nt {
            let t = (j as f64) / (nt as f64);
            for i in 0..=nr {
                let s = (i as f64) / (nr as f64);
                let nid = NodeId(coords.len());
                coords.push(polar_point(s, t, a, r_out));
                grid[j][i] = nid;
                if j == 0 {
                    sym_y0.push(nid);
                }
                if j == nt {
                    sym_x0.push(nid);
                }
            }
        }
        let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
        let mut eid = 0usize;
        for j in 0..nt {
            for i in 0..nr {
                let nodes = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]];
                blk.push_element(ElemId(eid), &nodes).unwrap();
                if i + 1 == nr {
                    outer_edges.push((ElemId(eid), 1)); // face 1: [1, 2]
                }
                eid += 1;
            }
        }
        blk
    } else {
        let mut node_map = BTreeMap::<(usize, usize), NodeId>::new();
        for j in 0..=(2 * nt) {
            let t = (j as f64) / ((2 * nt) as f64);
            for i in 0..=(2 * nr) {
                if i % 2 == 1 && j % 2 == 1 {
                    continue;
                }
                let s = (i as f64) / ((2 * nr) as f64);
                let nid = NodeId(coords.len());
                coords.push(polar_point(s, t, a, r_out));
                node_map.insert((i, j), nid);
                if j == 0 {
                    sym_y0.push(nid);
                }
                if j == 2 * nt {
                    sym_x0.push(nid);
                }
            }
        }
        let mut blk = ElementBlock::new(CellType::Quad8, PropertyId(1));
        let mut eid = 0usize;
        for j in 0..nt {
            for i in 0..nr {
                let (i0, j0) = (2 * i, 2 * j);
                let nodes = [
                    node_map[&(i0, j0)],
                    node_map[&(i0 + 2, j0)],
                    node_map[&(i0 + 2, j0 + 2)],
                    node_map[&(i0, j0 + 2)],
                    node_map[&(i0 + 1, j0)],
                    node_map[&(i0 + 2, j0 + 1)],
                    node_map[&(i0 + 1, j0 + 2)],
                    node_map[&(i0, j0 + 1)],
                ];
                blk.push_element(ElemId(eid), &nodes).unwrap();
                if i + 1 == nr {
                    outer_edges.push((ElemId(eid), 1)); // face 1: [1, 2, 5]
                }
                eid += 1;
            }
        }
        blk
    };

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mesh = MeshIR {
        external_ids: ExternalIdMap::one_based(coords.len(), block.num_elems()),
        coords,
        blocks: vec![block],
        groups: vec![
            PhysicalGroup {
                id: GroupId(1),
                name: "sym_y0".into(),
                aliases: vec![],
                nodes: sym_y0,
                elements: vec![],
            },
            PhysicalGroup {
                id: GroupId(2),
                name: "sym_x0".into(),
                aliases: vec![],
                nodes: sym_x0,
                elements: vec![],
            },
        ],
        frames,
        node_frames: BTreeMap::new(),
        units_tag: None,
    };
    mesh.validate().unwrap();
    (mesh, outer_edges)
}

/// Computes exact `(L2_disp_error, energy_norm_error)` on a 2D `Quad4` or `Quad8` plane-stress mesh.
fn compute_2d_l2_and_energy_errors<F>(
    mesh: &MeshIR,
    layout: &kits::variational::DofLayout,
    u: &[f64],
    e: f64,
    nu: f64,
    exact_fn: F,
) -> (f64, f64)
where
    F: Fn(f64, f64) -> ([f64; 2], [f64; 3], [f64; 3]),
{
    let d_mat = Elastic::try_new(e, nu)
        .unwrap()
        .tangent_matrix(AnalysisMode::PlaneStress { thickness: 1.0 })
        .unwrap();
    let d3 = [
        [d_mat[0], d_mat[1], d_mat[3]],
        [d_mat[6], d_mat[7], d_mat[9]],
        [d_mat[18], d_mat[19], d_mat[21]],
    ];

    let blk = &mesh.blocks[0];
    let mut l2_sq = 0.0;
    let mut energy_sq = 0.0;

    for el in 0..blk.num_elems() {
        let nodes = blk.nodes_of(el);
        match blk.cell_type {
            CellType::Quad4 => {
                let mut coords = [[0.0; 2]; 4];
                let mut ue = [0.0; 8];
                for a in 0..4 {
                    coords[a] = [mesh.coords[nodes[a].0][0], mesh.coords[nodes[a].0][1]];
                    ue[2 * a] = u[layout.node_dof(nodes[a], DofKind::Tx).unwrap()];
                    ue[2 * a + 1] = u[layout.node_dof(nodes[a], DofKind::Ty).unwrap()];
                }
                let gps = quad4_gauss_points(&coords, Some(ElemId(el)), None).unwrap();
                for (gp, &w) in gps.iter().zip(QUAD4_GAUSS_WEIGHTS.iter()) {
                    let mut ux_h = 0.0;
                    let mut uy_h = 0.0;
                    for a in 0..4 {
                        ux_h += gp.n[a] * ue[2 * a];
                        uy_h += gp.n[a] * ue[2 * a + 1];
                    }
                    let eps_h = quad4_strain_at(&gp.b, &ue);
                    let ([ux_e, uy_e], eps_e, _) = exact_fn(gp.coords[0], gp.coords[1]);
                    let du_sq = (ux_h - ux_e).powi(2) + (uy_h - uy_e).powi(2);
                    let de = [eps_h.0[0] - eps_e[0], eps_h.0[1] - eps_e[1], eps_h.0[3] - eps_e[2]];
                    let mut d_de = [0.0; 3];
                    for r in 0..3 {
                        d_de[r] = d3[r][0] * de[0] + d3[r][1] * de[1] + d3[r][2] * de[2];
                    }
                    let en = de[0] * d_de[0] + de[1] * d_de[1] + de[2] * d_de[2];
                    l2_sq += du_sq * gp.det_j * w;
                    energy_sq += en * gp.det_j * w;
                }
            }
            CellType::Quad8 => {
                let mut coords = [[0.0; 2]; 8];
                let mut ue = [0.0; 16];
                for a in 0..8 {
                    coords[a] = [mesh.coords[nodes[a].0][0], mesh.coords[nodes[a].0][1]];
                    ue[2 * a] = u[layout.node_dof(nodes[a], DofKind::Tx).unwrap()];
                    ue[2 * a + 1] = u[layout.node_dof(nodes[a], DofKind::Ty).unwrap()];
                }
                let gps = quad8_gauss_points(&coords, Some(ElemId(el)), None).unwrap();
                for (gp, &w) in gps.iter().zip(QUAD8_GAUSS_WEIGHTS.iter()) {
                    let mut ux_h = 0.0;
                    let mut uy_h = 0.0;
                    for a in 0..8 {
                        ux_h += gp.n[a] * ue[2 * a];
                        uy_h += gp.n[a] * ue[2 * a + 1];
                    }
                    let eps_h = quad8_strain_at(&gp.b, &ue);
                    let ([ux_e, uy_e], eps_e, _) = exact_fn(gp.coords[0], gp.coords[1]);
                    let du_sq = (ux_h - ux_e).powi(2) + (uy_h - uy_e).powi(2);
                    let de = [eps_h.0[0] - eps_e[0], eps_h.0[1] - eps_e[1], eps_h.0[3] - eps_e[2]];
                    let mut d_de = [0.0; 3];
                    for r in 0..3 {
                        d_de[r] = d3[r][0] * de[0] + d3[r][1] * de[1] + d3[r][2] * de[2];
                    }
                    let en = de[0] * d_de[0] + de[1] * d_de[1] + de[2] * d_de[2];
                    l2_sq += du_sq * gp.det_j * w;
                    energy_sq += en * gp.det_j * w;
                }
            }
            other => panic!("unsupported cell {other:?}"),
        }
    }

    (l2_sq.sqrt(), energy_sq.sqrt())
}

#[test]
fn m6_gate2_kirsch_quarter_annulus_quad4_and_quad8_convergence() {
    let a = 1.0;
    let r_out = 5.0 * a;
    let s_inf = 100.0;
    let e = 100_000.0;
    let nu = 0.3;

    let run_kirsch_family = |quadratic: bool, levels: &[usize]| -> (Vec<f64>, Vec<f64>) {
        let mut l2_errs = Vec::new();
        let mut en_errs = Vec::new();
        for &n in levels {
            let (mesh, outer_edges) = build_kirsch_mesh(n, n, a, r_out, quadratic);
            let mut cset = ConstraintSet::new(1, "kirsch_sym");
            let mut cid = 1u32;
            for &nid in &mesh.group_by_name("sym_y0").unwrap().nodes {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, 0.0);
                cid += 1;
            }
            for &nid in &mesh.group_by_name("sym_x0").unwrap().nodes {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
                cid += 1;
            }
            let case = make_case(
                "kirsch",
                mesh.clone(),
                e,
                nu,
                SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                None,
                cset,
            );
            let layout = FemAssembler::build_dof_layout(&mesh).unwrap();
            let mut f_arc = vec![0.0; layout.num_dofs()];
            let blk = &mesh.blocks[0];
            for &(eid, face_idx) in &outer_edges {
                let nodes = blk.nodes_of(eid.0);
                let face = blk.cell_type.canonical_faces()[face_idx];
                if !quadratic {
                    let n0 = nodes[face[0]];
                    let n1 = nodes[face[1]];
                    let p0 = [mesh.coords[n0.0][0], mesh.coords[n0.0][1]];
                    let p1 = [mesh.coords[n1.0][0], mesh.coords[n1.0][1]];
                    let t0 = kirsch_outer_traction(p0[0], p0[1], a, s_inf, e, nu);
                    let t1 = kirsch_outer_traction(p1[0], p1[1], a, s_inf, e, nu);
                    let fe = quad4_edge_traction_linear(p0, p1, t0, t1, 1.0).unwrap();
                    f_arc[layout.node_dof(n0, DofKind::Tx).unwrap()] += fe[0];
                    f_arc[layout.node_dof(n0, DofKind::Ty).unwrap()] += fe[1];
                    f_arc[layout.node_dof(n1, DofKind::Tx).unwrap()] += fe[2];
                    f_arc[layout.node_dof(n1, DofKind::Ty).unwrap()] += fe[3];
                } else {
                    let n0 = nodes[face[0]];
                    let n1 = nodes[face[1]];
                    let nm = nodes[face[2]];
                    let p0 = [mesh.coords[n0.0][0], mesh.coords[n0.0][1]];
                    let p1 = [mesh.coords[n1.0][0], mesh.coords[n1.0][1]];
                    let pm = [mesh.coords[nm.0][0], mesh.coords[nm.0][1]];
                    let t0 = kirsch_outer_traction(p0[0], p0[1], a, s_inf, e, nu);
                    let t1 = kirsch_outer_traction(p1[0], p1[1], a, s_inf, e, nu);
                    let tm = kirsch_outer_traction(pm[0], pm[1], a, s_inf, e, nu);
                    let fe = quad8_edge_traction_quadratic(&[p0, p1, pm], &[t0, t1, tm], 1.0).unwrap();
                    f_arc[layout.node_dof(n0, DofKind::Tx).unwrap()] += fe[0];
                    f_arc[layout.node_dof(n0, DofKind::Ty).unwrap()] += fe[1];
                    f_arc[layout.node_dof(n1, DofKind::Tx).unwrap()] += fe[2];
                    f_arc[layout.node_dof(n1, DofKind::Ty).unwrap()] += fe[3];
                    f_arc[layout.node_dof(nm, DofKind::Tx).unwrap()] += fe[4];
                    f_arc[layout.node_dof(nm, DofKind::Ty).unwrap()] += fe[5];
                }
            }

            let (phys, u, _, r, mask, berr) = solve_spc_llt(&case, false, Some(&f_arc));
            assert!(berr < 1e-12);
            check_equilibrium(&mesh, &phys.dof_layout, &phys.f_ext, &r, &mask, s_inf * r_out, r_out);
            let (l2, en) = compute_2d_l2_and_energy_errors(&mesh, &phys.dof_layout, &u, e, nu, |x, y| {
                kirsch_exact(x, y, a, s_inf, e, nu)
            });
            l2_errs.push(l2);
            en_errs.push(en);
        }
        (l2_errs, en_errs)
    };

    // h, h/2, h/4, h/8 refinement levels (4, 8, 16, 32)
    let levels = [4usize, 8, 16, 32];
    let (q4_l2, q4_en) = run_kirsch_family(false, &levels);
    let q4_l2_min = (q4_l2[1] / q4_l2[2]).log2().min((q4_l2[2] / q4_l2[3]).log2());
    let q4_en_min = (q4_en[1] / q4_en[2]).log2().min((q4_en[2] / q4_en[3]).log2());
    assert!(
        q4_l2_min >= 1.8 && q4_en_min >= 0.9,
        "Kirsch Quad4 convergence rates below §7.2 targets: L2_min={q4_l2_min} (errs={q4_l2:?}), En_min={q4_en_min} (errs={q4_en:?})"
    );

    let (q8_l2, q8_en) = run_kirsch_family(true, &levels);
    let q8_l2_min = (q8_l2[1] / q8_l2[2]).log2().min((q8_l2[2] / q8_l2[3]).log2());
    let q8_en_min = (q8_en[1] / q8_en[2]).log2().min((q8_en[2] / q8_en[3]).log2());
    assert!(
        q8_l2_min >= 2.7 && q8_en_min >= 1.8,
        "Kirsch Quad8 curved convergence rates below §7.2 targets: L2_min={q8_l2_min} (errs={q8_l2:?}), En_min={q8_en_min} (errs={q8_en:?})"
    );
}

// ============================================================================
// Gate 2b: Timoshenko 2D Cantilever Beam Mesh Convergence (§7.2)
// ============================================================================

/// Exact 2D plane-stress Timoshenko cantilever on `[0, L] x [-c, c]` under tip shear `+P` in `+y`.
fn timoshenko_beam_exact(
    x: f64,
    y: f64,
    l: f64,
    c: f64,
    p: f64,
    e: f64,
    nu: f64,
) -> ([f64; 2], [f64; 3], [f64; 3]) {
    let i_mom = 2.0 * c.powi(3) / 3.0;
    let g = e / (2.0 * (1.0 + nu));

    let s_xx = -p * (l - x) * y / i_mom;
    let s_yy = 0.0;
    let t_xy = p * (c * c - y * y) / (2.0 * i_mom);

    let e_xx = s_xx / e;
    let e_yy = -nu * s_xx / e;
    let g_xy = t_xy / g;

    let ux = -(p * y / (6.0 * e * i_mom)) * ((6.0 * l - 3.0 * x) * x + (2.0 + nu) * (y * y - c * c));
    let uy = (p / (6.0 * e * i_mom))
        * (3.0 * nu * y * y * (l - x) + (4.0 + 5.0 * nu) * c * c * x + (3.0 * l - x) * x * x);
    ([ux, uy], [e_xx, e_yy, g_xy], [s_xx, s_yy, t_xy])
}

fn build_beam_mesh(nx: usize, ny: usize, l: f64, c: f64, quadratic: bool) -> (MeshIR, Vec<(ElemId, usize)>) {
    let mut coords = Vec::new();
    let mut left_nodes = Vec::new();
    let mut right_edges = Vec::new();

    let block = if !quadratic {
        let mut grid = vec![vec![NodeId(0); nx + 1]; ny + 1];
        for j in 0..=ny {
            let y = -c + 2.0 * c * (j as f64) / (ny as f64);
            for i in 0..=nx {
                let x = l * (i as f64) / (nx as f64);
                let nid = NodeId(coords.len());
                coords.push([x, y, 0.0]);
                grid[j][i] = nid;
                if i == 0 {
                    left_nodes.push(nid);
                }
            }
        }
        let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
        let mut eid = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                blk.push_element(ElemId(eid), &[grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]])
                    .unwrap();
                if i + 1 == nx {
                    right_edges.push((ElemId(eid), 1));
                }
                eid += 1;
            }
        }
        blk
    } else {
        let mut node_map = BTreeMap::<(usize, usize), NodeId>::new();
        for j in 0..=(2 * ny) {
            let y = -c + 2.0 * c * (j as f64) / ((2 * ny) as f64);
            for i in 0..=(2 * nx) {
                if i % 2 == 1 && j % 2 == 1 {
                    continue;
                }
                let x = l * (i as f64) / ((2 * nx) as f64);
                let nid = NodeId(coords.len());
                coords.push([x, y, 0.0]);
                node_map.insert((i, j), nid);
                if i == 0 {
                    left_nodes.push(nid);
                }
            }
        }
        let mut blk = ElementBlock::new(CellType::Quad8, PropertyId(1));
        let mut eid = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                let (i0, j0) = (2 * i, 2 * j);
                let nodes = [
                    node_map[&(i0, j0)],
                    node_map[&(i0 + 2, j0)],
                    node_map[&(i0 + 2, j0 + 2)],
                    node_map[&(i0, j0 + 2)],
                    node_map[&(i0 + 1, j0)],
                    node_map[&(i0 + 2, j0 + 1)],
                    node_map[&(i0 + 1, j0 + 2)],
                    node_map[&(i0, j0 + 1)],
                ];
                blk.push_element(ElemId(eid), &nodes).unwrap();
                if i + 1 == nx {
                    right_edges.push((ElemId(eid), 1));
                }
                eid += 1;
            }
        }
        blk
    };

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mesh = MeshIR {
        external_ids: ExternalIdMap::one_based(coords.len(), block.num_elems()),
        coords,
        blocks: vec![block],
        groups: vec![PhysicalGroup {
            id: GroupId(1),
            name: "left".into(),
            aliases: vec![],
            nodes: left_nodes,
            elements: vec![],
        }],
        frames,
        node_frames: BTreeMap::new(),
        units_tag: None,
    };
    mesh.validate().unwrap();
    (mesh, right_edges)
}

#[test]
fn m6_gate2_cantilever_beam_quad4_and_quad8_convergence() {
    let l = 8.0;
    let c = 1.0;
    let p = 100.0;
    let e = 100_000.0;
    let nu = 0.3;

    let run_beam = |quadratic: bool, scales: &[usize]| -> (Vec<f64>, Vec<f64>) {
        let mut l2_errs = Vec::new();
        let mut en_errs = Vec::new();
        for &s in scales {
            let (nx, ny) = (4 * s, s);
            let (mesh, right_edges) = build_beam_mesh(nx, ny, l, c, quadratic);
            let mut cset = ConstraintSet::new(1, "beam_left_exact");
            let mut cid = 1u32;
            for &nid in &mesh.group_by_name("left").unwrap().nodes {
                let [x, y, _] = mesh.coords[nid.0];
                let ([ux, uy], _, _) = timoshenko_beam_exact(x, y, l, c, p, e, nu);
                cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, ux);
                cid += 1;
                cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, uy);
                cid += 1;
            }
            let case = make_case(
                "timoshenko_beam",
                mesh.clone(),
                e,
                nu,
                SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                None,
                cset,
            );
            let layout = FemAssembler::build_dof_layout(&mesh).unwrap();
            let mut f_tip = vec![0.0; layout.num_dofs()];
            let blk = &mesh.blocks[0];
            for &(eid, face_idx) in &right_edges {
                let nodes = blk.nodes_of(eid.0);
                let face = blk.cell_type.canonical_faces()[face_idx];
                if !quadratic {
                    let n0 = nodes[face[0]];
                    let n1 = nodes[face[1]];
                    let p0 = [mesh.coords[n0.0][0], mesh.coords[n0.0][1]];
                    let p1 = [mesh.coords[n1.0][0], mesh.coords[n1.0][1]];
                    let (_, _, [_, _, txy0]) = timoshenko_beam_exact(p0[0], p0[1], l, c, p, e, nu);
                    let (_, _, [_, _, txy1]) = timoshenko_beam_exact(p1[0], p1[1], l, c, p, e, nu);
                    let fe = quad4_edge_traction_linear(p0, p1, [0.0, txy0], [0.0, txy1], 1.0).unwrap();
                    f_tip[layout.node_dof(n0, DofKind::Tx).unwrap()] += fe[0];
                    f_tip[layout.node_dof(n0, DofKind::Ty).unwrap()] += fe[1];
                    f_tip[layout.node_dof(n1, DofKind::Tx).unwrap()] += fe[2];
                    f_tip[layout.node_dof(n1, DofKind::Ty).unwrap()] += fe[3];
                } else {
                    let n0 = nodes[face[0]];
                    let n1 = nodes[face[1]];
                    let nm = nodes[face[2]];
                    let p0 = [mesh.coords[n0.0][0], mesh.coords[n0.0][1]];
                    let p1 = [mesh.coords[n1.0][0], mesh.coords[n1.0][1]];
                    let pm = [mesh.coords[nm.0][0], mesh.coords[nm.0][1]];
                    let (_, _, [_, _, txy0]) = timoshenko_beam_exact(p0[0], p0[1], l, c, p, e, nu);
                    let (_, _, [_, _, txy1]) = timoshenko_beam_exact(p1[0], p1[1], l, c, p, e, nu);
                    let (_, _, [_, _, txym]) = timoshenko_beam_exact(pm[0], pm[1], l, c, p, e, nu);
                    let fe = quad8_edge_traction_quadratic(
                        &[p0, p1, pm],
                        &[[0.0, txy0], [0.0, txy1], [0.0, txym]],
                        1.0,
                    )
                    .unwrap();
                    f_tip[layout.node_dof(n0, DofKind::Tx).unwrap()] += fe[0];
                    f_tip[layout.node_dof(n0, DofKind::Ty).unwrap()] += fe[1];
                    f_tip[layout.node_dof(n1, DofKind::Tx).unwrap()] += fe[2];
                    f_tip[layout.node_dof(n1, DofKind::Ty).unwrap()] += fe[3];
                    f_tip[layout.node_dof(nm, DofKind::Tx).unwrap()] += fe[4];
                    f_tip[layout.node_dof(nm, DofKind::Ty).unwrap()] += fe[5];
                }
            }

            let (phys, u, _, r, mask, berr) = solve_spc_llt(&case, false, Some(&f_tip));
            assert!(berr < 1e-12);
            check_equilibrium(&mesh, &phys.dof_layout, &phys.f_ext, &r, &mask, p, l);
            let (l2, en) = compute_2d_l2_and_energy_errors(&mesh, &phys.dof_layout, &u, e, nu, |x, y| {
                timoshenko_beam_exact(x, y, l, c, p, e, nu)
            });
            l2_errs.push(l2);
            en_errs.push(en);
        }
        (l2_errs, en_errs)
    };

    // h, h/2, h/4, h/8 -> scales 1, 2, 4, 8
    let scales = [1usize, 2, 4, 8];
    let (q4_l2, q4_en) = run_beam(false, &scales);
    let q4_l2_min = (q4_l2[1] / q4_l2[2]).log2().min((q4_l2[2] / q4_l2[3]).log2());
    let q4_en_min = (q4_en[1] / q4_en[2]).log2().min((q4_en[2] / q4_en[3]).log2());
    assert!(
        q4_l2_min >= 1.8 && q4_en_min >= 0.9,
        "Cantilever Quad4 rates below §7.2 targets: L2_min={q4_l2_min} ({q4_l2:?}), En_min={q4_en_min} ({q4_en:?})"
    );

    let (q8_l2, q8_en) = run_beam(true, &scales);
    let q8_l2_min = (q8_l2[1] / q8_l2[2]).log2().min((q8_l2[2] / q8_l2[3]).log2());
    let q8_en_min = (q8_en[1] / q8_en[2]).log2().min((q8_en[2] / q8_en[3]).log2());
    assert!(
        q8_l2_min >= 2.7 && q8_en_min >= 1.8,
        "Cantilever Quad8 rates below §7.2 targets: L2_min={q8_l2_min} ({q8_l2:?}), En_min={q8_en_min} ({q8_en:?})"
    );
}

// ============================================================================
// Gate 3: Per-Property Nodal Smoothing Preserves Bi-Material Stress Jump (§5.2)
// ============================================================================

#[test]
fn m6_gate3_per_property_nodal_smoothing_preserves_bimaterial_jump() {
    // Two-property 4x2 Quad4 plate on [0, 2] x [0, 1]:
    //   Left half (x in [0, 1]):  PropertyId(1), E1 = 1e6, nu = 0.0
    //   Right half (x in [1, 2]): PropertyId(2), E2 = 1e7, nu = 0.0
    // Uniform vertical strain eps_yy = 1e-3 produces exact 10x stress jump across x = 1:
    //   sigma_yy(prop 1) = 1_000.0, sigma_yy(prop 2) = 10_000.0!
    let base = generate_quad4_grid(2.0, 1.0, 4, 2, PropertyId(1)).unwrap();
    let mut blk1 = ElementBlock::new(CellType::Quad4, PropertyId(1));
    let mut blk2 = ElementBlock::new(CellType::Quad4, PropertyId(2));
    for e_idx in 0..base.blocks[0].num_elems() {
        let nodes = base.blocks[0].nodes_of(e_idx);
        let cx: f64 = nodes.iter().map(|n| base.coords[n.0][0]).sum::<f64>() / 4.0;
        if cx < 1.0 {
            blk1.push_element(ElemId(e_idx), nodes).unwrap();
        } else {
            blk2.push_element(ElemId(e_idx), nodes).unwrap();
        }
    }
    let mut mesh = base;
    mesh.blocks = vec![blk1, blk2];
    mesh.validate().unwrap();

    let mut cset = ConstraintSet::new(1, "uniform_eyy");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("bottom").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, 0.0);
        cid += 1;
    }
    for &nid in &mesh.group_by_name("top").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, 1e-3);
        cid += 1;
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Tx, 0.0);

    let case = CaseIR {
        name: "m6_bimaterial_smoothing".into(),
        mesh: std::sync::Arc::new(mesh.clone()),
        materials: BTreeMap::from([
            (
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "soft".into(),
                    model_plugin_id: ELASTIC_PLUGIN_ID.into(),
                    params: BTreeMap::from([("E".into(), 1e6), ("nu".into(), 0.0)]),
                    aliases: vec![],
                },
            ),
            (
                MaterialId(2),
                MaterialSpec {
                    id: MaterialId(2),
                    name: "stiff".into(),
                    model_plugin_id: ELASTIC_PLUGIN_ID.into(),
                    params: BTreeMap::from([("E".into(), 1e7), ("nu".into(), 0.0)]),
                    aliases: vec![],
                },
            ),
        ]),
        properties: BTreeMap::from([
            (
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "left_soft".into(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                    aliases: vec![],
                },
            ),
            (
                PropertyId(2),
                PropertySpec {
                    id: PropertyId(2),
                    name: "right_stiff".into(),
                    material_id: MaterialId(2),
                    section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                    aliases: vec![],
                },
            ),
        ]),
        load_sets: BTreeMap::new(),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".into(),
            load_set_id: None,
            constraint_set_id: Some(1),
            temp_load_set_id: None,
            temp_init_set_id: None,
method_id: None,
statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    };

    let (_, _, rec, _, _, berr) = solve_spc_llt(&case, false, None);
    assert!(berr < 1e-12);
    let raw_gp_before_0 = rec.blocks[0].stresses.clone();
    let raw_gp_before_1 = rec.blocks[1].stresses.clone();

    // Shared interface nodes on x == 1.0
    let interface_nodes: Vec<NodeId> = (0..mesh.num_nodes())
        .filter(|&nid| (mesh.coords[nid][0] - 1.0).abs() < 1e-12)
        .map(NodeId)
        .collect();
    assert_eq!(interface_nodes.len(), 3);

    for method in [SmoothingMethod::NodalAverage, SmoothingMethod::SuperconvergentPatchRecovery] {
        let cfg = SmoothingConfig {
            method,
            per_property_group: true,
        };
        let smoothed = smooth_nodal_stresses(&case, &rec, &cfg).unwrap();
        assert!(smoothed.per_property_group);
        let g1 = smoothed.group_for_property(PropertyId(1)).unwrap();
        let g2 = smoothed.group_for_property(PropertyId(2)).unwrap();

        for &nid in &interface_nodes {
            let s1 = g1.stress_at(nid).unwrap();
            let s2 = g2.stress_at(nid).unwrap();
            assert!(
                (s1.0[1] - 1_000.0).abs() < 1e-8,
                "{method:?} Prop 1 interface stress_yy = {}, expected 1000.0",
                s1.0[1]
            );
            assert!(
                (s2.0[1] - 10_000.0).abs() < 1e-7,
                "{method:?} Prop 2 interface stress_yy = {}, expected 10000.0",
                s2.0[1]
            );
        }

        // Exported smoothed FieldBuffer carries LocationKind::Node, strictly separate from GaussPoint.
        let buf_node = g1.to_field_buffer("stress_prop1", Some("MPa".into())).unwrap();
        assert_eq!(buf_node.meta().location.as_str(), LocationKind::Node.to_tag().as_str());
        let buf_gp = rec.blocks[0]
            .to_stress_field_buffer("stress_gp_0", Some("MPa".into()))
            .unwrap();
        assert_eq!(buf_gp.meta().location.as_str(), LocationKind::GaussPoint.to_tag().as_str());
    }

    // Raw Gauss-point buffers remain completely untouched.
    assert_eq!(rec.blocks[0].stresses, raw_gp_before_0);
    assert_eq!(rec.blocks[1].stresses, raw_gp_before_1);
}

// ============================================================================
// Gate 4: Bidirectional `.bdf <-> .inp` Independent Physical Equivalence &
//         Abaqus Multi-`*STEP` `OP=MOD` vs `OP=NEW` Inheritance (§5.1)
// ============================================================================

#[test]
fn m6_gate4_bidirectional_bdf_inp_physical_equivalence_and_step_inheritance() {
    // --- Part A: .bdf -> CaseIR -> .inp -> CaseIR independent physical equivalence ---
    let bdf_src = r#"SOL 101
CEND
TITLE = BIDIRECTIONAL BDF INP EQUIVALENCE 3D SOLID
SUBCASE 1
  SPC = 10
  MPC = 20
  LOAD = 30
BEGIN BULK
GRID,101,0,0.0,0.0,0.0
GRID,102,0,1.0,0.0,0.0
GRID,103,0,1.0,1.0,0.0
GRID,104,0,0.0,1.0,0.0
GRID,105,0,0.0,0.0,1.0
GRID,106,0,1.0,0.0,1.0
GRID,107,0,1.0,1.0,1.0
GRID,108,0,0.0,1.0,1.0
CHEXA,501,1,101,102,103,104,105,106,+E1
+E1,107,108
$ Explicit full 2x2x2 integration matches Abaqus C3D8 identically
PSOLID,1,1,0,2,,FULL
MAT1,1,2.0+5,,0.3
SPC1,10,123,101,104,105,108
$ Collinear internal MPC tying node 103 Ty to node 102 Ty (along y-axis edge)
MPC,20,103,2,1.0,102,2,-1.0
FORCE,30,102,0,100.0,1.0,-0.3,0.2
FORCE,30,107,0,80.0,1.0,0.4,-0.1
ENDDATA
"#;

    let (case_bdf, rep_bdf) =
        import_deck_str(DeckFormat::NastranBdf, bdf_src, &ImportOptions::default()).unwrap();
    assert!(rep_bdf.lossless);

    let (inp_text, rep_exp) =
        export_deck_string(DeckFormat::AbaqusInp, &case_bdf, &ExportOptions::default()).unwrap();
    assert!(rep_exp.unsupported_physics_count == 0);

    let (case_inp, rep_inp) =
        import_deck_str(DeckFormat::AbaqusInp, &inp_text, &ImportOptions::default()).unwrap();
    assert!(rep_inp.lossless);

    // Solve BOTH CaseIRs independently using FemAssembler + EliminationConstraintPass + FaerLlt!
    let solve_any = |case: &CaseIR| -> (kits::variational::PhysicalSystem, Vec<f64>, Vec<f64>, Vec<bool>) {
        let mut asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        });
        for (&mid, spec) in &case.materials {
            asm.register_material(mid, Arc::new(Elastic::from_spec(spec).unwrap()) as Arc<dyn ConstitutiveModel>);
        }
        let (lid, cid) = match &case.analysis {
            AnalysisSequence::IndependentCases(cs) => (cs[0].load_set_id, cs[0].constraint_set_id),
            AnalysisSequence::SequentialSteps(ss) => (ss[0].load_set_id, ss[0].constraint_set_id),
        };
        let phys = asm
            .assemble_physical_system(case, lid, cid, VersionChain::new())
            .unwrap();
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                phys.constraints_support.clone(),
                phys.constraints_mpc.clone(),
            )
            .unwrap(),
        );
        let (red, tok) = elim.forward(phys.into_initial_reduced()).unwrap();
        let llt = FaerLltSolver::default();
        let sym = llt.analyze_typed(&red.matrix.pattern(), red.versions.pattern).unwrap();
        let fac = llt.factorize_typed(&sym, &red.matrix, red.versions.numeric).unwrap();
        let mut u_red = vec![0.0; red.active_dof_count];
        let st = fac.solve_with_stats(&red.rhs, &mut u_red).unwrap();
        assert!(st.backward_error < 1e-12);

        let mut stack = RecoveryStack::new();
        stack.push(Arc::clone(&elim) as Arc<dyn SystemPass>, tok.clone());
        let sol = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        let rec = asm.compute_internal_forces(case, &phys, &sol.u).unwrap();
        let (_, lm) = elim
            .recover_multipliers(&rec.f_int, &phys.f_ext, &tok)
            .unwrap();
        let r_s = rec.support_reactions(&phys, lm.as_deref()).unwrap();
        let mut mask = vec![false; phys.dof_layout.num_dofs()];
        if let Some((cs, _)) = &phys.constraints_support {
            for col in 0..cs.ncols() {
                if cs.col_ptrs()[col] < cs.col_ptrs()[col + 1] {
                    mask[col] = true;
                }
            }
        }
        (phys, sol.u, r_s, mask)
    };

    let (phys_bdf, u_bdf, r_bdf, mask_bdf) = solve_any(&case_bdf);
    let (phys_inp, u_inp, r_inp, mask_inp) = solve_any(&case_inp);

    // Compare by external node ID across both independently solved models (< 1e-11)!
    let u_scale = 1e-4_f64.max(u_bdf.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let r_scale = 100.0_f64.max(r_bdf.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    for ext_gid in 101..=108 {
        let nb = case_bdf.mesh.external_ids.internal_node_id(ext_gid).unwrap();
        let ni = case_inp.mesh.external_ids.internal_node_id(ext_gid).unwrap();
        for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            let db = phys_bdf.dof_layout.node_dof(nb, kind).unwrap();
            let di = phys_inp.dof_layout.node_dof(ni, kind).unwrap();
            assert!((phys_bdf.f_ext[db] - phys_inp.f_ext[di]).abs() / r_scale < 1e-12);
            assert!((u_bdf[db] - u_inp[di]).abs() / u_scale < 1e-11);
            assert!((r_bdf[db] - r_inp[di]).abs() / r_scale < 1e-11);
        }
    }
    check_equilibrium(&case_bdf.mesh, &phys_bdf.dof_layout, &phys_bdf.f_ext, &r_bdf, &mask_bdf, 180.0, 1.0);
    check_equilibrium(&case_inp.mesh, &phys_inp.dof_layout, &phys_inp.f_ext, &r_inp, &mask_inp, 180.0, 1.0);

    // --- Part B: Abaqus Multi-*STEP OP=MOD (Inherit) vs OP=NEW (Replace) Physical Verification ---
    let inp_multi = r#"*HEADING
Multi-step OP=MOD vs OP=NEW inheritance verification
*NODE
1, 0.0, 0.0
2, 1.0, 0.0
3, 1.0, 1.0
4, 0.0, 1.0
*ELEMENT, TYPE=CPS4, ELSET=EALL
1, 1, 2, 3, 4
*MATERIAL, NAME=MAT1
*ELASTIC
1000.0, 0.0
*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1
1.0
*STEP, NAME=STEP1
*STATIC
*BOUNDARY
1, 1, 2, 0.0
4, 1, 1, 0.0
*CLOAD
2, 1, 50.0
3, 1, 50.0
*END STEP
*STEP, NAME=STEP2_MOD
*STATIC
*CLOAD, OP=MOD
2, 1, 100.0
*END STEP
*STEP, NAME=STEP3_NEW
*STATIC
*CLOAD, OP=NEW
2, 1, 25.0
3, 1, 25.0
*END STEP
"#;
    let (case_ms, rep_ms) =
        import_deck_str(DeckFormat::AbaqusInp, inp_multi, &ImportOptions::default()).unwrap();
    assert!(rep_ms.lossless);
    let steps = match &case_ms.analysis {
        AnalysisSequence::SequentialSteps(s) => s,
        _ => panic!("Abaqus *STEP must map strictly to SequentialSteps"),
    };
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[1].load_policy, StepInheritance::Inherit);
    assert_eq!(steps[2].load_policy, StepInheritance::Replace);

    let mut asm_ms = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, spec) in &case_ms.materials {
        asm_ms.register_material(mid, Arc::new(Elastic::from_spec(spec).unwrap()) as Arc<dyn ConstitutiveModel>);
    }

    // Solve each step's resolved load/BC set and verify exact physical displacement scaling!
    // Unit square E=1000, nu=0, t=1: total Fx -> mean u_x(x=1) = Fx / 1000.
    //   Step 1: Fx = 50 + 50 = 100 => u_x(right) = 0.10
    //   Step 2 (OP=MOD): overrides/modifies node 2 to 100 while inheriting node 3 = 50 => Fx = 150
    //   Step 3 (OP=NEW): replaces loads completely with 25 + 25 = 50 => u_x(right) = 0.05
    let mut step_total_fx = Vec::new();
    for step in steps {
        let phys = asm_ms
            .assemble_physical_system(&case_ms, step.load_set_id, step.constraint_set_id, VersionChain::new())
            .unwrap();
        let total_fx: f64 = (0..case_ms.mesh.num_nodes())
            .map(|n| phys.f_ext[phys.dof_layout.node_dof(NodeId(n), DofKind::Tx).unwrap()])
            .sum();
        step_total_fx.push(total_fx);
    }
    assert!((step_total_fx[0] - 100.0).abs() < 1e-12);
    assert!(
        (step_total_fx[1] - 150.0).abs() < 1e-12,
        "Step 2 OP=MOD must keep node 3 (50) and update node 2 (100) => 150, got {}",
        step_total_fx[1]
    );
    assert!(
        (step_total_fx[2] - 50.0).abs() < 1e-12,
        "Step 3 OP=NEW must replace all previous CLOADs => 50, got {}",
        step_total_fx[2]
    );
}

// ============================================================================
// Gate 5: DAG Collective Comm Serialization & MockMultiRank Halo/AllReduce (§3.6)
// ============================================================================

#[test]
fn m6_gate5_dag_comm_serialization_and_mock_multirank_halo_allreduce() {
    // --- Part A: Distributed MockMultiRank Halo Exchange & AllReduce matching serial SOL 101 ---
    let mesh = generate_quad4_grid(2.0, 2.0, 4, 4, PropertyId(1)).unwrap();
    let mut cset = ConstraintSet::new(1, "left_fixed");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("left").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);
    let load_set = LoadSet {
        id: 1,
        name: "right_traction".into(),
        nodal_loads: vec![],
        tractions: (0..4)
            .map(|j| SurfaceTraction {
                elem: ElemId(j * 4 + 3),
                face_idx: 1,
                traction: [100.0, 0.0, 0.0],
            })
            .collect(),
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case = make_case(
        "m6_dist_sol101",
        mesh.clone(),
        210_000.0,
        0.3,
        SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
        Some(load_set),
        cset,
    );
    let (phys, u_serial, _, _, _, berr) = solve_spc_llt(&case, false, None);
    assert!(berr < 1e-12);

    // Serial global norms and K*u dot product.
    let n_dofs = u_serial.len();
    let mut ku_serial = vec![0.0; n_dofs];
    phys.stiffness.spmv(&u_serial, &mut ku_serial).unwrap();
    let serial_l2 = u_serial.iter().map(|v| v * v).sum::<f64>().sqrt();
    let serial_inf = u_serial.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let serial_dot: f64 = u_serial.iter().zip(ku_serial.iter()).map(|(a, b)| a * b).sum();

    // Partition DOFs across 2 ranks with overlapping ghost halo DOFs at the partition boundary!
    let split = n_dofs / 2;
    let halo_width = 6usize;
    let r0_owned: Vec<usize> = (0..split).collect();
    let r0_ghosts: Vec<(usize, usize)> = (split..split + halo_width).map(|g| (g, 1)).collect();

    let r1_owned: Vec<usize> = (split..n_dofs).collect();
    let r1_ghosts: Vec<(usize, usize)> = (split - halo_width..split).map(|g| (g, 0)).collect();

    let map0 = PartitionedIndexMap::try_new(0, 2, r0_owned, r0_ghosts).unwrap();
    let map1 = PartitionedIndexMap::try_new(1, 2, r1_owned, r1_ghosts).unwrap();
    let mut ranks = MockMultiRank::new_world(2).unwrap();
    let comm1 = ranks.pop().unwrap();
    let comm0 = ranks.pop().unwrap();

    let u_ser_0 = u_serial.clone();
    let ku_ser_0 = ku_serial.clone();
    let u_ser_1 = u_serial.clone();
    let ku_ser_1 = ku_serial.clone();

    let t0 = thread::spawn(move || {
        // Initialize owned entries from serial solve, set ghost entries to sentinel -999.0!
        let mut u_loc = vec![-999.0; map0.total_len()];
        let mut ku_loc = vec![-999.0; map0.total_len()];
        for (li, &gid) in map0.owned_global_ids().iter().enumerate() {
            u_loc[li] = u_ser_0[gid];
            ku_loc[li] = ku_ser_0[gid];
        }
        comm0.halo_exchange_f64(&map0, &mut u_loc).unwrap();
        comm0.halo_exchange_f64(&map0, &mut ku_loc).unwrap();

        // Verify every ghost slot received the EXACT neighbor owned value!
        for (gi, &gid) in map0.ghost_global_ids().iter().enumerate() {
            let local_idx = map0.owned_len() + gi;
            assert_eq!(u_loc[local_idx], u_ser_0[gid]);
            assert_eq!(ku_loc[local_idx], ku_ser_0[gid]);
        }

        // Global reductions strictly exclude ghosts (zero double-counting).
        let l2 = global_norm_l2_f64(&comm0, &map0, &u_loc).unwrap();
        let inf = global_norm_inf_f64(&comm0, &map0, &u_loc).unwrap();
        let dot = global_dot_f64(&comm0, &map0, &u_loc, &ku_loc).unwrap();
        (l2, inf, dot)
    });

    let t1 = thread::spawn(move || {
        let mut u_loc = vec![-999.0; map1.total_len()];
        let mut ku_loc = vec![-999.0; map1.total_len()];
        for (li, &gid) in map1.owned_global_ids().iter().enumerate() {
            u_loc[li] = u_ser_1[gid];
            ku_loc[li] = ku_ser_1[gid];
        }
        comm1.halo_exchange_f64(&map1, &mut u_loc).unwrap();
        comm1.halo_exchange_f64(&map1, &mut ku_loc).unwrap();

        for (gi, &gid) in map1.ghost_global_ids().iter().enumerate() {
            let local_idx = map1.owned_len() + gi;
            assert_eq!(u_loc[local_idx], u_ser_1[gid]);
            assert_eq!(ku_loc[local_idx], ku_ser_1[gid]);
        }

        let l2 = global_norm_l2_f64(&comm1, &map1, &u_loc).unwrap();
        let inf = global_norm_inf_f64(&comm1, &map1, &u_loc).unwrap();
        let dot = global_dot_f64(&comm1, &map1, &u_loc, &ku_loc).unwrap();
        (l2, inf, dot)
    });

    let (l2_0, inf_0, dot_0) = t0.join().unwrap();
    let (l2_1, inf_1, dot_1) = t1.join().unwrap();
    assert!((l2_0 - serial_l2).abs() / serial_l2 < 1e-12);
    assert!((l2_1 - serial_l2).abs() / serial_l2 < 1e-12);
    assert!((inf_0 - serial_inf).abs() / serial_inf < 1e-12);
    assert!((inf_1 - serial_inf).abs() / serial_inf < 1e-12);
    assert!((dot_0 - serial_dot).abs() / serial_dot < 1e-12);
    assert!((dot_1 - serial_dot).abs() / serial_dot < 1e-12);

    // --- Part B: DAG Collective Comm Serialization (§3.6) ---
    // DagGraph enforces serial collective-comm ordering by construction: independent local
    // compute nodes run in parallel in wave 0, while collective comm nodes receive explicit
    // CollectiveCommSerial edges and execute in strictly separate ordered waves.
    let mut dag = DagGraph::new();
    let n_asm_a = dag
        .add_node(
            DagNodeSpec::new("assemble_part_a")
                .writes("k_a")
                .with_thread_safety(ThreadSafety::SendSync),
        )
        .unwrap();
    let n_asm_b = dag
        .add_node(
            DagNodeSpec::new("assemble_part_b")
                .writes("k_b")
                .with_thread_safety(ThreadSafety::SendSync),
        )
        .unwrap();
    let c1 = dag
        .add_node(
            DagNodeSpec::new("allreduce_norm_a")
                .reads("k_a")
                .with_comm(CommSideEffect::Collective),
        )
        .unwrap();
    let c2 = dag
        .add_node(
            DagNodeSpec::new("allreduce_norm_b")
                .reads("k_b")
                .with_comm(CommSideEffect::Collective),
        )
        .unwrap();
    let c3 = dag
        .add_node(
            DagNodeSpec::new("allreduce_dot_c")
                .reads("k_a")
                .with_comm(CommSideEffect::Collective),
        )
        .unwrap();

    // Verify automatic synthesis of CollectiveCommSerial edges and total-order validation.
    dag.validate_comm_serialization().unwrap();
    assert!(dag.edges().iter().any(|e| {
        e.from == c1 && e.to == c2 && e.kind == DagEdgeKind::CollectiveCommSerial
    }));
    assert!(dag.edges().iter().any(|e| {
        e.from == c2 && e.to == c3 && e.kind == DagEdgeKind::CollectiveCommSerial
    }));

    // Attempting to invert collective comm order MUST be rejected with DAG_CYCLE.
    let err_rev = dag
        .add_edge(c2, c1, DagEdgeKind::Explicit)
        .unwrap_err();
    assert_eq!(err_rev.code.as_str(), ErrorCode::DAG_CYCLE);

    // Parallel compute nodes share wave 0; collective comm nodes execute in strictly separate waves.
    let waves = dag.parallel_waves().unwrap();
    let wave_of = |id| waves.iter().position(|w| w.contains(&id)).unwrap();
    assert_eq!(wave_of(n_asm_a), wave_of(n_asm_b));
    assert!(wave_of(n_asm_a) < wave_of(c1));
    assert!(wave_of(c1) < wave_of(c2));
    assert!(wave_of(c2) < wave_of(c3));
}
