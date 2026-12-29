//! M2 End-to-End 3D Solids, Bidirectional Pass Pipeline, Constraint Cross-Validation,
//! Penalty Method, Capability Negotiation, and Numerical Diagnostic Benchmarks (§4.3, §7.1–7.2 M2).
//!
//! Exercises `Tet4` + `Hex8` + `RBE2`/`MPC` (`plugin-fem`), `Elastic` (`plugin-materials`),
//! all M2 `SystemPass` transforms, `FaerLltSolver`, `FaerLuSolver`, `KrystPcgSolver`,
//! `KrystGmresSolver`, `OxiblasMinresSolver`, `Jacobi`/`Ic0`/`Ilu0` preconditioners
//! (`plugin-solvers`), `RecoveryStack` & `PhysicalSystem` (`kits`), and `PluginRegistry` (`kernel`).

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::telemetry::{ErrorCode, MemoryEventSink};
use kits::continuum::{ConstitutiveModel, Stress};
use kits::diagnostics::DomainErrorCode;
use fem_ir::builtin::generate_hex8_grid;
use fem_ir::solver::{LinearSolver, Preconditioner};
use fem_ir::{
    compute_equilibrium_metrics, compute_support_reactions, linear_backward_error,
    AnalysisSequence, BodyForce, CaseIR, CellType, ConstraintId, ConstraintSet, ConstraintTerm,
    DofKind, DofLayout, DofLayoutBuilder, ElemId, ElementBlock, ExternalIdMap, FrameId, GroupId,
    IndependentLoadCase, LoadSet, LocalFrame, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId,
    PhysicalGroup, PhysicalSystem, PropertyId, PropertySpec, RecoveryStack, ReducedSystem,
    SectionSpec, SurfaceTraction, SystemPass, SystemSolution,
};
use plugin_fem::{
    hex8_gauss_points, tet4_gauss_point, FemAssembler, FemAssemblyConfig, MpcBuilder, Rbe2Spec,
};
use plugin_materials::{Elastic, ELASTIC_PLUGIN_ID};
use plugin_solvers::{
    AutoSpcPass, EliminationConstraintPass, EquilibrationScalingPass, ExpandSymmetryPass,
    FaerLltConfig, FaerLltSolver, FaerLuConfig, FaerLuSolver, Ic0PrecondPlugin, Ilu0PrecondPlugin,
    JacobiPrecondPlugin, KrystGmresConfig, KrystGmresSolver, KrystPcgConfig, KrystPcgSolver,
    LagrangeConstraintPass, LocalFrameRotationPass, OxiblasMinresConfig, OxiblasMinresSolver,
    PenaltyConstraintPass, ReorderingPass, SpcEliminationPass, VerifyMatrixConfig,
    VerifyMatrixPass, PASS_EXPAND_SYMMETRY_ID, PRECOND_ILU0_ID, PRECOND_JACOBI_ID,
    SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_MINRES_ID, SOLVER_PCG_ID,
};

fn register_all_m2_plugins() -> PluginRegistry {
    let mut registry = PluginRegistry::new();
    plugin_materials::register_plugins(&mut registry).expect("register plugin-materials");
    plugin_fem::register_plugins(&mut registry).expect("register plugin-fem");
    plugin_solvers::register_plugins(&mut registry).expect("register plugin-solvers");
    registry
}

fn make_solid3d_case(
    name: &str,
    mesh: MeshIR,
    e: f64,
    nu: f64,
    load_set: Option<LoadSet>,
    cset: ConstraintSet,
) -> CaseIR {
    let mat_id = MaterialId(1);
    let prop_id = PropertyId(1);
    let materials = BTreeMap::from([(
        mat_id,
        MaterialSpec {
            id: mat_id,
            name: "isotropic_steel".to_string(),
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
            aliases: vec![],
        },
    )]);
    let properties = BTreeMap::from([(
        prop_id,
        PropertySpec {
            id: prop_id,
            name: "solid_3d".to_string(),
            material_id: mat_id,
            section: SectionSpec::Solid3D,
            aliases: vec![],
        },
    )]);
    let (load_sets, load_set_id) = match load_set {
        Some(ls) => {
            let lid = ls.id;
            (BTreeMap::from([(lid, ls)]), Some(lid))
        }
        None => (BTreeMap::new(), None),
    };
    let cid = cset.id;
    CaseIR {
        name: name.to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets,
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(cid, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "M2_SOL101".to_string(),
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
        sol_type: fem_ir::SolutionType::Static101,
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

/// Dimensionless 3D nodal displacement error `e_u = max_i ||u_i - u_i*||_2 / max(max_i ||u_i*||_2, q_0)` (§7.2).
fn dimensionless_error_vec3(actual: &[[f64; 3]], exact: &[[f64; 3]], q0: f64) -> f64 {
    assert_eq!(actual.len(), exact.len());
    assert!(q0.is_finite() && q0 > 0.0);
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (a, e) in actual.iter().zip(exact.iter()) {
        assert!(a.iter().all(|v| v.is_finite()) && e.iter().all(|v| v.is_finite()));
        let err = ((a[0] - e[0]).powi(2) + (a[1] - e[1]).powi(2) + (a[2] - e[2]).powi(2)).sqrt();
        let r = (e[0].powi(2) + e[1].powi(2) + e[2].powi(2)).sqrt();
        max_err = max_err.max(err);
        max_ref = max_ref.max(r);
    }
    let out = max_err / max_ref.max(q0);
    assert!(out.is_finite());
    out
}

/// Dimensionless 6-component Cauchy stress error (§7.2).
fn dimensionless_error_stress(actual: &[Stress], exact: &[Stress], q0: f64) -> f64 {
    assert_eq!(actual.len(), exact.len());
    assert!(q0.is_finite() && q0 > 0.0);
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (a, e) in actual.iter().zip(exact.iter()) {
        assert!(a.0.iter().all(|v| v.is_finite()) && e.0.iter().all(|v| v.is_finite()));
        let err = a
            .0
            .iter()
            .zip(e.0.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let r = e.0.iter().map(|y| y.powi(2)).sum::<f64>().sqrt();
        max_err = max_err.max(err);
        max_ref = max_ref.max(r);
    }
    let out = max_err / max_ref.max(q0);
    assert!(out.is_finite());
    out
}

/// Independent closed-form 3D isotropic Hooke's law stress for `u*(x) = A x + b`.
fn closed_form_3d_affine_stress(e: f64, nu: f64, a: [[f64; 3]; 3]) -> Stress {
    let exx = a[0][0];
    let eyy = a[1][1];
    let ezz = a[2][2];
    let gxy = a[0][1] + a[1][0];
    let gyz = a[1][2] + a[2][1];
    let gzx = a[2][0] + a[0][2];

    let g = e / (2.0 * (1.0 + nu));
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let tr = exx + eyy + ezz;
    Stress::from_components(
        lam * tr + 2.0 * g * exx,
        lam * tr + 2.0 * g * eyy,
        lam * tr + 2.0 * g * ezz,
        g * gxy,
        g * gyz,
        g * gzx,
    )
}

/// Builds a 3D distorted 2x2x2 `Hex8` patch mesh on `[0, L]^3` with center node `NodeId(13)`
/// shifted by `center_shift`.
fn build_distorted_hex8_patch_2x2x2(length: f64, center_shift: [f64; 3]) -> MeshIR {
    let mut mesh = generate_hex8_grid(length, length, length, 2, 2, 2, PropertyId(1)).unwrap();
    // Center node of 3x3x3 grid: (i=1, j=1, k=1) => (1*3 + 1)*3 + 1 = 13.
    let center_idx = 13usize;
    mesh.coords[center_idx][0] += center_shift[0];
    mesh.coords[center_idx][1] += center_shift[1];
    mesh.coords[center_idx][2] += center_shift[2];

    let mut boundary_nodes = Vec::new();
    for nid in 0..mesh.num_nodes() {
        if nid != center_idx {
            boundary_nodes.push(NodeId(nid));
        }
    }
    mesh.groups.push(PhysicalGroup {
        id: GroupId(100),
        name: "boundary".to_string(),
        aliases: vec![],
        nodes: boundary_nodes,
        elements: vec![],
    });
    mesh.groups.push(PhysicalGroup {
        id: GroupId(101),
        name: "interior".to_string(),
        aliases: vec![],
        nodes: vec![NodeId(center_idx)],
        elements: vec![],
    });
    mesh.validate().unwrap();
    mesh
}

/// Decomposes each hex cell of the distorted 2x2x2 grid into 6 conforming Kuhn `Tet4` elements
/// (48 `Tet4` elements total, matching face diagonals across all shared faces).
fn build_distorted_tet4_patch_from_hex8(hex_mesh: &MeshIR) -> MeshIR {
    let hex_block = &hex_mesh.blocks[0];
    let mut tet_block = ElementBlock::new(CellType::Tet4, hex_block.property_id);
    let mut next_eid = 0usize;

    // 6 conforming positively-oriented Kuhn simplices sharing main diagonal n0 -> n6:
    // Every face diagonal follows the same (0,0)->(1,1) orientation on opposite faces!
    const KUHN_TETS: [[usize; 4]; 6] = [
        [0, 1, 2, 6],
        [0, 1, 6, 5],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];

    for local_e in 0..hex_block.num_elems() {
        let h = hex_block.nodes_of(local_e);
        for pat in KUHN_TETS {
            tet_block
                .push_element(
                    ElemId(next_eid),
                    &[h[pat[0]], h[pat[1]], h[pat[2]], h[pat[3]]],
                )
                .unwrap();
            next_eid += 1;
        }
    }

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let external_ids = ExternalIdMap::one_based(hex_mesh.num_nodes(), tet_block.num_elems());
    let mesh = MeshIR {
        coords: hex_mesh.coords.clone(),
        blocks: vec![tet_block],
        groups: hex_mesh.groups.clone(),
        frames,
        node_frames: BTreeMap::new(),
        external_ids,
        units_tag: None,
    };
    mesh.validate().unwrap();
    mesh
}

/// Collects 3D nodal actions `(x_i, F_i, M_i)` from `f_ext` and support reactions `r_s`
/// (including rotational moments `[Rx, Ry, Rz]` when present in `DofLayout`).
fn build_3d_equilibrium_actions(
    mesh: &MeshIR,
    layout: &DofLayout,
    f_ext: &[f64],
    r_support: &[f64],
    support_dof_mask: &[bool],
) -> Vec<([f64; 3], [f64; 3], [f64; 3])> {
    let mut actions = Vec::with_capacity(mesh.num_nodes() * 2);
    for nid in 0..mesh.num_nodes() {
        let node = NodeId(nid);
        let pos = mesh.coords[nid];

        let mut f_e = [0.0; 3];
        let mut m_e = [0.0; 3];
        let mut f_r = [0.0; 3];
        let mut m_r = [0.0; 3];
        let mut has_ext = false;
        let mut has_sup = false;

        for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    f_e[k] = f_ext[d];
                    has_ext = true;
                }
                if support_dof_mask[d] {
                    f_r[k] = r_support[d];
                    has_sup = true;
                }
            }
        }
        for (k, kind) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    m_e[k] = f_ext[d];
                    has_ext = true;
                }
                if support_dof_mask[d] {
                    m_r[k] = r_support[d];
                    has_sup = true;
                }
            }
        }
        if has_ext {
            actions.push((pos, f_e, m_e));
        }
        if has_sup {
            actions.push((pos, f_r, m_r));
        }
    }
    actions
}

/// Runs a 3D distorted patch test suite (normal strain, pure shear, combined affine + rotation)
/// on either a distorted `Hex8` or `Tet4` mesh.
fn verify_3d_patch_suite(mesh: &MeshIR, length: f64, expected_gp_count: usize, tag: &str) {
    let e = 210_000.0;
    let nu = 0.3;
    let q0_u = 1e-3 * length;
    let q0_sigma = 1e-3 * e;
    let f0 = q0_sigma * length * length;
    let l0 = length;

    let patch_states: &[(&str, [[f64; 3]; 3], [f64; 3])] = &[
        (
            "3d_normal_strain",
            [[2.0e-3, 0.0, 0.0], [0.0, -0.8e-3, 0.0], [0.0, 0.0, 1.1e-3]],
            [0.04, -0.03, 0.02],
        ),
        (
            "3d_pure_shear",
            [
                [0.0, 1.2e-3, -0.7e-3],
                [1.2e-3, 0.0, 0.9e-3],
                [-0.7e-3, 0.9e-3, 0.0],
            ],
            [-0.01, 0.02, -0.03],
        ),
        (
            "3d_combined_affine_and_rotation",
            [
                [1.6e-3, -0.9e-3, 0.5e-3],
                [0.6e-3, -1.2e-3, -0.8e-3],
                [-0.4e-3, 1.1e-3, 0.7e-3],
            ],
            [0.05, 0.01, -0.04],
        ),
    ];

    let registry = register_all_m2_plugins();
    let boundary = &mesh.group_by_name("boundary").unwrap().nodes;
    let interior = &mesh.group_by_name("interior").unwrap().nodes;
    assert_eq!(interior.len(), 1);
    let center_node = interior[0];

    for &(state_label, a_mat, b_vec) in patch_states {
        let mut cset = ConstraintSet::new(1, format!("{tag}_{state_label}"));
        let mut cid = 1u32;
        for &nid in boundary {
            let [x, y, z] = mesh.coords[nid.0];
            let ux = a_mat[0][0] * x + a_mat[0][1] * y + a_mat[0][2] * z + b_vec[0];
            let uy = a_mat[1][0] * x + a_mat[1][1] * y + a_mat[1][2] * z + b_vec[1];
            let uz = a_mat[2][0] * x + a_mat[2][1] * y + a_mat[2][2] * z + b_vec[2];
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, ux);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, uy);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tz, uz);
            cid += 1;
        }

        let case = make_solid3d_case(
            &format!("{tag}_{state_label}"),
            mesh.clone(),
            e,
            nu,
            None,
            cset,
        );
        let mat = Arc::new(Elastic::try_new(e, nu).unwrap()) as Arc<dyn ConstitutiveModel>;
        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), mat);

        let phys = asm
            .assemble_linear_subcase(&case, 1, VersionChain::new())
            .unwrap();
        let (c_s, g_s) = phys.constraints_support.as_ref().unwrap();
        let spc_pass = Arc::new(SpcEliminationPass::from_support_matrix(c_s, g_s).unwrap());
        let mut support_mask = vec![false; phys.dof_layout.num_dofs()];
        for &(d, _) in spc_pass.prescribed() {
            support_mask[d] = true;
        }

        let (reduced, tok) = spc_pass.forward(phys.into_initial_reduced()).unwrap();
        assert_eq!(
            reduced.active_dof_count, 3,
            "{tag}/{state_label}: exactly 3 interior DOFs must remain free"
        );
        registry
            .validate_solver_compatibility(&reduced.properties, SOLVER_FAER_LLT_ID, None)
            .unwrap();

        let solver = FaerLltSolver::new(FaerLltConfig {
            deterministic: true,
            thread_budget: 1,
            ..Default::default()
        })
        .unwrap();
        let sym = solver
            .analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)
            .unwrap();
        let fac = solver
            .factorize_typed(&sym, &reduced.matrix, reduced.versions.numeric)
            .unwrap();
        let mut u_free = vec![0.0; 3];
        let stats = fac.solve_with_stats(&reduced.rhs, &mut u_free).unwrap();
        let berr = linear_backward_error(&reduced.matrix, &u_free, &reduced.rhs).unwrap();
        assert!(
            stats.backward_error < 1e-12 && berr < 1e-12,
            "{tag}/{state_label}: linear backward error = {berr}"
        );

        let mut stack = RecoveryStack::new();
        stack.push(spc_pass, tok);
        let recovered = stack
            .recover(SystemSolution {
                versions: reduced.versions,
                subcase_id: reduced.subcase_id,
                u: u_free,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        assert_eq!(recovered.versions, phys.versions);

        // Verify exact 3D affine displacements e_u < 1e-12.
        let actual_u: Vec<[f64; 3]> = (0..mesh.num_nodes())
            .map(|nid| {
                [
                    recovered.u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()],
                    recovered.u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()],
                    recovered.u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()],
                ]
            })
            .collect();
        let exact_u: Vec<[f64; 3]> = mesh
            .coords
            .iter()
            .map(|&[x, y, z]| {
                [
                    a_mat[0][0] * x + a_mat[0][1] * y + a_mat[0][2] * z + b_vec[0],
                    a_mat[1][0] * x + a_mat[1][1] * y + a_mat[1][2] * z + b_vec[1],
                    a_mat[2][0] * x + a_mat[2][1] * y + a_mat[2][2] * z + b_vec[2],
                ]
            })
            .collect();
        let e_u = dimensionless_error_vec3(&actual_u, &exact_u, q0_u);
        assert!(e_u < 1e-12, "{tag}/{state_label}: e_u = {e_u} >= 1e-12");

        // Verify exact 3D Gauss-point stresses e_sigma < 1e-12.
        let rec = asm
            .compute_internal_forces(&case, &phys, &recovered.u)
            .unwrap();
        let gp_stresses = &rec.blocks[0].stresses;
        assert_eq!(gp_stresses.len(), expected_gp_count);
        let exact_s = closed_form_3d_affine_stress(e, nu, a_mat);
        let e_sigma =
            dimensionless_error_stress(gp_stresses, &vec![exact_s; gp_stresses.len()], q0_sigma);
        assert!(
            e_sigma < 1e-12,
            "{tag}/{state_label}: e_sigma = {e_sigma} >= 1e-12"
        );

        // Physical reaction consistency: r_fint == K_orig * u - f_orig and zero interior residual.
        let r_fint = rec.support_reactions(&phys, None).unwrap();
        let mut ku = vec![0.0; phys.dof_layout.num_dofs()];
        phys.stiffness.spmv(&recovered.u, &mut ku).unwrap();
        let r_korig = compute_support_reactions(&ku, &phys.f_ext, None, None).unwrap();
        let r_scale = f0.max(r_korig.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
        let max_r_diff = r_fint
            .iter()
            .zip(r_korig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_r_diff / r_scale < 1e-12,
            "{tag}/{state_label}: r_fint vs r_korig diff = {}",
            max_r_diff / r_scale
        );
        for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            let d = phys.dof_layout.node_dof(center_node, kind).unwrap();
            assert!(
                r_fint[d].abs() / r_scale < 1e-12,
                "{tag}/{state_label}: interior residual on {kind:?} = {}",
                r_fint[d]
            );
        }

        // 3D global force & moment equilibrium max(e_F, e_M) < 1e-11 at origin and off-center O.
        let actions = build_3d_equilibrium_actions(
            mesh,
            &phys.dof_layout,
            &phys.f_ext,
            &r_fint,
            &support_mask,
        );
        for origin in [[0.0, 0.0, 0.0], [0.3 * length, -0.4 * length, 0.6 * length]] {
            let eq = compute_equilibrium_metrics(origin, &actions, f0, l0).unwrap();
            assert!(
                eq.force_error.max(eq.moment_error) < 1e-11,
                "{tag}/{state_label}: equilibrium failed at {origin:?}: e_F={}, e_M={}",
                eq.force_error,
                eq.moment_error
            );
        }
    }
}

/// Gate 1a (§7.2 M2): Distorted 3D `Hex8` 2x2x2 Patch Test (positive Jacobian on all 8 elements /
/// 64 GPs, normal strain, pure shear, combined affine + rotation).
#[test]
fn m2_gate1_distorted_hex8_3d_patch_test() {
    let length = 2.0;
    let mesh =
        build_distorted_hex8_patch_2x2x2(length, [0.1 * length, -0.05 * length, 0.08 * length]);
    assert_eq!(mesh.num_nodes(), 27);
    assert_eq!(mesh.num_elements(), 8);

    // Explicit positive Jacobian and exact total volume check on all 8 distorted Hex8 elements.
    let block = &mesh.blocks[0];
    let mut total_vol = 0.0;
    let mut gp_count = 0usize;
    for local_e in 0..block.num_elems() {
        let nodes = block.nodes_of(local_e);
        let mut coords = [[0.0; 3]; 8];
        for a in 0..8 {
            coords[a] = mesh.coords[nodes[a].0];
        }
        let eid = block.elem_ids[local_e];
        let ext_id = mesh.external_ids.external_elem_id(eid);
        let gps = hex8_gauss_points(&coords, Some(eid), ext_id).unwrap();
        for gp in &gps {
            assert!(gp.det_j > 0.0 && gp.det_j.is_finite());
            total_vol += gp.det_j;
            gp_count += 1;
        }
    }
    assert_eq!(gp_count, 64);
    assert!(
        (total_vol - length.powi(3)).abs() < 1e-12,
        "Distorted Hex8 volume {total_vol} != {}",
        length.powi(3)
    );

    verify_3d_patch_suite(&mesh, length, 64, "hex8_patch");
}

/// Gate 1b (§7.2 M2): Distorted 3D `Tet4` 48-element conforming patch test (positive Jacobian on
/// all 48 elements, normal strain, pure shear, combined affine + rotation).
#[test]
fn m2_gate1_distorted_tet4_3d_patch_test() {
    let length = 2.0;
    let hex_mesh =
        build_distorted_hex8_patch_2x2x2(length, [0.1 * length, -0.05 * length, 0.08 * length]);
    let tet_mesh = build_distorted_tet4_patch_from_hex8(&hex_mesh);
    assert_eq!(tet_mesh.num_nodes(), 27);
    assert_eq!(tet_mesh.num_elements(), 48);

    // Explicit positive Jacobian and exact total volume check on all 48 distorted Tet4 elements.
    let block = &tet_mesh.blocks[0];
    let mut total_vol = 0.0;
    for local_e in 0..block.num_elems() {
        let nodes = block.nodes_of(local_e);
        let coords = [
            tet_mesh.coords[nodes[0].0],
            tet_mesh.coords[nodes[1].0],
            tet_mesh.coords[nodes[2].0],
            tet_mesh.coords[nodes[3].0],
        ];
        let eid = block.elem_ids[local_e];
        let ext_id = tet_mesh.external_ids.external_elem_id(eid);
        let gp = tet4_gauss_point(&coords, Some(eid), ext_id).unwrap();
        assert!(gp.det_j > 0.0 && gp.det_j.is_finite());
        total_vol += gp.volume;
    }
    assert!(
        (total_vol - length.powi(3)).abs() < 1e-12,
        "Distorted Tet4 volume {total_vol} != {}",
        length.powi(3)
    );

    verify_3d_patch_suite(&tet_mesh, length, 48, "tet4_patch");
}

/// Builds an orthonormal 3D rotation matrix `R = R_z(alpha) * R_x(beta)` (columns are local axes
/// in global coordinates: `u_global = R * u_local`).
fn rotation_matrix_3d(alpha_z: f64, beta_x: f64) -> [[f64; 3]; 3] {
    let (sz, cz) = alpha_z.sin_cos();
    let (sx, cx) = beta_x.sin_cos();
    [
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0.0, sx, cx],
    ]
}

/// Gate 2 (§4.3 & §7.1 M2): Combined bidirectional pass stack on a 3D `Hex8 + RBE2` model:
/// non-zero prescribed displacements in a rotated 3D local frame (`LocalFrameRotationPass`) +
/// 3D `RBE2` MPCs (`EliminationConstraintPass`) + `EquilibrationScalingPass` + `ReorderingPass` +
/// `VerifyMatrixPass` + `RecoveryStack`, cross-validated against global-frame
/// `LagrangeConstraintPass` + `ExpandSymmetryPass` + `FaerLuSolver`, verifying exact full-space
/// `u`, `R_s = r - q_m`, untouched `PhysicalSystem`, and 3D force & moment equilibrium `< 1e-11`.
#[test]
fn m2_gate2_combined_bidirectional_passes_and_physical_recovery() {
    let e = 210_000.0;
    let nu = 0.3;

    // 2x1x1 Hex8 cantilever bar on [0, 2] x [0, 1] x [0, 1] plus an external RBE2 master node
    // at [2.5, 0.5, 0.5] coupled to the 4 nodes on the x = 2 face.
    let mut mesh = generate_hex8_grid(2.0, 1.0, 1.0, 2, 1, 1, PropertyId(1)).unwrap();
    let master = NodeId(mesh.coords.len());
    mesh.coords.push([2.5, 0.5, 0.5]);
    mesh.external_ids = ExternalIdMap::one_based(mesh.num_nodes(), mesh.num_elements());

    let left_nodes = mesh.group_by_name("x_min").unwrap().nodes.clone();
    let right_nodes = mesh.group_by_name("x_max").unwrap().nodes.clone();
    assert_eq!(left_nodes.len(), 4);
    assert_eq!(right_nodes.len(), 4);

    // 3D local coordinate frame on left-face support nodes (30 deg around Z, 20 deg around X).
    let r_mat = rotation_matrix_3d(30.0_f64.to_radians(), 20.0_f64.to_radians());

    // Prescribed non-zero local-frame displacements on the 4 left-face nodes.
    let local_prescribed = |nid: NodeId| -> [f64; 3] {
        let [_, y, z] = mesh.coords[nid.0];
        [1.5e-3 + 0.4e-3 * y, -0.8e-3 + 0.3e-3 * z, 0.5e-3 * (y - z)]
    };

    // Build global-frame ConstraintSet:
    // - Support rows C_s_global: R^T u_global[node] = g_local (3 rows per left-face node).
    // - Internal MPC rows C_m: 3D RBE2 coupling master -> right_nodes (12 rows).
    let mut builder_global = MpcBuilder::new(1, "global_rotated_supports_and_rbe2");
    for &nid in &left_nodes {
        let g_loc = local_prescribed(nid);
        for local_axis in 0..3 {
            // Column `local_axis` of R gives the row of R^T.
            let terms = vec![
                ConstraintTerm {
                    node: nid,
                    dof: DofKind::Tx,
                    coeff: r_mat[0][local_axis],
                },
                ConstraintTerm {
                    node: nid,
                    dof: DofKind::Ty,
                    coeff: r_mat[1][local_axis],
                },
                ConstraintTerm {
                    node: nid,
                    dof: DofKind::Tz,
                    coeff: r_mat[2][local_axis],
                },
            ];
            builder_global
                .add_support_equation(terms, g_loc[local_axis], Some("rotated_spc".to_string()))
                .unwrap();
        }
    }
    let rbe2 = Rbe2Spec::solid_3d(master, right_nodes.clone()).with_label("tip_rbe2");
    builder_global.add_rbe2(&mesh, &rbe2).unwrap();
    let cset_global = builder_global.build();

    // External loads: concentrated 3D force AND 3D moment on the RBE2 master node + 3D gravity!
    let load_set = LoadSet {
        id: 1,
        name: "master_force_moment_and_gravity".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: master,
                dof: DofKind::Tx,
                value: 150.0,
            },
            NodalLoad {
                node: master,
                dof: DofKind::Ty,
                value: -85.0,
            },
            NodalLoad {
                node: master,
                dof: DofKind::Tz,
                value: 60.0,
            },
            NodalLoad {
                node: master,
                dof: DofKind::Rx,
                value: 45.0,
            },
            NodalLoad {
                node: master,
                dof: DofKind::Ry,
                value: -30.0,
            },
            NodalLoad {
                node: master,
                dof: DofKind::Rz,
                value: 25.0,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![BodyForce {
            property_id: Some(PropertyId(1)),
            force_per_vol: [4.0, -9.81, 2.0],
        }],
        line_loads: vec![],
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = make_solid3d_case(
        "m2_combined_passes_3d",
        mesh.clone(),
        e,
        nu,
        Some(load_set),
        cset_global.clone(),
    );

    let mat = Arc::new(Elastic::try_new(e, nu).unwrap()) as Arc<dyn ConstitutiveModel>;
    let asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), mat);

    let phys = asm
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();
    let orig_k = phys.stiffness.clone();
    let orig_f = phys.f_ext.clone();
    let n_dofs = phys.dof_layout.num_dofs();

    // --- Pipeline A: LocalFrameRotationPass -> EliminationConstraintPass ->
    //                 EquilibrationScalingPass -> ReorderingPass -> VerifyMatrixPass -> FaerLlt ---
    let mut rot_specs = Vec::with_capacity(left_nodes.len());
    let mut support_mask = vec![false; n_dofs];
    let mut builder_local = MpcBuilder::new(2, "local_frame_supports_and_rbe2");
    for &nid in &left_nodes {
        let dx = phys.dof_layout.node_dof(nid, DofKind::Tx).unwrap();
        let dy = phys.dof_layout.node_dof(nid, DofKind::Ty).unwrap();
        let dz = phys.dof_layout.node_dof(nid, DofKind::Tz).unwrap();
        rot_specs.push(([dx, dy, dz], r_mat));
        support_mask[dx] = true;
        support_mask[dy] = true;
        support_mask[dz] = true;

        let g_loc = local_prescribed(nid);
        builder_local.add_spc(nid, DofKind::Tx, g_loc[0]).unwrap();
        builder_local.add_spc(nid, DofKind::Ty, g_loc[1]).unwrap();
        builder_local.add_spc(nid, DofKind::Tz, g_loc[2]).unwrap();
    }
    builder_local.add_rbe2(&mesh, &rbe2).unwrap();
    let cset_local = builder_local.build();

    let p_rot = Arc::new(LocalFrameRotationPass::from_3d_frames(&rot_specs).unwrap());
    let (c_s_loc, c_m_loc) = fem_ir::extract_constraint_matrices(&cset_local, &phys.dof_layout).unwrap();
    let p_elim = Arc::new(EliminationConstraintPass::try_new(c_s_loc, c_m_loc).unwrap());
    let p_scale = Arc::new(EquilibrationScalingPass::default());
    let p_reord = Arc::new(ReorderingPass::new());
    let p_verify = Arc::new(VerifyMatrixPass::new(VerifyMatrixConfig::default()).unwrap());

    let mut stack_a = RecoveryStack::new();
    let (s1, t1) = p_rot.forward(phys.into_initial_reduced()).unwrap();
    stack_a.push(Arc::clone(&p_rot) as Arc<dyn SystemPass>, t1);

    let (s2, t2) = p_elim.forward(s1).unwrap();
    let elim_token = t2.clone();
    stack_a.push(Arc::clone(&p_elim) as Arc<dyn SystemPass>, t2);

    let (s3, t3) = p_scale.forward(s2).unwrap();
    stack_a.push(p_scale, t3);

    let (s4, t4) = p_reord.forward(s3).unwrap();
    stack_a.push(p_reord, t4);

    let (s5, t5) = p_verify.forward(s4).unwrap();
    let verify_report = p_verify.last_report().expect("VerifyMatrixPass report");
    assert!(verify_report.norm_inf.is_finite() && verify_report.norm_inf > 0.0);
    assert!(verify_report.is_symmetric);
    assert!(verify_report.zero_diagonal_dofs.is_empty());
    stack_a.push(p_verify, t5);
    assert_eq!(stack_a.len(), 5);

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym_a = llt
        .analyze_typed(&s5.matrix.pattern(), s5.versions.pattern)
        .unwrap();
    let fac_a = llt
        .factorize_typed(&sym_a, &s5.matrix, s5.versions.numeric)
        .unwrap();
    let mut u_red_a = vec![0.0; s5.active_dof_count];
    let stats_a = fac_a.solve_with_stats(&s5.rhs, &mut u_red_a).unwrap();
    assert!(
        stats_a.backward_error < 1e-12,
        "Pipeline A backward error = {}",
        stats_a.backward_error
    );

    let sol_a = stack_a
        .recover(SystemSolution {
            versions: s5.versions,
            subcase_id: s5.subcase_id,
            u: u_red_a,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    assert_eq!(sol_a.versions, phys.versions);

    // --- Pipeline B (Independent Reference): Global LagrangeConstraintPass + ExpandSymmetryPass + FaerLu ---
    let p_lag = Arc::new(
        LagrangeConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let p_exp = Arc::new(ExpandSymmetryPass::new());

    let mut stack_b = RecoveryStack::new();
    let (b1, bt1) = p_lag.forward(phys.into_initial_reduced()).unwrap();
    stack_b.push(p_lag, bt1);
    let (b2, bt2) = p_exp.forward(b1).unwrap();
    stack_b.push(p_exp, bt2);

    let lu = FaerLuSolver::new(FaerLuConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym_b = lu
        .analyze_typed(&b2.matrix.pattern(), b2.versions.pattern)
        .unwrap();
    let fac_b = lu
        .factorize_typed(&sym_b, &b2.matrix, b2.versions.numeric)
        .unwrap();
    let mut u_red_b = vec![0.0; b2.active_dof_count];
    let stats_b = fac_b.solve_with_stats(&b2.rhs, &mut u_red_b).unwrap();
    assert!(
        stats_b.backward_error < 1e-12,
        "Pipeline B backward error = {}",
        stats_b.backward_error
    );

    let sol_b = stack_b
        .recover(SystemSolution {
            versions: b2.versions,
            subcase_id: b2.subcase_id,
            u: u_red_b,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    assert_eq!(sol_b.versions, phys.versions);

    // 1. PhysicalSystem MUST remain completely untouched after both pass stacks.
    assert_eq!(phys.stiffness, orig_k);
    assert_eq!(phys.f_ext, orig_f);

    // 2. Full global-space displacement vectors from Pipeline A and Pipeline B match to < 1e-11.
    let u_scale = 1e-3_f64.max(sol_b.u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let max_u_diff = sol_a
        .u
        .iter()
        .zip(sol_b.u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_u_diff / u_scale < 1e-11,
        "Pipeline A vs Pipeline B u mismatch: rel={}",
        max_u_diff / u_scale
    );

    // 3. Verify rotated local-frame BCs (R^T u_global == g_local) & RBE2 constraints (C_m u == 0).
    for &nid in &left_nodes {
        let g_loc = local_prescribed(nid);
        let ug = [
            sol_a.u[phys.dof_layout.node_dof(nid, DofKind::Tx).unwrap()],
            sol_a.u[phys.dof_layout.node_dof(nid, DofKind::Ty).unwrap()],
            sol_a.u[phys.dof_layout.node_dof(nid, DofKind::Tz).unwrap()],
        ];
        for axis in 0..3 {
            let u_loc = r_mat[0][axis] * ug[0] + r_mat[1][axis] * ug[1] + r_mat[2][axis] * ug[2];
            assert!(
                (u_loc - g_loc[axis]).abs() < 1e-12,
                "Rotated local BC violated at {nid:?} axis {axis}: {u_loc} != {}",
                g_loc[axis]
            );
        }
    }
    let (c_m, g_m) = phys.constraints_mpc.as_ref().unwrap();
    let mut cmu = vec![0.0; c_m.nrows()];
    c_m.spmv(&sol_a.u, &mut cmu).unwrap();
    for (row, (&v, &g)) in cmu.iter().zip(g_m.iter()).enumerate() {
        assert!(
            (v - g).abs() < 1e-12,
            "RBE2 constraint row {row} violated: {v} != {g}"
        );
    }

    // 4. Physical-space internal forces f_int(u) == K_orig * u (< 1e-12).
    let rec_a = asm.compute_internal_forces(&case, &phys, &sol_a.u).unwrap();
    let mut k_u = vec![0.0; n_dofs];
    phys.stiffness.spmv(&sol_a.u, &mut k_u).unwrap();
    let f0 = 200.0_f64;
    let l0 = 2.5_f64;
    let f_scale = f0.max(k_u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let max_fint_diff = rec_a
        .f_int
        .iter()
        .zip(k_u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_fint_diff / f_scale < 1e-12,
        "f_int(u) != K_orig * u: rel={}",
        max_fint_diff / f_scale
    );

    // 5. Recover MPC multipliers from Pipeline A (transforming global f_int/f_ext into the local
    //    frame in which EliminationConstraintPass ran) and compare with Pipeline B's lambda_mpc!
    let mut f_int_local = rec_a.f_int.clone();
    let mut f_ext_local = phys.f_ext.clone();
    for &([dx, dy, dz], r) in &rot_specs {
        let fi = [f_int_local[dx], f_int_local[dy], f_int_local[dz]];
        let fe = [f_ext_local[dx], f_ext_local[dy], f_ext_local[dz]];
        for axis in 0..3 {
            f_int_local[match axis {
                0 => dx,
                1 => dy,
                _ => dz,
            }] = r[0][axis] * fi[0] + r[1][axis] * fi[1] + r[2][axis] * fi[2];
            f_ext_local[match axis {
                0 => dx,
                1 => dy,
                _ => dz,
            }] = r[0][axis] * fe[0] + r[1][axis] * fe[1] + r[2][axis] * fe[2];
        }
    }
    let (_, lambda_mpc_a) = p_elim
        .recover_multipliers(&f_int_local, &f_ext_local, &elim_token)
        .unwrap();
    let lm_a = lambda_mpc_a.expect("Pipeline A recovered RBE2 lambda_mpc");
    let lm_b = sol_b
        .lambda_mpc
        .as_ref()
        .expect("Pipeline B recovered RBE2 lambda_mpc");
    assert_eq!(lm_a.len(), lm_b.len());
    for (i, (&la, &lb)) in lm_a.iter().zip(lm_b.iter()).enumerate() {
        assert!(
            (la - lb).abs() / f_scale < 1e-11,
            "RBE2 lambda_mpc[{i}] mismatch: A={la}, B={lb}"
        );
    }

    // 6. Exact support reaction recovery R_s = r - q_m = (f_int - f_ext) + C_m^T lambda_m (§4.3).
    let r_s_a = rec_a.support_reactions(&phys, Some(&lm_a)).unwrap();
    let r_s_korig = compute_support_reactions(&k_u, &phys.f_ext, Some(c_m), Some(lm_b)).unwrap();
    let max_rs_diff = r_s_a
        .iter()
        .zip(r_s_korig.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rs_diff / f_scale < 1e-11,
        "R_s(f_int) vs R_s(K_orig) mismatch: rel={}",
        max_rs_diff / f_scale
    );

    // Every non-support DOF (including right-face slaves and RBE2 master Tx..Rz!) must have R_s == 0.
    for (dof, &is_sup) in support_mask.iter().enumerate() {
        if !is_sup {
            assert!(
                r_s_a[dof].abs() / f_scale < 1e-11,
                "Non-support DOF {dof} has non-zero R_s = {} (internal RBE2 force not separated!)",
                r_s_a[dof]
            );
        }
    }

    // 7. 3D Global force AND moment equilibrium (including external moment on master node!) < 1e-11.
    let actions = build_3d_equilibrium_actions(
        &mesh,
        &phys.dof_layout,
        &phys.f_ext,
        &r_s_a,
        &support_mask,
    );
    for origin in [[0.0, 0.0, 0.0], [0.7, -0.5, 1.3]] {
        let eq = compute_equilibrium_metrics(origin, &actions, f0, l0).unwrap();
        assert!(
            eq.force_error.max(eq.moment_error) < 1e-11,
            "3D Combined equilibrium failed at {origin:?}: e_F={}, e_M={}",
            eq.force_error,
            eq.moment_error
        );
    }
}

/// Gate 3a (§7.2 M2): Cross-validation of exact constraint formulations
/// (`EliminationConstraintPass` vs `LagrangeConstraintPass` with `FaerLu` and `OxiblasMinres`)
/// AND cross-validation of all 5 M2 linear solvers (`FaerLlt`, `FaerLu`, `KrystPcg` + Jacobi/IC0,
/// `KrystGmres` + ILU0, `OxiblasMinres` + Jacobi/IC0) on the same 3D FEM model and scales.
#[test]
fn m2_gate3_exact_constraint_and_solver_cross_validation() {
    let e = 210_000.0;
    let nu = 0.3;
    let mesh = generate_hex8_grid(2.0, 1.0, 1.0, 2, 1, 1, PropertyId(1)).unwrap();

    // Fix x = 0 face with non-zero SPCs + tie two nodes on the x = 2 face via an internal MPC.
    let left_nodes = mesh.group_by_name("x_min").unwrap().nodes.clone();
    let right_nodes = mesh.group_by_name("x_max").unwrap().nodes.clone();
    let mut mb = MpcBuilder::new(1, "xval_constraints");
    for &nid in &left_nodes {
        let [_, y, z] = mesh.coords[nid.0];
        mb.add_spc(nid, DofKind::Tx, 1e-3 * y).unwrap();
        mb.add_spc(nid, DofKind::Ty, -0.5e-3 * z).unwrap();
        mb.add_spc(nid, DofKind::Tz, 0.0).unwrap();
    }
    // Physically self-equilibrating collinear internal MPC ties (zero net force AND zero net
    // moment, since each tie force acts along the line connecting the two nodes):
    // - right_nodes[0] = (2, 0, 0) to right_nodes[1] = (2, 1, 0): collinear along Ty
    // - right_nodes[0] = (2, 0, 0) to right_nodes[2] = (2, 0, 1): collinear along Tz
    mb.add_tie_dof(right_nodes[1], right_nodes[0], DofKind::Ty, 0.0)
        .unwrap();
    mb.add_tie_dof(right_nodes[2], right_nodes[0], DofKind::Tz, 0.0)
        .unwrap();
    let cset = mb.build();

    // Uniform traction on the x = 2 face of element 1 (Hex8 canonical face 3: [1, 2, 6, 5]).
    let load_set = LoadSet {
        id: 1,
        name: "end_traction".to_string(),
        nodal_loads: vec![],
        tractions: vec![SurfaceTraction {
            elem: ElemId(1),
            face_idx: 3,
            traction: [120.0, -35.0, 20.0],
        }],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = make_solid3d_case("m2_xval_3d", mesh.clone(), e, nu, Some(load_set), cset);
    let mat = Arc::new(Elastic::try_new(e, nu).unwrap()) as Arc<dyn ConstitutiveModel>;
    let asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), mat);

    let phys = asm
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();
    let (c_s, g_s) = phys.constraints_support.as_ref().unwrap();
    let (c_m, g_m) = phys.constraints_mpc.as_ref().unwrap();
    let n_dofs = phys.dof_layout.num_dofs();
    let mut support_mask = vec![false; n_dofs];
    for &nid in &left_nodes {
        for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            support_mask[phys.dof_layout.node_dof(nid, kind).unwrap()] = true;
        }
    }
    let f0 = 150.0_f64;
    let l0 = 2.0_f64;

    // --- 1. Reference: EliminationConstraintPass + FaerLltSolver ---
    let elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let (red_elim, tok_elim) = elim.forward(phys.into_initial_reduced()).unwrap();
    let mut stack_elim = RecoveryStack::new();
    stack_elim.push(Arc::clone(&elim) as Arc<dyn SystemPass>, tok_elim.clone());

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym_llt = llt
        .analyze_typed(&red_elim.matrix.pattern(), red_elim.versions.pattern)
        .unwrap();
    let fac_llt = llt
        .factorize_typed(&sym_llt, &red_elim.matrix, red_elim.versions.numeric)
        .unwrap();
    let mut u_red_llt = vec![0.0; red_elim.active_dof_count];
    let stats_llt = fac_llt
        .solve_with_stats(&red_elim.rhs, &mut u_red_llt)
        .unwrap();
    assert!(stats_llt.backward_error < 1e-12);

    let sol_elim = stack_elim
        .recover(SystemSolution {
            versions: red_elim.versions,
            subcase_id: red_elim.subcase_id,
            u: u_red_llt.clone(),
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    let rec_elim = asm
        .compute_internal_forces(&case, &phys, &sol_elim.u)
        .unwrap();
    let (_, lm_elim) = elim
        .recover_multipliers(&rec_elim.f_int, &phys.f_ext, &tok_elim)
        .unwrap();
    let r_s_elim = rec_elim
        .support_reactions(&phys, lm_elim.as_deref())
        .unwrap();

    // --- 2. LagrangeConstraintPass + ExpandSymmetryPass + FaerLuSolver ---
    let lag = Arc::new(
        LagrangeConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let exp = Arc::new(ExpandSymmetryPass::new());
    let (red_lag_sym, tok_lag) = lag.forward(phys.into_initial_reduced()).unwrap();
    let (red_lag_gen, tok_exp) = exp.forward(red_lag_sym.clone()).unwrap();
    let mut stack_lag = RecoveryStack::new();
    stack_lag.push(Arc::clone(&lag) as Arc<dyn SystemPass>, tok_lag.clone());
    stack_lag.push(Arc::clone(&exp) as Arc<dyn SystemPass>, tok_exp);

    let lu = FaerLuSolver::new(FaerLuConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym_lu = lu
        .analyze_typed(&red_lag_gen.matrix.pattern(), red_lag_gen.versions.pattern)
        .unwrap();
    let fac_lu = lu
        .factorize_typed(&sym_lu, &red_lag_gen.matrix, red_lag_gen.versions.numeric)
        .unwrap();
    let mut u_lag_lu = vec![0.0; red_lag_gen.active_dof_count];
    let stats_lu = fac_lu
        .solve_with_stats(&red_lag_gen.rhs, &mut u_lag_lu)
        .unwrap();
    assert!(stats_lu.backward_error < 1e-12);

    let sol_lag_lu = stack_lag
        .recover(SystemSolution {
            versions: red_lag_gen.versions,
            subcase_id: red_lag_gen.subcase_id,
            u: u_lag_lu,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    let rec_lag_lu = asm
        .compute_internal_forces(&case, &phys, &sol_lag_lu.u)
        .unwrap();
    let r_s_lag_lu = rec_lag_lu
        .support_reactions(&phys, sol_lag_lu.lambda_mpc.as_deref())
        .unwrap();

    // --- 3. LagrangeConstraintPass + OxiblasMinresSolver + SPD Block-Diagonal Schur Preconditioner ---
    // Textbook Elman-Silvester-Wathen SPD block-diagonal preconditioner for saddle-point systems
    // [K C^T; C 0]: M = blkdiag(diag(K), diag(C diag(K)^{-1} C^T)), eliminating the ||K||/||S||
    // unit scaling mismatch while staying strictly SPD (required by MINRES per §3.1).
    struct SaddleBlockDiagSpdPrecond {
        inv_diag: Vec<f64>,
    }
    impl SaddleBlockDiagSpdPrecond {
        fn build(k: &CscMatrix, c_s: &CscMatrix, c_m: &CscMatrix) -> Self {
            let n = k.nrows();
            let mut k_diag = vec![0.0; n];
            for col in 0..n {
                for idx in k.col_ptrs()[col]..k.col_ptrs()[col + 1] {
                    if k.row_indices()[idx] == col {
                        k_diag[col] = k.values()[idx];
                    }
                }
            }
            let mut inv_diag = Vec::with_capacity(n + c_s.nrows() + c_m.nrows());
            for &d in &k_diag {
                assert!(d > 0.0 && d.is_finite());
                inv_diag.push(1.0 / d);
            }
            for c in [c_s, c_m] {
                let mut s_diag = vec![0.0; c.nrows()];
                for col in 0..c.ncols() {
                    let inv_k = 1.0 / k_diag[col];
                    for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
                        let r = c.row_indices()[idx];
                        let v = c.values()[idx];
                        s_diag[r] += v * v * inv_k;
                    }
                }
                for s in s_diag {
                    assert!(s > 0.0 && s.is_finite());
                    inv_diag.push(1.0 / s);
                }
            }
            Self { inv_diag }
        }
    }
    impl Preconditioner for SaddleBlockDiagSpdPrecond {
        fn descriptor(&self) -> kernel::plugin::PluginDescriptor {
            plugin_solvers::jacobi_precond_descriptor()
        }
        fn is_spd(&self) -> bool {
            true
        }
        fn setup(
            &mut self,
            _op: &dyn fem_ir::LinearOperator,
        ) -> kernel::telemetry::KernelResult<()> {
            Ok(())
        }
        fn apply(&self, r: &[f64], z: &mut [f64]) -> kernel::telemetry::KernelResult<()> {
            for ((zi, &ri), &d) in z.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
                *zi = ri * d;
            }
            Ok(())
        }
    }

    let saddle_pc = SaddleBlockDiagSpdPrecond::build(&phys.stiffness, c_s, c_m);
    assert!(saddle_pc.is_spd());
    let minres = OxiblasMinresSolver::try_new(OxiblasMinresConfig::default()).unwrap();
    let mut u_lag_minres = vec![0.0; red_lag_sym.active_dof_count];
    let stats_lag_minres = minres
        .solve_csc(
            &red_lag_sym.matrix,
            Some(&saddle_pc as &dyn Preconditioner),
            &red_lag_sym.rhs,
            &mut u_lag_minres,
            1e-13,
            2000,
        )
        .unwrap();
    assert!(
        stats_lag_minres.converged,
        "PMINRES on Lagrange saddle-point did not converge: {stats_lag_minres:?}"
    );
    let berr_lag_minres =
        linear_backward_error(&red_lag_sym.matrix, &u_lag_minres, &red_lag_sym.rhs).unwrap();
    assert!(berr_lag_minres < 1e-11, "PMINRES saddle berr={berr_lag_minres}");

    let mut stack_lag_minres = RecoveryStack::new();
    stack_lag_minres.push(lag, tok_lag);
    let sol_lag_minres = stack_lag_minres
        .recover(SystemSolution {
            versions: red_lag_sym.versions,
            subcase_id: red_lag_sym.subcase_id,
            u: u_lag_minres,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    let rec_lag_minres = asm
        .compute_internal_forces(&case, &phys, &sol_lag_minres.u)
        .unwrap();
    let r_s_lag_minres = rec_lag_minres
        .support_reactions(&phys, sol_lag_minres.lambda_mpc.as_deref())
        .unwrap();

    // Compare Elimination vs Lagrange(FaerLu) vs Lagrange(OxiblasMinres) to L1 (< 1e-10).
    let u_scale = 1e-3_f64.max(sol_elim.u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let r_scale = f0.max(r_s_elim.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));

    for (name, u_cand, r_cand) in [
        ("Lagrange+FaerLu", &sol_lag_lu.u, &r_s_lag_lu),
        ("Lagrange+Minres", &sol_lag_minres.u, &r_s_lag_minres),
    ] {
        let du = u_cand
            .iter()
            .zip(sol_elim.u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / u_scale;
        let dr = r_cand
            .iter()
            .zip(r_s_elim.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / r_scale;
        assert!(du < 1e-10, "{name} displacement diff vs Elimination: {du}");
        assert!(dr < 1e-10, "{name} reaction diff vs Elimination: {dr}");

        // Exact constraint satisfaction ||C_s u - g_s||_inf and ||C_m u - g_m||_inf < 1e-10.
        let mut csu = vec![0.0; c_s.nrows()];
        c_s.spmv(u_cand, &mut csu).unwrap();
        let vs = csu
            .iter()
            .zip(g_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let mut cmu = vec![0.0; c_m.nrows()];
        c_m.spmv(u_cand, &mut cmu).unwrap();
        let vm = cmu
            .iter()
            .zip(g_m.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(vs < 1e-10 && vm < 1e-10, "{name} constraint violation: vs={vs}, vm={vm}");

        let actions = build_3d_equilibrium_actions(
            &mesh,
            &phys.dof_layout,
            &phys.f_ext,
            r_cand,
            &support_mask,
        );
        let eq = compute_equilibrium_metrics([0.2, 0.3, 0.4], &actions, f0, l0).unwrap();
        assert!(
            eq.force_error.max(eq.moment_error) < 1e-11,
            "{name} equilibrium failed: e_F={}, e_M={}",
            eq.force_error,
            eq.moment_error
        );
    }

    // --- 4. Solver Cross-Validation on the SAME Eliminated SPD System & Scales ---
    // Compare FaerLlt (baseline) vs FaerLu vs PCG(Jacobi) vs PCG(IC0) vs GMRES(ILU0) vs
    // MINRES(Jacobi) vs MINRES(IC0).
    let (red_elim_gen, _) = exp.forward(red_elim.clone()).unwrap();

    // 4a. FaerLu on expanded eliminated system
    let sym_lu_e = lu
        .analyze_typed(&red_elim_gen.matrix.pattern(), red_elim_gen.versions.pattern)
        .unwrap();
    let fac_lu_e = lu
        .factorize_typed(&sym_lu_e, &red_elim_gen.matrix, red_elim_gen.versions.numeric)
        .unwrap();
    let mut u_red_lu = vec![0.0; red_elim.active_dof_count];
    let st_lu_e = fac_lu_e
        .solve_with_stats(&red_elim_gen.rhs, &mut u_red_lu)
        .unwrap();
    assert!(st_lu_e.backward_error < 1e-12);

    // 4b. KrystPcg + Jacobi and KrystPcg + IC0
    let pcg = KrystPcgSolver::new(KrystPcgConfig { deterministic: true });
    let jac = Arc::new(JacobiPrecondPlugin::try_from_csc(&red_elim.matrix).unwrap());
    let ic0 = Arc::new(Ic0PrecondPlugin::try_from_csc(&red_elim.matrix).unwrap());

    let mut u_red_pcg_jac = vec![0.0; red_elim.active_dof_count];
    let st_pcg_jac = pcg
        .solve_csc(
            &red_elim.matrix,
            Some(Arc::clone(&jac) as Arc<dyn Preconditioner>),
            &red_elim.rhs,
            &mut u_red_pcg_jac,
            1e-13,
            1000,
        )
        .unwrap();
    assert!(st_pcg_jac.converged);

    let mut u_red_pcg_ic0 = vec![0.0; red_elim.active_dof_count];
    let st_pcg_ic0 = pcg
        .solve_csc(
            &red_elim.matrix,
            Some(Arc::clone(&ic0) as Arc<dyn Preconditioner>),
            &red_elim.rhs,
            &mut u_red_pcg_ic0,
            1e-13,
            1000,
        )
        .unwrap();
    assert!(st_pcg_ic0.converged);

    // 4c. KrystGmres + ILU0 (on General storage)
    let gmres = KrystGmresSolver::try_new(KrystGmresConfig {
        restart: 40,
        deterministic: true,
    })
    .unwrap();
    let ilu0 = Arc::new(Ilu0PrecondPlugin::try_from_csc(&red_elim_gen.matrix).unwrap());
    let mut u_red_gmres = vec![0.0; red_elim.active_dof_count];
    let st_gmres = gmres
        .solve_csc(
            &red_elim_gen.matrix,
            Some(ilu0 as Arc<dyn Preconditioner>),
            &red_elim_gen.rhs,
            &mut u_red_gmres,
            1e-13,
            1000,
        )
        .unwrap();
    assert!(st_gmres.converged);

    // 4d. OxiblasMinres + Jacobi and OxiblasMinres + IC0
    let mut u_red_minres_jac = vec![0.0; red_elim.active_dof_count];
    let st_minres_jac = minres
        .solve_csc(
            &red_elim.matrix,
            Some(jac.as_ref() as &dyn Preconditioner),
            &red_elim.rhs,
            &mut u_red_minres_jac,
            1e-13,
            1000,
        )
        .unwrap();
    assert!(st_minres_jac.converged);

    let mut u_red_minres_ic0 = vec![0.0; red_elim.active_dof_count];
    let st_minres_ic0 = minres
        .solve_csc(
            &red_elim.matrix,
            Some(ic0.as_ref() as &dyn Preconditioner),
            &red_elim.rhs,
            &mut u_red_minres_ic0,
            1e-13,
            1000,
        )
        .unwrap();
    assert!(st_minres_ic0.converged);

    for (solver_name, u_red) in [
        ("FaerLu", &u_red_lu),
        ("KrystPcg+Jacobi", &u_red_pcg_jac),
        ("KrystPcg+Ic0", &u_red_pcg_ic0),
        ("KrystGmres+Ilu0", &u_red_gmres),
        ("OxiblasMinres+Jacobi", &u_red_minres_jac),
        ("OxiblasMinres+Ic0", &u_red_minres_ic0),
    ] {
        let berr = linear_backward_error(&red_elim.matrix, u_red, &red_elim.rhs).unwrap();
        assert!(berr < 1e-10, "{solver_name} backward error = {berr}");

        let sol_s = stack_elim
            .recover(SystemSolution {
                versions: red_elim.versions,
                subcase_id: red_elim.subcase_id,
                u: u_red.clone(),
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        let du = sol_s
            .u
            .iter()
            .zip(sol_elim.u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / u_scale;
        assert!(du < 1e-10, "{solver_name} displacement diff vs FaerLlt: {du}");

        let rec_s = asm.compute_internal_forces(&case, &phys, &sol_s.u).unwrap();
        let (_, lm_s) = elim
            .recover_multipliers(&rec_s.f_int, &phys.f_ext, &tok_elim)
            .unwrap();
        let r_s = rec_s.support_reactions(&phys, lm_s.as_deref()).unwrap();
        let dr = r_s
            .iter()
            .zip(r_s_elim.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / r_scale;
        assert!(dr < 1e-10, "{solver_name} reaction diff vs FaerLlt: {dr}");
    }
}

/// Gate 3b (§7.2 M2): Separate Penalty Method Gate:
/// 1. Baseline `K = C = f = 1, g = 0` at `alpha = 1e3, 1e4, 1e5`: slope in `[0.95, 1.05]` and
///    `v(1e4) <= 1e-4`.
/// 2. Baseline `K = I_2, C = [1, 0]`: ill-conditioning warning when `1 + alpha` exceeds threshold.
/// 3. 3D FEM penalty convergence trend vs exact `EliminationConstraintPass` reference.
#[test]
fn m2_gate3_penalty_convergence_slope_and_condition_warning() {
    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    // --- 1. §7.2 Scalar Baseline: K = 1, C = 1, f = 1, g = 0 ---
    let k1 = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, 1.0)]).unwrap();
    let c1 = CscMatrix::from_triplets(1, 1, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
    let mut b1 = DofLayoutBuilder::new();
    b1.activate_node_dofs(NodeId(0), &[DofKind::Tx]);
    let phys1 = PhysicalSystem {
        versions: VersionChain::new(),
        subcase_id: 1,
        dof_layout: b1.build_serial(),
        stiffness: k1,
        f_ext: vec![1.0],
        constraints_support: Some((c1.clone(), vec![0.0])),
        constraints_mpc: None,
        properties: Default::default(),
    };

    let alphas = [1e3_f64, 1e4_f64, 1e5_f64];
    let mut violations = Vec::with_capacity(alphas.len());
    for &alpha in &alphas {
        let pen = Arc::new(
            PenaltyConstraintPass::with_threshold(
                alpha,
                1e9,
                phys1.constraints_support.clone(),
                None,
            )
            .unwrap(),
        );
        let (red, tok) = pen.forward(phys1.into_initial_reduced()).unwrap();
        let sym = llt
            .analyze_typed(&red.matrix.pattern(), red.versions.pattern)
            .unwrap();
        let fac = llt
            .factorize_typed(&sym, &red.matrix, red.versions.numeric)
            .unwrap();
        let mut u_red = vec![0.0; 1];
        let st = fac.solve_with_stats(&red.rhs, &mut u_red).unwrap();
        assert!(st.backward_error < 1e-14);

        let mut stack = RecoveryStack::new();
        stack.push(pen, tok);
        let sol = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        let v = (sol.u[0] - 0.0).abs();
        violations.push(v);

        // Multiplier convention: lambda = alpha * (C u - g) -> +alpha / (1 + alpha) ≈ +1.0
        // (since f_int - f_ext + C^T lambda = u - 1 + alpha*u = 0 => lambda = 1 - u > 0).
        let lam = sol.lambda_support.as_ref().unwrap()[0];
        assert!(
            (lam - alpha / (1.0 + alpha)).abs() < 1e-12,
            "Penalty multiplier mismatch at alpha={alpha}: got {lam}"
        );
    }

    assert!(
        violations[1] <= 1e-4,
        "§7.2 gate v(1e4) = {} must be <= 1e-4",
        violations[1]
    );
    let slope_01 = (violations[0] / violations[1]).log10();
    let slope_12 = (violations[1] / violations[2]).log10();
    assert!(
        (0.95..=1.05).contains(&slope_01) && (0.95..=1.05).contains(&slope_12),
        "Penalty slopes out of [0.95, 1.05]: slope_01={slope_01}, slope_12={slope_12}"
    );

    // --- 2. §7.2 Condition Warning Baseline: K = I_2, C = [1, 0], condition = 1 + alpha ---
    let k2 = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 1, 1.0)],
    )
    .unwrap();
    let c2 = CscMatrix::from_triplets(1, 2, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
    let mut b2 = DofLayoutBuilder::new();
    b2.activate_node_dofs(NodeId(0), &[DofKind::Tx, DofKind::Ty]);
    let phys2 = PhysicalSystem {
        versions: VersionChain::new(),
        subcase_id: 1,
        dof_layout: b2.build_serial(),
        stiffness: k2,
        f_ext: vec![1.0, 1.0],
        constraints_support: Some((c2, vec![0.0])),
        constraints_mpc: None,
        properties: Default::default(),
    };

    // Above threshold: alpha = 1e5 => 1 + alpha = 100001 > threshold 1e4 => warning emitted!
    let sink_warn = Arc::new(MemoryEventSink::new());
    let pen_hi = PenaltyConstraintPass::with_threshold(
        1e5,
        1e4,
        phys2.constraints_support.clone(),
        None,
    )
    .unwrap()
    .with_event_sink(Arc::clone(&sink_warn) as Arc<dyn kernel::telemetry::EventSink>);
    let _ = pen_hi.forward(phys2.into_initial_reduced()).unwrap();
    let rep_hi = pen_hi.last_report().expect("PenaltyConditionReport recorded");
    assert!(rep_hi.warning_emitted);
    assert!(rep_hi.warning.is_some());
    assert!((rep_hi.estimated_condition - (1.0 + 1e5)).abs() < 1e-6);
    assert!(
        !sink_warn.snapshot().is_empty(),
        "Expected structured ill-conditioning warning event in EventSink"
    );

    // Below threshold: alpha = 1e2 => 1 + alpha = 101 < threshold 1e4 => no warning!
    let pen_lo = PenaltyConstraintPass::with_threshold(
        1e2,
        1e4,
        phys2.constraints_support.clone(),
        None,
    )
    .unwrap();
    let _ = pen_lo.forward(phys2.into_initial_reduced()).unwrap();
    let rep_lo = pen_lo.last_report().expect("PenaltyConditionReport recorded");
    assert!(!rep_lo.warning_emitted);
    assert!(rep_lo.warning.is_none());

    // --- 3. 3D Hex8 FEM Penalty Convergence Trend vs Exact EliminationConstraintPass ---
    let mesh = generate_hex8_grid(2.0, 1.0, 1.0, 2, 1, 1, PropertyId(1)).unwrap();
    let left_nodes = mesh.group_by_name("x_min").unwrap().nodes.clone();
    let right_nodes = mesh.group_by_name("x_max").unwrap().nodes.clone();
    let mut mb = MpcBuilder::new(1, "fem_penalty_constraints");
    for &nid in &left_nodes {
        mb.add_spc(nid, DofKind::Tx, 0.0).unwrap();
        mb.add_spc(nid, DofKind::Ty, 0.0).unwrap();
        mb.add_spc(nid, DofKind::Tz, 0.0).unwrap();
    }
    mb.add_tie_dof(right_nodes[1], right_nodes[0], DofKind::Tx, 0.0)
        .unwrap();
    let load_set = LoadSet {
        id: 1,
        name: "tip_load".to_string(),
        nodal_loads: vec![NodalLoad {
            node: right_nodes[0],
            dof: DofKind::Tx,
            value: 100.0,
        }],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case = make_solid3d_case("m2_fem_penalty", mesh, 1000.0, 0.3, Some(load_set), mb.build());
    let mat = Arc::new(Elastic::try_new(1000.0, 0.3).unwrap()) as Arc<dyn ConstitutiveModel>;
    let asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), mat);
    let phys_fem = asm
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();

    // Exact Elimination reference solution.
    let elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys_fem.constraints_support.clone(),
            phys_fem.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let (red_ex, tok_ex) = elim.forward(phys_fem.into_initial_reduced()).unwrap();
    let sym_ex = llt
        .analyze_typed(&red_ex.matrix.pattern(), red_ex.versions.pattern)
        .unwrap();
    let fac_ex = llt
        .factorize_typed(&sym_ex, &red_ex.matrix, red_ex.versions.numeric)
        .unwrap();
    let mut u_red_ex = vec![0.0; red_ex.active_dof_count];
    fac_ex.solve_with_stats(&red_ex.rhs, &mut u_red_ex).unwrap();
    let mut stack_ex = RecoveryStack::new();
    stack_ex.push(elim, tok_ex);
    let u_exact = stack_ex
        .recover(SystemSolution {
            versions: red_ex.versions,
            subcase_id: 1,
            u: u_red_ex,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap()
        .u;

    let (c_s, g_s) = phys_fem.constraints_support.as_ref().unwrap();
    let (c_m, g_m) = phys_fem.constraints_mpc.as_ref().unwrap();
    let k_scale = phys_fem.stiffness.norm_inf();

    let mut fem_violations = Vec::new();
    let mut fem_u_errs = Vec::new();
    for factor in [1e3_f64, 1e4_f64, 1e5_f64] {
        let alpha = factor * k_scale;
        let pen = Arc::new(
            PenaltyConstraintPass::with_threshold(
                alpha,
                1e18,
                phys_fem.constraints_support.clone(),
                phys_fem.constraints_mpc.clone(),
            )
            .unwrap(),
        );
        let (red_p, tok_p) = pen.forward(phys_fem.into_initial_reduced()).unwrap();
        let sym_p = llt
            .analyze_typed(&red_p.matrix.pattern(), red_p.versions.pattern)
            .unwrap();
        let fac_p = llt
            .factorize_typed(&sym_p, &red_p.matrix, red_p.versions.numeric)
            .unwrap();
        let mut u_p = vec![0.0; red_p.active_dof_count];
        fac_p.solve_with_stats(&red_p.rhs, &mut u_p).unwrap();

        let mut stack_p = RecoveryStack::new();
        stack_p.push(pen, tok_p);
        let sol_p = stack_p
            .recover(SystemSolution {
                versions: red_p.versions,
                subcase_id: 1,
                u: u_p,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        let mut csu = vec![0.0; c_s.nrows()];
        c_s.spmv(&sol_p.u, &mut csu).unwrap();
        let mut cmu = vec![0.0; c_m.nrows()];
        c_m.spmv(&sol_p.u, &mut cmu).unwrap();
        let v_max = csu
            .iter()
            .zip(g_s.iter())
            .chain(cmu.iter().zip(g_m.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let du = sol_p
            .u
            .iter()
            .zip(u_exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        fem_violations.push(v_max);
        fem_u_errs.push(du);
    }

    // Both constraint violation and displacement error drop ~10x per decade of alpha.
    let fem_slope_01 = (fem_violations[0] / fem_violations[1]).log10();
    let fem_slope_12 = (fem_violations[1] / fem_violations[2]).log10();
    assert!(
        (0.95..=1.05).contains(&fem_slope_01) && (0.95..=1.05).contains(&fem_slope_12),
        "3D FEM penalty violation slopes out of [0.95, 1.05]: {fem_slope_01}, {fem_slope_12}"
    );
    let u_slope_01 = (fem_u_errs[0] / fem_u_errs[1]).log10();
    let u_slope_12 = (fem_u_errs[1] / fem_u_errs[2]).log10();
    assert!(
        (0.95..=1.05).contains(&u_slope_01) && (0.95..=1.05).contains(&u_slope_12),
        "3D FEM penalty displacement error slopes out of [0.95, 1.05]: {u_slope_01}, {u_slope_12}"
    );
}

/// Gate 4 (§3.1 & §7.1 M2): Capability negotiation rules, zero-pivot vs numerical singularity
/// distinction, duplicate/linearly-dependent MPC rejection, and `AutoSpcPass` structured report.
#[test]
fn m2_gate4_capability_negotiation_and_numerical_diagnostics() {
    let registry = register_all_m2_plugins();

    // Build a real 3D Hex8 Lagrange saddle-point ReducedSystem (SymmetricLower).
    let mesh = generate_hex8_grid(1.0, 1.0, 1.0, 1, 1, 1, PropertyId(1)).unwrap();
    let mut mb = MpcBuilder::new(1, "cap_test");
    for &nid in &mesh.group_by_name("x_min").unwrap().nodes {
        mb.add_spc(nid, DofKind::Tx, 0.0).unwrap();
        mb.add_spc(nid, DofKind::Ty, 0.0).unwrap();
        mb.add_spc(nid, DofKind::Tz, 0.0).unwrap();
    }
    let case = make_solid3d_case("m2_cap", mesh, 210_000.0, 0.3, None, mb.build());
    let mat = Arc::new(Elastic::try_new(210_000.0, 0.3).unwrap()) as Arc<dyn ConstitutiveModel>;
    let asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), mat);
    let phys = asm
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();

    let lag = LagrangeConstraintPass::try_new(phys.constraints_support.clone(), None).unwrap();
    let (saddle_sym, _) = lag.forward(phys.into_initial_reduced()).unwrap();
    let (saddle_gen, _) = ExpandSymmetryPass::new().forward(saddle_sym.clone()).unwrap();

    // 1. Lagrange saddle-point + LLT rejected (suggests solver.faer_lu / solver.minres).
    let err_llt = registry
        .validate_solver_compatibility(&saddle_gen.properties, SOLVER_FAER_LLT_ID, None)
        .unwrap_err();
    assert_eq!(err_llt.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(
        err_llt
            .suggestions
            .iter()
            .any(|s| s.plugin_id.as_deref() == Some(SOLVER_FAER_LU_ID)),
        "Expected solver.faer_lu suggestion for Lagrange+LLT, got {:?}",
        err_llt.suggestions
    );

    // 2. Lagrange saddle-point + PCG rejected (suggests solver.faer_lu / solver.minres).
    let err_pcg = registry
        .validate_solver_compatibility(
            &saddle_gen.properties,
            SOLVER_PCG_ID,
            Some(PRECOND_JACOBI_ID),
        )
        .unwrap_err();
    assert_eq!(err_pcg.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(err_pcg.suggestions.iter().any(|s| {
        matches!(
            s.plugin_id.as_deref(),
            Some(SOLVER_FAER_LU_ID) | Some(SOLVER_MINRES_ID)
        )
    }));

    // 3. MINRES + ILU0 (non-SPD precond) rejected; MINRES + identity (None) accepted!
    let err_minres_ilu = registry
        .validate_solver_compatibility(
            &saddle_sym.properties,
            SOLVER_MINRES_ID,
            Some(PRECOND_ILU0_ID),
        )
        .unwrap_err();
    assert_eq!(err_minres_ilu.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    let ok_minres_id = registry
        .validate_solver_compatibility(&saddle_sym.properties, SOLVER_MINRES_ID, None)
        .unwrap();
    assert!(ok_minres_id.uses_identity_precond);

    // 4. SymmetricLower + FaerLu rejected and explicitly suggests pass.expand_symmetry;
    //    after ExpandSymmetryPass (General), FaerLu is accepted!
    let err_lu_half = registry
        .validate_solver_compatibility(&saddle_sym.properties, SOLVER_FAER_LU_ID, None)
        .unwrap_err();
    assert_eq!(err_lu_half.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(
        err_lu_half
            .suggestions
            .iter()
            .any(|s| s.plugin_id.as_deref() == Some(PASS_EXPAND_SYMMETRY_ID)),
        "Expected pass.expand_symmetry suggestion for SymmetricLower + faer_lu"
    );
    registry
        .validate_solver_compatibility(&saddle_gen.properties, SOLVER_FAER_LU_ID, None)
        .unwrap();

    // Also verify GMRES on SymmetricLower suggests pass.expand_symmetry, and General + ILU0 passes.
    let err_gmres_half = registry
        .validate_solver_compatibility(&saddle_sym.properties, SOLVER_GMRES_ID, None)
        .unwrap_err();
    assert_eq!(err_gmres_half.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(err_gmres_half
        .suggestions
        .iter()
        .any(|s| s.plugin_id.as_deref() == Some(PASS_EXPAND_SYMMETRY_ID)));
    registry
        .validate_solver_compatibility(
            &saddle_gen.properties,
            SOLVER_GMRES_ID,
            Some(PRECOND_ILU0_ID),
        )
        .unwrap();

    // 5. Zero-pivot vs numerical singularity distinction:
    //    (a) [[0, 1], [1, 0]] has zero diagonal pivot but is NON-SINGULAR (det = -1).
    //        FaerLlt rejects it (NonPositivePivot, suggesting solver.faer_lu), while FaerLu
    //        solves it accurately via partial pivoting!
    let zero_diag_nonsing = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::General,
        &[(0, 1, 1.0), (1, 0, 1.0)],
    )
    .unwrap();
    let llt = FaerLltSolver::default();
    let v_z = VersionChain::new();
    let sym_z_llt = llt
        .analyze(&zero_diag_nonsing.pattern(), v_z.pattern)
        .unwrap();
    let err_z_llt = llt
        .factorize(sym_z_llt.as_ref(), &zero_diag_nonsing, v_z.numeric)
        .err()
        .expect("[[0,1],[1,0]] is indefinite and must fail Cholesky");
    assert_eq!(err_z_llt.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    assert!(err_z_llt
        .suggestions
        .iter()
        .any(|s| s.plugin_id.as_deref() == Some(SOLVER_FAER_LU_ID)));

    let lu = FaerLuSolver::default();
    let sym_z_lu = lu
        .analyze_typed(&zero_diag_nonsing.pattern(), v_z.pattern)
        .unwrap();
    let fac_z_lu = lu
        .factorize_typed(&sym_z_lu, &zero_diag_nonsing, v_z.numeric)
        .unwrap();
    let mut x_z = [0.0; 2];
    let st_z = fac_z_lu.solve_with_stats(&[3.0, -5.0], &mut x_z).unwrap();
    assert!(st_z.backward_error < 1e-14);
    assert!((x_z[0] - (-5.0)).abs() < 1e-14 && (x_z[1] - 3.0).abs() < 1e-14);

    //    (b) [[1, 1], [1, 1]] is numerically singular -> FaerLu catches numerical zero U-pivot!
    let num_sing = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::General,
        &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
    )
    .unwrap();
    let v_s = VersionChain::new();
    let sym_s_lu = lu.analyze_typed(&num_sing.pattern(), v_s.pattern).unwrap();
    let err_s_lu = lu
        .factorize_typed(&sym_s_lu, &num_sing, v_s.numeric)
        .err()
        .expect("[[1,1],[1,1]] must fail numerical singularity probe");
    assert_eq!(err_s_lu.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    assert_eq!(
        err_s_lu.context.get("pivot_kind").and_then(|v| v.as_str()),
        Some("numerical_zero_u_pivot")
    );

    // 6. Duplicate & linearly-dependent MPC rows rejected by BOTH Lagrange and Elimination passes.
    let dup_mpc = CscMatrix::from_triplets(
        2,
        3,
        MatrixStorage::General,
        &[(0, 0, 1.0), (0, 1, -1.0), (1, 0, 1.0), (1, 1, -1.0)],
    )
    .unwrap();
    let dep_cycle_mpc = CscMatrix::from_triplets(
        3,
        3,
        MatrixStorage::General,
        &[
            (0, 0, 1.0),
            (0, 1, -1.0),
            (1, 1, 1.0),
            (1, 2, -1.0),
            (2, 0, 1.0),
            (2, 2, -1.0),
        ],
    )
    .unwrap();
    let k3 = CscMatrix::from_triplets(
        3,
        3,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 10.0), (1, 1, 10.0), (2, 2, 10.0)],
    )
    .unwrap();
    let red3 = ReducedSystem {
        versions: VersionChain::new(),
        subcase_id: 1,
        matrix: k3,
        rhs: vec![1.0, 2.0, 3.0],
        properties: Default::default(),
        active_dof_count: 3,
    };

    for (label, cm, gm) in [
        ("duplicate", dup_mpc, vec![0.0, 0.0]),
        ("dependent_cycle", dep_cycle_mpc, vec![0.0, 0.0, 0.0]),
    ] {
        let lag_bad = LagrangeConstraintPass::try_new(None, Some((cm.clone(), gm.clone()))).unwrap();
        assert_eq!(
            lag_bad
                .forward(red3.clone())
                .err()
                .expect("LagrangeConstraintPass must reject singular MPC")
                .code
                .as_str(),
            DomainErrorCode::SingularConstraint.as_str(),
            "LagrangeConstraintPass must reject {label} MPC rows"
        );
        let elim_bad = EliminationConstraintPass::try_new(None, Some((cm, gm))).unwrap();
        assert_eq!(
            elim_bad
                .forward(red3.clone())
                .err()
                .expect("EliminationConstraintPass must reject singular MPC")
                .code
                .as_str(),
            DomainErrorCode::SingularConstraint.as_str(),
            "EliminationConstraintPass must reject {label} MPC rows"
        );
    }

    // 7. AutoSpcPass constrains zero-diagonal singular/unattached DOFs with structured report +
    //    EventSink emission, enables SPD solve, and restores 0.0 in RecoveryStack.
    let k_sing = CscMatrix::from_triplets(
        4,
        4,
        MatrixStorage::SymmetricLower,
        &[
            (0, 0, 10.0),
            (1, 0, -4.0),
            (1, 1, 10.0),
            // DOF 2 has zero diagonal (unattached rotational/drilling DOF)
            (3, 3, 5.0),
        ],
    )
    .unwrap();
    let red_sing = ReducedSystem {
        versions: VersionChain::new(),
        subcase_id: 1,
        matrix: k_sing,
        rhs: vec![6.0, 6.0, 0.0, 10.0],
        properties: Default::default(),
        active_dof_count: 4,
    };

    let auto_sink = Arc::new(MemoryEventSink::new());
    let auto_spc = Arc::new(
        AutoSpcPass::try_new(1e-12)
            .unwrap()
            .with_event_sink(Arc::clone(&auto_sink) as Arc<dyn kernel::telemetry::EventSink>),
    );
    let (red_auto, tok_auto) = auto_spc.forward(red_sing.clone()).unwrap();
    let auto_report = auto_spc.last_report().expect("AutoSpcReport recorded");
    assert_eq!(auto_report.constrained_dofs, vec![(2, 0.0)]);
    assert_eq!(red_auto.active_dof_count, 3);
    assert!(
        !auto_sink.snapshot().is_empty(),
        "AutoSpcPass must emit structured diagnostic event"
    );

    let sym_a = llt
        .analyze_typed(&red_auto.matrix.pattern(), red_auto.versions.pattern)
        .unwrap();
    let fac_a = llt
        .factorize_typed(&sym_a, &red_auto.matrix, red_auto.versions.numeric)
        .unwrap();
    let mut u_red_auto = vec![0.0; 3];
    let st_auto = fac_a
        .solve_with_stats(&red_auto.rhs, &mut u_red_auto)
        .unwrap();
    assert!(st_auto.backward_error < 1e-14);

    let mut stack_auto = RecoveryStack::new();
    stack_auto.push(auto_spc, tok_auto);
    let sol_auto = stack_auto
        .recover(SystemSolution {
            versions: red_auto.versions,
            subcase_id: 1,
            u: u_red_auto,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    assert_eq!(sol_auto.versions, red_sing.versions);
    // Exact: [[10,-4],[-4,10]]*[1,1] = [6,6], u[2] = 0 (AutoSPC), 5*u[3] = 10 => u[3] = 2.
    assert!((sol_auto.u[0] - 1.0).abs() < 1e-14);
    assert!((sol_auto.u[1] - 1.0).abs() < 1e-14);
    assert_eq!(sol_auto.u[2], 0.0);
    assert!((sol_auto.u[3] - 2.0).abs() < 1e-14);
}

// ============================================================================
// Hex8 Incompatible Bubble (QM6-3D) & EAS-21 (MSC PSOLID Default) Verification
// ============================================================================

#[test]
fn m2_gate_hex8_incompatible_bubble_and_eas21_patch_bending_and_consistency() {
    use fem_ir::Solid3DFormulation;
    use plugin_fem::{ExtraNeumannLoads, SurfacePressure};

    // ------------------------------------------------------------------------
    // 1. 3D Distorted Hex8 Patch Test (2x2x2 cube with shifted center node)
    //    for BOTH IncompatibleBubble (Wilson-Taylor QM6-3D) and Eas21!
    // ------------------------------------------------------------------------
    let e_mod = 210_000.0;
    let nu = 0.3;
    let a_lin = [
        [1.2e-3, -0.7e-3, 0.5e-3],
        [0.4e-3, -1.5e-3, 0.9e-3],
        [-0.6e-3, 0.8e-3, 1.7e-3],
    ];
    let exact_u = |p: [f64; 3]| -> [f64; 3] {
        [
            a_lin[0][0] * p[0] + a_lin[0][1] * p[1] + a_lin[0][2] * p[2] + 1.0e-4,
            a_lin[1][0] * p[0] + a_lin[1][1] * p[1] + a_lin[1][2] * p[2] - 2.0e-4,
            a_lin[2][0] * p[0] + a_lin[2][1] * p[1] + a_lin[2][2] * p[2] + 1.5e-4,
        ]
    };

    for formulation in [
        Solid3DFormulation::IncompatibleBubble,
        Solid3DFormulation::Eas21,
    ] {
        let mut mesh = build_distorted_hex8_patch_2x2x2(2.0, [0.18, -0.14, 0.16]);
        mesh.blocks[0].solid3d_formulation = formulation;
        let boundary = mesh
            .groups
            .iter()
            .find(|g| g.name == "boundary")
            .unwrap()
            .nodes
            .clone();
        let mut cset = ConstraintSet::new(1, "patch_bc");
        let mut next_cid = 1u32;
        for &nid in &boundary {
            let ue = exact_u(mesh.coords[nid.0]);
            for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                cset.add_spc(ConstraintId(next_cid), nid, *kind, ue[k]);
                next_cid += 1;
            }
        }
        let case = make_solid3d_case(
            &format!("hex8_patch_{formulation:?}"),
            mesh.clone(),
            e_mod,
            nu,
            None,
            cset,
        );
        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(
            MaterialId(1),
            Arc::new(Elastic::try_new(e_mod, nu).unwrap()) as Arc<dyn ConstitutiveModel>,
        );
        let phys = asm
            .assemble_linear_subcase(&case, 1, VersionChain::new())
            .unwrap();
        let spc = Arc::new(
            SpcEliminationPass::try_new(
                fem_ir::extract_spc_prescribed(&case.constraint_sets[&1], &phys.dof_layout)
                    .unwrap(),
            )
            .unwrap(),
        );
        let (red, tok) = spc.forward(phys.into_initial_reduced()).unwrap();
        let llt = FaerLltSolver::default();
        let sym = llt
            .analyze_typed(&red.matrix.pattern(), red.versions.pattern)
            .unwrap();
        let fac = llt
            .factorize_typed(&sym, &red.matrix, red.versions.numeric)
            .unwrap();
        let mut u_red = vec![0.0; red.active_dof_count];
        let st = fac.solve_with_stats(&red.rhs, &mut u_red).unwrap();
        assert!(st.backward_error < 1e-13);

        let mut stack = RecoveryStack::new();
        stack.push(spc, tok);
        let sol = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        // Check interior center node (13) exact linear displacement recovery (< 1e-12)!
        let u_exact_center = exact_u(mesh.coords[13]);
        let u_scale = u_exact_center
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            let dof = phys.dof_layout.node_dof(NodeId(13), *kind).unwrap();
            let rel_err = (sol.u[dof] - u_exact_center[k]).abs() / u_scale;
            assert!(
                rel_err < 1e-12,
                "{formulation:?} distorted 3D patch test failed on {kind:?}: rel_err={rel_err:.3e}"
            );
        }

        // Check internal force consistency and global static equilibrium (< 1e-12)!
        let rec = asm.compute_internal_forces(&case, &phys, &sol.u).unwrap();
        let r_s = rec.support_reactions(&phys, None).unwrap();
        let mut mask = vec![false; phys.dof_layout.num_dofs()];
        for &nid in &boundary {
            for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                mask[phys.dof_layout.node_dof(nid, kind).unwrap()] = true;
            }
        }
        let actions = build_3d_equilibrium_actions(&mesh, &phys.dof_layout, &phys.f_ext, &r_s, &mask);
        let eq = compute_equilibrium_metrics([0.0; 3], &actions, 1.0, 2.0).unwrap();
        assert!(
            eq.force_error < 1e-12 && eq.moment_error < 1e-12,
            "{formulation:?} distorted patch equilibrium failed: eq_F={:.3e}, eq_M={:.3e}",
            eq.force_error,
            eq.moment_error
        );

        // Variational consistency check on distorted multi-element mesh: ||f_int(u) - K_eff u||_inf < 1e-12!
        let mut ku = vec![0.0; sol.u.len()];
        phys.stiffness.spmv(&sol.u, &mut ku).unwrap();
        let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let diff_inf = rec
            .f_int
            .iter()
            .zip(ku.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_inf / ku_inf < 1e-12,
            "{formulation:?} variational consistency failed: ||f_int - K*u||/||K*u|| = {:.3e}",
            diff_inf / ku_inf
        );
    }

    // ------------------------------------------------------------------------
    // 2. 1-Element Hex8 Pure Bending Cantilever (nu=0 exact Euler-Bernoulli)
    //    + Exact chexa.bdf MSC OP2 Verification (E=3e7, nu=0.3)
    // ------------------------------------------------------------------------
    let solve_single_hex_cantilever = |e_val: f64,
                                       nu_val: f64,
                                       formulation: Solid3DFormulation,
                                       load_set: LoadSet,
                                       extra: &ExtraNeumannLoads|
     -> (Vec<f64>, DofLayout, f64, f64) {
        let mut mesh = generate_hex8_grid(1.0, 1.0, 2.0, 1, 1, 1, PropertyId(1)).unwrap();
        mesh.blocks[0].solid3d_formulation = formulation;
        let mut cset = ConstraintSet::new(1, "clamp_z0");
        let mut cid = 1u32;
        for nid in 0..4usize {
            for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                cset.add_spc(ConstraintId(cid), NodeId(nid), kind, 0.0);
                cid += 1;
            }
        }
        let case = make_solid3d_case("hex1_cant", mesh.clone(), e_val, nu_val, Some(load_set), cset);
        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(
            MaterialId(1),
            Arc::new(Elastic::try_new(e_val, nu_val).unwrap()) as Arc<dyn ConstitutiveModel>,
        );
        let phys = asm
            .assemble_physical_system_with_extra_loads(
                &case,
                Some(1),
                extra,
                Some(1),
                VersionChain::new(),
            )
            .unwrap();
        let spc = Arc::new(
            SpcEliminationPass::try_new(
                fem_ir::extract_spc_prescribed(&case.constraint_sets[&1], &phys.dof_layout)
                    .unwrap(),
            )
            .unwrap(),
        );
        let (red, tok) = spc.forward(phys.into_initial_reduced()).unwrap();
        let llt = FaerLltSolver::default();
        let sym = llt
            .analyze_typed(&red.matrix.pattern(), red.versions.pattern)
            .unwrap();
        let fac = llt
            .factorize_typed(&sym, &red.matrix, red.versions.numeric)
            .unwrap();
        let mut u_red = vec![0.0; red.active_dof_count];
        let st = fac.solve_with_stats(&red.rhs, &mut u_red).unwrap();
        assert!(st.backward_error < 1e-13);

        let mut stack = RecoveryStack::new();
        stack.push(spc, tok);
        let sol = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        // Check variational consistency ||f_int(u) - K_eff u||_inf < 1e-12 on bending displacement!
        let rec = asm.compute_internal_forces(&case, &phys, &sol.u).unwrap();
        let mut ku = vec![0.0; sol.u.len()];
        phys.stiffness.spmv(&sol.u, &mut ku).unwrap();
        let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let cons_err = rec
            .f_int
            .iter()
            .zip(ku.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / ku_inf;

        // Check global equilibrium
        let r_s = rec.support_reactions(&phys, None).unwrap();
        let mut mask = vec![false; phys.dof_layout.num_dofs()];
        for nid in 0..4usize {
            for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                mask[phys.dof_layout.node_dof(NodeId(nid), kind).unwrap()] = true;
            }
        }
        let actions = build_3d_equilibrium_actions(&mesh, &phys.dof_layout, &phys.f_ext, &r_s, &mask);
        let eq = compute_equilibrium_metrics([0.0; 3], &actions, 1.0, 2.0).unwrap();
        assert!(eq.force_error < 1e-12 && eq.moment_error < 1e-12);

        (sol.u, phys.dof_layout, cons_err, eq.force_error.max(eq.moment_error))
    };

    // 2a. Pure end bending moment M_y = 1.0 on 1x1x2 beam (nu = 0, E = 1e6):
    //     I = 1/12, L = 2 => exact Euler-Bernoulli:
    //       u_x(z=2) = M L^2 / (2 E I) = 24 / E = 2.4e-5
    //       u_z(x=0, z=2) = +M L (h/2) / (E I) = +12 / E = +1.2e-5
    //       u_z(x=1, z=2) = -12 / E = -1.2e-5
    let ref_mesh = generate_hex8_grid(1.0, 1.0, 2.0, 1, 1, 1, PropertyId(1)).unwrap();
    let mut ls_moment = LoadSet {
        id: 1,
        name: "pure_moment".to_string(),
        ..Default::default()
    };
    let mut top_x0_node = NodeId(0);
    let mut top_x1_node = NodeId(0);
    // Couple of forces at z=2: x=0 nodes get +0.5 in +z, x=1 nodes get -0.5 in +z -> M_y = 1.0
    for nid in 0..ref_mesh.num_nodes() {
        let p = ref_mesh.coords[nid];
        if (p[2] - 2.0).abs() < 1e-12 {
            let fz = if p[0] < 0.5 {
                top_x0_node = NodeId(nid);
                0.5
            } else {
                top_x1_node = NodeId(nid);
                -0.5
            };
            ls_moment.nodal_loads.push(NodalLoad {
                node: NodeId(nid),
                dof: DofKind::Tz,
                value: fz,
            });
        }
    }
    let (u_std_m, lay_m, _, _) = solve_single_hex_cantilever(
        1.0e6,
        0.0,
        Solid3DFormulation::Standard,
        ls_moment.clone(),
        &ExtraNeumannLoads::default(),
    );
    let ux_std_m = u_std_m[lay_m.node_dof(top_x0_node, DofKind::Tx).unwrap()];
    // Standard Hex8 suffers severe shear locking in pure bending on AR=2 brick!
    assert!(
        ux_std_m < 1.5e-5,
        "Expected standard Hex8 pure-bending shear locking, got ux={ux_std_m:.6e}"
    );

    for formulation in [
        Solid3DFormulation::IncompatibleBubble,
        Solid3DFormulation::Eas21,
    ] {
        let (u_m, lay, cons_err, _) = solve_single_hex_cantilever(
            1.0e6,
            0.0,
            formulation,
            ls_moment.clone(),
            &ExtraNeumannLoads::default(),
        );
        assert!(cons_err < 1e-13, "{formulation:?} f_int consistency err = {cons_err:.3e}");
        let ux_tip = u_m[lay.node_dof(top_x0_node, DofKind::Tx).unwrap()];
        let uz_x0 = u_m[lay.node_dof(top_x0_node, DofKind::Tz).unwrap()];
        let uz_x1 = u_m[lay.node_dof(top_x1_node, DofKind::Tz).unwrap()];
        assert!(
            ((ux_tip - 2.4e-5) / 2.4e-5).abs() < 1e-12,
            "{formulation:?} pure bending ux={ux_tip:.12e} != exact 2.4e-5"
        );
        assert!(
            ((uz_x0 - 1.2e-5) / 1.2e-5).abs() < 1e-12,
            "{formulation:?} pure bending uz_x0={uz_x0:.12e} != exact 1.2e-5"
        );
        assert!(
            ((uz_x1 + 1.2e-5) / 1.2e-5).abs() < 1e-12,
            "{formulation:?} pure bending uz_x1={uz_x1:.12e} != exact -1.2e-5"
        );
    }

    // 2b. Exact chexa.bdf MSC OP2 verification (E = 3.0e7, nu = 0.3):
    //     Top face pressure p=1.0 (SC 5-8): OP2 G25=(0,0,2) = [-7.5e-9, -7.5e-9, -6.238095238e-8]
    //     Side x=0 pressure p=1.0 (SC 9-12): OP2 G25=(0,0,2) = [9.678333333e-7, 4.125e-8, 3.985e-7]
    let g25_node = (0..ref_mesh.num_nodes())
        .find(|&n| {
            let p = ref_mesh.coords[n];
            p[0].abs() < 1e-12 && p[1].abs() < 1e-12 && (p[2] - 2.0).abs() < 1e-12
        })
        .map(NodeId)
        .unwrap();
    let extra_top = ExtraNeumannLoads {
        surface_pressures: vec![SurfacePressure {
            elem: ElemId(0),
            face_idx: 1, // top z=2 face in VTK Hex8
            pressure: 1.0,
        }],
        ..Default::default()
    };
    let extra_lat = ExtraNeumannLoads {
        surface_pressures: vec![SurfacePressure {
            elem: ElemId(0),
            face_idx: 5, // x=0 face (0-4-7-3) in VTK Hex8
            pressure: 1.0,
        }],
        ..Default::default()
    };

    // Axial SC 5-8: BOTH IncompatibleBubble and Eas21 match MSC OP2 to < 1e-12!
    for formulation in [
        Solid3DFormulation::IncompatibleBubble,
        Solid3DFormulation::Eas21,
    ] {
        let (u5, lay5, cons_err, _) = solve_single_hex_cantilever(
            3.0e7,
            0.3,
            formulation,
            LoadSet {
                id: 1,
                ..Default::default()
            },
            &extra_top,
        );
        assert!(cons_err < 1e-13);
        let uz4 = u5[lay5.node_dof(g25_node, DofKind::Tz).unwrap()];
        let ux4 = u5[lay5.node_dof(g25_node, DofKind::Tx).unwrap()];
        let expected_uz = -6.238_095_238_095_238e-8;
        assert!(
            ((uz4 - expected_uz) / expected_uz).abs() < 1e-12,
            "{formulation:?} chexa SC5 uz={uz4:.12e} vs {expected_uz:.12e}"
        );
        assert!(
            ((ux4 - (-7.5e-9)) / 7.5e-9).abs() < 1e-12,
            "{formulation:?} chexa SC5 ux={ux4:.12e} vs -7.5e-9"
        );
    }

    // Lateral SC 9-12: Eas21 matches MSC OP2 to < 1e-12; IncompatibleBubble is within 1%; Standard locks by 50.7%!
    let (u9_eas, lay9, cons_err9, _) = solve_single_hex_cantilever(
        3.0e7,
        0.3,
        Solid3DFormulation::Eas21,
        LoadSet {
            id: 1,
            ..Default::default()
        },
        &extra_lat,
    );
    assert!(cons_err9 < 1e-13);
    let g25_eas = [
        u9_eas[lay9.node_dof(g25_node, DofKind::Tx).unwrap()],
        u9_eas[lay9.node_dof(g25_node, DofKind::Ty).unwrap()],
        u9_eas[lay9.node_dof(g25_node, DofKind::Tz).unwrap()],
    ];
    let g25_op2 = [29.035 / 3.0e7, 1.2375 / 3.0e7, 11.955 / 3.0e7];
    for c in 0..3 {
        let rel = (g25_eas[c] - g25_op2[c]).abs() / g25_op2[0];
        assert!(
            rel < 1e-12,
            "Eas21 chexa SC9 comp {c} mismatch: got {:.12e}, expected {:.12e} (rel={rel:.3e})",
            g25_eas[c],
            g25_op2[c]
        );
    }
}
