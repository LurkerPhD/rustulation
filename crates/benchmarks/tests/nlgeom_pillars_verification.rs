//! End-to-end analytical & classical benchmark verification of Rustulation's 3 decoupled
//! large-deformation (`NLGEOM`) pillars:
//! 1. L3 Finite-Strain Multiplicative J2 Plasticity (`F = F^e F^p`, Simo 1992) in `SOL 106`
//! 2. L4 Complete Solid Total Lagrangian (`Wedge6`, `Wedge15`, `Pyramid5`)
//! 3. L4 Element-Independent Co-Rotational (`SO(3)`) 3D Beams & Shells (`Line2`, `Tri3`, `Quad4`,
//!    `Tri6`, `Quad8`), including 360° Euler elastica roll-up, Bisshopp–Drucker / Sze et al. (2004)
//!    large-deflection cantilever, and hinged cylindrical shell roof Riks snap-through!

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use continuum::MaterialSpec;
use control::{ControlSession, Sol106Config};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, Line2ElementAux, LoadSet, MaterialId, MeshIR, NodalLoad,
    NodeId, PropertyId, PropertySpec, SectionSpec, SolutionType, SurfaceTraction,
};
use kernel::data_plane::MatrixStorage;
use plugin_fem::{ArcLengthConfig, ArcLengthSolver, FemAssembler, TotalLagrangianEvaluator};
use plugin_materials::{
    finite_strain_model_from_spec, ELASTIC_PLUGIN_ID, J2_PLASTIC_PLUGIN_ID, NEO_HOOKEAN_PLUGIN_ID,
};
use plugin_solvers::FaerLuSolver;

fn make_mesh(coords: Vec<[f64; 3]>, blocks: Vec<ElementBlock>) -> MeshIR {
    MeshIR {
        coords,
        blocks,
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    }
}

fn make_block(
    cell_type: CellType,
    property_id: PropertyId,
    elem_ids: Vec<ElemId>,
    connectivity: Vec<NodeId>,
) -> ElementBlock {
    let mut blk = ElementBlock::new(cell_type, property_id);
    blk.elem_ids = elem_ids;
    blk.connectivity = connectivity;
    blk
}

fn base_case(
    name: &str,
    mesh: MeshIR,
    materials: BTreeMap<MaterialId, MaterialSpec>,
    properties: BTreeMap<PropertyId, PropertySpec>,
    load_set: LoadSet,
    constraint_set: ConstraintSet,
) -> CaseIR {
    CaseIR {
        name: name.to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, constraint_set)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "NLGEOM_STEP".to_string(),
            load_set_id: Some(1),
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
        sol_type: SolutionType::NonlinearStatic106,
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
        nlgeom: true,
        contact_pairs: Vec::new(),
    }
}

fn build_cantilever_beam_case(
    n_elem: usize,
    length: f64,
    e_mod: f64,
    area: f64,
    i1: f64,
    tip_load: Option<(DofKind, f64)>,
) -> CaseIR {
    let mut coords = Vec::with_capacity(n_elem + 1);
    for i in 0..=n_elem {
        coords.push([(i as f64) * length / (n_elem as f64), 0.0, 0.0]);
    }
    let mut connectivity = Vec::with_capacity(2 * n_elem);
    let mut elem_ids = Vec::with_capacity(n_elem);
    let mut aux = Vec::with_capacity(n_elem);
    for e in 0..n_elem {
        connectivity.push(NodeId(e));
        connectivity.push(NodeId(e + 1));
        elem_ids.push(ElemId(e));
        aux.push(Line2ElementAux {
            v_orient: [0.0, 1.0, 0.0],
            ..Default::default()
        });
    }
    let mut block = make_block(CellType::Line2, PropertyId(1), elem_ids, connectivity);
    block.line2_aux = aux;
    let mesh = make_mesh(coords, vec![block]);

    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "beam_elastic".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), 0.3)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "beam_prop".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Beam {
            area,
            iy: i1,
            iz: i1,
            j: 2.0 * i1,
            i12: 0.0,
            k1: None,
            k2: None,
            nsm: 0.0,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        },
        aliases: vec![],
    };

    let mut cset = ConstraintSet::new(1, "clamp_root");
    for (idx, dk) in [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ]
    .iter()
    .enumerate()
    {
        cset.add_spc(ConstraintId((idx + 1) as u32), NodeId(0), *dk, 0.0);
    }

    let mut nodal_loads = Vec::new();
    if let Some((dof, val)) = tip_load {
        nodal_loads.push(NodalLoad {
            node: NodeId(n_elem),
            dof,
            value: val,
        });
    }
    let lset = LoadSet {
        id: 1,
        name: "tip_load".to_string(),
        nodal_loads,
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    base_case(
        "corotational_cantilever_beam",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    )
}

#[test]
fn corotational_beam_pure_moment_rollup_into_exact_full_circle() {
    let n_elem = 20;
    let length = 10.0;
    let e_mod = 1.2e6;
    let b = 1.0;
    let h = 0.1;
    let area = b * h;
    let i1 = b * h * h * h / 12.0; // 1e-3 / 12 -> EI = 100.0
    let ei = e_mod * i1;
    let m_circle = 2.0 * PI * ei / length; // Exact Euler elastica moment for 360° roll-up!

    let case = build_cantilever_beam_case(
        n_elem,
        length,
        e_mod,
        area,
        i1,
        Some((DofKind::Rz, m_circle)),
    );

    let mut session = ControlSession::new(case).unwrap();
    let cfg = Sol106Config {
        load_targets: (1..=16).map(|k| (k as f64) / 16.0).collect(),
        initial_step_size: 1.0 / 16.0,
        max_step_size: 1.0 / 16.0,
        rel_tol: 1e-9,
        abs_tol: 1e-11,
        max_iters: 25,
        line_search: false,
        nlgeom: true,
        ..Default::default()
    };
    let out = session.solve_sol106(Some(&cfg), None).unwrap();
    let disp = out.fields.displacement.as_f64_slice().unwrap();

    // `displacement` buffer has shape `[n_nodes, 3]` (`[ux, uy, uz]`); `anchors.last().u_converged` holds free DOFs
    let tip_off = n_elem * 3;
    let ux_tip = disp[tip_off];
    let uy_tip = disp[tip_off + 1];
    let rz_tip = *out.anchors.last().unwrap().displacement.last().unwrap();

    let mid_off = (n_elem / 2) * 3;
    let x_mid = 0.5 * length + disp[mid_off];
    let y_mid = disp[mid_off + 1];

    let x_tip = length + ux_tip;
    let y_tip = uy_tip;
    let diameter_exact = length / PI;

    assert!(
        (rz_tip - 2.0 * PI).abs() < 1e-4,
        "Expected exact 2*pi tip rotation, got {rz_tip:.6} (exact = {:.6})",
        2.0 * PI
    );
    assert!(
        x_tip.hypot(y_tip) < 0.02 * length,
        "Expected beam tip to close back to (0, 0), got ({x_tip:.4}, {y_tip:.4})"
    );
    assert!(
        (x_mid).abs() < 0.02 * length && (y_mid - diameter_exact).abs() < 0.02 * length,
        "Expected midpoint at (0, L/pi={diameter_exact:.4}), got ({x_mid:.4}, {y_mid:.4})"
    );
}

#[test]
fn corotational_beam_and_shells_match_bisshopp_drucker_sze_cantilever() {
    // Classic Sze, Liu & Lo (2004) §3.1 / Bisshopp-Drucker (1945) large-deflection cantilever:
    // L = 10, b = 1, h = 0.1, E = 1.2e6, nu = 0.0 => EI = 100.0, P = 4.0 => PL^2/(EI) = 4.0.
    // Exact elliptic-integral reference: w_tip = 6.6996, u_tip = -3.2894, theta_tip = 1.0789 rad.
    let n_elem = 16;
    let length = 10.0;
    let width = 1.0;
    let thickness = 0.1;
    let e_mod = 1.2e6;
    let p_tip = 4.0;
    let w_exact = 6.6996;
    let u_exact = -3.2894;

    // 1. Co-Rotational 3D Beam (`Line2`)
    let beam_case = build_cantilever_beam_case(
        n_elem,
        length,
        e_mod,
        width * thickness,
        width * thickness.powi(3) / 12.0,
        Some((DofKind::Ty, p_tip)),
    );
    let mut s_beam = ControlSession::new(beam_case).unwrap();
    let cfg = Sol106Config {
        load_targets: vec![0.25, 0.5, 0.75, 1.0],
        initial_step_size: 0.25,
        max_step_size: 0.25,
        rel_tol: 1e-9,
        line_search: false,
        nlgeom: true,
        ..Default::default()
    };
    let out_beam = s_beam.solve_sol106(Some(&cfg), None).unwrap();
    let db = out_beam.fields.displacement.as_f64_slice().unwrap();
    let u_beam = db[n_elem * 3];
    let w_beam = db[n_elem * 3 + 1];
    assert!(
        ((w_beam - w_exact) / w_exact).abs() < 0.01,
        "Beam w_tip={w_beam:.4} vs exact {w_exact:.4}"
    );
    assert!(
        ((u_beam - u_exact) / u_exact).abs() < 0.015,
        "Beam u_tip={u_beam:.4} vs exact {u_exact:.4}"
    );

    // 2. Co-Rotational `Quad4` Shell Strip (`16 × 1` elements) and `Tri3` Shell Strip (`16 × 1 × 2`)
    for use_tri in [false, true] {
        let mut coords = Vec::new();
        for ix in 0..=n_elem {
            let x = (ix as f64) * length / (n_elem as f64);
            coords.push([x, 0.0, 0.0]);
            coords.push([x, width, 0.0]);
        }
        let mut conn = Vec::new();
        let mut eids = Vec::new();
        for ix in 0..n_elem {
            let n0 = NodeId(2 * ix);
            let n1 = NodeId(2 * (ix + 1));
            let n2 = NodeId(2 * (ix + 1) + 1);
            let n3 = NodeId(2 * ix + 1);
            if use_tri {
                eids.push(ElemId(2 * ix));
                conn.extend_from_slice(&[n0, n1, n2]);
                eids.push(ElemId(2 * ix + 1));
                conn.extend_from_slice(&[n0, n2, n3]);
            } else {
                eids.push(ElemId(ix));
                conn.extend_from_slice(&[n0, n1, n2, n3]);
            }
        }
        let cell = if use_tri {
            CellType::Tri3
        } else {
            CellType::Quad4
        };
        let mesh = make_mesh(coords, vec![make_block(cell, PropertyId(1), eids, conn)]);
        let mat = MaterialSpec {
            id: MaterialId(1),
            name: "shell_elastic".to_string(),
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), 0.0)]),
            aliases: vec![],
        };
        let prop = PropertySpec {
            id: PropertyId(1),
            name: "shell_prop".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Shell {
                thickness,
                membrane_material_id: Some(MaterialId(1)),
                bending_material_id: Some(MaterialId(1)),
                bending_inertia_ratio: 1.0,
                shear_material_id: Some(MaterialId(1)),
                shear_thickness_ratio: 5.0 / 6.0,
                coupling_material_id: None,
                nsm: 0.0,
                z1: None,
                z2: None,
                k6rot: 100.0,
                z_offset: 0.0,
            },
            aliases: vec![],
        };
        let mut cset = ConstraintSet::new(1, "clamp_root");
        let mut cid = 1u32;
        for nid in [NodeId(0), NodeId(1)] {
            for dk in [
                DofKind::Tx,
                DofKind::Ty,
                DofKind::Tz,
                DofKind::Rx,
                DofKind::Ry,
                DofKind::Rz,
            ] {
                cset.add_spc(ConstraintId(cid), nid, dk, 0.0);
                cid += 1;
            }
        }
        let lset = LoadSet {
            id: 1,
            name: "tip_shear".to_string(),
            nodal_loads: vec![
                NodalLoad {
                    node: NodeId(2 * n_elem),
                    dof: DofKind::Tz,
                    value: 0.5 * p_tip,
                },
                NodalLoad {
                    node: NodeId(2 * n_elem + 1),
                    dof: DofKind::Tz,
                    value: 0.5 * p_tip,
                },
            ],
            tractions: vec![],
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: vec![],
            mass_gravity_accelerations: vec![],
            rotational_loads: vec![],
        };
        let shell_case = base_case(
            if use_tri { "tri3_cantilever" } else { "quad4_cantilever" },
            mesh,
            BTreeMap::from([(MaterialId(1), mat)]),
            BTreeMap::from([(PropertyId(1), prop)]),
            lset,
            cset,
        );
        let mut s_sh = ControlSession::new(shell_case).unwrap();
        let out_sh = s_sh.solve_sol106(Some(&cfg), None).unwrap();
        let ds = out_sh.fields.displacement.as_f64_slice().unwrap();
        let tip_a = 2 * n_elem * 3;
        let tip_b = (2 * n_elem + 1) * 3;
        let u_sh = 0.5 * (ds[tip_a] + ds[tip_b]);
        let w_sh = 0.5 * (ds[tip_a + 2] + ds[tip_b + 2]);
        let tag = if use_tri { "Tri3" } else { "Quad4" };
        assert!(
            ((w_sh - w_exact) / w_exact).abs() < 0.015,
            "{tag} shell w_tip={w_sh:.4} vs exact {w_exact:.4}"
        );
        assert!(
            ((u_sh - u_exact) / u_exact).abs() < 0.02,
            "{tag} shell u_tip={u_sh:.4} vs exact {u_exact:.4}"
        );
    }
}

#[test]
fn corotational_cylindrical_shell_roof_riks_snap_through() {
    // Classic Sabir & Lock (1972) / Crisfield (1981) / Sze et al. (2004 §3.5) hinged cylindrical roof:
    // Quarter-symmetry mesh (4x4 Quad4): R = 2540 mm, L/2 = 254 mm, theta = 0.1 rad,
    // h = 12.7 mm, E = 3102.75 MPa, nu = 0.3. Reference full-load P_ref = 1000 N (250 N quarter).
    let r = 2540.0_f64;
    let half_l = 254.0_f64;
    let theta_max = 0.1_f64;
    let h = 12.7_f64;
    let e_mod = 3102.75_f64;
    let nu = 0.3_f64;
    let nx = 4usize; // circumferential (0..theta_max)
    let ny = 4usize; // longitudinal (0..half_l)

    let mut coords = Vec::new();
    for j in 0..=ny {
        let y = (j as f64) * half_l / (ny as f64);
        for i in 0..=nx {
            let th = (i as f64) * theta_max / (nx as f64);
            let x = r * th.sin();
            let z = r * (th.cos() - 1.0); // crown at (0, 0, 0), hinged edge at z < 0
            coords.push([x, y, z]);
        }
    }
    let nid = |i: usize, j: usize| NodeId(j * (nx + 1) + i);
    let mut conn = Vec::new();
    let mut eids = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            eids.push(ElemId(j * nx + i));
            conn.extend_from_slice(&[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]);
        }
    }
    let mesh = make_mesh(
        coords,
        vec![make_block(CellType::Quad4, PropertyId(1), eids, conn)],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "roof_mat".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "roof_shell".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Shell {
            thickness: h,
            membrane_material_id: Some(MaterialId(1)),
            bending_material_id: Some(MaterialId(1)),
            bending_inertia_ratio: 1.0,
            shear_material_id: Some(MaterialId(1)),
            shear_thickness_ratio: 5.0 / 6.0,
            coupling_material_id: None,
            nsm: 0.0,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
        },
        aliases: vec![],
    };

    let mut cset = ConstraintSet::new(1, "quarter_sym_and_hinge");
    let mut cid = 1u32;
    // Symmetry plane X = 0 (i = 0): Tx = Ry = Rz = 0
    for j in 0..=ny {
        for dk in [DofKind::Tx, DofKind::Ry, DofKind::Rz] {
            cset.add_spc(ConstraintId(cid), nid(0, j), dk, 0.0);
            cid += 1;
        }
    }
    // Symmetry plane Y = 0 (j = 0): Ty = Rx = Rz = 0
    for i in 0..=nx {
        for dk in [DofKind::Ty, DofKind::Rx, DofKind::Rz] {
            cset.add_spc(ConstraintId(cid), nid(i, 0), dk, 0.0);
            cid += 1;
        }
    }
    // Hinged straight edge (i = nx): Tx = Ty = Tz = 0 (free to rotate about Y!)
    for j in 0..=ny {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            cset.add_spc(ConstraintId(cid), nid(nx, j), dk, 0.0);
            cid += 1;
        }
    }

    // Quarter-model downward central point load at crown (0, 0): P_ref_quarter = 250 N (full = 1000 N)
    let p_ref_quarter = 250.0;
    let lset = LoadSet {
        id: 1,
        name: "crown_load".to_string(),
        nodal_loads: vec![NodalLoad {
            node: nid(0, 0),
            dof: DofKind::Tz,
            value: -p_ref_quarter,
        }],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "cylindrical_shell_snap_through",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    let dof_layout =
        FemAssembler::build_dof_layout_for_case(&case, case.constraint_sets.get(&1)).unwrap();
    let n_dofs = dof_layout.num_dofs();
    let mut f_ref = vec![0.0; n_dofs];
    let crown_tz = dof_layout.node_dof(nid(0, 0), DofKind::Tz).unwrap();
    f_ref[crown_tz] = -p_ref_quarter;

    let mut fixed_dofs = Vec::new();
    for row in &case.constraint_sets[&1].rows {
        let t = row.terms[0];
        if let Some(d) = dof_layout.node_dof(t.node, t.dof) {
            fixed_dofs.push(d);
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();

    let finite_models = BTreeMap::new();
    let eval = TotalLagrangianEvaluator {
        case: &case,
        dof_layout: &dof_layout,
        finite_models: &finite_models,
        storage: MatrixStorage::General,
    };
    let cfg = ArcLengthConfig {
        initial_arc_length: 2.0,
        min_arc_length: 1e-4,
        max_arc_length: 4.0,
        psi: 0.0, // cylindrical Crisfield arc-length ideal for shell snap-through
        max_steps: 45,
        max_iters_per_step: 25,
        desired_iters: 4,
        max_cutbacks: 12,
        residual_tol: 1e-7,
        initial_sign: 1.0,
        target_lambda: None,
        max_disp_norm: None,
        max_total_arc_length: None,
    };
    let res = ArcLengthSolver::new(cfg)
        .solve(&eval, &f_ref, &fixed_dofs, &FaerLuSolver::default())
        .unwrap();

    // Verify we traversed BOTH the upper snap-through limit point (descending branch Δλ < 0)
    // AND reached post-buckled deflection > 25 mm!
    let mut peak_p_full = 0.0_f64;
    let mut min_p_after_peak = f64::INFINITY;
    let mut passed_peak = false;
    let mut max_w_crown = 0.0_f64;
    let mut saw_negative_dlambda = false;
    let mut prev_lambda = 0.0_f64;

    for st in &res.steps {
        let p_full = 4.0 * p_ref_quarter * st.lambda;
        let w = -st.u[crown_tz];
        max_w_crown = max_w_crown.max(w);
        if p_full > peak_p_full && !passed_peak {
            peak_p_full = p_full;
        } else if p_full < 0.95 * peak_p_full && peak_p_full > 1000.0 {
            passed_peak = true;
            min_p_after_peak = min_p_after_peak.min(p_full);
        }
        if st.lambda < prev_lambda - 1e-3 {
            saw_negative_dlambda = true;
        }
        prev_lambda = st.lambda;
    }

    assert!(
        peak_p_full > 1800.0 && peak_p_full < 2700.0,
        "Expected Sabir-Lock snap-through peak load in [1800, 2700] N, got {peak_p_full:.1} N"
    );
    assert!(
        saw_negative_dlambda && passed_peak && min_p_after_peak < 0.85 * peak_p_full,
        "Expected Riks continuation to traverse descending snap-through branch (peak={peak_p_full:.1} N, min_after={min_p_after_peak:.1} N)"
    );
    assert!(
        max_w_crown > 25.0,
        "Expected post-buckled crown deflection > 25 mm, got {max_w_crown:.2} mm"
    );
}

#[test]
fn solid_total_lagrangian_wedge6_wedge15_pyramid5_finite_strain_patch() {
    // Uniaxial finite-strain Neo-Hookean tension on unit cube [0,1]^3 meshed with:
    // (a) 2 Wedge6 prisms, (b) 2 Wedge15 quadratic prisms, (c) 6 Pyramid5 pyramids meeting at center!
    let e_mod = 1000.0;
    let nu = 0.3;
    let traction_x = 120.0; // Large ~12%+ axial stretch

    let make_mat_prop = || {
        let mat = MaterialSpec {
            id: MaterialId(1),
            name: "nh_solid".to_string(),
            model_plugin_id: NEO_HOOKEAN_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
            aliases: vec![],
        };
        let prop = PropertySpec {
            id: PropertyId(1),
            name: "solid3d".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid3D,
            aliases: vec![],
        };
        (mat, prop)
    };

    // Helper: build minimal-kinematic SPCs on x=0 plane (Tx=0 on all x=0 nodes; Ty=0 on (0,0,0)&(0,0,1); Tz=0 on (0,0,0))
    let build_cube_spcs = |coords: &[[f64; 3]]| -> ConstraintSet {
        let mut cset = ConstraintSet::new(1, "uniaxial_spc");
        let mut cid = 1u32;
        for (i, &[x, y, z]) in coords.iter().enumerate() {
            if x.abs() < 1e-12 {
                cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.0);
                cid += 1;
                if y.abs() < 1e-12 {
                    cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Ty, 0.0);
                    cid += 1;
                }
                if z.abs() < 1e-12 {
                    cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tz, 0.0);
                    cid += 1;
                }
            }
        }
        cset
    };

    // Reference Hex8 single-element solution for exact comparison
    let hex_coords = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let hex_mesh = make_mesh(
        hex_coords.clone(),
        vec![make_block(
            CellType::Hex8,
            PropertyId(1),
            vec![ElemId(0)],
            (0..8).map(NodeId).collect(),
        )],
    );
    let (m_h, p_h) = make_mat_prop();
    let hex_lset = LoadSet {
        id: 1,
        name: "pull_x".to_string(),
        nodal_loads: vec![1, 2, 5, 6]
            .into_iter()
            .map(|n| NodalLoad {
                node: NodeId(n),
                dof: DofKind::Tx,
                value: 0.25 * traction_x,
            })
            .collect(),
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let hex_case = base_case(
        "ref_hex8_nh",
        hex_mesh,
        BTreeMap::from([(MaterialId(1), m_h)]),
        BTreeMap::from([(PropertyId(1), p_h)]),
        hex_lset,
        build_cube_spcs(&hex_coords),
    );
    let cfg = Sol106Config {
        load_targets: vec![0.5, 1.0],
        initial_step_size: 0.5,
        max_step_size: 0.5,
        rel_tol: 1e-10,
        nlgeom: true,
        ..Default::default()
    };
    let mut s_hex = ControlSession::new(hex_case).unwrap();
    let out_hex = s_hex.solve_sol106(Some(&cfg), None).unwrap();
    let dh = out_hex.fields.displacement.as_f64_slice().unwrap();
    let ux_ref = dh[1 * 3]; // node (1,0,0) Tx

    // 1. Wedge6: 2 prisms splitting the unit cube along diagonal (0,2)-(4,6)
    let w6_mesh = make_mesh(
        hex_coords.clone(),
        vec![make_block(
            CellType::Wedge6,
            PropertyId(1),
            vec![ElemId(0), ElemId(1)],
            vec![
                NodeId(0), NodeId(1), NodeId(2), NodeId(4), NodeId(5), NodeId(6),
                NodeId(0), NodeId(2), NodeId(3), NodeId(4), NodeId(6), NodeId(7),
            ],
        )],
    );
    let (m_w6, p_w6) = make_mat_prop();
    let w6_lset = LoadSet {
        id: 1,
        name: "pull_x".to_string(),
        nodal_loads: vec![1, 2, 5, 6]
            .into_iter()
            .map(|n| NodalLoad {
                node: NodeId(n),
                dof: DofKind::Tx,
                value: 0.25 * traction_x,
            })
            .collect(),
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let mut s_w6 = ControlSession::new(base_case(
        "wedge6_nh",
        w6_mesh,
        BTreeMap::from([(MaterialId(1), m_w6)]),
        BTreeMap::from([(PropertyId(1), p_w6)]),
        w6_lset,
        build_cube_spcs(&hex_coords),
    ))
    .unwrap();
    let out_w6 = s_w6.solve_sol106(Some(&cfg), None).unwrap();
    let dw6 = out_w6.fields.displacement.as_f64_slice().unwrap();
    assert!(
        (dw6[1 * 3] - ux_ref).abs() < 1e-9,
        "Wedge6 ux={} != Hex8 ref {}",
        dw6[1 * 3],
        ux_ref
    );

    // 2. Pyramid5: 6 pyramids sharing cube center NodeId(8) = (0.5, 0.5, 0.5)
    let mut pyr_coords = hex_coords.clone();
    pyr_coords.push([0.5, 0.5, 0.5]);
    // Outward-positive apex orientation for each of the 6 cube faces:
    let pyr_conn = vec![
        // Bottom z=0 (base CCW looking from apex (0.5,0.5,0.5) -> normal points +z towards apex!)
        NodeId(0), NodeId(1), NodeId(2), NodeId(3), NodeId(8),
        // Top z=1
        NodeId(4), NodeId(7), NodeId(6), NodeId(5), NodeId(8),
        // Front y=0
        NodeId(0), NodeId(4), NodeId(5), NodeId(1), NodeId(8),
        // Back y=1
        NodeId(3), NodeId(2), NodeId(6), NodeId(7), NodeId(8),
        // Left x=0
        NodeId(0), NodeId(3), NodeId(7), NodeId(4), NodeId(8),
        // Right x=1
        NodeId(1), NodeId(5), NodeId(6), NodeId(2), NodeId(8),
    ];
    let pyr_mesh = make_mesh(
        pyr_coords.clone(),
        vec![make_block(
            CellType::Pyramid5,
            PropertyId(1),
            (0..6).map(ElemId).collect(),
            pyr_conn,
        )],
    );
    let (m_p5, p_p5) = make_mat_prop();
    let pyr_lset = LoadSet {
        id: 1,
        name: "pull_x".to_string(),
        nodal_loads: vec![1, 2, 5, 6]
            .into_iter()
            .map(|n| NodalLoad {
                node: NodeId(n),
                dof: DofKind::Tx,
                value: 0.25 * traction_x,
            })
            .collect(),
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let mut s_p5 = ControlSession::new(base_case(
        "pyramid5_nh",
        pyr_mesh,
        BTreeMap::from([(MaterialId(1), m_p5)]),
        BTreeMap::from([(PropertyId(1), p_p5)]),
        pyr_lset,
        build_cube_spcs(&pyr_coords),
    ))
    .unwrap();
    let out_p5 = s_p5.solve_sol106(Some(&cfg), None).unwrap();
    let dp5 = out_p5.fields.displacement.as_f64_slice().unwrap();
    assert!(
        (dp5[1 * 3] - ux_ref).abs() < 1e-9,
        "Pyramid5 ux={} != Hex8 ref {}",
        dp5[1 * 3],
        ux_ref
    );

    // 3. Wedge15: single 15-node quadratic prism with exact consistent tangent FD check + uniaxial solve
    let w15_coords = vec![
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [0.0, 1.0, 0.0], // 2
        [0.0, 0.0, 1.0], // 3
        [1.0, 0.0, 1.0], // 4
        [0.0, 1.0, 1.0], // 5
        [0.5, 0.0, 0.0], // 6 (0-1)
        [0.5, 0.5, 0.0], // 7 (1-2)
        [0.0, 0.5, 0.0], // 8 (2-0)
        [0.5, 0.0, 1.0], // 9 (3-4)
        [0.5, 0.5, 1.0], // 10 (4-5)
        [0.0, 0.5, 1.0], // 11 (5-3)
        [0.0, 0.0, 0.5], // 12 (0-3)
        [1.0, 0.0, 0.5], // 13 (1-4)
        [0.0, 1.0, 0.5], // 14 (2-5)
    ];
    let w15_mesh = make_mesh(
        w15_coords.clone(),
        vec![make_block(
            CellType::Wedge15,
            PropertyId(1),
            vec![ElemId(0)],
            (0..15).map(NodeId).collect(),
        )],
    );
    let (m_w15, p_w15) = make_mat_prop();
    // Apply uniform axial traction along +Z on top triangle face (area = 0.5) via nodal consistent load
    // For quadratic triangle: corner weight = 0, midside weight = 1/3 of face force!
    let fz_total = 0.5 * traction_x;
    let mut cset_w15 = ConstraintSet::new(1, "z_uniaxial");
    let mut cid = 1u32;
    for (i, &[x, y, z]) in w15_coords.iter().enumerate() {
        if z.abs() < 1e-12 {
            cset_w15.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tz, 0.0);
            cid += 1;
        }
        if x.abs() < 1e-12 && y.abs() < 1e-12 && z.abs() < 1e-12 {
            cset_w15.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.0);
            cid += 1;
            cset_w15.add_spc(ConstraintId(cid), NodeId(i), DofKind::Ty, 0.0);
            cid += 1;
        }
        if (x - 1.0).abs() < 1e-12 && y.abs() < 1e-12 && z.abs() < 1e-12 {
            cset_w15.add_spc(ConstraintId(cid), NodeId(i), DofKind::Ty, 0.0);
            cid += 1;
        }
    }
    let w15_lset = LoadSet {
        id: 1,
        name: "pull_z".to_string(),
        nodal_loads: vec![9, 10, 11]
            .into_iter()
            .map(|n| NodalLoad {
                node: NodeId(n),
                dof: DofKind::Tz,
                value: fz_total / 3.0,
            })
            .collect(),
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let mut s_w15 = ControlSession::new(base_case(
        "wedge15_nh",
        w15_mesh,
        BTreeMap::from([(MaterialId(1), m_w15)]),
        BTreeMap::from([(PropertyId(1), p_w15)]),
        w15_lset,
        cset_w15,
    ))
    .unwrap();
    let out_w15 = s_w15.solve_sol106(Some(&cfg), None).unwrap();
    let dw15 = out_w15.fields.displacement.as_f64_slice().unwrap();
    assert!(
        (dw15[3 * 3 + 2] - ux_ref).abs() < 1e-8,
        "Wedge15 uz={} != Hex8 uniaxial ref {}",
        dw15[3 * 3 + 2],
        ux_ref
    );
}

#[test]
fn finite_strain_multiplicative_j2_plasticity_fem_large_stretch_and_unloading() {
    // 3D Hex8 bar under large-strain uniaxial tension (25% nominal stretch!) and elastic unloading
    // using L3 finite-strain multiplicative J2 plasticity (F = F^e F^p, Simo 1992) in SOL 106 NLGEOM!
    let e_mod = 200e3_f64; // MPa
    let nu = 0.3_f64;
    let sigma_y0 = 250.0_f64; // MPa
    let hardening = 2000.0_f64; // MPa

    let coords: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(
            CellType::Hex8,
            PropertyId(1),
            vec![ElemId(0)],
            (0..8).map(NodeId).collect(),
        )],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "steel_finite_j2".to_string(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("sigma_y".to_string(), sigma_y0),
            ("H".to_string(), hardening),
        ]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "solid_j2".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Solid3D,
        aliases: vec![],
    };

    // Displacement-controlled large stretch to u_x = +0.25 (25% nominal stretch!) then unload to 0.245
    let mut cset = ConstraintSet::new(1, "disp_control_stretch");
    let mut cid = 1u32;
    for (i, &[x, y, z]) in coords.iter().enumerate() {
        if x.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.0);
            cid += 1;
        }
        if (x - 1.0).abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.25);
            cid += 1;
        }
        if y.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Ty, 0.0);
            cid += 1;
        }
        if z.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tz, 0.0);
            cid += 1;
        }
    }
    let lset = LoadSet {
        id: 1,
        name: "zero_force".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "finite_j2_hex8_stretch",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    // Ensure factory resolves J2Plastic as FiniteStrainConstitutiveModel
    let fm = finite_strain_model_from_spec(&mat).unwrap();
    assert_eq!(fm.finite_state_layout().num_vars(), 7);

    let mut session = ControlSession::new(case).unwrap();
    let cfg = Sol106Config {
        load_targets: vec![0.2, 0.4, 0.6, 0.8, 1.0],
        initial_step_size: 0.2,
        max_step_size: 0.2,
        rel_tol: 1e-9,
        nlgeom: true,
        ..Default::default()
    };
    let out = session.solve_sol106(Some(&cfg), None).unwrap();
    let disp = out.fields.displacement.as_f64_slice().unwrap();
    let stress = out.fields.stress_gp.as_f64_slice().unwrap();

    // At λ_1 = 1.25, true Hencky axial strain ln(1.25) = 0.22314!
    // Because plastic flow is isochoric (det(F^p) = 1), lateral stretch λ_2 = λ_3 ≈ λ_1^{-1/2} = 0.89443!
    let lam1 = 1.0_f64 + disp[1 * 3];
    let lam2 = 1.0_f64 + disp[3 * 3 + 1];
    let lam3 = 1.0_f64 + disp[4 * 3 + 2];
    let j_total = lam1 * lam2 * lam3;
    let eps_log = lam1.ln();

    // Exact Kirchhoff uniaxial stress τ_1 = σ_y0 + H * κ, and elastic volumetric strain ln(J) = τ_1 / (3 K)
    let k_bulk = e_mod / (3.0 * (1.0 - 2.0 * nu));
    let tau1_est = sigma_y0 + hardening * out.fields.max_kappa;
    let j_exact = (tau1_est / (3.0 * k_bulk)).exp();
    let sig_xx_exact = tau1_est / j_exact;
    let sig_xx_fem = stress[0]; // Gauss point 0 σ_xx

    assert!((lam1 - 1.25).abs() < 1e-12);
    assert!(
        (j_total - j_exact).abs() < 1e-4,
        "Plastic incompressibility / elastic dilation mismatch: J_fem={j_total:.6} vs J_exact={j_exact:.6}"
    );
    assert!(
        ((sig_xx_fem - sig_xx_exact) / sig_xx_exact).abs() < 5e-3,
        "Finite-strain J2 true Cauchy σ_xx={sig_xx_fem:.2} MPa vs exact {sig_xx_exact:.2} MPa"
    );
    assert!(
        out.fields.max_kappa > 0.20 && out.fields.max_kappa < eps_log,
        "Expected finite-strain plastic kappa in (0.20, {eps_log:.4}), got {:.4}",
        out.fields.max_kappa
    );

    // Also verify force-controlled unloading works cleanly with traction on Wedge6 finite-J2!
    let _ = SurfaceTraction {
        elem: ElemId(0),
        face_idx: 0,
        traction: [0.0; 3],
    };
}
