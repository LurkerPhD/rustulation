//! M1 End-to-End SOL 101 Closed-Loop Verification Benchmarks (§4.3, §7.1 M1, §7.2).
//!
//! Exercises the complete M1 numerical pipeline:
//! `Quad4` (`plugin-fem`) + `Elastic` (`plugin-materials`) + `SpcEliminationPass` &
//! `FaerLltSolver` (`plugin-solvers`) + `RecoveryStack` & `PhysicalSystem` reaction
//! recovery (`kits`) + `PluginRegistry` capability negotiation (`kernel`).

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PluginRegistry, PrecondRequirement, Symmetry,
    SystemProperties, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::continuum::{ConstitutiveModel, Stress};
use kits::diagnostics::DomainErrorCode;
use kits::variational::builtin::{generate_distorted_quad4_patch_2x2, generate_quad4_grid};
use kits::variational::{
    compute_equilibrium_metrics, compute_support_reactions, linear_backward_error,
    AnalysisSequence, BodyForce, CaseIR, ConstraintId, ConstraintSet, DofKind, DofLayout, ElemId,
    IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId,
    PhysicalSystem, PropertyId, PropertySpec, RecoveryStack, ReducedSystem, SectionSpec,
    SurfaceTraction, SystemPass, SystemSolution,
};
use plugin_fem::{
    quad4_gauss_points, FemAssembler, FemAssemblyConfig, InternalForceRecovery,
    FEM_ASSEMBLE_LINEAR_PLUGIN_ID, FEM_METHOD_PLUGIN_ID,
};
use plugin_materials::{Elastic, ELASTIC_PLUGIN_ID};
use plugin_solvers::{
    FaerLltConfig, FaerLltSolver, SolveStats, SpcEliminationPass, CONSTRAINT_ELIMINATION_ID,
    SOLVER_FAER_LLT_ID,
};

/// Registers every M1 plugin crate into a single `PluginRegistry`.
fn register_all_m1_plugins() -> PluginRegistry {
    let mut registry = PluginRegistry::new();
    plugin_materials::register_plugins(&mut registry).expect("register plugin-materials");
    plugin_fem::register_plugins(&mut registry).expect("register plugin-fem");
    plugin_solvers::register_plugins(&mut registry).expect("register plugin-solvers");
    registry
}

/// Complete artifacts produced by one M1 SOL 101 closed-loop run.
struct Sol101Output {
    physical: PhysicalSystem,
    reduced: ReducedSystem,
    u_full: Vec<f64>,
    recovery: InternalForceRecovery,
    r_fint: Vec<f64>,
    r_korig: Vec<f64>,
    solve_stats: SolveStats,
    checked_backward_error: f64,
    support_dof_mask: Vec<bool>,
}

/// Executes the full M1 SOL 101 closed loop on `case` (subcase `1`):
/// assembly -> SPC elimination -> capability check -> 3-stage `FaerLltSolver` ->
/// `RecoveryStack` -> physical-space internal force & reaction recovery.
fn run_sol101_closed_loop(
    case: &CaseIR,
    storage: MatrixStorage,
    deterministic: bool,
    thread_budget: usize,
    use_constraint_set_builder: bool,
) -> KernelResult<Sol101Output> {
    case.validate()?;
    let registry = register_all_m1_plugins();

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage,
        deterministic,
        subcase_id: 1,
    });
    for (&mat_id, spec) in &case.materials {
        let model = Arc::new(Elastic::from_spec(spec)?);
        assembler.register_material(mat_id, model as Arc<dyn ConstitutiveModel>);
    }

    let v0 = VersionChain::new();
    let physical = assembler.assemble_linear_subcase(case, 1, v0)?;

    // Snapshot original stiffness & external load to prove PhysicalSystem remains untouched.
    let orig_k = physical.stiffness.clone();
    let orig_f = physical.f_ext.clone();

    let spc_pass = if use_constraint_set_builder {
        let cset = case
            .constraint_sets
            .get(&1)
            .expect("ConstraintSet 1 present");
        Arc::new(SpcEliminationPass::from_constraint_set(
            cset,
            &physical.dof_layout,
        )?)
    } else {
        let (c_s, g_s) = physical
            .constraints_support
            .as_ref()
            .expect("PhysicalSystem carries support constraints");
        Arc::new(SpcEliminationPass::from_support_matrix(c_s, g_s)?)
    };

    let n_dofs = physical.dof_layout.num_dofs();
    let mut support_dof_mask = vec![false; n_dofs];
    for &(dof, _) in spc_pass.prescribed() {
        support_dof_mask[dof] = true;
    }

    let (reduced, undo_token) = spc_pass.forward(physical.into_initial_reduced())?;

    // PhysicalSystem MUST remain completely unmodified after elimination pass.
    assert_eq!(physical.stiffness, orig_k);
    assert_eq!(physical.f_ext, orig_f);

    // Stage 2 capability negotiation on the actual assembled & eliminated ReducedSystem.
    registry.validate_solver_compatibility(&reduced.properties, SOLVER_FAER_LLT_ID, None)?;

    let solver = FaerLltSolver::new(FaerLltConfig {
        deterministic,
        thread_budget,
        ..Default::default()
    })?;
    let sym = solver.analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)?;
    let fac = solver.factorize_typed(&sym, &reduced.matrix, reduced.versions.numeric)?;

    let mut u_free = vec![0.0; reduced.active_dof_count];
    let solve_stats = fac.solve_with_stats(&reduced.rhs, &mut u_free)?;
    let checked_backward_error = linear_backward_error(&reduced.matrix, &u_free, &reduced.rhs)?;
    assert!(
        (solve_stats.backward_error - checked_backward_error).abs() <= 1e-15,
        "SolveStats backward error {} != linear_backward_error {}",
        solve_stats.backward_error,
        checked_backward_error
    );

    let mut stack = RecoveryStack::new();
    stack.push(spc_pass, undo_token);
    let recovered = stack.recover(SystemSolution {
        versions: reduced.versions,
        subcase_id: reduced.subcase_id,
        u: u_free,
        lambda_support: None,
        lambda_mpc: None,
    })?;
    assert_eq!(recovered.versions, physical.versions);
    assert_eq!(recovered.subcase_id, physical.subcase_id);
    assert_eq!(recovered.u.len(), n_dofs);

    // Physical-space internal force & Gauss-point stress/strain recovery.
    let recovery = assembler.compute_internal_forces(case, &physical, &recovered.u)?;
    let r_fint = recovery.support_reactions(&physical, None)?;

    // Independent reaction computation directly from untouched PhysicalSystem: K_orig * u - f_orig.
    let mut k_u = vec![0.0; n_dofs];
    physical.stiffness.spmv(&recovered.u, &mut k_u)?;
    let r_korig = compute_support_reactions(&k_u, &physical.f_ext, None, None)?;

    Ok(Sol101Output {
        physical,
        reduced,
        u_full: recovered.u,
        recovery,
        r_fint,
        r_korig,
        solve_stats,
        checked_backward_error,
        support_dof_mask,
    })
}

/// Dimensionless error metric `e_q = max_i ||q_i - q_i*||_2 / max(max_i ||q_i*||_2, q_0)` (§7.2).
fn dimensionless_error_vec2(actual: &[[f64; 2]], exact: &[[f64; 2]], q0: f64) -> f64 {
    assert_eq!(actual.len(), exact.len());
    assert!(q0.is_finite() && q0 > 0.0, "reference scale q0 must be > 0");
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (a, e) in actual.iter().zip(exact.iter()) {
        assert!(
            a[0].is_finite() && a[1].is_finite() && e[0].is_finite() && e[1].is_finite(),
            "non-finite displacement value encountered"
        );
        let dx = a[0] - e[0];
        let dy = a[1] - e[1];
        max_err = max_err.max((dx * dx + dy * dy).sqrt());
        max_ref = max_ref.max((e[0] * e[0] + e[1] * e[1]).sqrt());
    }
    let err = max_err / max_ref.max(q0);
    assert!(err.is_finite(), "non-finite displacement error metric");
    err
}

/// Dimensionless error metric over 6-component Cauchy stress vectors (§7.2).
fn dimensionless_error_stress(actual: &[Stress], exact: &[Stress], q0: f64) -> f64 {
    assert_eq!(actual.len(), exact.len());
    assert!(q0.is_finite() && q0 > 0.0, "reference scale q0 must be > 0");
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (a, e) in actual.iter().zip(exact.iter()) {
        assert!(
            a.0.iter().all(|v| v.is_finite()) && e.0.iter().all(|v| v.is_finite()),
            "non-finite stress value encountered"
        );
        let err_norm = a
            .0
            .iter()
            .zip(e.0.iter())
            .map(|(ai, ei)| (ai - ei) * (ai - ei))
            .sum::<f64>()
            .sqrt();
        let ref_norm = e.0.iter().map(|ei| ei * ei).sum::<f64>().sqrt();
        max_err = max_err.max(err_norm);
        max_ref = max_ref.max(ref_norm);
    }
    let err = max_err / max_ref.max(q0);
    assert!(err.is_finite(), "non-finite stress error metric");
    err
}

/// Extracts nodal displacement pairs `[u_x, u_y]` in node-ID order.
fn nodal_displacements_2d(mesh: &MeshIR, layout: &DofLayout, u: &[f64]) -> Vec<[f64; 2]> {
    (0..mesh.num_nodes())
        .map(|nid| {
            let ux = u[layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
            let uy = u[layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
            [ux, uy]
        })
        .collect()
}

/// Builds the global Cartesian nodal action list `(x_i, F_i, M_i)` containing all external
/// nodal forces and all recovered support reactions (extracted on constrained support DOFs)
/// per §4.3 and §7.2.
fn build_equilibrium_actions(
    mesh: &MeshIR,
    layout: &DofLayout,
    f_ext: &[f64],
    r_support: &[f64],
    support_dof_mask: &[bool],
) -> Vec<([f64; 3], [f64; 3], [f64; 3])> {
    let mut actions = Vec::with_capacity(mesh.num_nodes() * 2);
    for nid in 0..mesh.num_nodes() {
        let pos = mesh.coords[nid];
        let dx = layout.node_dof(NodeId(nid), DofKind::Tx).unwrap();
        let dy = layout.node_dof(NodeId(nid), DofKind::Ty).unwrap();

        let fx_ext = f_ext[dx];
        let fy_ext = f_ext[dy];
        if fx_ext != 0.0 || fy_ext != 0.0 {
            actions.push((pos, [fx_ext, fy_ext, 0.0], [0.0, 0.0, 0.0]));
        }

        let rx = if support_dof_mask[dx] {
            r_support[dx]
        } else {
            0.0
        };
        let ry = if support_dof_mask[dy] {
            r_support[dy]
        } else {
            0.0
        };
        if support_dof_mask[dx] || support_dof_mask[dy] {
            actions.push((pos, [rx, ry, 0.0], [0.0, 0.0, 0.0]));
        }
    }
    actions
}

/// Asserts that `r_fint = f_int(u) - f_ext` matches `r_korig = K_orig * u - f_orig` to
/// machine precision (`< 1e-12`), and that free-DOF equilibrium residuals vanish.
fn assert_reaction_and_free_residual_consistency(out: &Sol101Output, char_force_f0: f64) {
    assert_eq!(out.r_fint.len(), out.r_korig.len());
    let r_inf = out
        .r_korig
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let scale = char_force_f0.max(r_inf);
    assert!(scale > 0.0 && scale.is_finite());

    let max_diff = out
        .r_fint
        .iter()
        .zip(out.r_korig.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff / scale < 1e-12,
        "r_fint vs r_korig mismatch: max_diff={max_diff}, scale={scale}, rel={}",
        max_diff / scale
    );

    // Free DOFs must satisfy equilibrium f_int - f_ext == 0.
    let mut max_free_res = 0.0_f64;
    for (dof, &is_sup) in out.support_dof_mask.iter().enumerate() {
        if !is_sup {
            max_free_res = max_free_res.max(out.r_fint[dof].abs());
        }
    }
    assert!(
        max_free_res / scale < 1e-12,
        "non-zero free-DOF equilibrium residual: max_free_res={max_free_res}, scale={scale}"
    );
}

/// Builds a `CaseIR` with a single elastic material, single property, load set, and constraint set.
fn make_single_subcase_case(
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
    let materials = BTreeMap::from([(
        mat_id,
        MaterialSpec {
            id: mat_id,
            name: "isotropic_elastic".to_string(),
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
            aliases: vec![],
        },
    )]);
    let properties = BTreeMap::from([(
        prop_id,
        PropertySpec {
            id: prop_id,
            name: "quad4_section".to_string(),
            material_id: mat_id,
            section,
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
            name: "SOL101_LC1".to_string(),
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

/// Builds the §7.2 uniaxial tension square case:
/// side `L`, `nx x ny` Quad4 mesh, left edge `u_x = 0`, bottom-left corner `u_y = 0`,
/// uniform right-edge traction `t` in `+x`.
fn build_uniaxial_tension_case(
    name: &str,
    length: f64,
    nx: usize,
    ny: usize,
    e: f64,
    nu: f64,
    traction: f64,
    section: SectionSpec,
) -> CaseIR {
    let mesh = generate_quad4_grid(length, length, nx, ny, PropertyId(1)).unwrap();

    let mut cset = ConstraintSet::new(1, "uniaxial_supports");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("left").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    // Pin bottom-left corner (NodeId(0)) in Ty to remove vertical rigid-body translation.
    let bl = mesh.group_by_name("bottom_left").unwrap().nodes[0];
    cset.add_spc(ConstraintId(cid), bl, DofKind::Ty, 0.0);

    // Uniform traction `t` on right edge (canonical Quad4 face 1: local nodes [1, 2]).
    let mut tractions = Vec::with_capacity(ny);
    for j in 0..ny {
        let elem = ElemId(j * nx + (nx - 1));
        tractions.push(SurfaceTraction {
            elem,
            face_idx: 1,
            traction: [traction, 0.0, 0.0],
        });
    }
    let load_set = LoadSet {
        id: 1,
        name: "right_uniform_tension".to_string(),
        nodal_loads: vec![],
        tractions,
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    make_single_subcase_case(name, mesh, e, nu, section, Some(load_set), cset)
}

/// Gate 1a (§7.2): Unit-thickness plane-stress uniaxial tension analytical solution across
/// all three `MatrixStorage` conventions (`SymmetricLower`, `SymmetricUpper`, `General`).
#[test]
fn m1_gate1_uniaxial_tension_plane_stress_analytical() {
    let length = 2.0;
    let nx = 4;
    let ny = 4;
    let e = 210_000.0;
    let nu = 0.3;
    let traction = 100.0;
    let f0 = traction * length;
    let l0 = length;
    let q0_u = traction * length / e;
    let q0_sigma = traction;

    let case = build_uniaxial_tension_case(
        "m1_uniaxial_plane_stress",
        length,
        nx,
        ny,
        e,
        nu,
        traction,
        SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
    );

    let exact_u: Vec<[f64; 2]> = case
        .mesh
        .coords
        .iter()
        .map(|&[x, y, _]| [traction * x / e, -nu * traction * y / e])
        .collect();
    let exact_sigma = Stress::from_components(traction, 0.0, 0.0, 0.0, 0.0, 0.0);

    for storage in [
        MatrixStorage::SymmetricLower,
        MatrixStorage::SymmetricUpper,
        MatrixStorage::General,
    ] {
        let out = run_sol101_closed_loop(&case, storage, true, 1, false).unwrap();

        // Must contain free interior and right-edge unknowns: (5*5)*2 - (5 + 1) = 44 free DOFs.
        assert_eq!(out.reduced.active_dof_count, 44);

        // Analytical nodal displacements: u_x = t*x/E, u_y = -nu*t*y/E.
        let actual_u = nodal_displacements_2d(&case.mesh, &out.physical.dof_layout, &out.u_full);
        let e_u = dimensionless_error_vec2(&actual_u, &exact_u, q0_u);
        assert!(
            e_u < 1e-12,
            "PlaneStress uniaxial e_u = {e_u} >= 1e-12 (storage={storage:?})"
        );
        for (nid, (act, ex)) in actual_u.iter().zip(exact_u.iter()).enumerate() {
            assert!(
                (act[0] - ex[0]).abs() < 1e-12 * q0_u,
                "Node {nid} u_x mismatch: got {}, expected {}",
                act[0],
                ex[0]
            );
            assert!(
                (act[1] - ex[1]).abs() < 1e-12 * q0_u,
                "Node {nid} u_y mismatch: got {}, expected {}",
                act[1],
                ex[1]
            );
        }

        // Analytical Gauss-point stresses: sigma_xx = t, sigma_yy = 0, sigma_zz = 0, tau_xy = 0.
        let gp_stresses = &out.recovery.blocks[0].stresses;
        assert_eq!(gp_stresses.len(), nx * ny * 4);
        let exact_stresses = vec![exact_sigma; gp_stresses.len()];
        let e_sigma = dimensionless_error_stress(gp_stresses, &exact_stresses, q0_sigma);
        assert!(
            e_sigma < 1e-12,
            "PlaneStress uniaxial e_sigma = {e_sigma} >= 1e-12 (storage={storage:?})"
        );
        for (gp, s) in gp_stresses.iter().enumerate() {
            assert!((s.0[0] - traction).abs() < 1e-12 * q0_sigma, "gp {gp} sigma_xx");
            assert!(s.0[1].abs() < 1e-12 * q0_sigma, "gp {gp} sigma_yy");
            assert_eq!(s.0[2], 0.0, "PlaneStress sigma_zz must be identically 0");
            assert!(s.0[3].abs() < 1e-12 * q0_sigma, "gp {gp} tau_xy");
        }

        // Total left-edge reaction force = -t * L, bottom-left Ty reaction = 0.
        let left_rx_sum: f64 = case
            .mesh
            .group_by_name("left")
            .unwrap()
            .nodes
            .iter()
            .map(|&nid| out.r_fint[out.physical.dof_layout.node_dof(nid, DofKind::Tx).unwrap()])
            .sum();
        assert!(
            (left_rx_sum - (-traction * length)).abs() < 1e-12 * f0,
            "Left-edge total reaction Rx = {left_rx_sum}, expected {}",
            -traction * length
        );
        let bl_ry = out.r_fint[out
            .physical
            .dof_layout
            .node_dof(NodeId(0), DofKind::Ty)
            .unwrap()];
        assert!(
            bl_ry.abs() < 1e-12 * f0,
            "Bottom-left corner Ry reaction should be 0, got {bl_ry}"
        );

        // Reaction consistency (f_int - f_ext == K_orig * u - f_orig) & free residual check.
        assert_reaction_and_free_residual_consistency(&out, f0);

        // Linear backward error < 1e-12.
        assert!(
            out.solve_stats.backward_error < 1e-12 && out.checked_backward_error < 1e-12,
            "Linear backward error {} >= 1e-12",
            out.checked_backward_error
        );

        // Global static force & moment equilibrium < 1e-11 (tested at origin and off-center O).
        let actions = build_equilibrium_actions(
            &case.mesh,
            &out.physical.dof_layout,
            &out.physical.f_ext,
            &out.r_fint,
            &out.support_dof_mask,
        );
        for origin in [[0.0, 0.0, 0.0], [0.3 * length, 0.7 * length, 0.0]] {
            let eq = compute_equilibrium_metrics(origin, &actions, f0, l0).unwrap();
            assert!(
                eq.force_error.max(eq.moment_error) < 1e-11,
                "Equilibrium failed at origin {origin:?}: e_F={}, e_M={}",
                eq.force_error,
                eq.moment_error
            );
        }
    }
}

/// Gate 1b (§4.1 & §7.2): Plane-strain uniaxial tension verifying analytical displacements,
/// reactions, equilibrium, AND true non-zero out-of-plane stress `sigma_zz = nu * sigma_xx`.
#[test]
fn m1_gate1_uniaxial_tension_plane_strain_true_sigma_zz() {
    let length = 2.0;
    let nx = 4;
    let ny = 4;
    let e = 210_000.0;
    let nu = 0.3;
    let traction = 100.0;
    let f0 = traction * length;
    let l0 = length;
    let q0_u = (1.0 - nu * nu) * traction * length / e;
    let q0_sigma = traction;

    let case = build_uniaxial_tension_case(
        "m1_uniaxial_plane_strain",
        length,
        nx,
        ny,
        e,
        nu,
        traction,
        SectionSpec::Solid2DPlaneStrain,
    );

    let out = run_sol101_closed_loop(&case, MatrixStorage::SymmetricLower, true, 1, true).unwrap();
    assert_eq!(out.reduced.active_dof_count, 44);

    // Plane-strain analytical displacement field for sigma_xx = t, sigma_yy = 0, eps_zz = 0:
    //   eps_xx = (1 - nu^2) * t / E,  eps_yy = -nu * (1 + nu) * t / E.
    let exact_u: Vec<[f64; 2]> = case
        .mesh
        .coords
        .iter()
        .map(|&[x, y, _]| {
            [
                (1.0 - nu * nu) * traction * x / e,
                -nu * (1.0 + nu) * traction * y / e,
            ]
        })
        .collect();
    let actual_u = nodal_displacements_2d(&case.mesh, &out.physical.dof_layout, &out.u_full);
    let e_u = dimensionless_error_vec2(&actual_u, &exact_u, q0_u);
    assert!(e_u < 1e-12, "PlaneStrain uniaxial e_u = {e_u} >= 1e-12");

    // True out-of-plane stress: sigma_zz = nu * sigma_xx = nu * t (strictly non-zero).
    let expected_szz = nu * traction;
    let exact_sigma = Stress::from_components(traction, 0.0, expected_szz, 0.0, 0.0, 0.0);
    let gp_stresses = &out.recovery.blocks[0].stresses;
    assert_eq!(gp_stresses.len(), nx * ny * 4);
    let exact_stresses = vec![exact_sigma; gp_stresses.len()];
    let e_sigma = dimensionless_error_stress(gp_stresses, &exact_stresses, q0_sigma);
    assert!(
        e_sigma < 1e-12,
        "PlaneStrain uniaxial e_sigma = {e_sigma} >= 1e-12"
    );

    for (gp, s) in gp_stresses.iter().enumerate() {
        assert!((s.0[0] - traction).abs() < 1e-12 * q0_sigma);
        assert!(s.0[1].abs() < 1e-12 * q0_sigma);
        assert!(
            s.0[2] > 0.25 * traction,
            "PlaneStrain sigma_zz at gp {gp} must be strictly non-zero, got {}",
            s.0[2]
        );
        assert!(
            (s.0[2] - nu * s.0[0]).abs() < 1e-12 * q0_sigma,
            "PlaneStrain sigma_zz ({}) != nu * sigma_xx ({}) at gp {gp}",
            s.0[2],
            nu * s.0[0]
        );
        assert!(s.0[3].abs() < 1e-12 * q0_sigma);
    }

    // Total left-edge reaction = -t * L (unit out-of-plane depth).
    let left_rx_sum: f64 = case
        .mesh
        .group_by_name("left")
        .unwrap()
        .nodes
        .iter()
        .map(|&nid| out.r_fint[out.physical.dof_layout.node_dof(nid, DofKind::Tx).unwrap()])
        .sum();
    assert!((left_rx_sum - (-traction * length)).abs() < 1e-12 * f0);

    assert_reaction_and_free_residual_consistency(&out, f0);
    assert!(out.solve_stats.backward_error < 1e-12 && out.checked_backward_error < 1e-12);

    let actions = build_equilibrium_actions(
        &case.mesh,
        &out.physical.dof_layout,
        &out.physical.f_ext,
        &out.r_fint,
        &out.support_dof_mask,
    );
    let eq = compute_equilibrium_metrics([0.25 * length, -0.4 * length, 0.0], &actions, f0, l0)
        .unwrap();
    assert!(
        eq.force_error.max(eq.moment_error) < 1e-11,
        "PlaneStrain equilibrium failed: e_F={}, e_M={}",
        eq.force_error,
        eq.moment_error
    );
}

/// Independent closed-form Hooke's law stress for an affine field `u*(x, y) = A [x, y]^T + b`.
fn closed_form_affine_stress(e: f64, nu: f64, section: SectionSpec, a: [[f64; 2]; 2]) -> Stress {
    let eps_xx = a[0][0];
    let eps_yy = a[1][1];
    let gamma_xy = a[0][1] + a[1][0];
    let g = e / (2.0 * (1.0 + nu));
    match section {
        SectionSpec::Solid2DPlaneStress { .. } => {
            let c = e / (1.0 - nu * nu);
            Stress::from_components(
                c * (eps_xx + nu * eps_yy),
                c * (nu * eps_xx + eps_yy),
                0.0,
                g * gamma_xy,
                0.0,
                0.0,
            )
        }
        SectionSpec::Solid2DPlaneStrain => {
            let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
            let s_xx = (lam + 2.0 * g) * eps_xx + lam * eps_yy;
            let s_yy = lam * eps_xx + (lam + 2.0 * g) * eps_yy;
            let s_zz = nu * (s_xx + s_yy);
            Stress::from_components(s_xx, s_yy, s_zz, g * gamma_xy, 0.0, 0.0)
        }
        other => panic!("unsupported section in 2D patch test: {other:?}"),
    }
}

/// Gate 2 (§7.2): Distorted 2x2 Quad4 Patch Test with center node shifted by `(0.1*L, -0.05*L)`.
/// Verifies strictly positive Jacobian on all 4 elements and exact affine field reproduction
/// (`e_u < 1e-12`, `e_sigma < 1e-12`, `max(e_F, e_M) < 1e-11`, backward error `< 1e-12`)
/// across normal strain, pure shear, and combined affine states in PlaneStress & PlaneStrain.
#[test]
fn m1_gate2_distorted_2x2_quad4_patch_test_normal_shear_and_combined() {
    let length = 2.0;
    let shift = [0.1 * length, -0.05 * length];
    let e = 210_000.0;
    let nu = 0.3;
    let thickness = 1.0;

    let mesh = generate_distorted_quad4_patch_2x2(length, shift, PropertyId(1)).unwrap();
    assert_eq!(mesh.num_nodes(), 9);
    assert_eq!(mesh.num_elements(), 4);
    assert_eq!(mesh.group_by_name("interior").unwrap().nodes, vec![NodeId(4)]);
    assert_eq!(mesh.group_by_name("boundary").unwrap().nodes.len(), 8);

    // Explicitly verify strictly positive Jacobian determinant on ALL 4 distorted elements (16 GPs).
    let block = &mesh.blocks[0];
    let mut positive_gp_count = 0usize;
    for local_e in 0..block.num_elems() {
        let nodes = block.nodes_of(local_e);
        let elem_coords = [
            [mesh.coords[nodes[0].0][0], mesh.coords[nodes[0].0][1]],
            [mesh.coords[nodes[1].0][0], mesh.coords[nodes[1].0][1]],
            [mesh.coords[nodes[2].0][0], mesh.coords[nodes[2].0][1]],
            [mesh.coords[nodes[3].0][0], mesh.coords[nodes[3].0][1]],
        ];
        let eid = block.elem_ids[local_e];
        let ext_id = mesh.external_ids.external_elem_id(eid);
        let gps = quad4_gauss_points(&elem_coords, Some(eid), ext_id).unwrap();
        for (gp_idx, gp) in gps.iter().enumerate() {
            assert!(
                gp.det_j > 0.0 && gp.det_j.is_finite(),
                "Element {local_e} GP {gp_idx} has non-positive Jacobian {}",
                gp.det_j
            );
            positive_gp_count += 1;
        }
    }
    assert_eq!(positive_gp_count, 16);

    // Explicit positive reference scales q_0 and equilibrium scales F_0, L_0 (§7.2).
    let q0_u = 1e-3 * length;
    let q0_sigma = 1e-3 * e;
    let f0 = q0_sigma * length * thickness;
    let l0 = length;

    let patch_cases: &[(&str, SectionSpec, [[f64; 2]; 2], [f64; 2])] = &[
        (
            "plane_stress_normal_strain",
            SectionSpec::Solid2DPlaneStress { thickness },
            [[2.0e-3, 0.0], [0.0, -0.8e-3]],
            [0.05, -0.03],
        ),
        (
            "plane_stress_pure_shear",
            SectionSpec::Solid2DPlaneStress { thickness },
            [[0.0, 1.5e-3], [1.5e-3, 0.0]],
            [-0.02, 0.04],
        ),
        (
            "plane_stress_combined_affine_with_rotation",
            SectionSpec::Solid2DPlaneStress { thickness },
            [[1.8e-3, -1.1e-3], [0.7e-3, -1.3e-3]],
            [0.03, -0.07],
        ),
        (
            "plane_strain_combined_affine",
            SectionSpec::Solid2DPlaneStrain,
            [[1.5e-3, 0.9e-3], [-0.4e-3, 1.1e-3]],
            [0.01, 0.02],
        ),
    ];

    for (label, section, a_mat, b_vec) in patch_cases {
        let label = *label;
        let a_mat = *a_mat;
        let b_vec = *b_vec;
        let mut cset = ConstraintSet::new(1, format!("patch_boundary_{label}"));
        let mut cid = 1u32;
        for &nid in &mesh.group_by_name("boundary").unwrap().nodes {
            let [x, y, _] = mesh.coords[nid.0];
            let ux = a_mat[0][0] * x + a_mat[0][1] * y + b_vec[0];
            let uy = a_mat[1][0] * x + a_mat[1][1] * y + b_vec[1];
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, ux);
            cid += 1;
            cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, uy);
            cid += 1;
        }

        let case = make_single_subcase_case(label, mesh.clone(), e, nu, section.clone(), None, cset);
        let out =
            run_sol101_closed_loop(&case, MatrixStorage::SymmetricLower, true, 1, false).unwrap();

        // Only the 2 DOFs of interior center node 4 remain free.
        assert_eq!(
            out.reduced.active_dof_count, 2,
            "Patch case {label} must have exactly 2 free interior DOFs"
        );

        // Exact affine nodal displacement field u* = A x + b.
        let exact_u: Vec<[f64; 2]> = mesh
            .coords
            .iter()
            .map(|&[x, y, _]| {
                [
                    a_mat[0][0] * x + a_mat[0][1] * y + b_vec[0],
                    a_mat[1][0] * x + a_mat[1][1] * y + b_vec[1],
                ]
            })
            .collect();
        let actual_u = nodal_displacements_2d(&mesh, &out.physical.dof_layout, &out.u_full);
        let e_u = dimensionless_error_vec2(&actual_u, &exact_u, q0_u);
        assert!(e_u < 1e-12, "Patch case {label}: e_u = {e_u} >= 1e-12");

        // Exact constant Gauss-point stress field from independent closed-form Hooke's law.
        let exact_s = closed_form_affine_stress(e, nu, section.clone(), a_mat);
        let gp_stresses = &out.recovery.blocks[0].stresses;
        assert_eq!(gp_stresses.len(), 16);
        let exact_stresses = vec![exact_s; gp_stresses.len()];
        let e_sigma = dimensionless_error_stress(gp_stresses, &exact_stresses, q0_sigma);
        assert!(
            e_sigma < 1e-12,
            "Patch case {label}: e_sigma = {e_sigma} >= 1e-12"
        );

        // Linear backward error < 1e-12.
        assert!(
            out.solve_stats.backward_error < 1e-12 && out.checked_backward_error < 1e-12,
            "Patch case {label}: backward error {} >= 1e-12",
            out.checked_backward_error
        );

        // Reaction recovery consistency (f_int - f_ext == K_orig * u - f_orig) & zero interior residual.
        assert_reaction_and_free_residual_consistency(&out, f0);

        // Global force and moment equilibrium max(e_F, e_M) < 1e-11 at origin and off-center O.
        let actions = build_equilibrium_actions(
            &mesh,
            &out.physical.dof_layout,
            &out.physical.f_ext,
            &out.r_fint,
            &out.support_dof_mask,
        );
        for origin in [[0.0, 0.0, 0.0], [0.25 * length, -0.3 * length, 0.0]] {
            let eq = compute_equilibrium_metrics(origin, &actions, f0, l0).unwrap();
            assert!(
                eq.force_error.max(eq.moment_error) < 1e-11,
                "Patch case {label} equilibrium failed at {origin:?}: e_F={}, e_M={}",
                eq.force_error,
                eq.moment_error
            );
        }
    }
}

/// Gate 3 (§4.3 & §7.2): Zero-load equilibrium scaling (`F_0, L_0 > 0`), non-finite guards
/// across the SOL 101 pipeline, and `PhysicalSystem` reaction recovery consistency
/// (`r = f_int(u) - f_ext` vs `K_orig * u - f_orig`) under combined non-trivial loading.
#[test]
fn m1_gate3_zero_load_equilibrium_non_finite_guards_and_reaction_consistency() {
    let length = 2.0;
    let e = 210_000.0;
    let nu = 0.3;
    let f0 = 100.0;
    let l0 = length;

    // --- Part A: Zero-load closed loop ---
    let mesh_zero = generate_quad4_grid(length, length, 2, 2, PropertyId(1)).unwrap();
    let mut cset_zero = ConstraintSet::new(1, "zero_load_supports");
    let mut cid = 1u32;
    for &nid in &mesh_zero.group_by_name("left").unwrap().nodes {
        cset_zero.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    cset_zero.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

    let case_zero = make_single_subcase_case(
        "m1_zero_load",
        mesh_zero.clone(),
        e,
        nu,
        SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
        None,
        cset_zero,
    );
    let out_zero =
        run_sol101_closed_loop(&case_zero, MatrixStorage::SymmetricLower, true, 1, false).unwrap();

    // Zero load + zero prescribed displacement => exact zero solution, zero residual, 0.0 backward error.
    assert!(out_zero.u_full.iter().all(|&v| v == 0.0));
    assert!(out_zero.r_fint.iter().all(|&v| v == 0.0));
    assert!(out_zero.r_korig.iter().all(|&v| v == 0.0));
    assert_eq!(out_zero.solve_stats.backward_error, 0.0);
    assert_eq!(out_zero.checked_backward_error, 0.0);

    // §7.2 zero-reference scaling: q_0 > 0 keeps e_u and e_sigma finite (0.0) when q* == 0.
    let zero_u = nodal_displacements_2d(&mesh_zero, &out_zero.physical.dof_layout, &out_zero.u_full);
    assert_eq!(
        dimensionless_error_vec2(&zero_u, &vec![[0.0, 0.0]; mesh_zero.num_nodes()], 1e-3 * length),
        0.0
    );
    let zero_gp_stresses = &out_zero.recovery.blocks[0].stresses;
    assert_eq!(
        dimensionless_error_stress(zero_gp_stresses, &vec![Stress::ZERO; zero_gp_stresses.len()], 1.0),
        0.0
    );

    // §7.2 zero-load equilibrium uses explicit F_0 > 0, L_0 > 0 -> exact 0.0 (never NaN).
    let actions_zero = build_equilibrium_actions(
        &mesh_zero,
        &out_zero.physical.dof_layout,
        &out_zero.physical.f_ext,
        &out_zero.r_fint,
        &out_zero.support_dof_mask,
    );
    let eq_zero = compute_equilibrium_metrics([0.5, -0.5, 0.0], &actions_zero, f0, l0).unwrap();
    assert!(eq_zero.force_error.is_finite() && eq_zero.moment_error.is_finite());
    assert_eq!(eq_zero.force_error, 0.0);
    assert_eq!(eq_zero.moment_error, 0.0);

    // --- Part B: Non-finite and invalid-scale guards ---
    assert_eq!(
        compute_equilibrium_metrics([0.0; 3], &actions_zero, 0.0, l0)
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::InvalidMaterialParams.as_str()
    );
    assert_eq!(
        compute_equilibrium_metrics([0.0; 3], &actions_zero, f0, -1.0)
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::InvalidMaterialParams.as_str()
    );
    assert_eq!(
        compute_equilibrium_metrics([0.0; 3], &actions_zero, f64::NAN, l0)
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
    assert_eq!(
        compute_equilibrium_metrics(
            [0.0; 3],
            &[([0.0; 3], [f64::INFINITY, 0.0, 0.0], [0.0; 3])],
            f0,
            l0
        )
        .unwrap_err()
        .code
        .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
    assert_eq!(
        SpcEliminationPass::try_new(vec![(0, f64::NAN)])
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
    assert_eq!(
        linear_backward_error(
            &out_zero.reduced.matrix,
            &vec![f64::NAN; out_zero.reduced.active_dof_count],
            &out_zero.reduced.rhs,
        )
        .unwrap_err()
        .code
        .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );

    // Non-finite RHS rejected by FaerNumericFactor, and non-finite u rejected by FemAssembler.
    let solver = FaerLltSolver::default();
    let sym = solver
        .analyze_typed(
            &out_zero.reduced.matrix.pattern(),
            out_zero.reduced.versions.pattern,
        )
        .unwrap();
    let fac = solver
        .factorize_typed(&sym, &out_zero.reduced.matrix, out_zero.reduced.versions.numeric)
        .unwrap();
    let mut bad_rhs = vec![0.0; out_zero.reduced.active_dof_count];
    bad_rhs[0] = f64::INFINITY;
    let mut dummy_out = vec![0.0; out_zero.reduced.active_dof_count];
    assert_eq!(
        fac.solve_with_stats(&bad_rhs, &mut dummy_out)
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );

    let asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(
        MaterialId(1),
        Arc::new(Elastic::try_new(e, nu).unwrap()) as Arc<dyn ConstitutiveModel>,
    );
    let mut bad_u = vec![0.0; out_zero.physical.dof_layout.num_dofs()];
    bad_u[0] = f64::NAN;
    assert_eq!(
        asm.compute_internal_forces(&case_zero, &out_zero.physical, &bad_u)
            .unwrap_err()
            .code
            .as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );

    // --- Part C: Non-trivial combined loading reaction recovery consistency ---
    // Distorted 2x2 Quad4 mesh with simultaneous non-zero prescribed boundary displacements,
    // surface traction, body force, and concentrated nodal load.
    let mesh_comb =
        generate_distorted_quad4_patch_2x2(length, [0.1 * length, -0.05 * length], PropertyId(1))
            .unwrap();
    let mut cset_comb = ConstraintSet::new(1, "combined_supports");
    let mut cid = 1u32;
    for &nid in &mesh_comb.group_by_name("left").unwrap().nodes {
        let [_, y, _] = mesh_comb.coords[nid.0];
        // Non-zero prescribed displacements on left edge.
        cset_comb.add_spc(ConstraintId(cid), nid, DofKind::Tx, 1.5e-3 * y + 2.0e-3);
        cid += 1;
    }
    cset_comb.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, -1.0e-3);

    let load_comb = LoadSet {
        id: 1,
        name: "combined_loads".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(4),
                dof: DofKind::Tx,
                value: 25.0,
            },
            NodalLoad {
                node: NodeId(4),
                dof: DofKind::Ty,
                value: -40.0,
            },
        ],
        tractions: vec![
            SurfaceTraction {
                elem: ElemId(1),
                face_idx: 1,
                traction: [80.0, -15.0, 0.0],
            },
            SurfaceTraction {
                elem: ElemId(3),
                face_idx: 1,
                traction: [60.0, 10.0, 0.0],
            },
        ],
        varying_tractions: vec![],
        body_forces: vec![BodyForce {
            property_id: Some(PropertyId(1)),
            force_per_vol: [5.0, -12.0, 0.0],
        }],
        line_loads: vec![],
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case_comb = make_single_subcase_case(
        "m1_combined_reaction_consistency",
        mesh_comb.clone(),
        e,
        nu,
        SectionSpec::Solid2DPlaneStress { thickness: 1.5 },
        Some(load_comb),
        cset_comb,
    );
    let out_comb =
        run_sol101_closed_loop(&case_comb, MatrixStorage::SymmetricLower, true, 1, false).unwrap();

    // Ensure reactions and external loads are strictly non-trivial.
    let r_inf = out_comb
        .r_korig
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let f_ext_inf = out_comb
        .physical
        .f_ext
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(r_inf > 1.0 && f_ext_inf > 1.0);

    // Exact match between r = f_int(u) - f_ext and r = K_orig * u - f_orig (< 1e-12).
    assert_reaction_and_free_residual_consistency(&out_comb, f0);
    assert!(out_comb.solve_stats.backward_error < 1e-12 && out_comb.checked_backward_error < 1e-12);

    // Global static equilibrium < 1e-11 on combined distorted case.
    let actions_comb = build_equilibrium_actions(
        &mesh_comb,
        &out_comb.physical.dof_layout,
        &out_comb.physical.f_ext,
        &out_comb.r_fint,
        &out_comb.support_dof_mask,
    );
    let eq_comb =
        compute_equilibrium_metrics([0.4, 0.8, 0.0], &actions_comb, f0, l0).unwrap();
    assert!(
        eq_comb.force_error.max(eq_comb.moment_error) < 1e-11,
        "Combined loading equilibrium failed: e_F={}, e_M={}",
        eq_comb.force_error,
        eq_comb.moment_error
    );
}

/// Gate 4 (§3.1 & §3.6): All M1 plugins register cleanly in `PluginRegistry`, capability
/// validation accepts valid SPD SOL 101 systems and rejects saddle-point/indefinite systems,
/// and `deterministic = true` matches parallel assembly/solve within tight tolerance (while
/// repeating `deterministic = true` is bit-for-bit identical).
#[test]
fn m1_gate4_plugin_registration_capability_validation_and_deterministic_vs_parallel() {
    // 1. Register all M1 plugins and verify descriptors.
    let mut registry = register_all_m1_plugins();
    for (id, expected_slot) in [
        (ELASTIC_PLUGIN_ID, "material"),
        (FEM_METHOD_PLUGIN_ID, "numerical_method"),
        (FEM_ASSEMBLE_LINEAR_PLUGIN_ID, "assembler"),
        (CONSTRAINT_ELIMINATION_ID, "constraint_pass"),
        (SOLVER_FAER_LLT_ID, "linear_solver"),
    ] {
        let desc = registry
            .get(id)
            .unwrap_or_else(|| panic!("M1 plugin '{id}' missing from PluginRegistry"));
        assert_eq!(desc.slot, expected_slot);
        assert_eq!(desc.protocol_version, KERNEL_PROTOCOL_VERSION);
        assert!(desc.deterministic, "M1 plugin '{id}' must declare deterministic = true");
    }

    // Duplicate registration must fail with DUPLICATE_PLUGIN.
    let dup_err = plugin_materials::register_plugins(&mut registry).unwrap_err();
    assert_eq!(dup_err.code.as_str(), ErrorCode::DUPLICATE_PLUGIN);

    // Negative capability validation: indefinite saddle-point system rejected by solver.faer_llt.
    let saddle = SystemProperties {
        symmetry: Symmetry::Symmetric,
        expected_definiteness: ExpectedDefiniteness::Indefinite,
        needs_pivoting: NeedsPivoting::Partial,
        precond_requirement: PrecondRequirement::None,
        storage: MatrixStorage::General,
        dim: Some((32, 32)),
        is_saddle_point: true,
        ..Default::default()
    };
    let cap_err = registry
        .validate_solver_compatibility(&saddle, SOLVER_FAER_LLT_ID, None)
        .unwrap_err();
    assert_eq!(cap_err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

    // 2. Deterministic vs Parallel full SOL 101 closed-loop comparison on an 8x8 Quad4 mesh.
    let length = 4.0;
    let nx = 8;
    let ny = 8;
    let e = 210_000.0;
    let nu = 0.3;
    let traction = 120.0;
    let thickness = 1.25;
    let f0 = traction * length * thickness;
    let l0 = length;
    let q0_u = traction * length / e;
    let q0_sigma = traction;

    let mesh = generate_quad4_grid(length, length, nx, ny, PropertyId(1)).unwrap();
    let mut cset = ConstraintSet::new(1, "left_fixed_with_inhomogeneous_disp");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("left").unwrap().nodes {
        let [_, y, _] = mesh.coords[nid.0];
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 1e-4 * y);
        cid += 1;
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

    let mut tractions = Vec::with_capacity(ny);
    for j in 0..ny {
        tractions.push(SurfaceTraction {
            elem: ElemId(j * nx + (nx - 1)),
            face_idx: 1,
            traction: [traction, -0.15 * traction, 0.0],
        });
    }
    let load_set = LoadSet {
        id: 1,
        name: "det_vs_par_loads".to_string(),
        nodal_loads: vec![NodalLoad {
            node: NodeId(mesh.num_nodes() - 1),
            dof: DofKind::Ty,
            value: -35.0,
        }],
        tractions,
        varying_tractions: vec![],
        body_forces: vec![BodyForce {
            property_id: Some(PropertyId(1)),
            force_per_vol: [2.5, -4.0, 0.0],
        }],
        line_loads: vec![],
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case = make_single_subcase_case(
        "m1_det_vs_par_8x8",
        mesh.clone(),
        e,
        nu,
        SectionSpec::Solid2DPlaneStress { thickness },
        Some(load_set),
        cset,
    );

    let det_a =
        run_sol101_closed_loop(&case, MatrixStorage::SymmetricLower, true, 1, false).unwrap();
    let det_b =
        run_sol101_closed_loop(&case, MatrixStorage::SymmetricLower, true, 1, false).unwrap();
    let par =
        run_sol101_closed_loop(&case, MatrixStorage::SymmetricLower, false, 4, false).unwrap();

    // Positive capability validation on actual reduced system properties.
    let decision = registry
        .validate_solver_compatibility(&det_a.reduced.properties, SOLVER_FAER_LLT_ID, None)
        .unwrap();
    assert_eq!(decision.solver_id, SOLVER_FAER_LLT_ID);
    assert!(!decision.uses_identity_precond);

    // Repeating deterministic = true must be bit-for-bit identical (§3.6).
    assert_eq!(det_a.physical.stiffness, det_b.physical.stiffness);
    assert_eq!(det_a.physical.f_ext, det_b.physical.f_ext);
    assert_eq!(det_a.u_full, det_b.u_full);
    assert_eq!(det_a.recovery.blocks[0].stresses, det_b.recovery.blocks[0].stresses);
    assert_eq!(det_a.r_fint, det_b.r_fint);

    // Deterministic vs Parallel must share identical sparsity pattern and match within tight tolerance.
    assert_eq!(
        det_a.physical.stiffness.col_ptrs(),
        par.physical.stiffness.col_ptrs()
    );
    assert_eq!(
        det_a.physical.stiffness.row_indices(),
        par.physical.stiffness.row_indices()
    );
    let k_norm = det_a.physical.stiffness.norm_inf();
    assert!(k_norm > 0.0);
    let max_k_diff = det_a
        .physical
        .stiffness
        .values()
        .iter()
        .zip(par.physical.stiffness.values().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_k_diff / k_norm < 1e-12,
        "Det vs parallel stiffness diff {} (norm {})",
        max_k_diff,
        k_norm
    );

    let u_det = nodal_displacements_2d(&mesh, &det_a.physical.dof_layout, &det_a.u_full);
    let u_par = nodal_displacements_2d(&mesh, &par.physical.dof_layout, &par.u_full);
    let e_u = dimensionless_error_vec2(&u_par, &u_det, q0_u);
    assert!(e_u < 1e-12, "Det vs parallel displacement diff e_u = {e_u}");

    let e_sigma = dimensionless_error_stress(
        &par.recovery.blocks[0].stresses,
        &det_a.recovery.blocks[0].stresses,
        q0_sigma,
    );
    assert!(
        e_sigma < 1e-12,
        "Det vs parallel stress diff e_sigma = {e_sigma}"
    );

    let r_scale = f0.max(
        det_a
            .r_fint
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max),
    );
    let max_r_diff = det_a
        .r_fint
        .iter()
        .zip(par.r_fint.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_r_diff / r_scale < 1e-12,
        "Det vs parallel reaction diff {} (scale {})",
        max_r_diff,
        r_scale
    );

    // Both deterministic and parallel runs satisfy equilibrium and linear backward error gates.
    for (tag, run) in [("deterministic", &det_a), ("parallel", &par)] {
        assert_reaction_and_free_residual_consistency(run, f0);
        assert!(
            run.solve_stats.backward_error < 1e-12 && run.checked_backward_error < 1e-12,
            "{tag} run backward error {} >= 1e-12",
            run.checked_backward_error
        );
        let actions = build_equilibrium_actions(
            &mesh,
            &run.physical.dof_layout,
            &run.physical.f_ext,
            &run.r_fint,
            &run.support_dof_mask,
        );
        let eq = compute_equilibrium_metrics([1.0, 2.0, 0.0], &actions, f0, l0).unwrap();
        assert!(
            eq.force_error.max(eq.moment_error) < 1e-11,
            "{tag} run equilibrium failed: e_F={}, e_M={}",
            eq.force_error,
            eq.moment_error
        );
    }
}
