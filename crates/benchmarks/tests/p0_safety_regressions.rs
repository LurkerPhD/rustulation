//! P0 solver & session safety regression suite:
//! - P0-1: Block `Lagrange + AutoSPC` silent corruption across all 3 defense layers
//!   (`AutoSpcPass::forward`, `validate_subcase_solve_config`, and post-solve `verify_subcase_physics`
//!   enforcing raw `||C u_loc - g||_inf`, finiteness, and constraint-inclusive equilibrium).
//! - P0-2: Transactional solve attempts (`solve_sol101_with_configs`) that never dirty
//!   `node.solve_configs` or `node.last_result` on failure, with monotonic `attempt_id` and
//!   `effective_config` provenance.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use control::{
    build_builtin_case, validate_subcase_solve_config, verify_subcase_physics, BuiltinModelSpec,
    ConstraintMethod, ControlSession, LinearSolverChoice, SubcaseSolveConfig,
};
use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::ExpectedDefiniteness;
use kernel::telemetry::ErrorCode;
use kits::continuum::ConstitutiveModel;
use kits::variational::builtin::generate_quad4_grid;
use kits::variational::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintRowKind, ConstraintSet, ConstraintTerm,
    DofKind, EquilibriumMetrics, IndependentLoadCase, LinearConstraintRow, LoadSet, MaterialId,
    MaterialSpec, NodalLoad, NodeId, PropertyId, PropertySpec, SectionSpec, SystemPass,
};
use plugin_fem::{FemAssembler, FemAssemblyConfig};
use plugin_materials::{Elastic, ELASTIC_PLUGIN_ID};
use plugin_solvers::{AutoSpcPass, LagrangeConstraintPass};

fn cantilever_bdf_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join("solid_cantilever_cord2r_rbe2")
        .join("model.bdf")
}

#[test]
fn p0_1_lagrange_plus_auto_spc_rejected_at_pass_validator_and_session_layers() {
    // -------------------------------------------------------------------------
    // Layer 1: Pass-level invariant (`AutoSpcPass::forward`) rejects saddle-point
    //          and indefinite systems with `CAPABILITY_MISMATCH`.
    // -------------------------------------------------------------------------
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 2,
        ny: 2,
        e: 1000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .expect("build uniaxial case");

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, spec) in &case.materials {
        let model = Arc::new(Elastic::from_spec(spec).unwrap()) as Arc<dyn ConstitutiveModel>;
        assembler.register_material(mid, model);
    }
    let physical = assembler
        .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
        .expect("assemble physical system");

    let lag_pass = LagrangeConstraintPass::try_new(
        physical.constraints_support.clone(),
        physical.constraints_mpc.clone(),
    )
    .expect("build LagrangeConstraintPass");
    let (lag_reduced, _tok) = lag_pass
        .forward(physical.into_initial_reduced())
        .expect("Lagrange forward succeeds");
    assert!(lag_reduced.properties.is_saddle_point);
    assert_eq!(
        lag_reduced.properties.expected_definiteness,
        ExpectedDefiniteness::Indefinite
    );

    let auto_spc = AutoSpcPass::try_new(1e-12).expect("AutoSpcPass");
    let pass_err = auto_spc
        .forward(lag_reduced.clone())
        .err()
        .expect("AutoSpcPass MUST reject Lagrange saddle-point system");
    assert_eq!(pass_err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(
        pass_err.message.contains("Lagrange") || pass_err.message.contains("saddle-point"),
        "unexpected message: {}",
        pass_err.message
    );

    // Also verify a non-saddle-point Indefinite system is refused by AutoSpcPass.
    let mut indef_only = lag_reduced;
    indef_only.properties.is_saddle_point = false;
    indef_only.properties.expected_definiteness = ExpectedDefiniteness::Indefinite;
    let indef_err = auto_spc
        .forward(indef_only)
        .err()
        .expect("AutoSpcPass MUST reject Indefinite systems");
    assert_eq!(indef_err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

    // -------------------------------------------------------------------------
    // Layer 2: Shared preflight/execution config validator (`validate_subcase_solve_config`).
    // -------------------------------------------------------------------------
    let bad_cfg = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLu,
        enable_auto_spc: true,
        ..SubcaseSolveConfig::default()
    };
    let val_err = validate_subcase_solve_config(&bad_cfg)
        .expect_err("Lagrange + AutoSPC must fail config validation");
    assert_eq!(val_err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(val_err.message.contains("enable_auto_spc = false"));
    assert!(val_err.message.contains("Elimination"));

    let ok_lag = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLu,
        enable_auto_spc: false,
        ..SubcaseSolveConfig::default()
    };
    validate_subcase_solve_config(&ok_lag).expect("Lagrange without AutoSPC is valid");

    let ok_elim = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Elimination,
        solver: LinearSolverChoice::FaerLlt,
        enable_auto_spc: true,
        ..SubcaseSolveConfig::default()
    };
    validate_subcase_solve_config(&ok_elim).expect("Elimination with AutoSPC is valid");

    // -------------------------------------------------------------------------
    // End-to-end Session: `Lagrange + FaerLu + AutoSPC` on real cantilever BDF
    // MUST be rejected cleanly (never returning corrupt `1.13e13` displacements!).
    // -------------------------------------------------------------------------
    let (bdf_case, _rep) = import_deck_path(
        &cantilever_bdf_path(),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .expect("import cantilever BDF");
    let mut session = ControlSession::new(bdf_case).expect("create session");
    let bad_overrides = BTreeMap::from([(10u32, bad_cfg)]);
    let err = session
        .solve_sol101_with_configs(Some(&[10]), Some(&bad_overrides), None)
        .expect_err("Lagrange + FaerLu + AutoSPC must fail cleanly");
    assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(session.last_result().is_none());

    // Valid Lagrange + FaerLu without AutoSPC succeeds with tiny constraint residual.
    let ok_overrides = BTreeMap::from([(10u32, ok_lag)]);
    let res = session
        .solve_sol101_with_configs(Some(&[10]), Some(&ok_overrides), None)
        .expect("Lagrange + FaerLu without AutoSPC must succeed");
    let sc10 = res.subcases.get(&10).expect("subcase 10");
    assert!(sc10.max_displacement.is_finite() && sc10.max_displacement < 1e3);
    assert!(
        sc10.max_constraint_residual < 1e-11,
        "expected exact constraint satisfaction, got {:.3e}",
        sc10.max_constraint_residual
    );
    assert!(sc10.equilibrium.force_error < 1e-10);
}

#[test]
fn p0_1_self_equilibrating_load_broken_constraint_caught_by_raw_cu_minus_g_gate() {
    // Build a 1x1 Quad4 plate under a strictly self-equilibrating load (+10 on right, -10 on left)
    // with minimal rigid-body supports (Node 0 Tx=Ty=0, Node 1 Ty=0).
    let mesh = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).expect("quad4 grid");
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "steel".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), 1000.0), ("nu".to_string(), 0.3)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "plate".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
        aliases: vec![],
    };
    let mut cset = ConstraintSet::new(1, "rbm_support");
    cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
    cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
    cset.add_spc(ConstraintId(3), NodeId(1), DofKind::Ty, 0.0);

    // Self-equilibrating horizontal forces: sum(Fx) = 0, sum(Fy) = 0, sum(Mz) = 0!
    // Bottom-left (0) & top-left (2) get -5 each; bottom-right (1) & top-right (3) get +5 each.
    let lset = LoadSet {
        id: 1,
        name: "self_equilibrating".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(0),
                dof: DofKind::Tx,
                value: -5.0,
            },
            NodalLoad {
                node: NodeId(2),
                dof: DofKind::Tx,
                value: -5.0,
            },
            NodalLoad {
                node: NodeId(1),
                dof: DofKind::Tx,
                value: 5.0,
            },
            NodalLoad {
                node: NodeId(3),
                dof: DofKind::Tx,
                value: 5.0,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case = CaseIR {
        name: "self_equilibrating_quad4".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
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

    let mut session = ControlSession::new(case.clone()).expect("session");
    let valid_res = session.solve_sol101(Some(&[1]), None).expect("valid solve");
    let sc1 = valid_res.subcases.get(&1).expect("subcase 1");
    assert!(sc1.equilibrium.force_error < 1e-12);
    assert!(sc1.equilibrium.moment_error < 1e-12);
    assert!(sc1.max_constraint_residual < 1e-14);

    // Assemble C_s, g_s so we can test `verify_subcase_physics` with a corrupted rigid-body shift!
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    });
    assembler.register_material(
        MaterialId(1),
        Arc::new(Elastic::from_spec(&case.materials[&MaterialId(1)]).unwrap())
            as Arc<dyn ConstitutiveModel>,
    );
    let physical = assembler
        .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
        .expect("assemble physical");

    // Shift every node's Tx by +1.0 (a pure rigid-body translation!).
    // Because the load is self-equilibrating, reactions remain 0 and eq_F == 0.0, eq_M == 0.0!
    // Yet the SPC constraint at Node 0 Tx = 0 is violated by 1.0!
    let mut u_corrupted = sc1.u_full.to_vec();
    for nid in 0..case.mesh.num_nodes() {
        let tx = physical.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap();
        u_corrupted[tx] += 1.0;
    }
    let zero_eq = EquilibriumMetrics {
        force_sum: [0.0; 3],
        moment_sum: [0.0; 3],
        force_error: 0.0,
        moment_error: 0.0,
    };

    for method in [ConstraintMethod::Elimination, ConstraintMethod::Lagrange] {
        let cfg = SubcaseSolveConfig {
            constraint_method: method,
            solver: LinearSolverChoice::FaerLu,
            ..SubcaseSolveConfig::default()
        };
        let err = verify_subcase_physics(
            1,
            &cfg,
            &u_corrupted,
            &u_corrupted,
            &sc1.reactions,
            physical.constraints_support.as_ref(),
            physical.constraints_mpc.as_ref(),
            &zero_eq,
        )
        .expect_err("broken constraint MUST be caught even when eq_F == 0");
        assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
        assert!(err.message.contains("||Cu - g||_inf"));
    }

    // Verify Penalty method is NOT falsely rejected by the exact 1e-6 tolerance (O(1/alpha) residual).
    let mut u_penalty_like = sc1.u_full.to_vec();
    let n0_tx = physical.dof_layout.node_dof(NodeId(0), DofKind::Tx).unwrap();
    u_penalty_like[n0_tx] = 1e-4; // O(1/alpha) for alpha = 1e4
    let pen_cfg = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Penalty {
            alpha: 1e4,
            cond_warn_threshold: 1e10,
        },
        solver: LinearSolverChoice::FaerLlt,
        ..SubcaseSolveConfig::default()
    };
    let pen_res = verify_subcase_physics(
        1,
        &pen_cfg,
        &u_penalty_like,
        &u_penalty_like,
        &sc1.reactions,
        physical.constraints_support.as_ref(),
        physical.constraints_mpc.as_ref(),
        &zero_eq,
    )
    .expect("Penalty method must preserve O(1/alpha) constraint residual without false failure");
    assert!((pen_res - 1e-4).abs() < 1e-12);

    // Verify non-finite displacement/reaction is ALWAYS rejected.
    let mut u_nan = sc1.u_full.to_vec();
    u_nan[0] = f64::NAN;
    let nan_err = verify_subcase_physics(
        1,
        &pen_cfg,
        &u_nan,
        &u_nan,
        &sc1.reactions,
        physical.constraints_support.as_ref(),
        physical.constraints_mpc.as_ref(),
        &zero_eq,
    )
    .expect_err("NaN displacement must be rejected");
    assert_eq!(nan_err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);

    // Verify broken equilibrium (like eq_F = 0.554 from corrupted solve) is rejected.
    let bad_eq = EquilibriumMetrics {
        force_sum: [5.54, 0.0, 0.0],
        moment_sum: [0.0; 3],
        force_error: 0.554,
        moment_error: 0.0,
    };
    let eq_err = verify_subcase_physics(
        1,
        &SubcaseSolveConfig::default(),
        &sc1.u_full,
        &sc1.u_full,
        &sc1.reactions,
        physical.constraints_support.as_ref(),
        physical.constraints_mpc.as_ref(),
        &bad_eq,
    )
    .expect_err("broken equilibrium must be rejected");
    assert_eq!(eq_err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);

    // Verify unused import is not triggered if CscMatrix is referenced via a tiny direct check.
    let _empty_c: Option<(CscMatrix, Vec<f64>)> = None;
}

#[test]
fn p0_1_non_rigid_mpc_passes_verification_with_exact_cross_validation() {
    // Build a 2x1 Quad4 cantilever with a non-rigid general MPC tying two nodes at different y:
    //   u_x(top-right) - 2 * u_x(bottom-right) = 0
    // This non-rigid MPC injects both external net force AND external net moment into support-only
    // equilibrium (just like S30 Solid MPC 2 terms coupled.bdf), yet total equilibrium including
    // MPC forces q_m = -C_m^T lambda_m is exact to machine precision!
    let mesh = generate_quad4_grid(2.0, 1.0, 2, 1, PropertyId(1)).expect("quad4 grid");
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "steel".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), 1000.0), ("nu".to_string(), 0.3)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "plate".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
        aliases: vec![],
    };

    // Nodes in 2x1 grid: row y=0 -> 0 (x=0), 1 (x=1), 2 (x=2); row y=1 -> 3 (x=0), 4 (x=1), 5 (x=2).
    let mut cset = ConstraintSet::new(1, "fixed_left_plus_nonrigid_mpc");
    cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
    cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
    cset.add_spc(ConstraintId(3), NodeId(3), DofKind::Tx, 0.0);
    cset.add_spc(ConstraintId(4), NodeId(3), DofKind::Ty, 0.0);
    // Non-rigid MPC: u_x(Node 5, y=1) - 2.0 * u_x(Node 2, y=0) = 0
    cset.rows.push(LinearConstraintRow {
        id: ConstraintId(5),
        kind: ConstraintRowKind::InternalMpc,
        terms: vec![
            ConstraintTerm {
                node: NodeId(5),
                dof: DofKind::Tx,
                coeff: 1.0,
            },
            ConstraintTerm {
                node: NodeId(2),
                dof: DofKind::Tx,
                coeff: -2.0,
            },
        ],
        rhs: 0.0,
        label: None,
    });

    let lset = LoadSet {
        id: 1,
        name: "tip_load".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(2),
                dof: DofKind::Tx,
                value: 10.0,
            },
            NodalLoad {
                node: NodeId(5),
                dof: DofKind::Ty,
                value: -5.0,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = CaseIR {
        name: "non_rigid_mpc_quad4".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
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

    let mut s_elim = ControlSession::new(case.clone()).expect("session elim");
    let res_elim = s_elim
        .solve_sol101(Some(&[1]), None)
        .expect("non-rigid MPC Elimination solve MUST succeed");
    let sc_elim = res_elim.subcases.get(&1).expect("sc1 elim");
    assert!(
        sc_elim.equilibrium.moment_error > 1e-3,
        "test setup check: non-rigid MPC should inject noticeable support moment error (got {:.3e})",
        sc_elim.equilibrium.moment_error
    );
    assert!(sc_elim.max_constraint_residual < 1e-12);

    let mut s_lag = ControlSession::new(case).expect("session lag");
    let lag_overrides = BTreeMap::from([(
        1u32,
        SubcaseSolveConfig {
            constraint_method: ConstraintMethod::Lagrange,
            solver: LinearSolverChoice::FaerLu,
            ..SubcaseSolveConfig::default()
        },
    )]);
    let res_lag = s_lag
        .solve_sol101_with_configs(Some(&[1]), Some(&lag_overrides), None)
        .expect("non-rigid MPC Lagrange solve MUST succeed");
    let sc_lag = res_lag.subcases.get(&1).expect("sc1 lag");
    assert!(sc_lag.max_constraint_residual < 1e-12);

    // Elimination and Lagrange must agree on full displacement vector to < 1e-11!
    for (a, b) in sc_elim.u_full.iter().zip(sc_lag.u_full.iter()) {
        assert!((a - b).abs() < 1e-11, "u mismatch: {a} vs {b}");
    }
}

#[test]
fn p0_2_transactional_solve_attempts_never_dirty_solve_configs_and_tag_provenance() {
    let (case, _rep) = import_deck_path(
        &cantilever_bdf_path(),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .expect("import cantilever BDF");
    let mut session = ControlSession::new(case).expect("create session");

    let cfg_lag_lu = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLu,
        enable_auto_spc: false,
        ..SubcaseSolveConfig::default()
    };
    let cfg_lag_llt = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLlt,
        enable_auto_spc: false,
        ..SubcaseSolveConfig::default()
    };
    let cfg_lag_autospc = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLu,
        enable_auto_spc: true,
        ..SubcaseSolveConfig::default()
    };

    // 1. Accepted attempt #1: Lagrange + FaerLu -> succeeds and commits accepted config.
    let overrides_1 = BTreeMap::from([(10u32, cfg_lag_lu.clone())]);
    let res1 = session
        .solve_sol101_with_configs(Some(&[10]), Some(&overrides_1), None)
        .expect("attempt 1 must succeed");
    assert_eq!(res1.attempt_id, 1);
    assert_eq!(res1.effective_configs.get(&10), Some(&cfg_lag_lu));
    let sc1 = res1.subcases.get(&10).expect("sc10");
    assert_eq!(sc1.attempt_id, 1);
    assert_eq!(sc1.effective_config, cfg_lag_lu);
    assert_eq!(
        session.tree().current().solve_configs.get(&10),
        Some(&cfg_lag_lu)
    );
    assert!(session.last_failed_attempt().is_none());

    // 2. Rejected attempt #2: Lagrange + FaerLlt -> CAPABILITY_MISMATCH, MUST NOT poison node.solve_configs!
    let overrides_2 = BTreeMap::from([(10u32, cfg_lag_llt.clone())]);
    let err2 = session
        .solve_sol101_with_configs(Some(&[10]), Some(&overrides_2), None)
        .expect_err("attempt 2 must fail with CAPABILITY_MISMATCH");
    assert_eq!(err2.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert_eq!(
        session.tree().current().solve_configs.get(&10),
        Some(&cfg_lag_lu),
        "node.solve_configs MUST remain on accepted Lagrange+FaerLu after failed attempt"
    );
    let last_res = session.last_result().expect("accepted result preserved");
    assert_eq!(last_res.attempt_id, 1);
    assert_eq!(last_res.effective_configs.get(&10), Some(&cfg_lag_lu));
    let failed2 = session
        .last_failed_attempt()
        .expect("last_failed_attempt recorded");
    assert_eq!(failed2.attempt_id, 2);
    assert_eq!(failed2.error_code, ErrorCode::CAPABILITY_MISMATCH);
    assert_eq!(failed2.attempted_configs.get(&10), Some(&cfg_lag_llt));

    // 3. Rejected attempt #3: Lagrange + AutoSPC -> CAPABILITY_MISMATCH, STILL does not poison config!
    let overrides_3 = BTreeMap::from([(10u32, cfg_lag_autospc.clone())]);
    let err3 = session
        .solve_sol101_with_configs(Some(&[10]), Some(&overrides_3), None)
        .expect_err("attempt 3 must fail with CAPABILITY_MISMATCH");
    assert_eq!(err3.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert_eq!(
        session.tree().current().solve_configs.get(&10),
        Some(&cfg_lag_lu)
    );
    assert_eq!(session.last_failed_attempt().unwrap().attempt_id, 3);

    // 4. Default retry (no overrides): executes accepted Lagrange + FaerLu and SUCCEEDS with attempt_id == 4!
    let res4 = session
        .solve_sol101(Some(&[10]), None)
        .expect("default retry after failed attempts must succeed using accepted config");
    assert_eq!(res4.attempt_id, 4);
    assert_eq!(res4.effective_configs.get(&10), Some(&cfg_lag_lu));
    let sc4 = res4.subcases.get(&10).expect("sc10 attempt 4");
    assert_eq!(sc4.attempt_id, 4);
    assert_eq!(sc4.effective_config, cfg_lag_lu);
    assert!((sc4.max_displacement - sc1.max_displacement).abs() < 1e-14);
}

#[test]
fn budget_rejection_preserves_accepted_attempt_and_active_model() {
    let model = control::build_builtin_case(&control::BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0, nx: 2, ny: 2, e: 1000.0, nu: 0.3, traction: 10.0,
        thickness: 1.0, units_tag: None,
    }).unwrap();
    let mut session = ControlSession::new(model).unwrap();
    let accepted = session.solve_sol101(None, None).unwrap();
    let head = session.current_snapshot_id();
    session.set_memory_limit_bytes_override(Some(1));
    assert!(session.solve_sol101(None, None).is_err());
    assert_eq!(session.last_result().unwrap().attempt_id, accepted.attempt_id);
    assert_ne!(session.last_failed_attempt().unwrap().attempt_id, accepted.attempt_id);
    let change = control::ModelMutation::ScaleLoad {
        target: control::EntitySelector::internal_id(1), factor: 2.0,
    };
    let err = session.apply_mutation(change, "double load").unwrap_err();
    assert!(err.message.contains("Memory usage"));
    assert_eq!(session.current_snapshot_id(), head);
    session.set_memory_limit_bytes_override(None);
    let retry = session.solve_sol101(None, None).unwrap();
    assert_eq!(accepted.subcases[&1].max_displacement, retry.subcases[&1].max_displacement);
}
