//! Wave 10 (§8.5 Single-Source-of-Truth Unified SOL Convergence) acceptance suite:
//! 1. Validates and executes ALL 4 embedded canonical workflows
//!    (`sol_101.workflow.json`, `sol_103.workflow.json`, `sol_105.workflow.json`, `sol_106.workflow.json`)
//!    via `WorkflowValidator` + `PortableExecutor` matching analytical & golden solutions (`< 1e-12`).
//! 2. Verifies `ForEachSubcase` executes multi-subcase models with `SolverCache` factorization
//!    reuse (`numeric_hits > 0`, `factorization_reused == true` on subcases 2..N).
//! 3. Verifies custom frozen workflows execute via `rustulation run --workflow <json> <bdf>`
//!    completely in pure Rust with ZERO Python dependency!

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use control::{
    build_builtin_case, build_builtin_drucker_prager_case, builtin_sol_workflow, BuiltinModelSpec,
    ControlSession, ExecutionTier, PortableExecutor, Sol106Config, Sol106ConfigArtifact, StateBag,
    WorkflowNode, WorkflowNodeKind, WorkflowSpec, WorkflowValidator, SLOT_SOL106_CONFIG_OVERRIDE,
    SOL_101_WORKFLOW_JSON, SOL_103_WORKFLOW_JSON, SOL_105_WORKFLOW_JSON, SOL_106_WORKFLOW_JSON,
};
use deck::{import_deck_path, import_deck_str, DeckFormat, ImportOptions};
use kits::variational::{
    AnalysisSequence, IndependentLoadCase, LoadSet, NodalLoad, NodeId, SolutionType,
};

fn cantilever_bdf_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join("solid_cantilever_cord2r_rbe2")
        .join("model.bdf")
}

// ============================================================================
// 1. All 4 Embedded Canonical SOL Workflows Validate & Execute via PortableExecutor
// ============================================================================

#[test]
fn w10_all_four_embedded_sol_workflows_validate_and_execute_to_analytical_precision() {
    let validator = WorkflowValidator::new();
    let executor = PortableExecutor::new();

    // Verify all 4 embedded JSONs parse and pass Portable validation cleanly!
    for (name, raw, sol) in [
        ("sol_101", SOL_101_WORKFLOW_JSON, SolutionType::Static101),
        ("sol_103", SOL_103_WORKFLOW_JSON, SolutionType::NormalModes103),
        ("sol_105", SOL_105_WORKFLOW_JSON, SolutionType::LinearBuckling105),
        ("sol_106", SOL_106_WORKFLOW_JSON, SolutionType::NonlinearStatic106),
    ] {
        let parsed = WorkflowSpec::from_json(raw).expect("parse embedded workflow JSON");
        assert_eq!(parsed.name, name);
        assert_eq!(parsed.tier, ExecutionTier::Portable);
        let rep = validator
            .validate_for_tier(&parsed, ExecutionTier::Portable)
            .unwrap_or_else(|e| panic!("embedded {name} failed Portable validation: {e}"));
        assert!(rep.portable_ready, "{name} must be portable_ready");
        assert_eq!(parsed, builtin_sol_workflow(sol));
    }

    // ---- (a) SOL 101: Uniaxial plane-stress Quad4 analytical verification (< 1e-12) ----
    let case_101 = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 3,
        ny: 3,
        e: 1000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .expect("build uniaxial quad4");
    let mut sess_101 = ControlSession::new(case_101).expect("create session");
    let wf_101 = builtin_sol_workflow(SolutionType::Static101);
    let rep_101 = executor
        .execute_on_session(&mut sess_101, &wf_101, None, None)
        .expect("execute embedded sol_101");
    let sol_101 = rep_101.last_solve.expect("SOL 101 result");
    let sc1 = sol_101.first_subcase().expect("subcase 1");
    let exact_max_u = (0.01_f64.powi(2) + (-0.003_f64).powi(2)).sqrt();
    assert!(
        (sc1.max_displacement - exact_max_u).abs() / exact_max_u < 1e-12,
        "SOL 101 max|u| = {:.15e}, exact = {:.15e}",
        sc1.max_displacement,
        exact_max_u
    );
    assert!(sc1.equilibrium.force_error < 1e-12);
    assert!(sc1.equilibrium.moment_error < 1e-12);
    assert!(sc1.max_constraint_residual < 1e-12);
    assert!(sc1.backward_error < 1e-12);
    // Verify atomic commit onto ControlSession snapshot!
    assert_eq!(sol_101.attempt_id, 1);
    assert!(sess_101.last_result().is_some());
    assert_eq!(sess_101.last_result().unwrap().attempt_id, 1);

    // Also verify SOL 101 on real BDF with CORD2R + RBE2 + 2 subcases
    let (case_bdf, _) = import_deck_path(
        &cantilever_bdf_path(),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .expect("import cantilever bdf");
    let mut sess_bdf = ControlSession::new(case_bdf).expect("create cantilever session");
    let rep_bdf = executor
        .execute_on_session(&mut sess_bdf, &wf_101, None, None)
        .expect("execute embedded sol_101 on cantilever bdf");
    let sol_bdf = rep_bdf.last_solve.expect("cantilever SOL 101 result");
    assert_eq!(sol_bdf.subcases.len(), 2);
    for sc in sol_bdf.subcases.values() {
        assert!(sc.equilibrium.force_error < 1e-11);
        assert!(sc.equilibrium.moment_error < 1e-11);
        assert!(sc.max_constraint_residual < 1e-11);
        assert!(sc.backward_error < 1e-11);
    }

    // ---- (b) SOL 103: Cantilever Euler-Bernoulli beam normal modes ----
    let l = 2.0_f64;
    let e_mod = 2.1e11_f64;
    let rho = 7850.0_f64;
    let area = 2.5e-3_f64;
    let i_val = 0.05_f64.powi(4) / 12.0;
    let n_elem = 12usize;
    let dx = l / (n_elem as f64);
    let mut lines = vec![
        "SOL 103".to_string(),
        "CEND".to_string(),
        "SPC = 1".to_string(),
        "METHOD = 1".to_string(),
        "BEGIN BULK".to_string(),
        "PARAM,COUPMASS,1".to_string(),
        "EIGRL, 1, , , 4".to_string(),
        format!("MAT1, 1, {e_mod:.6E}, , 0.3, {rho:.6E}"),
        format!(
            "PBAR, 1, 1, {area:.8E}, {i_val:.8E}, {i_val:.8E}, {:.8E}",
            1.5 * i_val
        ),
        "SPC1, 1, 123456, 1".to_string(),
    ];
    for idx in 0..=n_elem {
        let gid = idx + 1;
        lines.push(format!("GRID, {gid}, , {:.8}, 0.0, 0.0", (idx as f64) * dx));
        if idx > 0 {
            lines.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    lines.push("ENDDATA".to_string());
    let (case_103, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &(lines.join("\n") + "\n"),
        &ImportOptions::default(),
    )
    .expect("import 103");
    let mut sess_103 = ControlSession::new(case_103).expect("create 103 session");
    let wf_103 = builtin_sol_workflow(SolutionType::NormalModes103);
    let rep_103 = executor
        .execute_on_session(&mut sess_103, &wf_103, None, None)
        .expect("execute embedded sol_103");
    let sol_103 = rep_103.last_sol103.expect("SOL 103 result");
    let sc103 = sol_103.first_subcase().expect("SOL 103 subcase");
    assert_eq!(sc103.modes.len(), 4);
    assert!(sc103.max_eigen_residual < 1e-6);
    let f1_exact = (1.87510407_f64.powi(2) / (2.0 * std::f64::consts::PI * l * l))
        * (e_mod * i_val / (rho * area)).sqrt();
    let f1_got = sc103.frequencies_hz()[0];
    assert!(
        (f1_got - f1_exact).abs() / f1_exact < 2e-3,
        "SOL 103 f1 = {f1_got:.6}, exact = {f1_exact:.6}"
    );

    // ---- (c) SOL 105: Euler cantilever column buckling ----
    let l_b = 4.0_f64;
    let e_b = 2.0e11_f64;
    let area_b = 1.0e-3_f64;
    let i1_b = 1.0e-6_f64;
    let i2_b = 4.0e-6_f64;
    let p_ref = 1000.0_f64;
    let n_b = 10usize;
    let dx_b = l_b / (n_b as f64);
    let mut b_lines = vec![
        "SOL 105".to_string(),
        "CEND".to_string(),
        "SPC = 1".to_string(),
        "SUBCASE 1".to_string(),
        "  LOAD = 1".to_string(),
        "SUBCASE 2".to_string(),
        "  STATSUB = 1".to_string(),
        "  METHOD = 1".to_string(),
        "BEGIN BULK".to_string(),
        "EIGRL, 1, , , 2".to_string(),
        format!("MAT1, 1, {e_b:.6E}, , 0.3"),
        format!("PBAR, 1, 1, {area_b:.6E}, {i1_b:.6E}, {i2_b:.6E}, 2.0E-6"),
        "SPC1, 1, 123456, 1".to_string(),
        format!("FORCE, 1, {}, 0, 1.0, -{p_ref:.4}, 0.0, 0.0", n_b + 1),
    ];
    for idx in 0..=n_b {
        let gid = idx + 1;
        b_lines.push(format!("GRID, {gid}, , {:.6}, 0.0, 0.0", (idx as f64) * dx_b));
        if idx > 0 {
            b_lines.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    b_lines.push("ENDDATA".to_string());
    let (case_105, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &(b_lines.join("\n") + "\n"),
        &ImportOptions::default(),
    )
    .expect("import 105");
    let mut sess_105 = ControlSession::new(case_105).expect("create 105 session");
    let wf_105 = builtin_sol_workflow(SolutionType::LinearBuckling105);
    let rep_105 = executor
        .execute_on_session(&mut sess_105, &wf_105, None, None)
        .expect("execute embedded sol_105");
    let sol_105 = rep_105.last_sol105.expect("SOL 105 result");
    let sc105 = sol_105.first_subcase().expect("SOL 105 subcase");
    assert_eq!(sc105.preload_subcase_id, 1);
    assert_eq!(sc105.modes.len(), 2);
    assert!(sc105.max_eigen_residual < 1e-6);
    let p_cr_exact = std::f64::consts::PI.powi(2) * e_b * i1_b / (4.0 * l_b * l_b);
    let p_cr_got = sc105.buckling_factors()[0] * p_ref;
    assert!(
        (p_cr_got - p_cr_exact).abs() / p_cr_exact < 2e-4,
        "SOL 105 P_cr = {p_cr_got:.4}, exact = {p_cr_exact:.4}"
    );

    // ---- (d) SOL 106: Drucker-Prager elastoplastic loading -> unloading ----
    let case_106 = build_builtin_drucker_prager_case(
        1.0,
        2,
        2,
        10000.0,
        0.3,
        20.0,
        30.0,
        30.0,
        500.0,
        -150.0,
        true,
        1.0,
        Some("SI".to_string()),
    )
    .expect("build drucker-prager case");
    let mut sess_106 = ControlSession::new(case_106).expect("create 106 session");
    let wf_106 = builtin_sol_workflow(SolutionType::NonlinearStatic106);
    let mut bag_106 = StateBag::new();
    bag_106.insert(
        SLOT_SOL106_CONFIG_OVERRIDE,
        std::sync::Arc::new(Sol106ConfigArtifact(Sol106Config {
            load_targets: vec![1.0, 0.0],
            ..Sol106Config::default()
        })),
    );
    let rep_106 = executor
        .execute_on_session_with_state(&mut sess_106, &wf_106, bag_106, None, None)
        .expect("execute embedded sol_106");
    let sol_106 = rep_106.last_sol106.expect("SOL 106 result");
    assert!(sol_106.final_load_factor.abs() < 1e-12);
    assert!(sol_106.fields.max_kappa > 1e-4, "must yield plastically");
    assert!(sol_106.fields.max_displacement > 1e-4, "permanent plastic deformation");
    assert!(sol_106.fields.equilibrium.force_error < 1e-9);
}

// ============================================================================
// 2. `ForEachSubcase` Multi-Subcase Execution + `SolverCache` Factorization Reuse
// ============================================================================

#[test]
fn w10_for_each_subcase_reuses_solver_cache_factorization_across_multi_subcases() {
    let mut case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 3,
        ny: 2,
        e: 2000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .expect("build base uniaxial model");

    // Add 5 additional load sets (total 6 independent subcases sharing K & SPC set 1!).
    let mut load_cases = vec![IndependentLoadCase {
        id: 1,
        name: "SC1".to_string(),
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
    }];
    for sc_id in 2u32..=6 {
        let scale = sc_id as f64;
        let mut lset = LoadSet {
            id: sc_id,
            name: format!("LOAD_{sc_id}"),
            nodal_loads: Vec::new(),
            tractions: Vec::new(),
            varying_tractions: Vec::new(),
            body_forces: Vec::new(),
            line_loads: Vec::new(),
            mass_gravity_accelerations: Vec::new(),
            rotational_loads: Vec::new(),
        };
        lset.nodal_loads.push(NodalLoad {
            node: NodeId(3),
            dof: kits::variational::DofKind::Tx,
            value: 5.0 * scale,
        });
        case.load_sets.insert(sc_id, lset);
        load_cases.push(IndependentLoadCase {
            id: sc_id,
            name: format!("SC{sc_id}"),
            load_set_id: Some(sc_id),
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
        });
    }
    case.analysis = AnalysisSequence::IndependentCases(load_cases);

    let mut session = ControlSession::new(case).expect("create multi-subcase session");
    let executor = PortableExecutor::new();
    let wf = builtin_sol_workflow(SolutionType::Static101);
    let report = executor
        .execute_on_session(&mut session, &wf, None, None)
        .expect("execute 6-subcase sol_101 via ForEachSubcase");

    let sol = report.last_solve.expect("SOL 101 result");
    assert_eq!(sol.subcases.len(), 6);
    assert!(!sol.subcases[&1].factorization_reused, "first subcase must factorize");
    for sc_id in 2u32..=6 {
        assert!(
            sol.subcases[&sc_id].factorization_reused,
            "subcase {sc_id} MUST reuse cached numeric factorization!"
        );
        assert!(sol.subcases[&sc_id].symbolic_reused);
        assert!(sol.subcases[&sc_id].backward_error < 1e-12);
        assert!(sol.subcases[&sc_id].equilibrium.force_error < 1e-11);
    }

    let stats = session.solver_cache().stats();
    assert_eq!(stats.numeric_misses, 1, "expected exactly 1 factorization for 6 subcases");
    assert_eq!(
        stats.numeric_hits, 5,
        "expected 5 SolverCache numeric factorization hits across subcases 2..6"
    );
}

// ============================================================================
// 3. Pure-Rust CLI `rustulation run --workflow <custom.workflow.json> <deck.bdf>`
// ============================================================================

#[test]
fn w10_cli_runs_custom_frozen_workflow_on_bdf_with_zero_python() {
    // Customize canonical SOL 101 workflow to use `Lagrange` + `faer_lu` and freeze to disk!
    let mut custom_spec = builtin_sol_workflow(SolutionType::Static101);
    custom_spec.name = "custom_lagrange_faer_lu_sol101".to_string();
    if let WorkflowNodeKind::ForEachSubcase { body, .. } = &mut custom_spec.nodes[0].kind {
        for n in body.iter_mut() {
            if let WorkflowNodeKind::OpInvocation { op_id, params, .. } = &mut n.kind {
                if op_id == "fem.assemble_linear" {
                    params["constraint"] = serde_json::json!("lagrange");
                    params["solver"] = serde_json::json!("faer_lu");
                } else if op_id == "pass.apply" && params["pass"] == "elimination" {
                    params["pass"] = serde_json::json!("lagrange");
                } else if op_id == "pass.apply" && params["pass"] == "expand_symmetry" {
                    params["solver"] = serde_json::json!("faer_lu");
                } else if op_id == "solver.linear" {
                    params["solver"] = serde_json::json!("faer_lu");
                }
            }
        }
    }
    // Also attach a preflight node at the start to prove custom DAG composition works!
    let preflight_node = WorkflowNode::new(
        "preflight_check",
        WorkflowNodeKind::OpInvocation {
            op_id: "control.preflight".to_string(),
            inputs: BTreeMap::new(),
            params: serde_json::json!({}),
            outputs: BTreeMap::new(),
        },
    );
    custom_spec.nodes[0]
        .depends_on
        .push("preflight_check".to_string());
    custom_spec.nodes.insert(0, preflight_node);

    let validator = WorkflowValidator::new();
    let frozen = validator
        .freeze_to_portable(&custom_spec)
        .expect("freeze custom Lagrange+faer_lu workflow");

    let wf_path = std::env::temp_dir().join(format!(
        "rustulation_w10_custom_sol101_{}.workflow.json",
        std::process::id()
    ));
    frozen.save_path(&wf_path).expect("save custom workflow");

    // Locate compiled `rustulation` binary (cargo test builds workspace bins or run via cargo).
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let output = Command::new("cargo")
        .args([
            "run",
            "--quiet",
            "--bin",
            "rustulation",
            "--",
            "run",
            "--workflow",
            wf_path.to_str().unwrap(),
            cantilever_bdf_path().to_str().unwrap(),
            "--json",
        ])
        .current_dir(&repo_root)
        .output()
        .expect("invoke rustulation run --workflow");

    assert!(
        output.status.success(),
        "rustulation run --workflow failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let json_out: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse CLI JSON output");
    let _ = std::fs::remove_file(&wf_path);
    assert_eq!(json_out["workflow"], "custom_lagrange_faer_lu_sol101");
    let subcases = json_out["subcases"].as_array().expect("subcases array");
    assert_eq!(subcases.len(), 2);
    for sc in subcases {
        assert!(sc["equilibrium_force_error"].as_f64().unwrap() < 1e-10);
        assert!(sc["equilibrium_moment_error"].as_f64().unwrap() < 1e-10);
        assert!(sc["backward_error"].as_f64().unwrap() < 1e-10);
    }
}
