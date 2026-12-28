//! Verifies the fine-grained three-stage direct solver micro-operators
//! (`solver.analyze` -> `solver.factorize` -> `solver.solve`) registered in `OperatorRegistry`:
//!
//! 1. Pure algebraic / physics-agnostic reuse (zero `ControlSession`, invoked directly through
//!    `OperatorRegistry::with_builtin_sol_operators()` + `StateBag`):
//!    - Same sparsity pattern (`PatternVersion`): `solver.analyze` runs once and is reused across
//!      updated numeric matrices (`solver.factorize` runs on new values, `symbolic_analyze_count == 1`).
//!    - Same numeric matrix (`NumericVersion`): `solver.factorize` is reused across multiple RHS
//!      vectors (`solver.solve` back-substitutes each RHS with `backward_error < 1e-13`).
//! 2. End-to-end FEM multi-subcase `WorkflowSpec` composed from
//!    `fem.assemble_linear -> pass.apply -> solver.analyze -> solver.factorize -> solver.solve -> pass.recover -> fem.recover_fields -> control.commit_attempt`
//!    proving 1x analyze + 1x factorize + 2x solve matching `ControlSession::solve_sol101`.
//! 3. Clean `CAPABILITY_MISMATCH` rejection when an iterative solver (`solver.pcg`) is passed to
//!    `solver.analyze`.

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    build_builtin_case, register_builtin_sol_operators, BuiltinModelSpec, ControlSession,
    ExecutionTier, LinearSolutionArtifact, NumericFactorArtifact, OperatorContext,
    OperatorRegistry, PortableExecutor, PreconditionerArtifact, ReducedSystemArtifact,
    Sol101ResultArtifact, SolverPlanArtifact, StateBag, SymbolicFactorArtifact, WorkflowNode,
    WorkflowNodeKind, WorkflowSpec, SLOT_SOL101_RESULT,
};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::session::{Budget, CancellationToken};
use kernel::telemetry::ErrorCode;
use kits::variational::{AnalysisSequence, ReducedSystem};

fn make_tridiag_reduced(
    n: usize,
    diag: f64,
    off: f64,
    rhs: Vec<f64>,
    storage: MatrixStorage,
    versions: VersionChain,
) -> ReducedSystem {
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push((i, i, diag));
        if i > 0 {
            triplets.push((i, i - 1, off));
            if storage == MatrixStorage::General {
                triplets.push((i - 1, i, off));
            }
        }
    }
    let matrix = CscMatrix::from_triplets(n, n, storage, &triplets).unwrap();
    let properties = SystemProperties {
        dim: Some((n, n)),
        storage,
        symmetry: Symmetry::Symmetric,
        expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
        is_saddle_point: false,
        needs_pivoting: NeedsPivoting::No,
        precond_requirement: PrecondRequirement::Any,
        device: DeviceKind::Cpu,
    };
    ReducedSystem {
        subcase_id: 1,
        matrix,
        rhs,
        active_dof_count: n,
        properties,
        versions,
    }
}

fn call_op(
    registry: &OperatorRegistry,
    op_id: &str,
    bag: &mut StateBag,
    inputs: &[(&str, &str)],
    outputs: &[(&str, &str)],
    params: serde_json::Value,
) -> kernel::telemetry::KernelResult<serde_json::Value> {
    let op = registry.get(op_id).expect("operator must be registered");
    assert!(!op.requires_session(), "pure algebraic op '{op_id}' must not require ControlSession");
    let in_map: BTreeMap<String, String> = inputs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let out_map: BTreeMap<String, String> = outputs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let cancel = CancellationToken::new();
    let mut ctx = OperatorContext {
        session: None,
        state_bag: bag,
        inputs: &in_map,
        outputs: &out_map,
        params: &params,
        cancel: &cancel,
    };
    op.execute(&mut ctx)
}

#[test]
fn three_stage_solver_operators_reuse_symbolic_and_numeric_factors_pure_algebra() {
    let mut registry = OperatorRegistry::new();
    register_builtin_sol_operators(&mut registry);

    let mut bag = StateBag::new();
    let n = 32usize;
    let v0 = VersionChain::new();

    // 1. Initial matrix A1, RHS b1 -> analyze (miss) + factorize (miss) + solve
    let b1: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let sys1 = make_tridiag_reduced(n, 4.0, -1.0, b1.clone(), MatrixStorage::SymmetricLower, v0);
    bag.insert("alg.in", Arc::new(ReducedSystemArtifact(sys1)));

    let r_a1 = call_op(
        &registry,
        "solver.analyze",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("symbolic", "alg.sym")],
        serde_json::json!({ "solver": "faer_llt", "deterministic": true }),
    )
    .unwrap();
    assert_eq!(r_a1["reused"], serde_json::json!(false));

    let r_f1 = call_op(
        &registry,
        "solver.factorize",
        &mut bag,
        &[("algebraic", "alg.in"), ("symbolic", "alg.sym")],
        &[("numeric", "alg.num")],
        serde_json::json!({}),
    )
    .unwrap();
    assert_eq!(r_f1["reused"], serde_json::json!(false));

    let r_s1 = call_op(
        &registry,
        "solver.solve",
        &mut bag,
        &[("algebraic", "alg.in"), ("numeric", "alg.num")],
        &[("solution", "alg.sol")],
        serde_json::json!({}),
    )
    .unwrap();
    assert!(r_s1["backward_error"].as_f64().unwrap() < 1e-13);
    let sol1 = bag.get::<LinearSolutionArtifact>("alg.sol").unwrap().u_red.clone();

    // 2. Same matrix A1, NEW RHS b2 = 2 * b1 (only rhs version bumped) -> BOTH analyze & factorize reused!
    let v_rhs = v0.bump_rhs_only();
    let b2: Vec<f64> = b1.iter().map(|v| 2.0 * v).collect();
    let sys2 = make_tridiag_reduced(n, 4.0, -1.0, b2, MatrixStorage::SymmetricLower, v_rhs);
    bag.insert("alg.in", Arc::new(ReducedSystemArtifact(sys2)));

    let r_a2 = call_op(
        &registry,
        "solver.analyze",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("symbolic", "alg.sym")],
        serde_json::json!({ "solver": "faer_llt", "deterministic": true }),
    )
    .unwrap();
    assert_eq!(r_a2["reused"], serde_json::json!(true));

    let r_f2 = call_op(
        &registry,
        "solver.factorize",
        &mut bag,
        &[("algebraic", "alg.in"), ("symbolic", "alg.sym")],
        &[("numeric", "alg.num")],
        serde_json::json!({}),
    )
    .unwrap();
    assert_eq!(r_f2["reused"], serde_json::json!(true));

    let r_s2 = call_op(
        &registry,
        "solver.solve",
        &mut bag,
        &[("algebraic", "alg.in"), ("numeric", "alg.num")],
        &[("solution", "alg.sol")],
        serde_json::json!({}),
    )
    .unwrap();
    assert_eq!(r_s2["factorization_reused"], serde_json::json!(true));
    assert!(r_s2["backward_error"].as_f64().unwrap() < 1e-13);
    let sol2 = bag.get::<LinearSolutionArtifact>("alg.sol").unwrap().u_red.clone();
    for (u1, u2) in sol1.iter().zip(&sol2) {
        assert!((u2 - 2.0 * u1).abs() < 1e-12 * (1.0 + u2.abs()));
    }

    // 3. Updated matrix values A2 = 2 * A1 with SAME PatternVersion (numeric version bumped) ->
    //    analyze REUSED (count stays 1!), factorize RECOMPUTED, solve gives u3 = 0.5 * u1!
    let v_num = v0.bump_numeric();
    let sys3 = make_tridiag_reduced(n, 8.0, -2.0, b1, MatrixStorage::SymmetricLower, v_num);
    bag.insert("alg.in", Arc::new(ReducedSystemArtifact(sys3)));

    let r_a3 = call_op(
        &registry,
        "solver.analyze",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("symbolic", "alg.sym")],
        serde_json::json!({ "solver": "faer_llt", "deterministic": true }),
    )
    .unwrap();
    assert_eq!(r_a3["reused"], serde_json::json!(true));

    let r_f3 = call_op(
        &registry,
        "solver.factorize",
        &mut bag,
        &[("algebraic", "alg.in"), ("symbolic", "alg.sym")],
        &[("numeric", "alg.num")],
        serde_json::json!({}),
    )
    .unwrap();
    assert_eq!(r_f3["reused"], serde_json::json!(false));
    assert_eq!(r_f3["symbolic_reused"], serde_json::json!(true));

    let r_s3 = call_op(
        &registry,
        "solver.solve",
        &mut bag,
        &[("algebraic", "alg.in"), ("numeric", "alg.num")],
        &[("solution", "alg.sol")],
        serde_json::json!({}),
    )
    .unwrap();
    assert!(r_s3["backward_error"].as_f64().unwrap() < 1e-13);
    let sol3 = bag.get::<LinearSolutionArtifact>("alg.sol").unwrap().u_red.clone();
    for (u1, u3) in sol1.iter().zip(&sol3) {
        assert!((u3 - 0.5 * u1).abs() < 1e-12 * (1.0 + u1.abs()));
    }
    let sym_art = bag.get::<SymbolicFactorArtifact>("alg.sym").unwrap();
    assert_eq!(sym_art.solver.symbolic_analyze_count(), Some(1));
    assert!(bag.get::<NumericFactorArtifact>("alg.num").is_some());

    // 4. Reject iterative solver cleanly with CAPABILITY_MISMATCH
    let err = call_op(
        &registry,
        "solver.analyze",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("symbolic", "alg.sym_bad")],
        serde_json::json!({ "solver": "solver.pcg" }),
    )
    .unwrap_err();
    assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
}

#[test]
fn three_stage_solver_operators_compose_end_to_end_multi_subcase_fem_workflow() {
    // Build a 2-subcase FEM model sharing identical stiffness & SPCs (different loads).
    let mut case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 4,
        ny: 2,
        e: 2.0e5,
        nu: 0.3,
        traction: 100.0,
        thickness: 1.0,
        units_tag: None,
    })
    .unwrap();
    let mut load2 = case.load_sets[&1].clone();
    load2.id = 2;
    load2.name = "load_3x".to_string();
    for nl in &mut load2.nodal_loads {
        nl.value *= 3.0;
    }
    for sl in &mut load2.tractions {
        for v in &mut sl.traction {
            *v *= 3.0;
        }
    }
    case.load_sets.insert(2, load2);
    if let AnalysisSequence::IndependentCases(ref mut cases) = case.analysis {
        let mut lc2 = cases[0].clone();
        lc2.id = 2;
        lc2.load_set_id = Some(2);
        cases.push(lc2);
    } else {
        panic!("expected IndependentCases");
    }

    // Baseline via canonical ControlSession::solve_sol101
    let mut ref_session = ControlSession::new(case.clone()).unwrap();
    let ref_res = ref_session.solve_sol101(None, None).unwrap();

    // Custom WorkflowSpec using explicit solver.analyze -> solver.factorize -> solver.solve!
    let mut wf_session = ControlSession::new(case).unwrap();
    let spec = WorkflowSpec {
        schema_version: "1.0".to_string(),
        name: "sol_101_three_stage".to_string(),
        tier: ExecutionTier::Portable,
        budget: Budget::default(),
        nodes: vec![
            WorkflowNode::new(
                "for_each_subcase",
                WorkflowNodeKind::ForEachSubcase {
                    subcases: None,
                    selection: "static".to_string(),
                    body: vec![
                        WorkflowNode::new(
                            "assemble",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.assemble_linear".to_string(),
                                inputs: BTreeMap::new(),
                                outputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                params: serde_json::json!({ "solver": "faer_llt" }),
                            },
                        ),
                        WorkflowNode::new(
                            "apply_passes",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.apply".to_string(),
                                inputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                outputs: BTreeMap::from([(
                                    "algebraic".to_string(),
                                    "sol.algebraic".to_string(),
                                )]),
                                params: serde_json::json!({ "pass": "elimination" }),
                            },
                        )
                        .depends_on("assemble"),
                        WorkflowNode::new(
                            "analyze",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "solver.analyze".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "symbolic".to_string(),
                                    "solver.symbolic".to_string(),
                                )]),
                                params: serde_json::json!({ "solver": "faer_llt" }),
                            },
                        )
                        .depends_on("apply_passes"),
                        WorkflowNode::new(
                            "factorize",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "solver.factorize".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("symbolic".to_string(), "solver.symbolic".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "numeric".to_string(),
                                    "solver.numeric".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("analyze"),
                        WorkflowNode::new(
                            "solve",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "solver.solve".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("numeric".to_string(), "solver.numeric".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "solution".to_string(),
                                    "sol.solution".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("factorize"),
                        WorkflowNode::new(
                            "recover_disp",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.recover".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("solution".to_string(), "sol.solution".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "displacement".to_string(),
                                    "sol.displacement".to_string(),
                                )]),
                                params: serde_json::json!({ "mode": "displacement" }),
                            },
                        )
                        .depends_on("solve"),
                        WorkflowNode::new(
                            "recover_fields",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.recover_fields".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("displacement".to_string(), "sol.displacement".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "subcase_result".to_string(),
                                    "sol.subcase_result".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("recover_disp"),
                    ],
                },
            ),
            WorkflowNode::new(
                "commit",
                WorkflowNodeKind::OpInvocation {
                    op_id: "control.commit_attempt".to_string(),
                    inputs: BTreeMap::new(),
                    outputs: BTreeMap::from([(
                        "result".to_string(),
                        SLOT_SOL101_RESULT.to_string(),
                    )]),
                    params: serde_json::json!({ "sol_type": "sol_101" }),
                },
            )
            .depends_on("for_each_subcase"),
        ],
        metadata: BTreeMap::new(),
    };

    let executor = PortableExecutor::new();
    let report = executor
        .execute_on_session_with_state(&mut wf_session, &spec, StateBag::new(), None, None)
        .unwrap();

    let res = &report
        .state_bag
        .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
        .expect("committed SOL 101 result")
        .0;
    assert_eq!(res.subcases.len(), 2);
    // Verify numerical match against canonical SOL 101 to machine precision!
    for sid in [1u32, 2u32] {
        let a = &res.subcases[&sid];
        let b = &ref_res.subcases[&sid];
        assert!(
            (a.max_displacement - b.max_displacement).abs()
                <= 1e-12 * (1.0 + b.max_displacement.abs()),
            "subcase {sid} displacement mismatch: {} vs {}",
            a.max_displacement,
            b.max_displacement
        );
    }
    // Verify subcase 2 reused BOTH symbolic & numeric factorization from subcase 1!
    assert!(!res.subcases[&1].symbolic_reused);
    assert!(!res.subcases[&1].factorization_reused);
    assert!(res.subcases[&2].symbolic_reused);
    assert!(res.subcases[&2].factorization_reused);
    let sym_art = report
        .state_bag
        .get::<SymbolicFactorArtifact>("solver.symbolic")
        .unwrap();
    assert_eq!(sym_art.solver.symbolic_analyze_count(), Some(1));
}

#[test]
fn iterative_precond_reuse_and_adaptive_selector_operators_pure_algebra() {
    let mut registry = OperatorRegistry::new();
    register_builtin_sol_operators(&mut registry);

    let mut bag = StateBag::new();
    let n = 80usize;
    let v0 = VersionChain::new();
    let b1: Vec<f64> = (0..n).map(|i| ((i % 7) + 1) as f64).collect();
    let sys1 = make_tridiag_reduced(n, 4.0, -1.0, b1.clone(), MatrixStorage::SymmetricLower, v0);
    bag.insert("alg.in", Arc::new(ReducedSystemArtifact(sys1)));

    // 1. Build reusable SA-AMG preconditioner via `precond.setup` and solve with `solver.iterative`
    let r_p1 = call_op(
        &registry,
        "precond.setup",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("precond", "alg.pc")],
        serde_json::json!({ "precond": "amg" }),
    )
    .unwrap();
    assert_eq!(r_p1["precond_id"], serde_json::json!("precond.amg"));
    assert_eq!(r_p1["reused"], serde_json::json!(false));
    assert!(bag.get::<PreconditionerArtifact>("alg.pc").is_some());

    let r_i1 = call_op(
        &registry,
        "solver.iterative",
        &mut bag,
        &[("algebraic", "alg.in"), ("precond", "alg.pc")],
        &[("solution", "alg.sol")],
        serde_json::json!({ "solver": "pcg", "tol": 1e-11, "max_iters": 500 }),
    )
    .unwrap();
    assert_eq!(r_i1["precond_id"], serde_json::json!("precond.amg"));
    assert_eq!(r_i1["precond_reused"], serde_json::json!(false));
    assert!(r_i1["backward_error"].as_f64().unwrap() < 1e-10);
    let sol1 = bag.get::<LinearSolutionArtifact>("alg.sol").unwrap().u_red.clone();

    // 2. Bump RHS only -> `precond.setup` reuses the cached SA-AMG Arc handle zero-copy!
    let b2: Vec<f64> = b1.iter().map(|v| 2.5 * v).collect();
    let sys2 = make_tridiag_reduced(
        n,
        4.0,
        -1.0,
        b2,
        MatrixStorage::SymmetricLower,
        v0.bump_rhs_only(),
    );
    bag.insert("alg.in", Arc::new(ReducedSystemArtifact(sys2)));

    let r_p2 = call_op(
        &registry,
        "precond.setup",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("precond", "alg.pc")],
        serde_json::json!({ "precond": "amg" }),
    )
    .unwrap();
    assert_eq!(r_p2["reused"], serde_json::json!(true));

    let r_i2 = call_op(
        &registry,
        "solver.iterative",
        &mut bag,
        &[("algebraic", "alg.in"), ("precond", "alg.pc")],
        &[("solution", "alg.sol")],
        serde_json::json!({ "solver": "pcg", "tol": 1e-11, "max_iters": 500 }),
    )
    .unwrap();
    assert_eq!(r_i2["precond_reused"], serde_json::json!(true));
    let sol2 = bag.get::<LinearSolutionArtifact>("alg.sol").unwrap().u_red.clone();
    for (u1, u2) in sol1.iter().zip(&sol2) {
        assert!((u2 - 2.5 * u1).abs() < 1e-9 * (1.0 + u2.abs()));
    }

    // 3. `solver.select` inspects bare matrix & emits ranked SolverPlanArtifact
    let r_sel = call_op(
        &registry,
        "solver.select",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("plan", "alg.plan")],
        serde_json::json!({ "memory_budget_bytes": 64 }),
    )
    .unwrap();
    assert_eq!(r_sel["primary"]["solver_id"], serde_json::json!("solver.pcg"));
    assert_eq!(r_sel["primary"]["precond_id"], serde_json::json!("precond.amg"));
    assert!(bag.get::<SolverPlanArtifact>("alg.plan").is_some());

    // 4. `solver.auto` solves end-to-end with verified fallback & matches `sol2`
    let r_auto = call_op(
        &registry,
        "solver.auto",
        &mut bag,
        &[("algebraic", "alg.in")],
        &[("plan", "alg.plan"), ("solution", "alg.auto_sol")],
        serde_json::json!({}),
    )
    .unwrap();
    assert_eq!(r_auto["selected_solver_id"], serde_json::json!("solver.faer_llt"));
    assert_eq!(r_auto["used_fallback"], serde_json::json!(false));
    let auto_sol = bag
        .get::<LinearSolutionArtifact>("alg.auto_sol")
        .unwrap()
        .u_red
        .clone();
    for (u2, ua) in sol2.iter().zip(&auto_sol) {
        assert!((ua - u2).abs() < 1e-9 * (1.0 + ua.abs()));
    }
}

#[test]
fn solver_auto_operator_runs_inside_sol101_fem_workflow() {
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 4,
        ny: 2,
        e: 2.0e5,
        nu: 0.3,
        traction: 100.0,
        thickness: 1.0,
        units_tag: None,
    })
    .unwrap();

    let mut ref_session = ControlSession::new(case.clone()).unwrap();
    let ref_res = ref_session.solve_sol101(None, None).unwrap();

    let mut wf_session = ControlSession::new(case).unwrap();
    let spec = WorkflowSpec {
        schema_version: "1.0".to_string(),
        name: "sol_101_auto_solver".to_string(),
        tier: ExecutionTier::Portable,
        budget: Budget::default(),
        nodes: vec![
            WorkflowNode::new(
                "for_each_subcase",
                WorkflowNodeKind::ForEachSubcase {
                    subcases: None,
                    selection: "static".to_string(),
                    body: vec![
                        WorkflowNode::new(
                            "assemble",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.assemble_linear".to_string(),
                                inputs: BTreeMap::new(),
                                outputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        ),
                        WorkflowNode::new(
                            "apply_passes",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.apply".to_string(),
                                inputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                outputs: BTreeMap::from([(
                                    "algebraic".to_string(),
                                    "sol.algebraic".to_string(),
                                )]),
                                params: serde_json::json!({ "pass": "elimination" }),
                            },
                        )
                        .depends_on("assemble"),
                        WorkflowNode::new(
                            "auto_solve",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "solver.auto".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                ]),
                                outputs: BTreeMap::from([
                                    ("plan".to_string(), "solver.plan".to_string()),
                                    ("solution".to_string(), "sol.solution".to_string()),
                                ]),
                                params: serde_json::json!({ "prefer_iterative": true }),
                            },
                        )
                        .depends_on("apply_passes"),
                        WorkflowNode::new(
                            "recover_disp",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.recover".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("solution".to_string(), "sol.solution".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "displacement".to_string(),
                                    "sol.displacement".to_string(),
                                )]),
                                params: serde_json::json!({ "mode": "displacement" }),
                            },
                        )
                        .depends_on("auto_solve"),
                        WorkflowNode::new(
                            "recover_fields",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.recover_fields".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("displacement".to_string(), "sol.displacement".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "subcase_result".to_string(),
                                    "sol.subcase_result".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("recover_disp"),
                    ],
                },
            ),
            WorkflowNode::new(
                "commit",
                WorkflowNodeKind::OpInvocation {
                    op_id: "control.commit_attempt".to_string(),
                    inputs: BTreeMap::new(),
                    outputs: BTreeMap::from([(
                        "result".to_string(),
                        SLOT_SOL101_RESULT.to_string(),
                    )]),
                    params: serde_json::json!({ "sol_type": "sol_101" }),
                },
            )
            .depends_on("for_each_subcase"),
        ],
        metadata: BTreeMap::new(),
    };

    let executor = PortableExecutor::new();
    let report = executor
        .execute_on_session_with_state(&mut wf_session, &spec, StateBag::new(), None, None)
        .unwrap();
    let res = &report
        .state_bag
        .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
        .unwrap()
        .0;
    let a = &res.subcases[&1];
    let b = &ref_res.subcases[&1];
    assert!(
        (a.max_displacement - b.max_displacement).abs() <= 1e-8 * (1.0 + b.max_displacement.abs()),
        "auto solver SOL 101 mismatch: {} vs {}",
        a.max_displacement,
        b.max_displacement
    );
    assert!(report.state_bag.get::<SolverPlanArtifact>("solver.plan").is_some());
}
