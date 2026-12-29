//! Wave 8 (`P1` v1.2 Architecture Evolution) acceptance suite:
//! 1. Structural sharing `CaseIR.mesh: Arc<MeshIR>` across 20 material mutations + deduplicated
//!    `MemoryUsageReport` (`unique_mesh_arcs == 1`) + CoW `mesh_mut()` + byte-identical JSON schema.
//! 2. `kits::algebra` domain-agnostic algebraic solver protocols usable WITHOUT importing `kits::variational`.
//! 3. Generic `StateArtifact` + `StateBag` on `SnapshotNode` (mock FDM/FVM `StructuredGridArtifact`)
//!    with pointer-deduplicated memory accounting and snapshot rollback.
//! 4. Open `WorkflowNodeKind::OpInvocation` + dynamic `OperatorRegistry` validated by
//!    `WorkflowValidator` and executed end-to-end through `PortableExecutor` (plus unknown `op_id` rejection).
//! 5. Auto-Solve `preflight_analyze` / `ControlSession::preflight()` returning accurate DOF/memory
//!    band and 100% `validate_subcase_solve_config`-certified `compatible_recipes` (zero
//!    `Lagrange + AutoSPC`, zero `Lagrange + faer_llt`, zero `Lagrange + pcg`, zero `pcg/minres + ilu0`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use control::{
    build_builtin_case, preflight_analyze, validate_subcase_solve_config, BuiltinModelSpec,
    ConstraintMethod, ControlSession, EntitySelector, ExecutionTier, LinearSolverChoice,
    builtin_operator_registry, MeshArtifact, ModelMutation, OperatorContext,
    PortableExecutor,
    PrecondChoice, StateArtifact, WorkflowNode, WorkflowNodeKind, WorkflowOperator, WorkflowSpec,
    WorkflowValidator, ESTIMATE_STAGE_SYMBOLIC_GRAPH_HEURISTIC, SLOT_MODEL_MESH,
};
use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::session::Budget;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::{
    IdentityPreconditioner, IterativeLinearSolver, LinearOperator, LinearSolver, NumericFactor,
    Preconditioner, SolverCapabilities, SymbolicFactor,
};
use plugin_solvers::FaerLltSolver;

fn cantilever_bdf_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join("solid_cantilever_cord2r_rbe2")
        .join("model.bdf")
}

// ============================================================================
// 1. Structural Sharing `CaseIR.mesh: Arc<MeshIR>` + Memory Accounting + Serde
// ============================================================================

#[test]
fn p1_1_structural_sharing_20_material_mutations_single_mesh_arc_and_cow() {
    let base_case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 8,
        ny: 8,
        e: 210_000.0,
        nu: 0.3,
        traction: 100.0,
        thickness: 1.0,
        units_tag: Some("MPa".to_string()),
    })
    .expect("build 8x8 quad4 model");

    // Verify transparent serde: CaseIR JSON encodes `mesh` directly as a MeshIR object
    // (100% schema-compatible with prior owned MeshIR layout) and round-trips cleanly.
    let json_val = serde_json::to_value(&base_case).expect("serialize CaseIR");
    assert!(json_val["mesh"]["coords"].is_array());
    assert_eq!(json_val["mesh"]["coords"].as_array().unwrap().len(), 81);
    let roundtrip: kits::variational::CaseIR =
        serde_json::from_value(json_val).expect("deserialize CaseIR");
    assert_eq!(roundtrip, base_case);

    // Clone shares the exact same Arc<MeshIR>; calling mesh_mut() performs CoW only on write.
    let mut cow_case = base_case.clone();
    assert!(Arc::ptr_eq(&base_case.mesh, &cow_case.mesh));
    cow_case.mesh_mut().units_tag = Some("SI".to_string());
    assert!(!Arc::ptr_eq(&base_case.mesh, &cow_case.mesh));
    assert_eq!(base_case.mesh.units_tag.as_deref(), Some("MPa"));
    assert_eq!(cow_case.mesh.units_tag.as_deref(), Some("SI"));

    // Apply 20 sequential material mutations in ControlSession -> 21 resident snapshots,
    // ALL sharing the exact same Arc<MeshIR> pointer and counting unique_mesh_arcs == 1!
    let mut session = ControlSession::new(base_case).expect("create session");
    let root_id = session.current_snapshot_id();
    let mem_initial = session.memory_usage();
    assert_eq!(mem_initial.unique_mesh_arcs, 1);
    assert_eq!(mem_initial.unique_case_arcs, 1);
    assert!(mem_initial.snapshot_mesh_bytes > 0);

    let mut leaf_id = root_id;
    for step in 1..=20 {
        let new_e = 210_000.0 + (step as f64) * 5_000.0;
        let (sid, preview) = session
            .apply_mutation(
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("steel"),
                    param: "E".to_string(),
                    value: new_e,
                },
                format!("material mutation #{step}"),
            )
            .expect("apply material mutation");
        assert!(preview.valid);
        assert!(!preview.invalidates_sparsity_pattern);
        leaf_id = sid;
    }

    assert_eq!(session.tree().len(), 21);

    let root_case = session
        .tree()
        .get(root_id)
        .and_then(|n| n.case.as_ref())
        .expect("root case");
    let leaf_case = session
        .tree()
        .get(leaf_id)
        .and_then(|n| n.case.as_ref())
        .expect("leaf case");
    assert!(
        Arc::ptr_eq(&root_case.mesh, &leaf_case.mesh),
        "20 material mutations MUST preserve identical Arc<MeshIR> pointer"
    );
    assert!(!Arc::ptr_eq(root_case, leaf_case));

    // Also check state_bag["model.mesh"] shares the exact same Arc<MeshIR> pointer.
    let root_mesh_art = session
        .tree()
        .get_state_artifact::<MeshArtifact>(root_id, SLOT_MODEL_MESH)
        .expect("root state_bag model.mesh");
    let leaf_mesh_art = session
        .tree()
        .get_state_artifact::<MeshArtifact>(leaf_id, SLOT_MODEL_MESH)
        .expect("leaf state_bag model.mesh");
    assert!(Arc::ptr_eq(root_mesh_art.mesh(), leaf_mesh_art.mesh()));
    assert!(Arc::ptr_eq(root_mesh_art.mesh(), &root_case.mesh));

    let mem_after = session.memory_usage();
    assert_eq!(mem_after.resident_snapshots, 21);
    assert_eq!(
        mem_after.unique_mesh_arcs, 1,
        "20 material mutations on a mesh must count exactly 1 unique Arc<MeshIR>"
    );
    assert_eq!(
        mem_after.snapshot_mesh_bytes, mem_initial.snapshot_mesh_bytes,
        "Mesh bytes must remain constant across non-mesh mutations"
    );
    assert_eq!(mem_after.unique_case_arcs, 21);
    assert_eq!(
        mem_after.unique_artifact_arcs, 0,
        "MeshArtifact in state_bag must not be double-counted as a separate custom artifact"
    );
}

// ============================================================================
// 2. Pure Algebraic Solver Protocols Elevated to `kits::algebra`
// ============================================================================

#[test]
fn p1_2_kits_algebra_decoupled_from_variational() {
    // Exercise LinearOperator, Preconditioner, IdentityPreconditioner, LinearSolver,
    // SymbolicFactor, NumericFactor, IterativeLinearSolver, and SolverCapabilities
    // strictly via `kits::algebra` (no `kits::variational` import needed!).
    let mat = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 4.0), (1, 0, 1.0), (1, 1, 3.0)],
    )
    .expect("2x2 SPD CSC");

    let op: &dyn LinearOperator = &mat;
    assert_eq!(op.nrows(), 2);
    assert_eq!(op.ncols(), 2);
    let mut y = [0.0; 2];
    op.apply(&[1.0, 2.0], &mut y).expect("spmv via LinearOperator");
    assert!((y[0] - 6.0).abs() < 1e-14);
    assert!((y[1] - 7.0).abs() < 1e-14);

    let mut id_precond = IdentityPreconditioner;
    assert!(id_precond.is_spd());
    id_precond.setup(op).expect("identity setup");
    let mut z = [0.0; 2];
    id_precond.apply(&[3.0, -5.0], &mut z).expect("identity apply");
    assert_eq!(z, [3.0, -5.0]);

    let solver = FaerLltSolver::default();
    let solver_ref: &dyn LinearSolver = &solver;
    let desc = solver_ref.descriptor();
    let cap: &SolverCapabilities = desc
        .solver_capability
        .as_ref()
        .expect("FaerLltSolver declares SolverCapabilities");
    assert!(!cap.is_iterative);

    let versions = VersionChain::new();
    let sym: Box<dyn SymbolicFactor> = solver_ref
        .analyze(&mat.pattern(), versions.pattern)
        .expect("analyze");
    let num: Box<dyn NumericFactor> = solver_ref
        .factorize(sym.as_ref(), &mat, versions.numeric)
        .expect("factorize");
    let mut x = [0.0; 2];
    num.solve(&[6.0, 7.0], &mut x).expect("solve");
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);

    // Ensure IterativeLinearSolver trait object is also accessible from `kits::algebra`.
    let pcg = plugin_solvers::KrystPcgSolver::default();
    let iter_solver: &dyn IterativeLinearSolver = &pcg;
    let mut x_iter = [0.0; 2];
    let stats = iter_solver
        .solve(op, Some(&id_precond), &[6.0, 7.0], &mut x_iter, 1e-12, 50)
        .expect("pcg solve");
    assert!(stats.converged);
    assert!((x_iter[0] - 1.0).abs() < 1e-10);
    assert!((x_iter[1] - 2.0).abs() < 1e-10);
}

// ============================================================================
// 3. Generic Non-FEM `StateArtifact` + `StateBag` on `SnapshotNode` & Rollback
// ============================================================================

/// Mock FDM/FVM structured grid artifact proving non-FEM domains plug straight into `SnapshotTree`.
#[derive(Debug, Clone)]
struct StructuredGridArtifact {
    nx: usize,
    ny: usize,
    dx: f64,
    temperature: Vec<f64>,
}

impl StateArtifact for StructuredGridArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.structured_grid_2d"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.temperature.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[test]
fn p1_3_custom_non_fem_state_artifact_memory_accounting_and_rollback() {
    let base_case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 2,
        ny: 2,
        e: 1000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .expect("build base case");

    let mut session = ControlSession::new(base_case).expect("create session");
    let snap0 = session.current_snapshot_id();

    let grid_v1 = Arc::new(StructuredGridArtifact {
        nx: 32,
        ny: 32,
        dx: 0.05,
        temperature: vec![300.0; 32 * 32],
    });
    let expected_v1_bytes = grid_v1.memory_bytes();
    session
        .insert_state_artifact("fdm.thermal_grid", Arc::clone(&grid_v1))
        .expect("attach fdm artifact to root");

    let mem0 = session.memory_usage();
    assert_eq!(mem0.unique_artifact_arcs, 1);
    assert_eq!(mem0.snapshot_artifact_bytes, expected_v1_bytes);

    // Forking inherits the exact same Arc<StructuredGridArtifact> zero-copy (still counted ONCE!).
    let snap1 = session
        .fork(snap0, "fdm_step_1", "fork before FDM update")
        .expect("fork");
    let mem1 = session.memory_usage();
    assert_eq!(mem1.unique_artifact_arcs, 1);
    assert_eq!(mem1.snapshot_artifact_bytes, expected_v1_bytes);

    // Replace slot on child snapshot with a new CoW artifact -> counted as 2 unique artifacts!
    let grid_v2 = Arc::new(StructuredGridArtifact {
        nx: 32,
        ny: 32,
        dx: 0.05,
        temperature: vec![450.0; 32 * 32],
    });
    session
        .insert_state_artifact("fdm.thermal_grid", Arc::clone(&grid_v2))
        .expect("update fdm artifact on child");

    let mem2 = session.memory_usage();
    assert_eq!(mem2.unique_artifact_arcs, 2);
    assert_eq!(mem2.snapshot_artifact_bytes, expected_v1_bytes * 2);
    assert_eq!(
        session
            .get_state_artifact::<StructuredGridArtifact>("fdm.thermal_grid")
            .unwrap()
            .temperature[0],
        450.0
    );

    // Rollback to snap0 restores grid_v1 cleanly!
    session.rollback(snap0).expect("rollback to snap0");
    assert_eq!(session.current_snapshot_id(), snap0);
    let restored = session
        .get_state_artifact::<StructuredGridArtifact>("fdm.thermal_grid")
        .expect("restored fdm artifact");
    assert_eq!(restored.nx, 32);
    assert_eq!(restored.ny, 32);
    assert!((restored.dx - 0.05).abs() < 1e-15);
    assert_eq!(restored.temperature[0], 300.0);

    // Child snapshot snap1 still keeps grid_v2 untouched!
    let child_art = session
        .tree()
        .get_state_artifact::<StructuredGridArtifact>(snap1, "fdm.thermal_grid")
        .expect("child fdm artifact");
    assert_eq!(child_art.temperature[0], 450.0);
}

// ============================================================================
// 4. Open `WorkflowNodeKind::OpInvocation` + Dynamic `OperatorRegistry`
// ============================================================================

/// Custom non-FEM FDM heat-diffusion step operator registered dynamically in `OperatorRegistry`.
struct MockFdmDiffuseOp;

impl WorkflowOperator for MockFdmDiffuseOp {
    fn op_id(&self) -> &str {
        "fdm.diffuse_step"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let nx = ctx.params.get("nx").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let t_init = ctx
            .params
            .get("t_init")
            .and_then(|v| v.as_f64())
            .unwrap_or(300.0);
        let delta_t = ctx
            .params
            .get("delta_t")
            .and_then(|v| v.as_f64())
            .unwrap_or(10.0);
        let out_slot = ctx
            .outputs
            .get("grid")
            .cloned()
            .unwrap_or_else(|| "fdm.grid".to_string());

        let grid = Arc::new(StructuredGridArtifact {
            nx,
            ny: nx,
            dx: 1.0 / (nx as f64),
            temperature: vec![t_init + delta_t; nx * nx],
        });
        let bytes = grid.memory_bytes();
        ctx.state_bag.insert(out_slot.clone(), grid);

        Ok(serde_json::json!({
            "slot": out_slot,
            "cells": nx * nx,
            "t_final": t_init + delta_t,
            "memory_bytes": bytes,
        }))
    }
}

#[test]
fn p1_4_dynamic_op_invocation_registry_validation_and_portable_execution() {
    // (a) Register custom FDM operator dynamically and execute a pure non-FEM Portable workflow!
    let mut op_registry = builtin_operator_registry();
    op_registry
        .register(Arc::new(MockFdmDiffuseOp))
        .expect("register fdm.diffuse_step");

    let mut wf = WorkflowSpec::new("fdm_dynamic_workflow", ExecutionTier::Portable);
    wf.push_node(WorkflowNode::new(
        "diffuse_1",
        WorkflowNodeKind::OpInvocation {
            op_id: "fdm.diffuse_step".to_string(),
            inputs: BTreeMap::new(),
            params: serde_json::json!({ "nx": 16, "t_init": 300.0, "delta_t": 25.0 }),
            outputs: BTreeMap::from([("grid".to_string(), "fdm.temp_field".to_string())]),
        },
    ));
    wf.push_node(
        WorkflowNode::new(
            "echo_audit",
            WorkflowNodeKind::OpInvocation {
                op_id: "core.echo".to_string(),
                inputs: BTreeMap::from([("grid".to_string(), "fdm.temp_field".to_string())]),
                params: serde_json::json!({ "tag": "fdm_step_done" }),
                outputs: BTreeMap::new(),
            },
        )
        .depends_on("diffuse_1"),
    );

    // JSON round-trip of frozen Portable workflow containing OpInvocation nodes.
    let json = wf.to_json_pretty().expect("serialize workflow");
    let reloaded = WorkflowSpec::from_json(&json).expect("deserialize workflow");

    let validator = WorkflowValidator::new().with_operator_registry(&op_registry);
    let val_rep = validator.validate(&reloaded).expect("validate dynamic workflow");
    assert!(val_rep.portable_ready);
    assert_eq!(val_rep.topological_order, vec!["diffuse_1", "echo_audit"]);

    let executor = PortableExecutor::with_operator_registry(op_registry);
    let run_rep = executor
        .execute(&reloaded, None, None)
        .expect("execute dynamic workflow");
    assert_eq!(run_rep.executed_nodes, vec!["diffuse_1", "echo_audit"]);
    assert_eq!(run_rep.op_outputs["diffuse_1"]["cells"], 256);
    assert_eq!(run_rep.op_outputs["diffuse_1"]["t_final"], 325.0);
    assert_eq!(
        run_rep.op_outputs["echo_audit"]["params"]["tag"],
        "fdm_step_done"
    );

    let stored_grid = run_rep
        .state_bag
        .get::<StructuredGridArtifact>("fdm.temp_field")
        .expect("fdm artifact stored in run_rep.state_bag");
    assert_eq!(stored_grid.nx, 16);
    assert_eq!(stored_grid.temperature[0], 325.0);

    // (b) Unknown op_id MUST be rejected cleanly by WorkflowValidator (and PortableExecutor)!
    let mut bad_wf = WorkflowSpec::new("unknown_op_workflow", ExecutionTier::Portable);
    bad_wf.push_node(WorkflowNode::new(
        "mystery_node",
        WorkflowNodeKind::OpInvocation {
            op_id: "mpm.nonexistent_operator".to_string(),
            inputs: BTreeMap::new(),
            params: serde_json::json!({}),
            outputs: BTreeMap::new(),
        },
    ));
    let default_validator = WorkflowValidator::new();
    let err = default_validator
        .validate(&bad_wf)
        .expect_err("unknown op_id must be rejected");
    assert_eq!(err.code.as_str(), "NON_PORTABLE_WORKFLOW");
    assert!(err.message.contains("mpm.nonexistent_operator"));

    let default_exec = PortableExecutor::new();
    let exec_err = default_exec
        .execute(&bad_wf, None, None)
        .expect_err("executor must reject unknown op_id");
    assert_eq!(exec_err.code.as_str(), "NON_PORTABLE_WORKFLOW");

    // (c) Built-in `control.preflight` dynamic operator works inside a FEM Portable workflow!
    let mut fem_wf = WorkflowSpec::new("fem_with_preflight_op", ExecutionTier::Portable);
    fem_wf.push_node(WorkflowNode::new(
        "build",
        WorkflowNodeKind::BuildBuiltinModel {
            spec: BuiltinModelSpec::UniaxialQuad4 {
                length: 1.0,
                nx: 2,
                ny: 2,
                e: 1000.0,
                nu: 0.3,
                traction: 10.0,
                thickness: 1.0,
                units_tag: Some("SI".to_string()),
            },
        },
    ));
    fem_wf.push_node(
        WorkflowNode::new(
            "preflight",
            WorkflowNodeKind::OpInvocation {
                op_id: "control.preflight".to_string(),
                inputs: BTreeMap::new(),
                params: serde_json::json!({}),
                outputs: BTreeMap::new(),
            },
        )
        .depends_on("build"),
    );
    let fem_rep = default_exec
        .execute(&fem_wf, None, None)
        .expect("execute fem + control.preflight");
    assert_eq!(fem_rep.op_outputs["preflight"]["summary"]["num_dofs"], 18);
}

// ============================================================================
// 5. Auto-Solve Preflight & 100% Validator-Consistent Compatible Knob Menu
// ============================================================================

#[test]
fn p1_5_preflight_accurate_summary_memory_band_and_validator_consistent_recipes() {
    // (a) Real BDF cantilever model with CORD2R local frames + RBE2 (MPC) + 2 subcases.
    let (bdf_case, _rep) = import_deck_path(
        &cantilever_bdf_path(),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .expect("import cantilever BDF");

    let budget = Budget::default();
    let report = preflight_analyze(&bdf_case, &budget);

    assert_eq!(report.summary.num_nodes, 13);
    assert_eq!(report.summary.num_elements, 2);
    assert!(report.summary.num_dofs >= 36);
    assert_eq!(report.summary.num_subcases, 2);
    assert!(report.summary.has_local_frames, "BDF has CORD2R local frames");
    assert!(report.summary.has_mpc_or_rbe, "BDF has RBE2 MPC constraints");
    assert!(!report.summary.has_springs_or_bushings);
    assert!(!report.summary.has_thermal_loads);

    // Explicit estimation stage & ordered uncertainty band.
    assert_eq!(
        report.memory_estimate.estimate_stage,
        ESTIMATE_STAGE_SYMBOLIC_GRAPH_HEURISTIC
    );
    assert!(report.memory_estimate.estimated_stiffness_bytes > 0);
    assert!(
        report.memory_estimate.estimated_direct_factor_bytes_low
            >= report.memory_estimate.estimated_stiffness_bytes
    );
    assert!(
        report.memory_estimate.estimated_direct_factor_bytes_high
            >= report.memory_estimate.estimated_direct_factor_bytes_low
    );
    assert!(report.memory_estimate.fits_budget);
    assert!(!report.memory_estimate.uncertainty_note.is_empty());

    // Compatible recipe menu invariants:
    // 1. Non-empty and includes recommended_recipe.
    assert!(!report.compatible_recipes.is_empty());
    assert!(report.recommended_recipe.recommended);
    assert!(validate_subcase_solve_config(&report.recommended_recipe.config).is_ok());

    // 2. EVERY single recipe MUST pass the SINGLE shared `validate_subcase_solve_config` validator!
    for r in &report.compatible_recipes {
        assert!(
            validate_subcase_solve_config(&r.config).is_ok(),
            "Recipe '{}' in compatible_recipes failed validate_subcase_solve_config!",
            r.recipe_id
        );
        // Explicitly assert forbidden combinations NEVER appear:
        assert!(
            !(matches!(r.constraint_method, ConstraintMethod::Lagrange) && r.enable_auto_spc),
            "Lagrange + AutoSPC MUST NEVER appear in compatible_recipes!"
        );
        assert!(
            !(matches!(r.constraint_method, ConstraintMethod::Lagrange)
                && matches!(
                    r.solver,
                    LinearSolverChoice::FaerLlt | LinearSolverChoice::Pcg { .. }
                )),
            "Lagrange + faer_llt / PCG MUST NEVER appear in compatible_recipes!"
        );
        assert!(
            !(matches!(
                r.solver,
                LinearSolverChoice::Pcg {
                    precond: PrecondChoice::Ilu0,
                    ..
                } | LinearSolverChoice::Minres {
                    precond: PrecondChoice::Ilu0,
                    ..
                }
            )),
            "PCG/MINRES + non-SPD ILU(0) MUST NEVER appear in compatible_recipes!"
        );
    }

    // Also verify `validate_subcase_solve_config` itself directly rejects Lagrange + faer_llt!
    let bad_lag_llt = control::SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        solver: LinearSolverChoice::FaerLlt,
        enable_auto_spc: false,
        ..control::SubcaseSolveConfig::default()
    };
    let err = validate_subcase_solve_config(&bad_lag_llt)
        .expect_err("Lagrange + faer_llt must be rejected by shared validator");
    assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

    // Ensure valid Lagrange + faer_lu (AutoSPC=false) IS present in compatible_recipes!
    assert!(report.compatible_recipes.iter().any(|r| {
        matches!(r.constraint_method, ConstraintMethod::Lagrange)
            && matches!(r.solver, LinearSolverChoice::FaerLu)
            && !r.enable_auto_spc
    }));

    // (b) Session::preflight() matches preflight_analyze and respects PARAM,AUTOSPC,YES + tight memory budget!
    let mut autospc_case = bdf_case;
    autospc_case.auto_spc = Some(true);
    let session = ControlSession::new(autospc_case).expect("create session");
    let sess_rep = session.preflight().expect("session preflight");
    assert!(sess_rep.summary.has_auto_spc_param);
    assert!(
        sess_rep.recommended_recipe.enable_auto_spc,
        "Recommended recipe should enable AutoSPC when PARAM,AUTOSPC,YES is set"
    );
    assert!(matches!(
        sess_rep.recommended_recipe.constraint_method,
        ConstraintMethod::Elimination
    ));

    // Tight budget (0 MB -> 0 bytes) triggers fits_budget == false and recommends iterative PCG!
    let tight_budget = Budget {
        max_memory_mb: Some(0),
        ..Budget::default()
    };
    let tight_rep = preflight_analyze(session.current_case().unwrap(), &tight_budget);
    assert!(!tight_rep.memory_estimate.fits_budget);
    assert!(matches!(
        tight_rep.recommended_recipe.solver,
        LinearSolverChoice::Pcg { .. }
    ));
}
