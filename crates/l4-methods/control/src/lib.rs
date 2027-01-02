//! Unified control-plane engine (M4 + M6):
//! - Git-style `SnapshotTree` & `ControlSession` with deduplicated memory governance,
//!   rebuildable-cache-first eviction, and lossless disk spilling via `DirectoryCheckpointStore`
//! - `EntityRegistry` (auto-ingesting `$ HMNAME` / `$ ANSA_NAME`) & compact low-token `ModelCatalog`
//! - Declarative strong-typed `ModelMutation`, `preview_mutation`, transactional `apply_mutation`,
//!   and `diff_snapshots`
//! - Full-context `evaluate_target` (strictly validating units, frame, subcase/step, location,
//!   component order, smoothing mode, and property group) & parallel `batch_evaluate` (`TrialTable`)
//! - Built-in SOL 101 runner with version-keyed `SolverCache`
//! - M6 `ExecutionTier` (`Eager`/`Traceable`/`Portable`), `WorkflowSpec`, `WorkflowValidator`,
//!   and pure-Rust `PortableExecutor` for Python-free replay.

pub mod advanced_solvers;
pub mod domain_adapter;
pub mod error;
pub mod evaluation;
pub mod fem_nonlinear;
pub mod mutation;
pub mod preflight;
pub mod profiling;
pub mod registry;
pub mod snapshot;
pub mod sol_ops;
pub mod solver_runner;
pub mod state_bag;
pub mod workflow;

pub use advanced_solvers::{
    run_explicit_springback, solve_coupled_thermo_plastic, solve_nonlinear_dynamic,
    CoupledThermoPlasticRequest, CoupledThermoPlasticStepSummary, CoupledThermoPlasticSummary,
    ExplicitSpringbackRequest, ExplicitSpringbackSummary, NonlinearDynamicRequest,
    NonlinearDynamicSummary,
};
pub use domain_adapter::{
    default_domain_adapter_registry, DomainAdapter, DomainAdapterRegistry, DomainCatalog,
    DomainEntityEntry, DomainMutationPreview, DomainSnapshotNode, DomainTransactionSession,
    FemCaseArtifact, FemDomainAdapter, FemMutationExt, GenericMutation, MutationDiff, StateDiff,
    SLOT_FEM_CASE,
};
pub use error::{control_error, control_error_code, DOMAIN_CONTROL};
pub use evaluation::{
    evaluate_target, evaluate_target_for_step, BatchCandidate, BatchTrialRow, DeviationDirection,
    EvaluationContext, GoldenTarget, QuantityEvalReport, QuantityTarget, SmoothingMode,
    TargetEvalReport, TargetSample, ToleranceSpec, ToleranceTier, TopDeviation, TrialStatus,
    TrialTable,
};
pub use mutation::{
    apply_case_mutation, diff_subcase_results, preview_case_mutation, ModelMutation,
    MutationDiffEntry, MutationPreview, MutationWarning, SnapshotDiff, WarningSeverity,
};
pub use profiling::{ControlProfileGuard, ControlProfiler};
pub use preflight::{
    preflight_analyze, PreflightMemoryEstimate, PreflightModelSummary, PreflightReport,
    RecipeOption, ESTIMATE_STAGE_SYMBOLIC_GRAPH_HEURISTIC,
};
pub use registry::{
    BoundaryCatalogEntry, BoundingBox, EntityKind, EntityRecord, EntityRegistry, EntitySelector,
    LoadCatalogEntry, MaterialCatalogEntry, ModelCatalog, PropertyCatalogEntry, RegionCatalogEntry,
    SubcaseCatalogEntry,
};
pub use snapshot::{
    batch_evaluate, diff_snapshots, preview_mutation, BranchOutcome, BranchSpec, ControlSession,
    FailedAttemptSummary, MemoryUsageReport, RaceParallelReport, SnapshotNode,
    SnapshotStorageState, SnapshotTree,
};
pub use fem_nonlinear::{
    build_builtin_drucker_prager_case, build_newton_config_kernel,
    build_sol106_linear_solver_kernel, compute_case_anchor_versions,
    effective_sol106_thread_budget, run_sol106_incremental, FemNonlinearEvaluator, FemTrialHandle,
    RecoveredSol106Fields, Sol106Config, Sol106IncrementSummary, Sol106RunResult,
};
pub use sol_ops::{
    register_builtin_sol_operators, resolve_subcase_iterations, ActiveSubcaseArtifact,
    AlgebraicSystemArtifact, AttemptIdArtifact, BaseDirArtifact, EigenSolutionArtifact,
    FemApplyNodalTemperatureOperator, FieldBufferArtifact, LinearSolutionArtifact, MatrixArtifact,
    NumericFactorArtifact, PhysicalSystemArtifact, PointCloudFieldArtifact, PrecondSetupOperator,
    PreconditionerArtifact, RecoveredDisplacementArtifact, ReducedSystemArtifact,
    SmoothedStressArtifact, SolverAnalyzeOperator, SolverAutoOperator, SolverFactorizeOperator,
    SolverIterativeOperator, SolverLinearOperator, SolverPlanArtifact, SolverSelectOperator,
    SolverSolveOperator, SymbolicFactorArtifact, TransferMapFieldOperator,
    Sol101AccumulatorArtifact, Sol101OverrideConfigsArtifact,
    Sol101ResultArtifact, Sol103AccumulatorArtifact, Sol103ConfigArtifact, Sol103ResultArtifact,
    Sol105AccumulatorArtifact, Sol105ConfigArtifact, Sol105PreloadCacheArtifact,
    Sol105ResultArtifact, Sol106ConfigArtifact, Sol106ResultArtifact, Sol108AccumulatorArtifact,
    Sol108ConfigArtifact, Sol108ResultArtifact, Sol109AccumulatorArtifact, Sol109ConfigArtifact,
    Sol109ResultArtifact, Sol111AccumulatorArtifact, Sol111ConfigArtifact, Sol111ResultArtifact,
    Sol112AccumulatorArtifact, Sol112ConfigArtifact, Sol112ResultArtifact, DynamicLoadArtifact,
    TransientLoadArtifact, SubcaseResultArtifact, SLOT_ACTIVE_SUBCASE,
    SLOT_EXPORT_VTU_REPORT, SLOT_SOL101_ACCUMULATOR, SLOT_SOL101_ATTEMPT_ID,
    SLOT_SOL101_OVERRIDE_CONFIGS, SLOT_SOL101_RESULT, SLOT_SOL101_SMOOTHED,
    SLOT_SOL103_ACCUMULATOR, SLOT_SOL103_CONFIG_OVERRIDE, SLOT_SOL103_RESULT,
    SLOT_SOL105_ACCUMULATOR, SLOT_SOL105_CONFIG_OVERRIDE, SLOT_SOL105_PRELOAD_CACHE,
    SLOT_SOL105_RESULT, SLOT_SOL106_CONFIG_OVERRIDE, SLOT_SOL106_RESULT, SLOT_SOL108_ACCUMULATOR,
    SLOT_SOL108_CONFIG_OVERRIDE, SLOT_SOL108_RESULT, SLOT_SOL109_ACCUMULATOR,
    SLOT_SOL109_CONFIG_OVERRIDE, SLOT_SOL109_RESULT, SLOT_SOL111_ACCUMULATOR,
    SLOT_SOL111_CONFIG_OVERRIDE, SLOT_SOL111_RESULT, SLOT_SOL112_ACCUMULATOR,
    SLOT_SOL112_CONFIG_OVERRIDE, SLOT_SOL112_RESULT, SLOT_WORKFLOW_BASE_DIR,
};
pub use solver_runner::{
    build_default_plugin_registry, run_sol101, run_sol103, run_sol105,
    validate_subcase_solve_config, verify_subcase_physics, ConstraintMethod, FreqResponsePoint,
    FreqResponseSubcaseResult, LinearSolverChoice, NumericCacheKey, PrecondChoice,
    RecoveredEigenMode, Sol101RunResult, Sol103Config, Sol103RunResult, Sol103SubcaseResult,
    Sol105Config, Sol105RunResult, Sol105SubcaseResult, Sol108Config, Sol108RunResult,
    Sol109Config, Sol109RunResult, Sol111Config, Sol111RunResult, Sol112Config, Sol112RunResult,
    SolverCache, SolverCacheStats, SubcaseResult, SubcaseSolveConfig, SymbolicCacheKey,
    TransientStepPoint, TransientSubcaseResult,
};
pub use state_bag::{MeshArtifact, StateArtifact, StateBag, SLOT_MODEL_MESH};
pub use workflow::{
    build_builtin_case, builtin_operator_registry, builtin_sol_workflow,
    builtin_sol_workflow_with_subcases, BuiltinEchoOperator, BuiltinModelSpec,
    BuiltinPreflightOperator, ExecutionTier, OperatorContext, OperatorRegistry, PortableExecutor,
    SourceLocation, WorkflowExportFormat, WorkflowNode, WorkflowNodeKind, WorkflowOperator,
    WorkflowRunReport, WorkflowSpec, WorkflowValidationReport, WorkflowValidator,
    SOL_101_WORKFLOW_JSON, SOL_103_WORKFLOW_JSON, SOL_105_WORKFLOW_JSON, SOL_106_WORKFLOW_JSON,
    SOL_108_WORKFLOW_JSON, SOL_109_WORKFLOW_JSON, SOL_111_WORKFLOW_JSON, SOL_112_WORKFLOW_JSON,
};

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
