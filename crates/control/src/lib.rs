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

pub mod domain_adapter;
pub mod error;
pub mod evaluation;
pub mod mutation;
pub mod preflight;
pub mod registry;
pub mod snapshot;
pub mod solver_runner;
pub mod state_bag;
pub mod workflow;

pub use domain_adapter::{
    DomainAdapter, DomainAdapterRegistry, DomainCatalog, DomainEntityEntry, DomainMutationPreview,
    DomainSnapshotNode, DomainTransactionSession, FemCaseArtifact, FemDomainAdapter,
    GenericMutation, MutationDiff, StateDiff, SLOT_FEM_CASE,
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
pub use solver_runner::{
    build_default_plugin_registry, run_sol101, run_sol103, run_sol105,
    validate_subcase_solve_config, verify_subcase_physics, ConstraintMethod, LinearSolverChoice,
    NumericCacheKey, PrecondChoice, RecoveredEigenMode, Sol101RunResult, Sol103Config,
    Sol103RunResult, Sol103SubcaseResult, Sol105Config, Sol105RunResult, Sol105SubcaseResult,
    SolverCache, SolverCacheStats, SubcaseResult, SubcaseSolveConfig, SymbolicCacheKey,
};
pub use state_bag::{MeshArtifact, StateArtifact, StateBag, SLOT_MODEL_MESH};
pub use workflow::{
    build_builtin_case, BuiltinEchoOperator, BuiltinModelSpec, BuiltinPreflightOperator,
    ExecutionTier, OperatorContext, OperatorRegistry, PortableExecutor, SourceLocation,
    WorkflowExportFormat, WorkflowNode, WorkflowNodeKind, WorkflowOperator, WorkflowRunReport,
    WorkflowSpec, WorkflowValidationReport, WorkflowValidator,
};

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
