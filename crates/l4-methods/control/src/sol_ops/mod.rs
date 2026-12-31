//! Fine-grained registered SOL operators (`OperatorRegistry`) operating on `StateBag`,
//! `SolverCache`, and transactional `attempt_id` across ALL 4 implemented SOLs
//! (`SOL 101`, `SOL 103`, `SOL 105`, `SOL 106`) (§8.5).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::{NumericVersion, PatternVersion, VersionChain};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, KernelResult};
use kits::algebra::{LinearSolver, NumericFactor, Preconditioner, SymbolicFactor};
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use kits::time::{run_step_chunk, ChunkConfig, StepMetrics, StopCondition, TimeStepper};
use fem_ir::{
    compute_support_reactions, ConstraintRowKind, ConstraintSet, DofKind, IndependentLoadCase,
    PhysicalSystem, PropertyId, RecoveryStack, ReducedSystem, ResultKey, ResultSink, SystemPass,
    SystemSolution, Tload1, Tload2, UndoPayload, UndoToken,
};
use plugin_fem::{
    smooth_nodal_stresses, ExtraNeumannLoads, InternalForceRecovery, SmoothingConfig,
    SmoothingMethod,
};
use plugin_io::{smooth_element_field_per_property, VtuPvdConfig, VtuPvdSink, LOC_NODE_SMOOTHED};
use plugin_solvers::{
    auto_solve_csc, select_solver_for_matrix, AutoSpcPass, SOLVER_COMPLEX_DIRECT_ID,
    ComplexSolverConfig, EigenConfig, EigenNormalization, EigenSolution, EigenTarget, EigenWindow,
    EliminationConstraintPass, EquilibrationScalingPass, ExpandSymmetryPass, SelectionHints,
    SolverOptions, SolverPlan, solvers, SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID,
    LagrangeConstraintPass, LocalFrameRotationPass, PenaltyConstraintPass, ReorderingPass,
    SOLVER_EIGEN_LANCZOS_ID, SpcEliminationPass,
};

use crate::error::{control_error, control_error_code};
use crate::fem_nonlinear::{run_sol106_bounded, Sol106Config, Sol106RunResult};
use crate::solver_runner::{
    build_complex_nodal_fields, build_fem_assembler, build_nodal_vector_field, build_preconditioner,
    build_reduced_nodal_blocks, build_stress_and_strain_fields, cached_default_plugin_registry,
    compute_case_equilibrium, constraint_structure_signature, map_norm_spec, remap_dof_vector,
    resolve_eigen_method, resolve_subcases_to_run, solve_reduced_system,
    validate_subcase_solve_config, verify_subcase_physics, CachedFactorization, ConstraintMethod,
    FreqResponsePoint, FreqResponseSubcaseResult, LinearSolverChoice, NumericCacheKey,
    PrecondChoice, RecoveredEigenMode, Sol101RunResult, Sol103Config, Sol103RunResult,
    Sol103SubcaseResult, Sol105Config, Sol105RunResult, Sol105SubcaseResult, Sol108Config,
    Sol108RunResult, Sol109Config, Sol109RunResult, Sol111Config, Sol111RunResult, Sol112Config,
    Sol112RunResult, SubcaseResult, SubcaseSolveConfig, SymbolicCacheKey, TransientStepPoint,
    TransientSubcaseResult,
};
use crate::state_bag::StateArtifact;
use crate::workflow::{OperatorContext, OperatorRegistry, WorkflowOperator};

// ============================================================================
// Standard `StateBag` Slot Constants
// ============================================================================

pub const SLOT_WORKFLOW_BASE_DIR: &str = "workflow.base_dir";
pub const SLOT_ACTIVE_SUBCASE: &str = "sol.active_subcase";

pub const SLOT_SOL101_OVERRIDE_CONFIGS: &str = "sol101.override_configs";
pub(crate) const SLOT_NONSTATIC_ATTEMPT_ID: &str = "control.nonstatic_attempt_id";
pub const SLOT_SOL101_ATTEMPT_ID: &str = "sol101.attempt_id";
pub const SLOT_SOL101_ACCUMULATOR: &str = "sol101.accumulator";
pub const SLOT_SOL101_RESULT: &str = "sol101.result";
pub const SLOT_SOL101_SMOOTHED: &str = "sol101.smoothed";

pub const SLOT_SOL103_CONFIG_OVERRIDE: &str = "sol103.config_override";
pub const SLOT_SOL103_ACCUMULATOR: &str = "sol103.accumulator";
pub const SLOT_SOL103_RESULT: &str = "sol103.result";

pub const SLOT_SOL105_CONFIG_OVERRIDE: &str = "sol105.config_override";
pub const SLOT_SOL105_PRELOAD_CACHE: &str = "sol105.preload_cache";
pub const SLOT_SOL105_ACCUMULATOR: &str = "sol105.accumulator";
pub const SLOT_SOL105_RESULT: &str = "sol105.result";

pub const SLOT_SOL106_CONFIG_OVERRIDE: &str = "sol106.config_override";
pub const SLOT_SOL106_RESULT: &str = "sol106.result";

pub const SLOT_SOL108_CONFIG_OVERRIDE: &str = "sol108.config_override";
pub const SLOT_SOL108_ACCUMULATOR: &str = "sol108.accumulator";
pub const SLOT_SOL108_RESULT: &str = "sol108.result";

pub const SLOT_SOL111_CONFIG_OVERRIDE: &str = "sol111.config_override";
pub const SLOT_SOL111_ACCUMULATOR: &str = "sol111.accumulator";
pub const SLOT_SOL111_RESULT: &str = "sol111.result";

pub const SLOT_SOL109_CONFIG_OVERRIDE: &str = "sol109.config_override";
pub const SLOT_SOL109_ACCUMULATOR: &str = "sol109.accumulator";
pub const SLOT_SOL109_RESULT: &str = "sol109.result";

pub const SLOT_SOL112_CONFIG_OVERRIDE: &str = "sol112.config_override";
pub const SLOT_SOL112_ACCUMULATOR: &str = "sol112.accumulator";
pub const SLOT_SOL112_RESULT: &str = "sol112.result";

pub const SLOT_EXPORT_VTU_REPORT: &str = "io.export_vtu_report";

// ============================================================================
// Domain `StateArtifact`s Flowing Between Registered Fine-Grained Operators
// ============================================================================

/// Base directory carried inside `StateBag` for resolving relative VTU export paths.
#[derive(Debug, Clone)]
pub struct BaseDirArtifact(pub PathBuf);

impl StateArtifact for BaseDirArtifact {
    fn type_tag(&self) -> &'static str {
        "workflow.base_dir"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Active subcase iteration state populated by `ForEachSubcase` (or Python Eager).
#[derive(Debug, Clone)]
pub struct ActiveSubcaseArtifact {
    pub subcase_id: u32,
    pub load_case: IndependentLoadCase,
    pub preload_load_case: Option<IndependentLoadCase>,
    pub attempt_id: u64,
    pub start_instant: Instant,
}

impl StateArtifact for ActiveSubcaseArtifact {
    fn type_tag(&self) -> &'static str {
        "sol.active_subcase"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional per-subcase SOL 101 config overrides injected by `ControlSession::solve_sol101_with_configs`.
#[derive(Debug, Clone)]
pub struct Sol101OverrideConfigsArtifact {
    pub configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub strict_override: bool,
}

impl StateArtifact for Sol101OverrideConfigsArtifact {
    fn type_tag(&self) -> &'static str {
        "sol101.override_configs"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.configs.len() * std::mem::size_of::<SubcaseSolveConfig>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Monotonic `attempt_id` allocated for a transactional SOL 101 execution.
#[derive(Debug, Clone)]
pub struct AttemptIdArtifact {
    pub attempt_id: u64,
    pub start_instant: Instant,
}

impl StateArtifact for AttemptIdArtifact {
    fn type_tag(&self) -> &'static str {
        "sol101.attempt_id"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol103Config` override injected by `ControlSession::solve_sol103`.
#[derive(Debug, Clone)]
pub struct Sol103ConfigArtifact(pub Sol103Config);

impl StateArtifact for Sol103ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol103.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol105Config` override injected by `ControlSession::solve_sol105`.
#[derive(Debug, Clone)]
pub struct Sol105ConfigArtifact(pub Sol105Config);

impl StateArtifact for Sol105ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol105.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol106Config` override injected by `ControlSession::solve_sol106`.
#[derive(Debug, Clone)]
pub struct Sol106ConfigArtifact(pub Sol106Config);

impl StateArtifact for Sol106ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol106.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol108Config` override injected by `ControlSession::solve_sol108`.
#[derive(Debug, Clone)]
pub struct Sol108ConfigArtifact(pub Sol108Config);

impl StateArtifact for Sol108ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol108.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol111Config` override injected by `ControlSession::solve_sol111`.
#[derive(Debug, Clone)]
pub struct Sol111ConfigArtifact(pub Sol111Config);

impl StateArtifact for Sol111ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol111.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol109Config` override injected by `ControlSession::solve_sol109`.
#[derive(Debug, Clone)]
pub struct Sol109ConfigArtifact(pub Sol109Config);

impl StateArtifact for Sol109ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol109.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Optional `Sol112Config` override injected by `ControlSession::solve_sol112`.
#[derive(Debug, Clone)]
pub struct Sol112ConfigArtifact(pub Sol112Config);

impl StateArtifact for Sol112ConfigArtifact {
    fn type_tag(&self) -> &'static str {
        "sol112.config_override"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Time-dependent transient load definition produced by `fem.assemble_transient_load`.
#[derive(Debug, Clone)]
pub struct TransientLoadArtifact {
    pub subcase_id: u32,
    pub segments: Vec<(usize, f64, usize)>,
    pub spatial_vectors: BTreeMap<u32, Vec<f64>>,
    pub active_tload1s: Vec<(f64, Tload1)>,
    pub active_tload2s: Vec<(f64, Tload2)>,
}

impl StateArtifact for TransientLoadArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.transient_load"
    }
    fn memory_bytes(&self) -> usize {
        self.spatial_vectors.values().map(|v| v.len() * 8).sum::<usize>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Frequency-dependent complex dynamic load vectors produced by `fem.assemble_dynamic_load`.
#[derive(Debug, Clone)]
pub struct DynamicLoadArtifact {
    pub subcase_id: u32,
    pub frequencies_hz: Vec<f64>,
    pub forces_re_full: Vec<Vec<f64>>,
    pub forces_im_full: Vec<Vec<f64>>,
    pub spatial_vectors: BTreeMap<u32, Vec<f64>>,
}

impl StateArtifact for DynamicLoadArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.dynamic_load"
    }
    fn memory_bytes(&self) -> usize {
        self.forces_re_full.iter().map(|v| v.len() * 16).sum::<usize>()
            + self.spatial_vectors.values().map(|v| v.len() * 8).sum::<usize>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Physical-space assembled system (`K`, `f_ext`, `C_s`, `C_m`, `dof_layout`, `node_frames`).
#[derive(Clone)]
pub struct PhysicalSystemArtifact {
    pub subcase_id: u32,
    pub load_case: IndependentLoadCase,
    pub physical: Arc<PhysicalSystem>,
    pub constraint_set: Option<ConstraintSet>,
    pub is_pure_spc: bool,
    pub support_dof_mask: Vec<bool>,
    pub deterministic: bool,
    pub versions: VersionChain,
    pub storage: MatrixStorage,
    /// When `Some`, indicates `SolverCache` already holds a numeric factorization for this
    /// subcase's `(K, constraints, solver)` in the pure-SPC RHS-only fast path.
    pub fast_path_num_key: Option<NumericCacheKey>,
    /// When `Some`, indicates this is a SOL 105 preload subcase already solved & cached.
    pub preload_cache_hit: Option<u32>,
    /// Effective `SubcaseSolveConfig` resolved for this subcase (when SOL 101 or SOL 105 preload).
    pub effective_config: Option<SubcaseSolveConfig>,
    pub start_instant: Instant,
}

impl StateArtifact for PhysicalSystemArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.physical_system"
    }
    fn memory_bytes(&self) -> usize {
        self.physical.stiffness.nnz() * 16 + self.physical.f_ext.len() * 8
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Sparse matrix artifact (`M` or `K_g`) carried in `StateBag`.
#[derive(Clone)]
pub struct MatrixArtifact {
    pub matrix: Arc<CscMatrix>,
    pub coupled_mass: bool,
    pub preload_subcase_id: Option<u32>,
}

impl StateArtifact for MatrixArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.sparse_matrix"
    }
    fn memory_bytes(&self) -> usize {
        self.matrix.nnz() * 16 + self.matrix.ncols() * 8
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Solve-space reduced algebraic system + companion matrix (`M`/`K_g`) + LIFO pass frames.
#[derive(Clone)]
pub struct AlgebraicSystemArtifact {
    pub subcase_id: u32,
    pub reduced: ReducedSystem,
    pub companion_matrix: Option<CscMatrix>,
    pub companion_coupled_mass: bool,
    pub companion_preload_subcase_id: Option<u32>,
    pub frames: Vec<(Arc<dyn SystemPass>, UndoToken)>,
    pub rot_pass: Option<Arc<LocalFrameRotationPass>>,
    pub spc_pass_for_cache: Option<(Arc<SpcEliminationPass>, UndoToken)>,
    pub elim_mpc_for_mult: Option<(Arc<EliminationConstraintPass>, UndoToken)>,
    pub auto_spc_for_vec: Option<(Arc<AutoSpcPass>, UndoToken)>,
    pub support_dof_mask: Vec<bool>,
    pub constraint_method: ConstraintMethod,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: bool,
    pub auto_spc_tol: f64,
    pub enable_scaling: bool,
    pub enable_reordering: bool,
    pub fast_path_num_key: Option<NumericCacheKey>,
    pub preload_cache_hit: Option<u32>,
    pub custom_pass_modified: bool,
    /// Versions right after the last Rust pass (preserved when Python custom passes modify `reduced`).
    pub pre_custom_versions: Option<VersionChain>,
}

impl AlgebraicSystemArtifact {
    /// Projects a full physical-space load vector `f_full` into reduced solve space
    /// consistently with the homogeneous forward pass chain (`LocalFrameRotation`,
    /// `SpcElimination` / `EliminationConstraint`, `AutoSpc`).
    pub fn reduce_vector_homogeneous(&self, f_full: &[f64]) -> KernelResult<Vec<f64>> {
        let mut v = match &self.rot_pass {
            Some(rot) => rot.global_to_local(f_full)?,
            None => f_full.to_vec(),
        };
        if let Some((spc, tok)) = &self.spc_pass_for_cache {
            v = spc.transform_vector(&v, tok)?;
        } else if let Some((elim, tok)) = &self.elim_mpc_for_mult {
            v = elim.transform_vector(&v, tok)?;
        }
        if let Some((auto_spc, tok)) = &self.auto_spc_for_vec {
            v = auto_spc.transform_vector(&v, tok)?;
        }
        Ok(v)
    }
}

impl StateArtifact for AlgebraicSystemArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.algebraic_system"
    }
    fn memory_bytes(&self) -> usize {
        let mut bytes = self.reduced.matrix.nnz() * 16 + self.reduced.rhs.len() * 8;
        if let Some(c) = &self.companion_matrix {
            bytes += c.nnz() * 16;
        }
        bytes
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub use kits::algebra::{
    LinearSolutionArtifact, NumericFactorArtifact, PreconditionerArtifact, ReducedSystemArtifact,
    SymbolicFactorArtifact,
};
pub use kits::transfer::{FieldBufferArtifact, PointCloudFieldArtifact};

/// Ranked matrix-driven solver plan produced by `solver.select` or `solver.auto`.
#[derive(Debug, Clone)]
pub struct SolverPlanArtifact(pub SolverPlan);

impl StateArtifact for SolverPlanArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.plan"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 512
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Full physical-space recovered displacement vector produced by `pass.recover(mode="displacement")`.
#[derive(Debug, Clone)]
pub struct RecoveredDisplacementArtifact {
    pub subcase_id: u32,
    pub u_full: Vec<f64>,
    pub lambda_mpc: Option<Vec<f64>>,
    pub backward_error: f64,
    pub symbolic_reused: bool,
    pub factorization_reused: bool,
    pub preload_cache_hit: Option<u32>,
}

impl StateArtifact for RecoveredDisplacementArtifact {
    fn type_tag(&self) -> &'static str {
        "pass.recovered_displacement"
    }
    fn memory_bytes(&self) -> usize {
        self.u_full.len() * 8
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reduced-space eigenproblem solution produced by `solver.eigen`.
#[derive(Clone)]
pub struct EigenSolutionArtifact {
    pub subcase_id: u32,
    pub mode: String,
    pub solution: EigenSolution,
    pub coupled_mass: bool,
    pub preload_subcase_id: Option<u32>,
}

impl StateArtifact for EigenSolutionArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.eigen_solution"
    }
    fn memory_bytes(&self) -> usize {
        self.solution
            .modes
            .iter()
            .map(|m| m.eigenvector.len() * 8)
            .sum()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Single recovered SOL 101 subcase result + internal force recovery handle (for optional SPR smoothing).
#[derive(Clone)]
pub struct SubcaseResultArtifact {
    pub result: SubcaseResult,
    pub recovery: Option<Arc<InternalForceRecovery>>,
}

impl StateArtifact for SubcaseResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.subcase_result"
    }
    fn memory_bytes(&self) -> usize {
        self.result.u_full.len() * 16
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 101 results prior to atomic `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol101AccumulatorArtifact {
    pub attempt_id: u64,
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, SubcaseResult>,
    pub effective_configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub recoveries: BTreeMap<u32, Arc<InternalForceRecovery>>,
}

impl StateArtifact for Sol101AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol101.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 101` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol101ResultArtifact(pub Arc<Sol101RunResult>);

impl StateArtifact for Sol101ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol101.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Per-subcase smoothed stress buffers stored by `io.smooth_stresses`.
#[derive(Clone)]
pub struct SmoothedStressArtifact {
    pub by_subcase: BTreeMap<u32, BTreeMap<u32, FieldBuffer>>,
}

impl StateArtifact for SmoothedStressArtifact {
    fn type_tag(&self) -> &'static str {
        "io.smoothed_stresses"
    }
    fn memory_bytes(&self) -> usize {
        self.by_subcase.len() * 512
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 103 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol103AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, Sol103SubcaseResult>,
}

impl StateArtifact for Sol103AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol103.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 103` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol103ResultArtifact(pub Arc<Sol103RunResult>);

impl StateArtifact for Sol103ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol103.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Cache of solved static preloads keyed by `preload_subcase_id` for shared `STATSUB` in SOL 105.
#[derive(Clone, Default)]
pub struct Sol105PreloadCacheArtifact {
    pub preloads: BTreeMap<u32, (IndependentLoadCase, SubcaseResult)>,
}

impl StateArtifact for Sol105PreloadCacheArtifact {
    fn type_tag(&self) -> &'static str {
        "sol105.preload_cache"
    }
    fn memory_bytes(&self) -> usize {
        self.preloads.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 105 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol105AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, Sol105SubcaseResult>,
}

impl StateArtifact for Sol105AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol105.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 105` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol105ResultArtifact(pub Arc<Sol105RunResult>);

impl StateArtifact for Sol105ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol105.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 106` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol106ResultArtifact(pub Arc<Sol106RunResult>);

impl StateArtifact for Sol106ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol106.result"
    }
    fn memory_bytes(&self) -> usize {
        let f = &self.0.fields;
        let fields = [&f.displacement, &f.reaction, &f.stress_gp, &f.strain_gp, &f.kappa_gp];
        self.0.increments.len() * std::mem::size_of::<crate::fem_nonlinear::Sol106IncrementSummary>()
            + self.0.anchors.iter().map(|a| a.estimated_bytes).sum::<usize>()
            + fields.iter().map(|f| f.len() * 8).sum::<usize>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 108 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol108AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, FreqResponseSubcaseResult>,
}

impl StateArtifact for Sol108AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol108.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 108` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol108ResultArtifact(pub Arc<Sol108RunResult>);

impl StateArtifact for Sol108ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol108.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 111 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol111AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, FreqResponseSubcaseResult>,
}

impl StateArtifact for Sol111AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol111.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 111` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol111ResultArtifact(pub Arc<Sol111RunResult>);

impl StateArtifact for Sol111ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol111.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 109 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol109AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, TransientSubcaseResult>,
}

impl StateArtifact for Sol109AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol109.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 109` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol109ResultArtifact(pub Arc<Sol109RunResult>);

impl StateArtifact for Sol109ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol109.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Accumulator holding per-subcase SOL 112 results prior to `control.commit_attempt`.
#[derive(Clone)]
pub struct Sol112AccumulatorArtifact {
    pub versions: VersionChain,
    pub start_instant: Instant,
    pub subcases: BTreeMap<u32, TransientSubcaseResult>,
}

impl StateArtifact for Sol112AccumulatorArtifact {
    fn type_tag(&self) -> &'static str {
        "sol112.accumulator"
    }
    fn memory_bytes(&self) -> usize {
        self.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Committed `SOL 112` result stored in `StateBag`.
#[derive(Clone)]
pub struct Sol112ResultArtifact(pub Arc<Sol112RunResult>);

impl StateArtifact for Sol112ResultArtifact {
    fn type_tag(&self) -> &'static str {
        "sol112.result"
    }
    fn memory_bytes(&self) -> usize {
        self.0.subcases.len() * 1024
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ============================================================================
// Registration Helper
// ============================================================================

/// Registers ALL built-in fine-grained SOL operators into `registry` (§8.5).
pub fn register_builtin_sol_operators(registry: &mut OperatorRegistry) {
    let ops: Vec<Arc<dyn WorkflowOperator>> = vec![
        Arc::new(AssembleLinearOperator),
        Arc::new(AssembleMassOperator),
        Arc::new(AssembleGeometricStiffnessOperator),
        Arc::new(AssembleDynamicLoadOperator),
        Arc::new(AssembleTransientLoadOperator),
        Arc::new(PassApplyOperator),
        Arc::new(SolverAnalyzeOperator),
        Arc::new(SolverFactorizeOperator),
        Arc::new(SolverSolveOperator),
        Arc::new(PrecondSetupOperator),
        Arc::new(SolverIterativeOperator),
        Arc::new(SolverSelectOperator),
        Arc::new(SolverAutoOperator),
        Arc::new(TransferMapFieldOperator),
        Arc::new(FemApplyNodalTemperatureOperator),
        Arc::new(SolverLinearOperator),
        Arc::new(SolverEigenOperator),
        Arc::new(SolverFreqDirectOperator),
        Arc::new(SolverFreqModalOperator),
        Arc::new(SolverTransientDirectOperator),
        Arc::new(SolverTransientModalOperator),
        Arc::new(PassRecoverOperator),
        Arc::new(RecoverFieldsOperator),
        Arc::new(CommitAttemptOperator),
        Arc::new(SolverNonlinearLoopOperator),
        Arc::new(SmoothStressesOperator),
        Arc::new(ExportVtuOperator),
    ];
    for op in ops {
        let _ = registry.register(op);
    }
}

// ============================================================================
// Subcase Selection Helpers (Shared by `ForEachSubcase` & Python Eager)
// ============================================================================

/// Resolves `(active_subcase, optional_preload_subcase)` pairs for `ForEachSubcase`.
pub fn resolve_subcase_iterations(
    case: &fem_ir::CaseIR,
    subcases: Option<&[u32]>,
    selection: &str,
) -> KernelResult<Vec<(IndependentLoadCase, Option<IndependentLoadCase>)>> {
    match selection.trim().to_ascii_lowercase().as_str() {
        "" | "all" | "static" | "modes" => {
            let lcs = resolve_subcases_to_run(case, subcases)?;
            Ok(lcs.into_iter().map(|lc| (lc, None)).collect())
        }
        "buckling" => {
            let all_cases = resolve_subcases_to_run(case, None)?;
            let buckling_cases: Vec<IndependentLoadCase> = match subcases {
                Some(ids) => resolve_subcases_to_run(case, Some(ids))?,
                None => {
                    let explicit_buck: Vec<IndependentLoadCase> = all_cases
                        .iter()
                        .filter(|lc| {
                            lc.method_id.is_some()
                                && (lc.statsub_id.is_some()
                                    || (lc.load_set_id.is_none()
                                        && lc.temp_load_set_id.is_none()))
                        })
                        .cloned()
                        .collect();
                    if !explicit_buck.is_empty() {
                        explicit_buck
                    } else {
                        let any_method: Vec<IndependentLoadCase> = all_cases
                            .iter()
                            .filter(|lc| lc.method_id.is_some())
                            .cloned()
                            .collect();
                        if !any_method.is_empty() {
                            any_method
                        } else {
                            vec![all_cases.last().expect("non-empty").clone()]
                        }
                    }
                }
            };

            let mut out = Vec::with_capacity(buckling_cases.len());
            for buck_lc in buckling_cases {
                let preload_lc = if let Some(ssid) = buck_lc.statsub_id {
                    all_cases
                        .iter()
                        .find(|c| c.id == ssid)
                        .cloned()
                        .ok_or_else(|| {
                            control_error(
                                control_error_code::ENTITY_NOT_FOUND,
                                format!(
                                    "SOL 105 subcase {} references missing STATSUB {}",
                                    buck_lc.id, ssid
                                ),
                            )
                        })?
                } else {
                    all_cases
                        .iter()
                        .find(|c| {
                            c.id != buck_lc.id
                                && (c.load_set_id.is_some() || c.temp_load_set_id.is_some())
                        })
                        .or_else(|| {
                            all_cases
                                .iter()
                                .find(|c| c.id != buck_lc.id && c.method_id.is_none())
                        })
                        .cloned()
                        .unwrap_or_else(|| buck_lc.clone())
                };
                out.push((buck_lc, Some(preload_lc)));
            }
            Ok(out)
        }
        other => Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!(
                "Unknown ForEachSubcase selection mode '{other}' (expected 'all' or 'buckling')"
            ),
        )),
    }
}

// ============================================================================
// Parameter Parsing Helpers
// ============================================================================

fn slot_in<'a>(ctx: &'a OperatorContext<'_>, key: &str, default: &'a str) -> &'a str {
    ctx.inputs.get(key).map(String::as_str).unwrap_or(default)
}

fn slot_out<'a>(ctx: &'a OperatorContext<'_>, key: &str, default: &'a str) -> &'a str {
    ctx.outputs.get(key).map(String::as_str).unwrap_or(default)
}

fn param_bool(params: &serde_json::Value, key: &str, default: bool) -> bool {
    params.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn param_opt_bool(params: &serde_json::Value, key: &str) -> Option<bool> {
    params.get(key).and_then(|v| v.as_bool())
}

fn param_f64(params: &serde_json::Value, key: &str, default: f64) -> f64 {
    params.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn param_opt_f64(params: &serde_json::Value, key: &str) -> Option<f64> {
    params.get(key).and_then(|v| v.as_f64())
}

fn param_usize(params: &serde_json::Value, key: &str, default: usize) -> usize {
    params
        .get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn param_opt_usize(params: &serde_json::Value, key: &str) -> Option<usize> {
    params
        .get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
}

fn param_opt_u32(params: &serde_json::Value, key: &str) -> Option<u32> {
    params
        .get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
}

fn param_str<'a>(params: &'a serde_json::Value, key: &str, default: &'a str) -> &'a str {
    params.get(key).and_then(|v| v.as_str()).unwrap_or(default)
}

fn parse_storage(s: &str) -> KernelResult<MatrixStorage> {
    match s.trim().to_ascii_lowercase().as_str() {
        "general" => Ok(MatrixStorage::General),
        "symmetriclower" | "symmetric_lower" | "lower" => Ok(MatrixStorage::SymmetricLower),
        "symmetricupper" | "symmetric_upper" | "upper" => Ok(MatrixStorage::SymmetricUpper),
        other => Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Unknown MatrixStorage '{other}'"),
        )),
    }
}

fn parse_precond(s: &str) -> KernelResult<PrecondChoice> {
    match s.trim().to_ascii_lowercase().as_str() {
        "identity" | "none" | "precond.identity" => Ok(PrecondChoice::Identity),
        "jacobi" | "diag" | "precond.jacobi" => Ok(PrecondChoice::Jacobi),
        "ic0" | "precond.ic0" => Ok(PrecondChoice::Ic0),
        "ilu0" | "precond.ilu0" => Ok(PrecondChoice::Ilu0),
        "amg" | "sa_amg" | "precond.amg" => Ok(PrecondChoice::Amg),
        other => Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Unknown preconditioner '{other}'"),
        )),
    }
}

fn parse_solver_choice(params: &serde_json::Value) -> KernelResult<LinearSolverChoice> {
    let name = param_str(params, "solver", "faer_llt");
    let tol = param_f64(params, "tol", 1e-10);
    let max_iters = param_usize(params, "max_iters", 1000);
    let restart = param_usize(params, "restart", 50);
    let precond = parse_precond(param_str(params, "precond", "identity"))?;
    LinearSolverChoice::from_plugin_id(name, tol, max_iters, restart, precond)
}

/// Resolves effective `SubcaseSolveConfig` for a SOL 101 subcase, honoring:
/// 1. Explicit `Sol101OverrideConfigsArtifact` (from `ControlSession::solve_sol101_with_configs`),
/// 2. Persisted `session.tree().current().solve_configs` when `respect_session_configs == true`,
/// 3. Workflow parameters + `CaseIR.auto_spc` inheritance (strictly NEVER enabling AutoSPC on Lagrange!).
fn resolve_effective_sol101_config(
    session: &crate::snapshot::ControlSession,
    state_bag: &crate::state_bag::StateBag,
    case: &fem_ir::CaseIR,
    sc_id: u32,
    params: &serde_json::Value,
    use_preload_subcase: bool,
) -> KernelResult<SubcaseSolveConfig> {
    if use_preload_subcase {
        let sol105_ov = state_bag.get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);
        let eff_det = sol105_ov
            .map(|c| c.0.deterministic)
            .unwrap_or_else(|| param_bool(params, "deterministic", true));
        let eff_rot = sol105_ov
            .map(|c| c.0.enable_local_rotation)
            .unwrap_or_else(|| param_bool(params, "enable_local_rotation", true));
        let eff_auto_spc = sol105_ov
            .and_then(|c| c.0.enable_auto_spc)
            .or_else(|| param_opt_bool(params, "enable_auto_spc"))
            .unwrap_or_else(|| case.auto_spc == Some(true));
        let eff_auto_spc_tol = sol105_ov
            .map(|c| c.0.auto_spc_tol)
            .unwrap_or_else(|| param_f64(params, "auto_spc_tol", 1e-15));
        let cfg = SubcaseSolveConfig {
            deterministic: eff_det,
            enable_local_rotation: eff_rot,
            enable_auto_spc: eff_auto_spc,
            auto_spc_tol: eff_auto_spc_tol,
            ..SubcaseSolveConfig::default()
        };
        validate_subcase_solve_config(&cfg)?;
        return Ok(cfg);
    }

    // Check explicit per-subcase candidate overrides first.
    if let Some(ov) = state_bag.get::<Sol101OverrideConfigsArtifact>(SLOT_SOL101_OVERRIDE_CONFIGS) {
        if let Some(cfg) = ov.configs.get(&sc_id) {
            let mut c = cfg.clone();
            if case.auto_spc == Some(true)
                && !c.enable_auto_spc
                && !ov.strict_override
                && matches!(c.constraint_method, ConstraintMethod::Elimination)
            {
                c.enable_auto_spc = true;
                if let Some(eps) = case.auto_spc_eps {
                    c.auto_spc_tol = eps;
                } else if (c.auto_spc_tol - 1e-12).abs() <= 1e-24 {
                    c.auto_spc_tol = 1e-8;
                }
            }
            validate_subcase_solve_config(&c)?;
            return Ok(c);
        }
    }

    let respect_session_configs = param_bool(params, "respect_session_configs", false);
    if respect_session_configs {
        if let Some(cfg) = session.tree().current().solve_configs.get(&sc_id) {
            let mut c = cfg.clone();
            validate_subcase_solve_config(&c)?;
            // Preserve stored subcase config identically to `run_sol101`.
            if case.auto_spc == Some(true)
                && !c.enable_auto_spc
                && matches!(c.constraint_method, ConstraintMethod::Elimination)
            {
                // Keep explicit subcase config as-is when stored on snapshot.
                let _ = &mut c;
            }
            return Ok(c);
        }
        // Fall back to session default solve config when respecting session configs.
        let mut c = session.default_solve_config().clone();
        if case.auto_spc == Some(true)
            && !c.enable_auto_spc
            && matches!(c.constraint_method, ConstraintMethod::Elimination)
        {
            c.enable_auto_spc = true;
            if let Some(eps) = case.auto_spc_eps {
                c.auto_spc_tol = eps;
            } else if (c.auto_spc_tol - 1e-12).abs() <= 1e-24 {
                c.auto_spc_tol = 1e-8;
            }
        }
        validate_subcase_solve_config(&c)?;
        return Ok(c);
    }

    // Build config directly from explicit workflow parameters.
    let constraint_str = param_str(params, "constraint", "elimination")
        .trim()
        .to_ascii_lowercase();
    let constraint_method = match constraint_str.as_str() {
        "elimination" => ConstraintMethod::Elimination,
        "penalty" => ConstraintMethod::Penalty {
            alpha: param_f64(params, "penalty_alpha", 1e8),
            cond_warn_threshold: param_f64(params, "penalty_cond_warn", 1e10),
        },
        "lagrange" => ConstraintMethod::Lagrange,
        other => {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Unknown constraint method '{other}'"),
            ));
        }
    };
    let solver = parse_solver_choice(params)?;
    let storage = parse_storage(param_str(params, "storage", "SymmetricLower"))?;
    let deterministic = param_bool(params, "deterministic", false);
    let enable_local_rotation = param_bool(params, "enable_local_rotation", true);
    let explicit_auto_spc = param_opt_bool(params, "enable_auto_spc");
    let enable_auto_spc = match explicit_auto_spc {
        Some(true) => true,
        Some(false) => {
            // Inherit CaseIR PARAM,AUTOSPC,YES in Elimination mode unless user explicitly
            // forced Lagrange (NEVER overriding P0-1's refusal on Lagrange!).
            param_bool(params, "inherit_case_autospc", true)
                && case.auto_spc == Some(true)
                && matches!(constraint_method, ConstraintMethod::Elimination)
        }
        None => case.auto_spc == Some(true) && matches!(constraint_method, ConstraintMethod::Elimination),
    };
    let mut auto_spc_tol = param_f64(params, "auto_spc_tol", 1e-12);
    if enable_auto_spc
        && explicit_auto_spc != Some(true)
        && case.auto_spc == Some(true)
    {
        if let Some(eps) = case.auto_spc_eps {
            auto_spc_tol = eps;
        } else if (auto_spc_tol - 1e-12).abs() <= 1e-24 {
            auto_spc_tol = 1e-8;
        }
    }
    let enable_scaling = param_bool(params, "enable_scaling", false);
    let enable_reordering = param_bool(params, "enable_reordering", false);

    let cfg = SubcaseSolveConfig {
        constraint_method,
        solver,
        storage,
        deterministic,
        enable_local_rotation,
        enable_auto_spc,
        auto_spc_tol,
        enable_scaling,
        enable_reordering,
    };
    validate_subcase_solve_config(&cfg)?;
    Ok(cfg)
}

fn is_pure_spc_cset(cset: Option<&ConstraintSet>) -> bool {
    cset.map(|cs| {
        cs.rows
            .iter()
            .all(|r| r.kind == ConstraintRowKind::Support && r.terms.len() == 1)
    })
    .unwrap_or(true)
}

fn can_use_rhs_only_fast_path(
    cfg: &SubcaseSolveConfig,
    is_pure_spc: bool,
    has_local_frames: bool,
) -> bool {
    matches!(cfg.constraint_method, ConstraintMethod::Elimination)
        && cfg.solver.is_direct()
        && is_pure_spc
        && !has_local_frames
        && !cfg.enable_auto_spc
        && !cfg.enable_scaling
        && !cfg.enable_reordering
}

fn build_cache_keys(
    versions: VersionChain,
    cfg: &SubcaseSolveConfig,
    cset: Option<&ConstraintSet>,
    has_local_frames: bool,
    thread_budget: usize,
) -> (SymbolicCacheKey, NumericCacheKey) {
    let c_sig = constraint_structure_signature(cset, cfg, has_local_frames);
    let det = cfg.deterministic || thread_budget <= 1;
    let sym_key = SymbolicCacheKey {
        pattern: versions.pattern,
        solver_id: cfg.solver.plugin_id().to_string(),
        storage: cfg.storage,
        constraint_signature: c_sig,
        deterministic: det,
        thread_budget,
    };
    let num_key = NumericCacheKey {
        pattern: versions.pattern,
        numeric: versions.numeric,
        solver_config: versions.solver_config,
        solver_id: cfg.solver.plugin_id().to_string(),
        storage: cfg.storage,
        constraint_signature: c_sig,
        deterministic: det,
        thread_budget,
    };
    (sym_key, num_key)
}


mod dynamics;
mod linear;
mod passes;
mod solvers;

pub use dynamics::*;
pub use linear::*;
pub use passes::*;
pub use solvers::*;
