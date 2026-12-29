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

/// Reduced-space linear solution produced by `solver.linear`.
#[derive(Debug, Clone)]
pub struct LinearSolutionArtifact {
    pub subcase_id: u32,
    pub u_red: Vec<f64>,
    pub backward_error: f64,
    pub symbolic_reused: bool,
    pub factorization_reused: bool,
    pub versions: VersionChain,
    pub preload_cache_hit: Option<u32>,
}

impl StateArtifact for LinearSolutionArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.linear_solution"
    }
    fn memory_bytes(&self) -> usize {
        self.u_red.len() * 8
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Physics-agnostic reduced algebraic system `(A, b)` stored in `StateBag` so non-FEM domains
/// (FVM, implicit MPM, custom Python PDEs) can invoke `solver.analyze` / `solver.factorize` /
/// `solver.solve` directly without a `ControlSession`.
#[derive(Debug, Clone)]
pub struct ReducedSystemArtifact(pub ReducedSystem);

impl StateArtifact for ReducedSystemArtifact {
    fn type_tag(&self) -> &'static str {
        "algebra.reduced_system"
    }
    fn memory_bytes(&self) -> usize {
        self.0.matrix.nnz() * 16 + self.0.rhs.len() * 8
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub use kits::transfer::PointCloudFieldArtifact;

/// Generic mapped `FieldBuffer` artifact stored in `StateBag` by `transfer.map_field`.
#[derive(Debug, Clone)]
pub struct FieldBufferArtifact {
    pub field: FieldBuffer,
    pub transfer_report: Option<kits::transfer::TransferReport>,
}

impl StateArtifact for FieldBufferArtifact {
    fn type_tag(&self) -> &'static str {
        "transfer.field_buffer"
    }
    fn memory_bytes(&self) -> usize {
        self.field.len() * 8 + 128
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable direct-solver symbolic analysis handle stored in `StateBag` by `solver.analyze`
/// and consumed zero-copy via `Arc` pointer by `solver.factorize`.
#[derive(Clone)]
pub struct SymbolicFactorArtifact {
    pub solver_id: String,
    pub pattern_version: PatternVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub solver: Arc<dyn LinearSolver>,
    pub symbolic: Arc<dyn SymbolicFactor>,
    pub reused: bool,
}

impl StateArtifact for SymbolicFactorArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.symbolic"
    }
    fn memory_bytes(&self) -> usize {
        self.nnz * 8 + 256
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable direct-solver numeric factorization handle stored in `StateBag` by `solver.factorize`
/// and consumed zero-copy via `Arc` pointer by `solver.solve` across multiple RHS vectors /
/// subcases / time steps.
#[derive(Clone)]
pub struct NumericFactorArtifact {
    pub solver_id: String,
    pub pattern_version: PatternVersion,
    pub numeric_version: NumericVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub reduced_matrix: CscMatrix,
    pub factor: Arc<dyn NumericFactor>,
    pub symbolic_reused: bool,
    pub reused: bool,
}

impl StateArtifact for NumericFactorArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.numeric"
    }
    fn memory_bytes(&self) -> usize {
        self.nnz * 24 + 256
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable orthogonal preconditioner handle stored in `StateBag` by `precond.setup` and consumed
/// zero-copy via `Arc` pointer by `solver.iterative` across multiple RHS solves / subcases / steps.
#[derive(Clone)]
pub struct PreconditionerArtifact {
    pub precond_id: String,
    pub pattern_version: PatternVersion,
    pub numeric_version: NumericVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub precond: Arc<dyn Preconditioner>,
    pub reused: bool,
}

impl StateArtifact for PreconditionerArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.precond"
    }
    fn memory_bytes(&self) -> usize {
        self.nnz * 16 + 256
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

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

// ============================================================================
// 1. `fem.assemble_linear`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleLinearOperator;

impl WorkflowOperator for AssembleLinearOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_linear"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_linear' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        case.validate()?;
        let versions = session.current_versions();
        let thread_budget = session.budget().max_threads.max(1);

        let use_preload = param_bool(ctx.params, "use_preload_subcase", false);
        let include_loads = param_bool(ctx.params, "include_loads", true);

        let lc = if let Some(active) = ctx.state_bag.get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
        {
            if use_preload {
                active
                    .preload_load_case
                    .clone()
                    .unwrap_or_else(|| active.load_case.clone())
            } else {
                active.load_case.clone()
            }
        } else {
            let req = param_opt_u32(ctx.params, "subcase_id").map(|id| vec![id]);
            resolve_subcases_to_run(case, req.as_deref())?
                .into_iter()
                .next()
                .expect("non-empty")
        };

        let out_slot = slot_out(ctx, "physical", "sol.physical").to_string();

        // Check SOL 105 preload cache hit (shared STATSUB across buckling subcases).
        if use_preload {
            if let Some(pcache) =
                ctx.state_bag.get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
            {
                if pcache.preloads.contains_key(&lc.id) {
                    let dummy_phys = PhysicalSystem {
                        versions,
                        subcase_id: lc.id,
                        dof_layout: pcache.preloads[&lc.id].1.dof_layout.clone(),
                        stiffness: CscMatrix::from_triplets(0, 0, MatrixStorage::SymmetricLower, &[])?,
                        f_ext: Vec::new(),
                        constraints_support: None,
                        constraints_mpc: None,
                        properties: kernel::plugin::SystemProperties::default(),
                    };
                    let art = PhysicalSystemArtifact {
                        subcase_id: lc.id,
                        load_case: lc.clone(),
                        physical: Arc::new(dummy_phys),
                        constraint_set: None,
                        is_pure_spc: true,
                        support_dof_mask: Vec::new(),
                        deterministic: true,
                        versions,
                        storage: MatrixStorage::SymmetricLower,
                        fast_path_num_key: None,
                        preload_cache_hit: Some(lc.id),
                        effective_config: None,
                        start_instant: Instant::now(),
                    };
                    ctx.state_bag.insert(out_slot, Arc::new(art));
                    return Ok(serde_json::json!({
                        "subcase_id": lc.id,
                        "preload_cache_hit": true,
                    }));
                }
            }
        }

        let effective_config = if include_loads {
            Some(resolve_effective_sol101_config(
                session,
                ctx.state_bag,
                case,
                lc.id,
                ctx.params,
                use_preload,
            )?)
        } else {
            None
        };

        let storage = effective_config
            .as_ref()
            .map(|c| c.storage)
            .unwrap_or(parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?);
        let deterministic = effective_config
            .as_ref()
            .map(|c| c.deterministic)
            .unwrap_or_else(|| {
                if let Some(ov) = ctx.state_bag.get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else {
                    param_bool(ctx.params, "deterministic", false)
                }
            });
        let eff_det = deterministic || thread_budget <= 1;

        let cset = match lc.constraint_set_id {
            Some(cid) => Some(
                case.constraint_sets
                    .get(&cid)
                    .ok_or_else(|| {
                        domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!("ConstraintSet {cid} not found"),
                        )
                    })?
                    .clone(),
            ),
            None => None,
        };
        let is_pure_spc = is_pure_spc_cset(cset.as_ref());
        let has_local_frames = !case.mesh.node_frames.is_empty();

        // Check SolverCache RHS-only fast path for SOL 101 multi-subcase reuse!
        let mut fast_path_num_key = None;
        let mut cached_entry = None;
        if let Some(cfg) = &effective_config {
            if can_use_rhs_only_fast_path(cfg, is_pure_spc, has_local_frames) {
                let (_sym_key, num_key) =
                    build_cache_keys(versions, cfg, cset.as_ref(), has_local_frames, thread_budget);
                if let Some(entry) = session.solver_cache().get_factor(&num_key) {
                    fast_path_num_key = Some(num_key);
                    cached_entry = Some(entry);
                }
            }
        }

        let assembler = build_fem_assembler(case, storage, eff_det, lc.id)?;
        let mut physical = assembler.assemble_physical_system_with_thermal(
            case,
            if include_loads { lc.load_set_id } else { None },
            &ExtraNeumannLoads::default(),
            lc.constraint_set_id,
            if include_loads { lc.temp_load_set_id } else { None },
            if include_loads { lc.temp_init_set_id } else { None },
            versions,
        )?;
        if let Some(entry) = cached_entry {
            physical.stiffness = entry.physical_k.clone();
            physical.dof_layout = entry.physical_dof_layout.clone();
        }

        let n_dofs = physical.dof_layout.num_dofs();
        let mut support_dof_mask = vec![false; n_dofs];
        if let Some(cs) = &cset {
            for row in cs.support_rows() {
                for term in &row.terms {
                    if let Some(idx) = physical.dof_layout.node_dof(term.node, term.dof) {
                        support_dof_mask[idx] = true;
                    }
                }
            }
        }

        let nnz = physical.stiffness.nnz();
        let cache_hit = fast_path_num_key.is_some();
        let art = PhysicalSystemArtifact {
            subcase_id: lc.id,
            load_case: lc.clone(),
            physical: Arc::new(physical),
            constraint_set: cset,
            is_pure_spc,
            support_dof_mask,
            deterministic: eff_det,
            versions,
            storage,
            fast_path_num_key,
            preload_cache_hit: None,
            effective_config,
            start_instant: Instant::now(),
        };
        ctx.state_bag.insert(out_slot, Arc::new(art));

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "num_dofs": n_dofs,
            "nnz": nnz,
            "cache_fast_path_hit": cache_hit,
        }))
    }
}

// ============================================================================
// 2. `fem.assemble_mass`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleMassOperator;

impl WorkflowOperator for AssembleMassOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_mass"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_mass' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol103.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.assemble_mass' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();

        let sol103_ov = ctx
            .state_bag
            .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
        let sol108_ov = ctx
            .state_bag
            .get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE);
        let sol109_ov = ctx
            .state_bag
            .get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE);
        let sol111_ov = ctx
            .state_bag
            .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
        let sol112_ov = ctx
            .state_bag
            .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);
        let coupled_mass = sol103_ov
            .and_then(|c| c.0.coupled_mass)
            .or_else(|| sol108_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol109_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol111_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol112_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| param_opt_bool(ctx.params, "coupled_mass"))
            .unwrap_or(case.coupled_mass);
        let storage = parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?;
        let assembler = build_fem_assembler(case, storage, phys.deterministic, phys.subcase_id)?;
        let mass = assembler.assemble_mass(case, &phys.physical.dof_layout, coupled_mass)?;
        let nrows = mass.nrows();
        let nnz = mass.nnz();

        let out_slot = slot_out(ctx, "mass", "sol103.mass").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(MatrixArtifact {
                matrix: Arc::new(mass),
                coupled_mass,
                preload_subcase_id: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "coupled_mass": coupled_mass,
            "nrows": nrows,
            "nnz": nnz,
        }))
    }
}

// ============================================================================
// 3. `fem.assemble_geometric_stiffness`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleGeometricStiffnessOperator;

impl WorkflowOperator for AssembleGeometricStiffnessOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_geometric_stiffness"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_geometric_stiffness' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol105.physical");
        let preload_slot = slot_in(ctx, "preload_result", "sol105.preload_result");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_geometric_stiffness' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();
        let preload = ctx
            .state_bag
            .get::<SubcaseResultArtifact>(preload_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_geometric_stiffness' missing preload result in slot '{preload_slot}'"
                    ),
                )
            })?
            .result
            .clone();

        let (temp_load_id, temp_init_id) = ctx
            .state_bag
            .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
            .and_then(|pc| pc.preloads.get(&preload.subcase_id))
            .map(|(lc, _)| (lc.temp_load_set_id, lc.temp_init_set_id))
            .or_else(|| {
                ctx.state_bag
                    .get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
                    .and_then(|a| a.preload_load_case.as_ref())
                    .map(|lc| (lc.temp_load_set_id, lc.temp_init_set_id))
            })
            .unwrap_or((None, None));

        let storage = parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?;
        let assembler = build_fem_assembler(case, storage, phys.deterministic, phys.subcase_id)?;
        let u_static_mapped = remap_dof_vector(
            &preload.u_full,
            &preload.dof_layout,
            &phys.physical.dof_layout,
        );
        let k_g = assembler.assemble_geometric_stiffness_with_thermal(
            case,
            &phys.physical.dof_layout,
            &u_static_mapped,
            temp_load_id,
            temp_init_id,
        )?;
        let nrows = k_g.nrows();
        let nnz = k_g.nnz();

        let out_slot = slot_out(ctx, "geom_stiffness", "sol105.geom_stiffness").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(MatrixArtifact {
                matrix: Arc::new(k_g),
                coupled_mass: false,
                preload_subcase_id: Some(preload.subcase_id),
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "preload_subcase_id": preload.subcase_id,
            "nrows": nrows,
            "nnz": nnz,
        }))
    }
}

// ============================================================================
// 4. `pass.apply`
// ============================================================================

#[derive(Debug, Default)]
pub struct PassApplyOperator;

impl WorkflowOperator for PassApplyOperator {
    fn op_id(&self) -> &str {
        "pass.apply"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'pass.apply' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'pass.apply' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();

        let out_slot = slot_out(ctx, "algebraic", "sol.algebraic").to_string();

        // Short-circuit if this is a cached SOL 105 preload hit.
        if let Some(hit_id) = phys.preload_cache_hit {
            let alg = AlgebraicSystemArtifact {
                subcase_id: phys.subcase_id,
                reduced: phys.physical.into_initial_reduced(),
                companion_matrix: None,
                companion_coupled_mass: false,
                companion_preload_subcase_id: None,
                frames: Vec::new(),
                rot_pass: None,
                spc_pass_for_cache: None,
                elim_mpc_for_mult: None,
                auto_spc_for_vec: None,
                support_dof_mask: Vec::new(),
                constraint_method: ConstraintMethod::Elimination,
                enable_local_rotation: false,
                enable_auto_spc: false,
                auto_spc_tol: 1e-12,
                enable_scaling: false,
                enable_reordering: false,
                fast_path_num_key: None,
                preload_cache_hit: Some(hit_id),
                custom_pass_modified: false,
                pre_custom_versions: None,
            };
            ctx.state_bag.insert(out_slot, Arc::new(alg));
            return Ok(serde_json::json!({
                "subcase_id": phys.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        // Load existing AlgebraicSystemArtifact or initialize from PhysicalSystem.
        let mut alg = if let Some(alg_slot) = ctx.inputs.get("algebraic") {
            if let Some(existing) = ctx.state_bag.get::<AlgebraicSystemArtifact>(alg_slot) {
                existing.clone()
            } else {
                init_algebraic_from_physical(&phys, ctx)
            }
        } else {
            init_algebraic_from_physical(&phys, ctx)
        };

        // Attach companion matrix (M or K_g) if explicitly provided as input and not yet attached.
        if alg.companion_matrix.is_none() {
            if let Some(comp_slot) = ctx.inputs.get("companion") {
                if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(comp_slot) {
                    alg.companion_matrix = Some((*mat_art.matrix).clone());
                    alg.companion_coupled_mass = mat_art.coupled_mass;
                    alg.companion_preload_subcase_id = mat_art.preload_subcase_id;
                }
            }
        }

        let pass_raw = param_str(ctx.params, "pass", "").trim().to_ascii_lowercase();
        let homogeneous = param_bool(ctx.params, "homogeneous_constraints", false);

        // Determine effective pass behavior respecting `phys.effective_config` (SOL 101) or
        // `Sol103Config`/`Sol105Config`/`Sol108Config`/`Sol111Config` overrides when present.
        let sol103_ov = ctx
            .state_bag
            .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
        let sol105_ov = ctx
            .state_bag
            .get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);
        let sol108_ov = ctx
            .state_bag
            .get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE);
        let sol109_ov = ctx
            .state_bag
            .get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE);
        let sol111_ov = ctx
            .state_bag
            .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
        let sol112_ov = ctx
            .state_bag
            .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);

        let applied = match pass_raw.as_str() {
            "local_rotation" | "local_frame_rotation" => {
                let enabled = if let Some(cfg) = &phys.effective_config {
                    cfg.enable_local_rotation
                } else if homogeneous {
                    if let Some(ov) = sol103_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol105_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol108_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol109_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol111_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol112_ov {
                        ov.0.enable_local_rotation
                    } else {
                        param_bool(ctx.params, "enabled", true)
                    }
                } else {
                    param_bool(ctx.params, "enabled", true)
                };
                alg.enable_local_rotation = enabled;
                if enabled && !case.mesh.node_frames.is_empty() {
                    let rot = LocalFrameRotationPass::try_new(
                        fem_ir::extract_local_frame_blocks(&case.mesh, &phys.physical.dof_layout)?,
                    )?;
                    if !rot.is_empty() {
                        let rot_arc = Arc::new(rot);
                        let (next, tok) = rot_arc.forward(alg.reduced)?;
                        if let Some(ref b) = alg.companion_matrix {
                            alg.companion_matrix = Some(rot_arc.transform_matrix(b)?);
                        }
                        alg.reduced = next;
                        alg.frames
                            .push((Arc::clone(&rot_arc) as Arc<dyn SystemPass>, tok));
                        alg.rot_pass = Some(rot_arc);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            "constraint" | "elimination" | "penalty" | "lagrange" => {
                let eff_method = if homogeneous {
                    ConstraintMethod::Elimination
                } else if let Some(cfg) = &phys.effective_config {
                    cfg.constraint_method
                } else {
                    match pass_raw.as_str() {
                        "penalty" => ConstraintMethod::Penalty {
                            alpha: param_f64(ctx.params, "alpha", 1e8),
                            cond_warn_threshold: param_f64(
                                ctx.params,
                                "cond_warn_threshold",
                                1e10,
                            ),
                        },
                        "lagrange" => ConstraintMethod::Lagrange,
                        _ => ConstraintMethod::Elimination,
                    }
                };
                alg.constraint_method = eff_method;

                match eff_method {
                    ConstraintMethod::Elimination => {
                        if phys.is_pure_spc {
                            if !homogeneous {
                                // Check pure-SPC RHS-only SolverCache fast path!
                                if let Some(ref num_key) = phys.fast_path_num_key {
                                    if let Some(entry) = session.solver_cache().get_factor(num_key)
                                    {
                                        let base_token = entry
                                            .base_spc_token
                                            .as_ref()
                                            .expect("fast path has base token");
                                        let current_spc = match &phys.constraint_set {
                                            Some(cs) => Arc::new(
                                                SpcEliminationPass::try_new(
                                                    fem_ir::extract_spc_prescribed(
                                                        cs,
                                                        &phys.physical.dof_layout,
                                                    )?,
                                                )?,
                                            ),
                                            None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                                        };
                                        let (rhs_f, sc_token) = current_spc.transform_rhs_only(
                                            &phys.physical.stiffness,
                                            &phys.physical.f_ext,
                                            base_token,
                                            phys.subcase_id,
                                            phys.physical.versions,
                                        )?;
                                        let n_free = rhs_f.len();
                                        alg.reduced = ReducedSystem {
                                            versions: sc_token.after_versions,
                                            subcase_id: phys.subcase_id,
                                            matrix: entry.reduced_matrix.clone(),
                                            rhs: rhs_f,
                                            properties: alg.reduced.properties.clone(),
                                            active_dof_count: n_free,
                                        };
                                        alg.reduced.properties.dim = Some((n_free, n_free));
                                        alg.spc_pass_for_cache =
                                            Some((Arc::clone(&current_spc), sc_token.clone()));
                                        alg.frames.push((current_spc, sc_token));
                                        alg.fast_path_num_key = Some(num_key.clone());
                                        ctx.state_bag.insert(out_slot, Arc::new(alg));
                                        return Ok(serde_json::json!({
                                            "pass": "elimination",
                                            "applied": true,
                                            "fast_path_rhs_only": true,
                                        }));
                                    }
                                }
                            }

                            let pass = if homogeneous {
                                let prescribed_zero: Vec<(usize, f64)> =
                                    match &phys.constraint_set {
                                        Some(cs) => {
                                            let raw_spc = SpcEliminationPass::try_new(
                                                fem_ir::extract_spc_prescribed(
                                                    cs,
                                                    &phys.physical.dof_layout,
                                                )?,
                                            )?;
                                            raw_spc
                                                .prescribed()
                                                .iter()
                                                .map(|&(d, _)| (d, 0.0))
                                                .collect()
                                        }
                                        None => Vec::new(),
                                    };
                                Arc::new(SpcEliminationPass::try_new(prescribed_zero)?)
                            } else {
                                match &phys.constraint_set {
                                    Some(cs) => Arc::new(SpcEliminationPass::try_new(
                                        fem_ir::extract_spc_prescribed(
                                            cs,
                                            &phys.physical.dof_layout,
                                        )?,
                                    )?),
                                    None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                                }
                            };
                            let (next, tok) = pass.forward(alg.reduced)?;
                            if let Some(ref b) = alg.companion_matrix {
                                alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                            }
                            alg.reduced = next;
                            alg.spc_pass_for_cache = Some((Arc::clone(&pass), tok.clone()));
                            alg.frames.push((pass, tok));
                        } else {
                            let (c_s, c_m) = if homogeneous {
                                (
                                    phys.physical
                                        .constraints_support
                                        .as_ref()
                                        .map(|(c, g)| (c.clone(), vec![0.0; g.len()])),
                                    phys.physical
                                        .constraints_mpc
                                        .as_ref()
                                        .map(|(c, g)| (c.clone(), vec![0.0; g.len()])),
                                )
                            } else {
                                (
                                    phys.physical.constraints_support.clone(),
                                    phys.physical.constraints_mpc.clone(),
                                )
                            };
                            let pass = Arc::new(EliminationConstraintPass::try_new(c_s, c_m)?);
                            let (next, tok) = pass.forward(alg.reduced)?;
                            if let Some(ref b) = alg.companion_matrix {
                                alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                            }
                            alg.reduced = next;
                            alg.elim_mpc_for_mult = Some((Arc::clone(&pass), tok.clone()));
                            alg.frames.push((pass, tok));
                        }
                        true
                    }
                    ConstraintMethod::Penalty {
                        alpha,
                        cond_warn_threshold,
                    } => {
                        let pass = Arc::new(PenaltyConstraintPass::with_threshold(
                            alpha,
                            cond_warn_threshold,
                            phys.physical.constraints_support.clone(),
                            phys.physical.constraints_mpc.clone(),
                        )?);
                        let (next, tok) = pass.forward(alg.reduced)?;
                        alg.reduced = next;
                        alg.frames.push((pass, tok));
                        true
                    }
                    ConstraintMethod::Lagrange => {
                        let pass = Arc::new(LagrangeConstraintPass::try_new(
                            phys.physical.constraints_support.clone(),
                            phys.physical.constraints_mpc.clone(),
                        )?);
                        let (next, tok) = pass.forward(alg.reduced)?;
                        alg.reduced = next;
                        alg.frames.push((pass, tok));
                        true
                    }
                }
            }
            "auto_spc" => {
                let (enabled, tol) = if let Some(cfg) = &phys.effective_config {
                    (cfg.enable_auto_spc, cfg.auto_spc_tol)
                } else if homogeneous {
                    let en = sol103_ov
                        .and_then(|c| c.0.enable_auto_spc)
                        .or_else(|| sol105_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol108_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol109_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol111_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol112_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| param_opt_bool(ctx.params, "enabled"))
                        .unwrap_or_else(|| case.auto_spc == Some(true));
                    let t = sol103_ov
                        .map(|c| c.0.auto_spc_tol)
                        .or_else(|| sol105_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol108_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol109_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol111_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol112_ov.map(|c| c.0.auto_spc_tol))
                        .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-15));
                    (en, t)
                } else {
                    let en = param_opt_bool(ctx.params, "enabled")
                        .unwrap_or_else(|| case.auto_spc == Some(true));
                    let t = param_f64(ctx.params, "tol", 1e-12);
                    (en, t)
                };

                alg.enable_auto_spc = enabled;
                alg.auto_spc_tol = tol;

                if enabled {
                    // Enforce P0-1 guard directly even if called standalone!
                    if matches!(alg.constraint_method, ConstraintMethod::Lagrange)
                        || alg.reduced.properties.is_saddle_point
                    {
                        let mut dummy_cfg = SubcaseSolveConfig::default();
                        dummy_cfg.constraint_method = ConstraintMethod::Lagrange;
                        dummy_cfg.enable_auto_spc = true;
                        validate_subcase_solve_config(&dummy_cfg)?;
                    }

                    let reduced_to_full: Option<Vec<usize>> =
                        if let Some((_, ref tok)) = alg.spc_pass_for_cache {
                            match &tok.payload {
                                UndoPayload::DofElimination { free_to_full, .. } => {
                                    Some(free_to_full.clone())
                                }
                                _ => None,
                            }
                        } else if let Some((_, ref tok)) = alg.elim_mpc_for_mult {
                            EliminationConstraintPass::master_to_full_dofs(tok)
                        } else {
                            None
                        };

                    let nodal_blocks = reduced_to_full
                        .as_deref()
                        .map(|r2f| build_reduced_nodal_blocks(&phys.physical.dof_layout, r2f))
                        .unwrap_or_default();

                    let ratio_tol = case.auto_spc_eps.unwrap_or(tol.max(1e-8));
                    let mut pass_obj = AutoSpcPass::try_new(tol)?;
                    if !nodal_blocks.is_empty() {
                        pass_obj = pass_obj.with_nodal_blocks(nodal_blocks, ratio_tol);
                    }
                    let pass = Arc::new(pass_obj);
                    let (next, tok) = pass.forward(alg.reduced)?;
                    if let Some(ref b) = alg.companion_matrix {
                        alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                    }
                    if let (Some(report), Some(r2f)) =
                        (pass.last_report(), reduced_to_full.as_deref())
                    {
                        for &(red_dof, _) in &report.constrained_dofs {
                            if let Some(&phys_dof) = r2f.get(red_dof) {
                                if phys_dof < alg.support_dof_mask.len() {
                                    alg.support_dof_mask[phys_dof] = true;
                                }
                            }
                        }
                    }
                    alg.reduced = next;
                    alg.auto_spc_for_vec = Some((Arc::clone(&pass), tok.clone()));
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "scaling" | "equilibration_scaling" => {
                let enabled = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.enable_scaling)
                    .unwrap_or_else(|| param_bool(ctx.params, "enabled", false));
                alg.enable_scaling = enabled;
                if enabled {
                    let min_diag = param_f64(ctx.params, "tol", 1e-30);
                    let pass = Arc::new(EquilibrationScalingPass::try_new(min_diag)?);
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "reordering" => {
                let enabled = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.enable_reordering)
                    .unwrap_or_else(|| param_bool(ctx.params, "enabled", false));
                alg.enable_reordering = enabled;
                if enabled {
                    let pass = Arc::new(ReorderingPass::new());
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "expand_symmetry" => {
                let solver_choice = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.solver)
                    .unwrap_or(parse_solver_choice(ctx.params)?);
                let explicit = param_opt_bool(ctx.params, "enabled");
                let needs_general = match explicit {
                    Some(flag) => flag,
                    None => solver_choice.requires_general_storage(),
                };
                if needs_general && alg.reduced.matrix.storage() != MatrixStorage::General {
                    let pass = Arc::new(ExpandSymmetryPass::new());
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            other => {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Unknown pass '{other}' in 'pass.apply'"),
                ));
            }
        };

        let active_dofs = alg.reduced.active_dof_count;
        ctx.state_bag.insert(out_slot, Arc::new(alg));
        Ok(serde_json::json!({
            "pass": pass_raw,
            "applied": applied,
            "active_dof_count": active_dofs,
        }))
    }
}

fn init_algebraic_from_physical(
    phys: &PhysicalSystemArtifact,
    ctx: &OperatorContext<'_>,
) -> AlgebraicSystemArtifact {
    let mut comp = None;
    let mut coupled = false;
    let mut preload_id = None;
    if let Some(comp_slot) = ctx.inputs.get("companion") {
        if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(comp_slot) {
            comp = Some((*mat_art.matrix).clone());
            coupled = mat_art.coupled_mass;
            preload_id = mat_art.preload_subcase_id;
        }
    }
    AlgebraicSystemArtifact {
        subcase_id: phys.subcase_id,
        reduced: phys.physical.into_initial_reduced(),
        companion_matrix: comp,
        companion_coupled_mass: coupled,
        companion_preload_subcase_id: preload_id,
        frames: Vec::new(),
        rot_pass: None,
        spc_pass_for_cache: None,
        elim_mpc_for_mult: None,
        auto_spc_for_vec: None,
        support_dof_mask: phys.support_dof_mask.clone(),
        constraint_method: phys
            .effective_config
            .as_ref()
            .map(|c| c.constraint_method)
            .unwrap_or(ConstraintMethod::Elimination),
        enable_local_rotation: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_local_rotation)
            .unwrap_or(true),
        enable_auto_spc: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_auto_spc)
            .unwrap_or(false),
        auto_spc_tol: phys
            .effective_config
            .as_ref()
            .map(|c| c.auto_spc_tol)
            .unwrap_or(1e-12),
        enable_scaling: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_scaling)
            .unwrap_or(false),
        enable_reordering: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_reordering)
            .unwrap_or(false),
        fast_path_num_key: None,
        preload_cache_hit: None,
        custom_pass_modified: false,
        pre_custom_versions: None,
    }
}

// ============================================================================
// 4b. Fine-Grained Direct Solver Micro-Operators:
//     `solver.analyze` -> `solver.factorize` -> `solver.solve`
// ============================================================================

struct ExtractedAlgebraicInput {
    subcase_id: u32,
    reduced: ReducedSystem,
    versions: VersionChain,
    /// Stable pre-pass pattern/numeric versions (from `PhysicalSystemArtifact` when present,
    /// else `reduced.versions`) so multi-subcase workflows sharing `(K, constraints)` hit
    /// symbolic and numeric reuse even though `pass.apply` stamps fresh per-subcase pass versions.
    reuse_pattern_version: PatternVersion,
    reuse_numeric_version: NumericVersion,
    constraint_sig: u64,
    custom_pass_modified: bool,
    preload_cache_hit: Option<u32>,
}

fn extract_algebraic_input(
    ctx: &OperatorContext<'_>,
    op_name: &str,
    alg_slot: &str,
    phys_slot: &str,
) -> KernelResult<ExtractedAlgebraicInput> {
    let phys_opt = ctx.state_bag.get::<PhysicalSystemArtifact>(phys_slot);
    if let Some(alg) = ctx.state_bag.get::<AlgebraicSystemArtifact>(alg_slot) {
        let subcase_id = phys_opt.map(|p| p.subcase_id).unwrap_or(alg.reduced.subcase_id);
        let versions = alg.pre_custom_versions.unwrap_or(alg.reduced.versions);
        let (reuse_pattern_version, reuse_numeric_version, constraint_sig) =
            if let Some(phys) = phys_opt {
                let has_local_frames = ctx
                    .host_ref::<crate::ControlSession>()
                    .and_then(|s| s.current_case().ok())
                    .map(|c| !c.mesh.node_frames.is_empty())
                    .unwrap_or(false);
                let sig_cfg = phys.effective_config.clone().unwrap_or_else(|| SubcaseSolveConfig {
                    constraint_method: alg.constraint_method,
                    solver: LinearSolverChoice::FaerLlt,
                    storage: phys.storage,
                    deterministic: phys.deterministic,
                    enable_local_rotation: alg.enable_local_rotation,
                    enable_auto_spc: alg.enable_auto_spc,
                    auto_spc_tol: alg.auto_spc_tol,
                    enable_scaling: alg.enable_scaling,
                    enable_reordering: alg.enable_reordering,
                });
                (
                    phys.versions.pattern,
                    phys.versions.numeric,
                    constraint_structure_signature(
                        phys.constraint_set.as_ref(),
                        &sig_cfg,
                        has_local_frames,
                    ),
                )
            } else {
                (alg.reduced.versions.pattern, alg.reduced.versions.numeric, 0)
            };
        let preload_cache_hit = phys_opt
            .and_then(|p| p.preload_cache_hit)
            .or(alg.preload_cache_hit);
        return Ok(ExtractedAlgebraicInput {
            subcase_id,
            reduced: alg.reduced.clone(),
            versions,
            reuse_pattern_version,
            reuse_numeric_version,
            constraint_sig,
            custom_pass_modified: alg.custom_pass_modified,
            preload_cache_hit,
        });
    }
    if let Some(red) = ctx.state_bag.get::<ReducedSystemArtifact>(alg_slot) {
        return Ok(ExtractedAlgebraicInput {
            subcase_id: red.0.subcase_id,
            reduced: red.0.clone(),
            versions: red.0.versions,
            reuse_pattern_version: red.0.versions.pattern,
            reuse_numeric_version: red.0.versions.numeric,
            constraint_sig: 0,
            custom_pass_modified: false,
            preload_cache_hit: None,
        });
    }
    Err(control_error(
        control_error_code::INVALID_WORKFLOW,
        format!(
            "Operator '{op_name}' missing AlgebraicSystemArtifact or ReducedSystemArtifact in slot '{alg_slot}'"
        ),
    ))
}

/// Stage 1 of direct sparse linear solving: symbolic analysis (`PatternVersion -> SymbolicFactor`).
///
/// Works both inside a FEM `ControlSession` workflow (`sol.algebraic`) and in pure algebraic /
/// FVM / MPM workflows (`algebra.reduced_system`) with zero physics coupling. Reuses an existing
/// `SymbolicFactorArtifact` in the output slot when `reuse=true` (default) and
/// `(solver_id, pattern_version, dim, nnz, storage)` match.
#[derive(Debug, Default)]
pub struct SolverAnalyzeOperator;

impl WorkflowOperator for SolverAnalyzeOperator {
    fn op_id(&self) -> &str {
        "solver.analyze"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "symbolic", "solver.symbolic").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let solver_choice = if ctx.params.get("solver").is_some() {
            parse_solver_choice(ctx.params)?
        } else if let Some(cfg) = phys_cfg {
            cfg.solver
        } else {
            LinearSolverChoice::FaerLlt
        };

        if !solver_choice.is_direct() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Operator 'solver.analyze' requires a direct LinearSolver plugin, got '{}'",
                    solver_choice.plugin_id()
                ),
            ));
        }

        let solver_id = solver_choice.plugin_id().to_string();
        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let pattern_version = input.reuse_pattern_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<SymbolicFactorArtifact>(&out_slot) {
                if existing.solver_id == solver_id
                    && existing.pattern_version == pattern_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    let analyze_count = updated.solver.symbolic_analyze_count();
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "solver_id": solver_id,
                        "dim": dim,
                        "nnz": nnz,
                        "reused": true,
                        "symbolic_analyze_count": analyze_count,
                    }));
                }
            }
        }

        let registry = cached_default_plugin_registry()?;
        registry.validate_solver_compatibility(&input.reduced.properties, &solver_id, None)?;

        let default_threads = ctx
            .host_ref::<crate::ControlSession>()
            .map(|s| s.budget().max_threads.max(1))
            .unwrap_or(1);
        let deterministic = param_bool(
            ctx.params,
            "deterministic",
            phys_cfg.map(|c| c.deterministic).unwrap_or(false),
        );
        let threads = param_usize(ctx.params, "threads", default_threads).max(1);
        let solver: Arc<dyn LinearSolver> =
            Arc::from(solvers().direct(&solver_id, SolverOptions::new(deterministic, threads))?);

        let pattern = input.reduced.matrix.pattern();
        let symbolic: Arc<dyn SymbolicFactor> =
            Arc::from(solver.analyze(&pattern, pattern_version)?);
        let analyze_count = solver.symbolic_analyze_count();

        ctx.state_bag.insert(
            out_slot,
            Arc::new(SymbolicFactorArtifact {
                solver_id: solver_id.clone(),
                pattern_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                solver,
                symbolic,
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": solver_id,
            "dim": dim,
            "nnz": nnz,
            "reused": false,
            "symbolic_analyze_count": analyze_count,
        }))
    }
}

/// Stage 2 of direct sparse linear solving: numeric factorization (`(SymbolicFactor, A) -> NumericFactor`).
///
/// Consumes the zero-copy `SymbolicFactorArtifact` produced by `solver.analyze` and reuses an
/// existing `NumericFactorArtifact` in the output slot when `reuse=true` (default) and
/// `(solver_id, pattern_version, numeric_version, dim, nnz, storage)` match.
#[derive(Debug, Default)]
pub struct SolverFactorizeOperator;

impl WorkflowOperator for SolverFactorizeOperator {
    fn op_id(&self) -> &str {
        "solver.factorize"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let sym_slot = slot_in(ctx, "symbolic", "solver.symbolic");
        let out_slot = slot_out(ctx, "numeric", "solver.numeric").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let sym = ctx
            .state_bag
            .get::<SymbolicFactorArtifact>(sym_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'solver.factorize' missing SymbolicFactorArtifact in slot '{sym_slot}'"
                    ),
                )
            })?
            .clone();

        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let numeric_version = input.reuse_numeric_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<NumericFactorArtifact>(&out_slot) {
                if existing.solver_id == sym.solver_id
                    && existing.pattern_version == sym.pattern_version
                    && existing.numeric_version == numeric_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    updated.symbolic_reused = true;
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "solver_id": sym.solver_id,
                        "dim": dim,
                        "nnz": nnz,
                        "symbolic_reused": true,
                        "reused": true,
                    }));
                }
            }
        }

        let factor: Arc<dyn NumericFactor> = Arc::from(sym.solver.factorize(
            sym.symbolic.as_ref(),
            &input.reduced.matrix,
            numeric_version,
        )?);

        ctx.state_bag.insert(
            out_slot,
            Arc::new(NumericFactorArtifact {
                solver_id: sym.solver_id.clone(),
                pattern_version: sym.pattern_version,
                numeric_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                reduced_matrix: input.reduced.matrix.clone(),
                factor,
                symbolic_reused: sym.reused,
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": sym.solver_id,
            "dim": dim,
            "nnz": nnz,
            "symbolic_reused": sym.reused,
            "reused": false,
        }))
    }
}

/// Stage 3 of direct sparse linear solving: triangular back-substitution (`(NumericFactor, b) -> x`).
///
/// Consumes the zero-copy `NumericFactorArtifact` from `solver.factorize` and writes a standard
/// `LinearSolutionArtifact` into `sol.solution` (drop-in compatible with `pass.recover` and
/// `fem.recover_fields`), verifying exact §7.2 `linear_backward_error` on every RHS solve.
#[derive(Debug, Default)]
pub struct SolverSolveOperator;

impl WorkflowOperator for SolverSolveOperator {
    fn op_id(&self) -> &str {
        "solver.solve"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let num_slot = slot_in(ctx, "numeric", "solver.numeric");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let num = ctx
            .state_bag
            .get::<NumericFactorArtifact>(num_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'solver.solve' missing NumericFactorArtifact in slot '{num_slot}'"
                    ),
                )
            })?
            .clone();

        let (u_red, berr) = if input.reduced.active_dof_count == 0 {
            (Vec::new(), 0.0)
        } else {
            let mut u = vec![0.0_f64; input.reduced.active_dof_count];
            num.factor.solve(&input.reduced.rhs, &mut u)?;
            let berr = fem_ir::linear_backward_error(
                &num.reduced_matrix,
                &u,
                &input.reduced.rhs,
            )?;
            (u, berr)
        };

        kits::algebra::verify_linear_backward_error(berr)?;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: num.symbolic_reused,
                factorization_reused: num.reused,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": num.solver_id,
            "backward_error": berr,
            "symbolic_reused": num.symbolic_reused,
            "factorization_reused": num.reused,
        }))
    }
}

// ============================================================================
// 4c. Fine-Grained Iterative Micro-Operators (`precond.setup` -> `solver.iterative`)
//     and Adaptive Matrix Selector (`solver.select` / `solver.auto`)
// ============================================================================

/// Builds and caches a reusable orthogonal `Preconditioner` (`identity`, `jacobi`, `ic0`, `ilu0`,
/// `amg`) in `StateBag` (`solver.precond`) for zero-copy reuse across multiple RHS solves,
/// subcases, or time steps. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct PrecondSetupOperator;

impl WorkflowOperator for PrecondSetupOperator {
    fn op_id(&self) -> &str {
        "precond.setup"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "precond", "solver.precond").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let precond_choice = if let Some(p) = ctx.params.get("precond").and_then(|v| v.as_str()) {
            parse_precond(p)?
        } else if let Some(pid) = phys_cfg.and_then(|c| c.solver.precond_id()) {
            parse_precond(pid)?
        } else {
            PrecondChoice::Amg
        };

        let precond_id = precond_choice.plugin_id().to_string();
        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let pattern_version = input.reuse_pattern_version;
        let numeric_version = input.reuse_numeric_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<PreconditionerArtifact>(&out_slot) {
                if existing.precond_id == precond_id
                    && existing.pattern_version == pattern_version
                    && existing.numeric_version == numeric_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "precond_id": precond_id,
                        "dim": dim,
                        "nnz": nnz,
                        "reused": true,
                    }));
                }
            }
        }

        let built = build_preconditioner(precond_choice, &input.reduced.matrix)?.ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to build preconditioner '{precond_id}'"),
            )
        })?;

        ctx.state_bag.insert(
            out_slot,
            Arc::new(PreconditionerArtifact {
                precond_id: precond_id.clone(),
                pattern_version,
                numeric_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                precond: Arc::from(built),
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "precond_id": precond_id,
            "dim": dim,
            "nnz": nnz,
            "reused": false,
        }))
    }
}

/// Iterative Krylov linear solve micro-operator (`solver.iterative`).
///
/// Consumes an optional cached `PreconditionerArtifact` from `solver.precond` (zero-copy `Arc`
/// reuse across RHS solves/subcases) or constructs the requested preconditioner on demand,
/// verifies true convergence & backward error, and writes a standard `LinearSolutionArtifact` to
/// `sol.solution`. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverIterativeOperator;

impl WorkflowOperator for SolverIterativeOperator {
    fn op_id(&self) -> &str {
        "solver.iterative"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let pc_slot = slot_in(ctx, "precond", "solver.precond");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let solver_name = if let Some(s) = ctx.params.get("solver").and_then(|v| v.as_str()) {
            s.to_string()
        } else if let Some(cfg) = phys_cfg.filter(|c| !c.solver.is_direct()) {
            cfg.solver.plugin_id().to_string()
        } else {
            "pcg".to_string()
        };
        let tol = param_f64(ctx.params, "tol", 1e-10);
        let max_iters = param_usize(ctx.params, "max_iters", 2000);
        let restart = param_usize(ctx.params, "restart", 50);

        let cached_pc = ctx
            .state_bag
            .get::<PreconditionerArtifact>(pc_slot)
            .cloned();

        let (pc_id_str, pc_arc, precond_reused): (
            String,
            Option<Arc<dyn Preconditioner>>,
            bool,
        ) = if let Some(art) = cached_pc {
            (art.precond_id.clone(), Some(Arc::clone(&art.precond)), art.reused)
        } else {
            let pc_choice = parse_precond(param_str(ctx.params, "precond", "identity"))?;
            let built = build_preconditioner(pc_choice, &input.reduced.matrix)?;
            (
                pc_choice.plugin_id().to_string(),
                built.map(Arc::from),
                false,
            )
        };

        let pc_choice_for_choice = parse_precond(&pc_id_str)?;
        let solver_choice = LinearSolverChoice::from_plugin_id(
            &solver_name,
            tol,
            max_iters,
            restart,
            pc_choice_for_choice,
        )?;
        if solver_choice.is_direct() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Operator 'solver.iterative' requires an iterative Krylov plugin, got '{}'",
                    solver_choice.plugin_id()
                ),
            ));
        }

        let solver_id = solver_choice.plugin_id();
        let registry = cached_default_plugin_registry()?;
        let precond_check = (pc_id_str != "precond.identity").then_some(pc_id_str.as_str());
        registry.validate_solver_compatibility(
            &input.reduced.properties,
            solver_id,
            precond_check,
        )?;

        let deterministic = param_bool(
            ctx.params,
            "deterministic",
            phys_cfg.map(|c| c.deterministic).unwrap_or(true),
        );
        let threads = param_usize(ctx.params, "threads", 1).max(1);
        let mut opts = SolverOptions::new(deterministic, threads);
        opts.restart = restart;

        let (u_red, iterations, berr) = if input.reduced.active_dof_count == 0 {
            (Vec::new(), 0usize, 0.0)
        } else {
            let solver = solvers().iterative(solver_id, opts)?;
            let mut u = vec![0.0_f64; input.reduced.active_dof_count];
            let stats = solver.solve_assembled(
                &input.reduced.matrix,
                pc_arc,
                &input.reduced.rhs,
                &mut u,
                tol,
                max_iters,
            )?;
            stats.require_convergence(tol)?;
            let berr = fem_ir::linear_backward_error(
                &input.reduced.matrix,
                &u,
                &input.reduced.rhs,
            )?;
            let berr_limit = (1e3 * tol).max(1e-3);
            if !berr.is_finite() || berr > berr_limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!(
                        "{}: backward error {:.3e} exceeds limit {:.3e}",
                        solver_id, berr, berr_limit
                    ),
                ));
            }
            (u, stats.iterations, berr)
        };

        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: precond_reused,
                factorization_reused: precond_reused,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": solver_id,
            "precond_id": pc_id_str,
            "iterations": iterations,
            "backward_error": berr,
            "precond_reused": precond_reused,
        }))
    }
}

fn parse_selection_hints(ctx: &OperatorContext<'_>) -> SelectionHints {
    let default_threads = ctx
        .host_ref::<crate::ControlSession>()
        .map(|s| s.budget().max_threads.max(1))
        .unwrap_or(1);
    let default_mem_bytes = ctx
        .host_ref::<crate::ControlSession>()
        .and_then(|s| s.budget().max_memory_mb)
        .map(|mb| (mb as usize).saturating_mul(1024 * 1024));
    let memory_budget_bytes = param_opt_usize(ctx.params, "memory_budget_bytes")
        .or_else(|| {
            param_opt_usize(ctx.params, "memory_budget_mb")
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .or(default_mem_bytes);

    SelectionHints {
        expected_rhs_count: param_usize(ctx.params, "expected_rhs_count", 1).max(1),
        tol: param_f64(ctx.params, "tol", 1e-10),
        max_iters: param_usize(ctx.params, "max_iters", 2000).max(1),
        restart: param_usize(ctx.params, "restart", 50).max(1),
        memory_budget_bytes,
        allow_ooc: param_bool(ctx.params, "allow_ooc", false),
        deterministic: param_bool(ctx.params, "deterministic", false),
        thread_budget: param_usize(ctx.params, "threads", default_threads).max(1),
        prefer_iterative: param_bool(ctx.params, "prefer_iterative", false),
        ooc_scratch_dir: ctx
            .params
            .get("ooc_scratch_dir")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
    }
}

/// Matrix-driven adaptive solver selector micro-operator (`solver.select`).
///
/// Accepts a bare `CscMatrix` (from `AlgebraicSystemArtifact`, `ReducedSystemArtifact`, or
/// `MatrixArtifact`), extracts $O(\text{nnz})$ matrix features, produces a ranked primary+fallback
/// `SolverPlanArtifact`, and stores it in `solver.plan`. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverSelectOperator;

impl WorkflowOperator for SolverSelectOperator {
    fn op_id(&self) -> &str {
        "solver.select"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "plan", "solver.plan").to_string();

        let matrix: CscMatrix = if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(alg_slot)
        {
            (*mat_art.matrix).clone()
        } else {
            extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?
                .reduced
                .matrix
        };

        let hints = parse_selection_hints(ctx);
        let plan = select_solver_for_matrix(&matrix, &hints)?;
        let out_json = serde_json::to_value(&plan).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize SolverPlan: {e}"),
            )
        })?;
        ctx.state_bag
            .insert(out_slot, Arc::new(SolverPlanArtifact(plan)));
        Ok(out_json)
    }
}

/// Adaptive linear solve micro-operator (`solver.auto`).
///
/// Extracts matrix features, plans primary + fallback backends from `SolverCatalog`, executes with
/// automatic storage promotion and verified fallback, writes `SolverPlanArtifact` to `solver.plan`
/// and a drop-in `LinearSolutionArtifact` to `sol.solution`. Physics-agnostic
/// (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverAutoOperator;

impl WorkflowOperator for SolverAutoOperator {
    fn op_id(&self) -> &str {
        "solver.auto"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let plan_slot = slot_out(ctx, "plan", "solver.plan").to_string();
        let sol_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                sol_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let hints = parse_selection_hints(ctx);
        let mut u_red = vec![0.0_f64; input.reduced.active_dof_count];
        let report = auto_solve_csc(&input.reduced.matrix, &input.reduced.rhs, &mut u_red, &hints)?;

        ctx.state_bag
            .insert(plan_slot, Arc::new(SolverPlanArtifact(report.plan.clone())));
        ctx.state_bag.insert(
            sol_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: report.backward_error,
                symbolic_reused: false,
                factorization_reused: false,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "inferred_class": report.plan.profile.inferred_class,
            "selected_solver_id": report.selected_solver_id,
            "selected_precond_id": report.selected_precond_id,
            "used_fallback": report.used_fallback,
            "iterations": report.iterations,
            "backward_error": report.backward_error,
            "attempts": report.attempts,
            "rationale": report.plan.rationale,
            "warnings": report.plan.warnings,
        }))
    }
}

// ============================================================================
// 4d. Cross-Method Zero-Copy Field Transfer (`transfer.map_field`) &
//     Thermal Injection (`fem.apply_nodal_temperature`) for FVM x FEM Coupling
// ============================================================================

/// Domain-agnostic field transfer micro-operator (`transfer.map_field`).
///
/// Maps a [`PointCloudFieldArtifact`] from any source solver (e.g. FVM cell temperatures or MPM
/// particle fields) onto target coordinates (either an explicit `PointCloudFieldArtifact` target
/// slot OR the active FEM `ControlSession`'s mesh nodes) using [`kits::transfer::FieldTransferPlan`].
/// Stores the resulting zero-copy [`FieldBufferArtifact`] in `StateBag`.
#[derive(Debug, Default)]
pub struct TransferMapFieldOperator;

impl WorkflowOperator for TransferMapFieldOperator {
    fn op_id(&self) -> &str {
        "transfer.map_field"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let src_slot = slot_in(ctx, "source", "fvm.phi_cloud");
        let dst_pts_slot = ctx.inputs.get("target_points").map(String::as_str);
        let out_slot = slot_out(ctx, "mapped", "transfer.mapped_field").to_string();

        let src = ctx
            .state_bag
            .get::<PointCloudFieldArtifact>(src_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'transfer.map_field' missing PointCloudFieldArtifact in slot '{src_slot}'"
                    ),
                )
            })?
            .clone();

        let (dst_points, default_loc): (Vec<[f64; 3]>, LocationTag) = if let Some(slot) =
            dst_pts_slot
        {
            let target = ctx
                .state_bag
                .get::<PointCloudFieldArtifact>(slot)
                .ok_or_else(|| {
                    control_error(
                        control_error_code::INVALID_WORKFLOW,
                        format!(
                            "Operator 'transfer.map_field' missing target PointCloudFieldArtifact in slot '{slot}'"
                        ),
                    )
                })?;
            (target.points.to_vec(), target.field.meta().location.clone())
        } else if let Some(session) = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()) {
            let case = session.current_case()?;
            (case.mesh.coords.clone(), LocationTag::new("Node"))
        } else {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'transfer.map_field' requires either inputs['target_points'] or an active ControlSession",
            ));
        };

        let method = match param_str(ctx.params, "method", "inverse_distance")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" => kits::transfer::TransferMethod::Nearest,
            "shepard" | "shepard_radius" => kits::transfer::TransferMethod::ShepardRadius {
                radius: param_f64(ctx.params, "radius", 1.0),
                power: param_f64(ctx.params, "power", 2.0),
            },
            _ => kits::transfer::TransferMethod::InverseDistance {
                k: param_usize(ctx.params, "k", 4).max(1),
                power: param_f64(ctx.params, "power", 2.0),
            },
        };

        let dst_name = param_str(ctx.params, "field_name", "mapped_temperature");
        let dst_loc = ctx
            .params
            .get("location")
            .and_then(|v| v.as_str())
            .map(LocationTag::new)
            .unwrap_or(default_loc);

        let plan = kits::transfer::FieldTransferPlan::build(&src.points, &dst_points, method)?;
        let (mapped_buf, report) = plan.apply(&src.field, dst_name, dst_loc)?;

        let out_json = serde_json::to_value(&report).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize TransferReport: {e}"),
            )
        })?;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(FieldBufferArtifact {
                field: mapped_buf,
                transfer_report: Some(report),
            }),
        );
        Ok(out_json)
    }
}

/// Injects a mapped nodal temperature `FieldBufferArtifact` from `StateBag` into the active FEM
/// `ControlSession` as a `ThermalLoadSet` (bumping `rhs_version` only so existing stiffness
/// symbolic/numeric factorizations stay warm across coupled FVM->FEM steps!).
#[derive(Debug, Default)]
pub struct FemApplyNodalTemperatureOperator;

impl WorkflowOperator for FemApplyNodalTemperatureOperator {
    fn op_id(&self) -> &str {
        "fem.apply_nodal_temperature"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let field_slot = slot_in(ctx, "temperature", "transfer.mapped_field");
        let field_art = ctx
            .state_bag
            .get::<FieldBufferArtifact>(field_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.apply_nodal_temperature' missing FieldBufferArtifact in slot '{field_slot}'"
                    ),
                )
            })?
            .clone();

        let vals = field_art.field.as_f64_slice()?;
        let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.apply_nodal_temperature' requires an active ControlSession",
            )
        })?;
        let n_nodes = session.current_case()?.mesh.num_nodes();
        if vals.len() != n_nodes {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "Mapped temperature field length {} != FEM mesh node count {n_nodes}",
                    vals.len()
                ),
            ));
        }

        let scale = param_f64(ctx.params, "scale", 1.0);
        let offset = param_f64(ctx.params, "offset", 0.0);
        let thermal_set_id = param_opt_u32(ctx.params, "thermal_set_id").unwrap_or(9001);
        let bind_subcases = param_bool(ctx.params, "bind_subcases", true);

        let mut nodal_temps = BTreeMap::new();
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            let t = v * scale + offset;
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            nodal_temps.insert(fem_ir::NodeId(i), t);
        }

        let snap_id = session.apply_nodal_temperatures(
            thermal_set_id,
            nodal_temps,
            None,
            bind_subcases,
            format!("apply_nodal_temperature(set={thermal_set_id})"),
        )?;

        Ok(serde_json::json!({
            "snapshot_id": snap_id.0,
            "thermal_set_id": thermal_set_id,
            "num_nodes": n_nodes,
            "t_min": t_min,
            "t_max": t_max,
        }))
    }
}

// ============================================================================
// 5. `solver.linear`
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverLinearOperator;

impl WorkflowOperator for SolverLinearOperator {
    fn op_id(&self) -> &str {
        "solver.linear"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.linear' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let thread_budget = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.linear' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.linear' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        // Short-circuit if SOL 105 preload was already solved & cached.
        if let Some(hit_id) = phys.preload_cache_hit.or(alg.preload_cache_hit) {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: phys.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: phys.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": phys.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let cfg = match &phys.effective_config {
            Some(c) => c.clone(),
            None => SubcaseSolveConfig {
                constraint_method: alg.constraint_method,
                solver: parse_solver_choice(ctx.params)?,
                storage: phys.storage,
                deterministic: param_bool(ctx.params, "deterministic", phys.deterministic),
                enable_local_rotation: alg.enable_local_rotation,
                enable_auto_spc: alg.enable_auto_spc,
                auto_spc_tol: alg.auto_spc_tol,
                enable_scaling: alg.enable_scaling,
                enable_reordering: alg.enable_reordering,
            },
        };
        validate_subcase_solve_config(&cfg)?;

        let has_local_frames = !case.mesh.node_frames.is_empty();
        let cache = session.solver_cache();
        let (sym_key, num_key) = build_cache_keys(
            phys.versions,
            &cfg,
            phys.constraint_set.as_ref(),
            has_local_frames,
            thread_budget,
        );

        let registry = cached_default_plugin_registry()?;

        // Check SolverCache numeric hit (both pure-SPC fast path AND general direct reuse when
        // custom_pass_modified is false and reduced matrix dims match!).
        let (u_red, berr, sym_reused, fac_reused) = if alg.reduced.active_dof_count == 0 {
            (Vec::new(), 0.0, false, false)
        } else if !alg.custom_pass_modified
            && cfg.solver.is_direct()
            && cache.get_factor(&num_key).is_some_and(|e| {
                e.reduced_matrix.nrows() == alg.reduced.active_dof_count
                    && e.reduced_matrix.nnz() == alg.reduced.matrix.nnz()
            })
        {
            let entry = cache.get_factor(&num_key).expect("checked is_some");
            cache.record_numeric_and_symbolic_hit();
            let mut u_free = vec![0.0_f64; alg.reduced.active_dof_count];
            entry.factor.solve(&alg.reduced.rhs, &mut u_free)?;
            let berr = fem_ir::linear_backward_error(
                &entry.reduced_matrix,
                &u_free,
                &alg.reduced.rhs,
            )?;
            (u_free, berr, true, true)
        } else {
            registry.validate_solver_compatibility(
                &alg.reduced.properties,
                cfg.solver.plugin_id(),
                cfg.solver.precond_id(),
            )?;
            ctx.cancel.check()?;
            let mut u_red = vec![0.0_f64; alg.reduced.active_dof_count];
            let (berr, sym_reused, factor_opt) = solve_reduced_system(
                &alg.reduced,
                phys.versions,
                &cfg,
                &sym_key,
                cache,
                thread_budget,
                &mut u_red,
            )?;

            // Cache numeric factorization for subsequent subcases sharing (K, constraints, solver)!
            if !alg.custom_pass_modified {
                if let Some(factor_arc) = factor_opt {
                    let base_tok = if can_use_rhs_only_fast_path(
                        &cfg,
                        phys.is_pure_spc,
                        has_local_frames,
                    ) {
                        alg.spc_pass_for_cache.as_ref().map(|(_, t)| t.clone())
                    } else {
                        None
                    };
                    let est_bytes =
                        alg.reduced.matrix.nnz() * 24 + phys.physical.stiffness.nnz() * 16 + 4096;
                    cache.insert_factor(
                        num_key,
                        Arc::new(CachedFactorization {
                            factor: factor_arc,
                            reduced_matrix: alg.reduced.matrix.clone(),
                            physical_k: phys.physical.stiffness.clone(),
                            physical_dof_layout: phys.physical.dof_layout.clone(),
                            base_spc_token: base_tok,
                            estimated_bytes: est_bytes,
                        }),
                    );
                }
            }
            (u_red, berr, sym_reused, false)
        };

        kits::algebra::verify_linear_backward_error(berr)?;
        let sol_versions = alg.pre_custom_versions.unwrap_or(alg.reduced.versions);
        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: phys.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: sym_reused,
                factorization_reused: fac_reused,
                versions: sol_versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "backward_error": berr,
            "symbolic_reused": sym_reused,
            "factorization_reused": fac_reused,
        }))
    }
}

// ============================================================================
// 6. `solver.eigen`
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverEigenOperator;

impl WorkflowOperator for SolverEigenOperator {
    fn op_id(&self) -> &str {
        "solver.eigen"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.eigen' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol103.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol103.algebraic");
        let out_slot = slot_out(ctx, "eigen_solution", "sol103.eigen_solution").to_string();

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.eigen' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.eigen' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        let mode = param_str(ctx.params, "mode", "modes").trim().to_ascii_lowercase();
        let reduced_b = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Operator 'solver.eigen' (mode='{mode}') requires companion matrix (M or K_g) in algebraic system"),
            )
        })?;

        if alg.reduced.active_dof_count == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("Eigen subcase {} has 0 free DOFs after constraints", phys.subcase_id),
            ));
        }

        let method = resolve_eigen_method(case, &phys.load_case);
        let solver = solvers().eigen(SOLVER_EIGEN_LANCZOS_ID)?;

        let sol = match mode.as_str() {
            "modes" | "normal_modes" | "sol_103" => {
                let ov = ctx
                    .state_bag
                    .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
                let ov111 = ctx
                    .state_bag
                    .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
                let ov112 = ctx
                    .state_bag
                    .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);
                let v1_raw = ov
                    .and_then(|c| c.0.v1_hz)
                    .or_else(|| ov111.and_then(|c| c.0.v1_hz))
                    .or_else(|| ov112.and_then(|c| c.0.v1_hz))
                    .or_else(|| param_opt_f64(ctx.params, "v1_hz"))
                    .or_else(|| method.and_then(|m| m.v1));
                let v2_raw = ov
                    .and_then(|c| c.0.v2_hz)
                    .or_else(|| ov111.and_then(|c| c.0.v2_hz))
                    .or_else(|| ov112.and_then(|c| c.0.v2_hz))
                    .or_else(|| param_opt_f64(ctx.params, "v2_hz"))
                    .or_else(|| method.and_then(|m| m.v2));
                let min_hz = v1_raw.and_then(|v| if v <= 0.0 { None } else { Some(v) });
                let max_hz = v2_raw.map(|v| v.max(0.0));
                let window = if min_hz.is_some() || max_hz.is_some() {
                    EigenWindow::FrequencyHz { min_hz, max_hz }
                } else {
                    EigenWindow::Unbounded
                };
                let requested_nd = ov
                    .and_then(|c| c.0.num_modes)
                    .or_else(|| ov111.and_then(|c| c.0.num_modes))
                    .or_else(|| ov112.and_then(|c| c.0.num_modes))
                    .or_else(|| param_opt_usize(ctx.params, "num_modes"))
                    .or_else(|| method.and_then(|m| m.nd))
                    .or_else(|| if max_hz.is_some() { None } else { Some(10) });
                let clamped_nd =
                    requested_nd.map(|nd| nd.min(alg.reduced.active_dof_count).max(1));
                let norm = method
                    .map(|m| map_norm_spec(m.norm))
                    .unwrap_or(EigenNormalization::MassNormalized);
                let tol = ov
                    .map(|c| c.0.tol)
                    .or_else(|| ov111.map(|c| c.0.eigen_tol))
                    .or_else(|| ov112.map(|c| c.0.eigen_tol))
                    .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-6));
                let shift = ov
                    .and_then(|c| c.0.shift)
                    .or_else(|| ov111.and_then(|c| c.0.shift))
                    .or_else(|| ov112.and_then(|c| c.0.shift))
                    .or_else(|| param_opt_f64(ctx.params, "shift"));
                let det = ov
                    .map(|c| c.0.deterministic)
                    .or_else(|| ov111.map(|c| c.0.deterministic))
                    .or_else(|| ov112.map(|c| c.0.deterministic))
                    .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
                    || eff_threads <= 1;

                let mut eigen_cfg = EigenConfig::normal_modes(clamped_nd.unwrap_or(10))
                    .with_num_modes(clamped_nd)
                    .with_window(window)
                    .with_normalization(norm)
                    .with_tol(tol);
                eigen_cfg.shift = shift;
                eigen_cfg.deterministic = det;
                eigen_cfg.thread_budget = eff_threads;

                solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
            }
            "buckling" | "linear_buckling" | "sol_105" => {
                let ov = ctx
                    .state_bag
                    .get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);
                let v1 = ov
                    .and_then(|c| c.0.v1)
                    .or_else(|| param_opt_f64(ctx.params, "v1"))
                    .or_else(|| method.and_then(|m| m.v1));
                let v2 = ov
                    .and_then(|c| c.0.v2)
                    .or_else(|| param_opt_f64(ctx.params, "v2"))
                    .or_else(|| method.and_then(|m| m.v2));
                let window = if v1.is_some() || v2.is_some() {
                    EigenWindow::Eigenvalue { min: v1, max: v2 }
                } else {
                    EigenWindow::Unbounded
                };
                let requested_nd = ov
                    .and_then(|c| c.0.num_modes)
                    .or_else(|| param_opt_usize(ctx.params, "num_modes"))
                    .or_else(|| method.and_then(|m| m.nd))
                    .or_else(|| if v2.is_some() { None } else { Some(5) });
                let clamped_nd =
                    requested_nd.map(|nd| nd.min(alg.reduced.active_dof_count).max(1));
                let norm = method
                    .map(|m| map_norm_spec(m.norm))
                    .unwrap_or(EigenNormalization::MaxNormalized);
                let tol = ov
                    .map(|c| c.0.tol)
                    .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-6));
                let shift = ov
                    .and_then(|c| c.0.shift)
                    .or_else(|| param_opt_f64(ctx.params, "shift"));
                let det = ov
                    .map(|c| c.0.deterministic)
                    .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
                    || eff_threads <= 1;

                let mut eigen_cfg = EigenConfig::linear_buckling(clamped_nd.unwrap_or(5))
                    .with_num_modes(clamped_nd)
                    .with_window(window)
                    .with_normalization(norm)
                    .with_tol(tol);
                eigen_cfg.shift = shift;
                eigen_cfg.deterministic = det;
                eigen_cfg.thread_budget = eff_threads;

                // In SOL 105 linear buckling, when no negative lower bound V1 is specified
                // (V1 blank or V1 >= 0) and V2 is not negative, prioritize positive compressive
                // buckling load factors λ > 0 first (matching NASTRAN/MYSTRAN EIGRL/EIGB
                // conventions on symmetric ±λ problems such as lateral-torsional buckling),
                // falling back to SmallestMagnitude only if the structure has no positive modes.
                let prefer_positive = v1.map_or(true, |lo| lo >= 0.0)
                    && v2.map_or(true, |hi| hi > 0.0)
                    && shift.map_or(true, |s| s >= 0.0);
                if prefer_positive {
                    let mut pos_cfg = eigen_cfg.clone().with_target(EigenTarget::SmallestPositive);
                    pos_cfg.require_convergence = false;
                    match solver.solve(&alg.reduced.matrix, reduced_b, &pos_cfg) {
                        Ok(pos_sol) if !pos_sol.modes.is_empty() && pos_sol.stats.converged => {
                            pos_sol
                        }
                        _ => solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?,
                    }
                } else {
                    solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
                }
            }
            other => {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Unknown solver.eigen mode '{other}' (expected 'modes' or 'buckling')"),
                ));
            }
        };

        let num_modes = sol.modes.len();
        let max_res = sol.stats.max_residual;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(EigenSolutionArtifact {
                subcase_id: phys.subcase_id,
                mode: mode.clone(),
                solution: sol,
                coupled_mass: alg.companion_coupled_mass,
                preload_subcase_id: alg.companion_preload_subcase_id,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "mode": mode,
            "num_modes": num_modes,
            "max_eigen_residual": max_res,
        }))
    }
}

// ============================================================================
// 7. `pass.recover`
// ============================================================================

#[derive(Debug, Default)]
pub struct PassRecoverOperator;

impl WorkflowOperator for PassRecoverOperator {
    fn op_id(&self) -> &str {
        "pass.recover"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'pass.recover' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let mode = param_str(ctx.params, "mode", "displacement")
            .trim()
            .to_ascii_lowercase();

        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'pass.recover' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        match mode.as_str() {
            "displacement" => {
                let sol_slot = slot_in(ctx, "solution", "sol.solution");
                let out_slot = slot_out(ctx, "u_phys", "sol.u_phys").to_string();
                let sol = ctx
                    .state_bag
                    .get::<LinearSolutionArtifact>(sol_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing linear solution in slot '{sol_slot}'"),
                        )
                    })?
                    .clone();

                if let Some(hit_id) = sol.preload_cache_hit.or(alg.preload_cache_hit) {
                    ctx.state_bag.insert(
                        out_slot,
                        Arc::new(RecoveredDisplacementArtifact {
                            subcase_id: sol.subcase_id,
                            u_full: Vec::new(),
                            lambda_mpc: None,
                            backward_error: 0.0,
                            symbolic_reused: true,
                            factorization_reused: true,
                            preload_cache_hit: Some(hit_id),
                        }),
                    );
                    return Ok(serde_json::json!({
                        "subcase_id": sol.subcase_id,
                        "preload_cache_hit": true,
                    }));
                }

                let recovered = stack.recover(SystemSolution {
                    versions: sol.versions,
                    subcase_id: sol.subcase_id,
                    u: sol.u_red,
                    lambda_support: None,
                    lambda_mpc: None,
                })?;
                let n_full = recovered.u.len();
                ctx.state_bag.insert(
                    out_slot,
                    Arc::new(RecoveredDisplacementArtifact {
                        subcase_id: sol.subcase_id,
                        u_full: recovered.u,
                        lambda_mpc: recovered.lambda_mpc,
                        backward_error: sol.backward_error,
                        symbolic_reused: sol.symbolic_reused,
                        factorization_reused: sol.factorization_reused,
                        preload_cache_hit: None,
                    }),
                );
                Ok(serde_json::json!({
                    "subcase_id": sol.subcase_id,
                    "num_dofs": n_full,
                }))
            }
            "eigenmodes" | "buckling_modes" => {
                let phys_slot = slot_in(ctx, "physical", "sol103.physical");
                let eig_slot = slot_in(ctx, "eigen_solution", "sol103.eigen_solution");
                let phys = ctx
                    .state_bag
                    .get::<PhysicalSystemArtifact>(phys_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing physical system in slot '{phys_slot}'"),
                        )
                    })?
                    .clone();
                let eig = ctx
                    .state_bag
                    .get::<EigenSolutionArtifact>(eig_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing eigen solution in slot '{eig_slot}'"),
                        )
                    })?
                    .clone();

                let is_buckling = mode == "buckling_modes";
                let prefix = if is_buckling { "buckling_mode" } else { "mode" };

                let mut recovered_modes = Vec::with_capacity(eig.solution.modes.len());
                for (idx, m) in eig.solution.modes.iter().enumerate() {
                    let rec = stack.recover(SystemSolution {
                        versions: alg.reduced.versions,
                        subcase_id: alg.reduced.subcase_id,
                        u: m.eigenvector.clone(),
                        lambda_support: None,
                        lambda_mpc: None,
                    })?;
                    let (field, _, _) = build_nodal_vector_field(
                        &format!("{prefix}_{}", idx + 1),
                        case,
                        &phys.physical.dof_layout,
                        &rec.u,
                        &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
                    )?;
                    recovered_modes.push(RecoveredEigenMode {
                        mode_number: idx + 1,
                        eigenvalue: m.eigenvalue,
                        frequency_hz: if is_buckling { 0.0 } else { m.frequency_hz },
                        generalized_mass: m.generalized_norm,
                        residual: m.residual,
                        backward_error: m.backward_error,
                        phi_full: Arc::from(rec.u),
                        mode_shape_field: field,
                    });
                }

                let max_eigen_residual = eig.solution.stats.max_residual;
                let num_modes = recovered_modes.len();

                if let Some(sink) = session.event_sink() {
                    sink.emit(Event {
                        seq: 1,
                        timestamp_ms: phys.start_instant.elapsed().as_millis() as u64,
                        source: if is_buckling {
                            "control.sol105"
                        } else {
                            "control.sol103"
                        }
                        .to_string(),
                        kind: EventKind::Metric {
                            name: if is_buckling {
                                "buckling.max_residual"
                            } else {
                                "eigen.max_residual"
                            }
                            .to_string(),
                            value: max_eigen_residual,
                            unit: None,
                            tags: BTreeMap::from([(
                                "subcase".to_string(),
                                phys.subcase_id.to_string(),
                            )]),
                        },
                    });
                }

                if is_buckling {
                    let preload_slot = slot_in(ctx, "preload_result", "sol105.preload_result");
                    let preload_res = ctx
                        .state_bag
                        .get::<SubcaseResultArtifact>(preload_slot)
                        .ok_or_else(|| {
                            control_error(
                                control_error_code::INVALID_WORKFLOW,
                                format!("Operator 'pass.recover(buckling_modes)' missing preload result in '{preload_slot}'"),
                            )
                        })?
                        .result
                        .clone();
                    let sc_res = Sol105SubcaseResult {
                        subcase_id: phys.subcase_id,
                        preload_subcase_id: preload_res.subcase_id,
                        dof_layout: phys.physical.dof_layout.clone(),
                        external_ids: case.mesh.external_ids.clone(),
                        preload_result: preload_res,
                        modes: recovered_modes,
                        eigen_stats: eig.solution.stats.clone(),
                        max_eigen_residual,
                    };
                    let mut accum = ctx
                        .state_bag
                        .get::<Sol105AccumulatorArtifact>(SLOT_SOL105_ACCUMULATOR)
                        .cloned()
                        .unwrap_or_else(|| Sol105AccumulatorArtifact {
                            versions: phys.versions,
                            start_instant: phys.start_instant,
                            subcases: BTreeMap::new(),
                        });
                    accum.subcases.insert(phys.subcase_id, sc_res);
                    ctx.state_bag
                        .insert(SLOT_SOL105_ACCUMULATOR, Arc::new(accum));
                } else {
                    let sc_res = Sol103SubcaseResult {
                        subcase_id: phys.subcase_id,
                        dof_layout: phys.physical.dof_layout.clone(),
                        external_ids: case.mesh.external_ids.clone(),
                        coupled_mass: eig.coupled_mass,
                        modes: recovered_modes,
                        eigen_stats: eig.solution.stats.clone(),
                        max_eigen_residual,
                    };
                    let mut accum = ctx
                        .state_bag
                        .get::<Sol103AccumulatorArtifact>(SLOT_SOL103_ACCUMULATOR)
                        .cloned()
                        .unwrap_or_else(|| Sol103AccumulatorArtifact {
                            versions: phys.versions,
                            start_instant: phys.start_instant,
                            subcases: BTreeMap::new(),
                        });
                    accum.subcases.insert(phys.subcase_id, sc_res);
                    ctx.state_bag
                        .insert(SLOT_SOL103_ACCUMULATOR, Arc::new(accum));
                }

                Ok(serde_json::json!({
                    "subcase_id": phys.subcase_id,
                    "mode": mode,
                    "num_modes": num_modes,
                    "max_eigen_residual": max_eigen_residual,
                }))
            }
            other => Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "Unknown pass.recover mode '{other}' (expected 'displacement', 'eigenmodes', or 'buckling_modes')"
                ),
            )),
        }
    }
}

// ============================================================================
// 8. `fem.recover_fields`
// ============================================================================

#[derive(Debug, Default)]
pub struct RecoverFieldsOperator;

impl WorkflowOperator for RecoverFieldsOperator {
    fn op_id(&self) -> &str {
        "fem.recover_fields"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.recover_fields' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let u_slot = slot_in(ctx, "u_phys", "sol.u_phys");
        let out_slot = slot_out(ctx, "subcase_result", "sol.subcase_result").to_string();

        let store_as_preload = param_bool(ctx.params, "store_as_preload", false);
        let smooth_stress = param_bool(ctx.params, "smooth_stress", true);

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let rec_disp = ctx
            .state_bag
            .get::<RecoveredDisplacementArtifact>(u_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing recovered displacement in '{u_slot}'"),
                )
            })?
            .clone();

        // Handle cached SOL 105 preload hit cleanly.
        if let Some(hit_id) = phys
            .preload_cache_hit
            .or(alg.preload_cache_hit)
            .or(rec_disp.preload_cache_hit)
        {
            let cached_res = ctx
                .state_bag
                .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
                .and_then(|pc| pc.preloads.get(&hit_id))
                .map(|(_, r)| r.clone())
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("Preload cache hit for subcase {hit_id} missing from StateBag"),
                    )
                })?;
            ctx.state_bag.insert(
                out_slot,
                Arc::new(SubcaseResultArtifact {
                    result: cached_res,
                    recovery: None,
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": hit_id,
                "preload_cache_hit": true,
            }));
        }

        let lc = &phys.load_case;
        let cfg = phys
            .effective_config
            .clone()
            .unwrap_or_else(|| SubcaseSolveConfig {
                constraint_method: alg.constraint_method,
                storage: phys.storage,
                deterministic: phys.deterministic,
                enable_local_rotation: alg.enable_local_rotation,
                enable_auto_spc: alg.enable_auto_spc,
                auto_spc_tol: alg.auto_spc_tol,
                enable_scaling: alg.enable_scaling,
                enable_reordering: alg.enable_reordering,
                ..SubcaseSolveConfig::default()
            });

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let recovery = assembler.compute_internal_forces_with_thermal(
            case,
            &phys.physical,
            &rec_disp.u_full,
            lc.temp_load_set_id,
            lc.temp_init_set_id,
        )?;

        let f_mech_glob: Vec<f64> = if lc.temp_load_set_id.is_some() {
            let f_th = assembler.assemble_thermal_load_vector(
                case,
                &phys.physical.dof_layout,
                lc.temp_load_set_id,
                lc.temp_init_set_id,
            )?;
            phys.physical
                .f_ext
                .iter()
                .zip(f_th.iter())
                .map(|(&fe, &ft)| fe - ft)
                .collect()
        } else {
            phys.physical.f_ext.clone()
        };

        let (f_int_loc, f_ext_loc) = match &alg.rot_pass {
            Some(rot) => (
                rot.global_to_local(&recovery.f_int)?,
                rot.global_to_local(&f_mech_glob)?,
            ),
            None => (recovery.f_int.clone(), f_mech_glob.clone()),
        };
        let lambda_mpc = if let Some((elim_pass, tok)) = &alg.elim_mpc_for_mult {
            let (_ls, lm) = elim_pass.recover_multipliers(&f_int_loc, &f_ext_loc, tok)?;
            lm
        } else {
            rec_disp.lambda_mpc.clone()
        };

        let r_s_loc = compute_support_reactions(
            &f_int_loc,
            &f_ext_loc,
            phys.physical.constraints_mpc.as_ref().map(|(c, _)| c),
            lambda_mpc.as_deref(),
        )?;
        let reactions_vec = match &alg.rot_pass {
            Some(rot) => rot.local_to_global(&r_s_loc)?,
            None => r_s_loc.clone(),
        };
        let r_s_support_loc: Vec<f64> = r_s_loc
            .iter()
            .zip(alg.support_dof_mask.iter())
            .map(|(&val, &is_sup)| if is_sup { val } else { 0.0 })
            .collect();
        let r_s_support_glob = match &alg.rot_pass {
            Some(rot) => rot.local_to_global(&r_s_support_loc)?,
            None => r_s_support_loc.clone(),
        };

        let r_discrete_all = assembler.compute_discrete_ground_reactions(
            case,
            &phys.physical.dof_layout,
            &rec_disp.u_full,
            true,
        )?;
        let r_s_with_ground_glob: Vec<f64> = r_s_support_glob
            .iter()
            .zip(r_discrete_all.iter())
            .map(|(&rs, &rg)| rs + rg)
            .collect();

        let equilibrium = compute_case_equilibrium(
            case,
            &phys.physical.dof_layout,
            &phys.physical.stiffness,
            &rec_disp.u_full,
            &f_mech_glob,
            &r_s_with_ground_glob,
        )?;

        let equilibrium_with_mpc = if let (Some((cm, _)), Some(lm)) = (
            phys.physical.constraints_mpc.as_ref(),
            lambda_mpc.as_deref(),
        ) {
            let mut cm_t_lm = vec![0.0_f64; f_int_loc.len()];
            cm.spmv_transpose(lm, &mut cm_t_lm)?;
            let total_reac_loc: Vec<f64> = r_s_support_loc
                .iter()
                .zip(cm_t_lm.iter())
                .map(|(&rs, &cm_l)| rs - cm_l)
                .collect();
            let mut total_reac_glob = match &alg.rot_pass {
                Some(rot) => rot.local_to_global(&total_reac_loc)?,
                None => total_reac_loc,
            };
            for (dst, &rd) in total_reac_glob.iter_mut().zip(r_discrete_all.iter()) {
                *dst += rd;
            }
            compute_case_equilibrium(
                case,
                &phys.physical.dof_layout,
                &phys.physical.stiffness,
                &rec_disp.u_full,
                &f_mech_glob,
                &total_reac_glob,
            )?
        } else {
            equilibrium
        };

        let u_loc_owned = match &alg.rot_pass {
            Some(rot) => Some(rot.global_to_local(&rec_disp.u_full)?),
            None => None,
        };
        let u_loc: &[f64] = u_loc_owned.as_deref().unwrap_or(&rec_disp.u_full);

        // Mandatory P0-1 physical verification gate before accepting any subcase result!
        let max_constraint_residual = verify_subcase_physics(
            lc.id,
            &cfg,
            &rec_disp.u_full,
            u_loc,
            &reactions_vec,
            phys.physical.constraints_support.as_ref(),
            phys.physical.constraints_mpc.as_ref(),
            &equilibrium_with_mpc,
        )?;

        let (displacement_field, max_displacement, max_displacement_ext_node) =
            build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_disp.u_full,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
        let (reaction_field, _, _) = build_nodal_vector_field(
            "reaction",
            case,
            &phys.physical.dof_layout,
            &reactions_vec,
            &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
        )?;
        let (
            stress_gp_field,
            strain_gp_field,
            stress_elem_field,
            von_mises_elem_field,
            max_von_mises,
            max_von_mises_ext_elem,
            gp_ranges,
        ) = build_stress_and_strain_fields(case, &recovery)?;

        let mut smoothed_stress_by_property = BTreeMap::new();
        if smooth_stress {
            let smoothed = smooth_element_field_per_property(&case.mesh, &stress_elem_field)?;
            for (pid, sm) in smoothed {
                smoothed_stress_by_property.insert(pid, sm.field);
            }
        }

        if let Some(sink) = session.event_sink() {
            let now_ms = phys.start_instant.elapsed().as_millis() as u64;
            sink.emit(Event {
                seq: 1,
                timestamp_ms: now_ms,
                source: "control.sol101".to_string(),
                kind: EventKind::Metric {
                    name: "equilibrium.force_error".to_string(),
                    value: equilibrium.force_error,
                    unit: None,
                    tags: BTreeMap::from([("subcase".to_string(), lc.id.to_string())]),
                },
            });
            sink.emit(Event {
                seq: 2,
                timestamp_ms: now_ms,
                source: "control.sol101".to_string(),
                kind: EventKind::Timing {
                    name: format!("sol101.subcase_{}", lc.id),
                    duration_ms: phys.start_instant.elapsed().as_secs_f64() * 1000.0,
                },
            });
        }

        let attempt_id = ctx
            .state_bag
            .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
            .map(|a| a.attempt_id)
            .or_else(|| {
                ctx.state_bag
                    .get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
                    .map(|a| a.attempt_id)
            })
            .unwrap_or(0);

        let sc_res = SubcaseResult {
            subcase_id: lc.id,
            attempt_id,
            effective_config: cfg.clone(),
            versions: phys.versions,
            units_tag: case.mesh.units_tag.clone(),
            coord_frame: "Global".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            u_full: Arc::from(rec_disp.u_full),
            reactions: Arc::from(reactions_vec),
            displacement_field,
            reaction_field,
            gp_ranges,
            stress_gp_field,
            strain_gp_field,
            stress_elem_field,
            von_mises_elem_field,
            smoothed_stress_by_property,
            equilibrium,
            max_constraint_residual,
            backward_error: rec_disp.backward_error,
            max_displacement,
            max_displacement_ext_node,
            max_von_mises,
            max_von_mises_ext_elem,
            symbolic_reused: rec_disp.symbolic_reused,
            factorization_reused: rec_disp.factorization_reused,
        };

        let recovery_arc = Arc::new(recovery);
        if store_as_preload {
            let mut pcache = ctx
                .state_bag
                .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
                .cloned()
                .unwrap_or_default();
            pcache.preloads.insert(lc.id, (lc.clone(), sc_res.clone()));
            ctx.state_bag
                .insert(SLOT_SOL105_PRELOAD_CACHE, Arc::new(pcache));
        } else {
            let start_instant = ctx
                .state_bag
                .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
                .map(|a| a.start_instant)
                .unwrap_or(phys.start_instant);
            let mut accum = ctx
                .state_bag
                .get::<Sol101AccumulatorArtifact>(SLOT_SOL101_ACCUMULATOR)
                .cloned()
                .unwrap_or_else(|| Sol101AccumulatorArtifact {
                    attempt_id,
                    versions: phys.versions,
                    start_instant,
                    subcases: BTreeMap::new(),
                    effective_configs: BTreeMap::new(),
                    recoveries: BTreeMap::new(),
                });
            accum.effective_configs.insert(lc.id, cfg);
            accum.subcases.insert(lc.id, sc_res.clone());
            accum.recoveries.insert(lc.id, Arc::clone(&recovery_arc));
            ctx.state_bag
                .insert(SLOT_SOL101_ACCUMULATOR, Arc::new(accum));
        }

        ctx.state_bag.insert(
            out_slot,
            Arc::new(SubcaseResultArtifact {
                result: sc_res,
                recovery: Some(recovery_arc),
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "max_displacement": max_displacement,
            "max_von_mises": max_von_mises,
            "equilibrium_force_error": equilibrium.force_error,
            "equilibrium_moment_error": equilibrium.moment_error,
            "max_constraint_residual": max_constraint_residual,
            "backward_error": rec_disp.backward_error,
            "symbolic_reused": rec_disp.symbolic_reused,
            "factorization_reused": rec_disp.factorization_reused,
        }))
    }
}

// ============================================================================
// 9. `control.commit_attempt`
// ============================================================================

#[derive(Debug, Default)]
pub struct CommitAttemptOperator;

impl WorkflowOperator for CommitAttemptOperator {
    fn op_id(&self) -> &str {
        "control.commit_attempt"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let sol_type = param_str(ctx.params, "sol_type", "sol_101")
            .trim()
            .to_ascii_lowercase();

        let attempt_id = ctx.state_bag.get::<AttemptIdArtifact>(SLOT_NONSTATIC_ATTEMPT_ID)
            .map(|a| a.attempt_id);
        match sol_type.as_str() {
            "sol_101" | "101" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL101_ACCUMULATOR).to_string();
                let out_slot = slot_out(ctx, "result", SLOT_SOL101_RESULT).to_string();
                let accum = ctx
                    .state_bag
                    .get::<Sol101AccumulatorArtifact>(&accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 101 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let aid_from_bag = ctx
                    .state_bag
                    .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
                    .map(|a| a.attempt_id);
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(
                        control_error_code::INVALID_WORKFLOW,
                        "Operator 'control.commit_attempt' requires an active ControlSession",
                    )
                })?;
                let attempt_id = if accum.attempt_id > 0 {
                    accum.attempt_id
                } else if let Some(aid) = aid_from_bag {
                    aid
                } else {
                    session.allocate_attempt_id()
                };
                let run_res = Sol101RunResult {
                    attempt_id,
                    effective_configs: accum.effective_configs,
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                };
                let committed = session.commit_sol101_attempt(attempt_id, run_res)?;
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol101ResultArtifact(Arc::clone(&committed))));
                ctx.state_bag.insert(
                    SLOT_SOL101_RESULT,
                    Arc::new(Sol101ResultArtifact(Arc::clone(&committed))),
                );

                Ok(serde_json::json!({
                    "sol_type": "sol_101",
                    "attempt_id": committed.attempt_id,
                    "subcase_count": committed.subcases.len(),
                    "elapsed_ms": committed.elapsed_ms,
                }))
            }
            "sol_103" | "103" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL103_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol103AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 103 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol103RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL103_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol103ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL103_RESULT, Arc::new(Sol103ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_103",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL103_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_105" | "105" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL105_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol105AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 105 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol105RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL105_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol105ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL105_RESULT, Arc::new(Sol105ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_105",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL105_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_106" | "106" => {
                let in_slot = slot_in(ctx, "result", SLOT_SOL106_RESULT);
                let res_art = ctx
                    .state_bag
                    .get::<Sol106ResultArtifact>(in_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 106 result in '{in_slot}'"),
                        )
                    })?
                    .clone();
                let out_slot = slot_out(ctx, "result", SLOT_SOL106_RESULT).to_string();
                ctx.state_bag.insert(out_slot, Arc::new(res_art.clone()));
                ctx.state_bag
                    .insert(SLOT_SOL106_RESULT, Arc::new(res_art.clone()));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_106",
                    "final_load_factor": res_art.0.final_load_factor,
                    "increments": res_art.0.increments.len(),
                    "total_iterations": res_art.0.total_iterations,
                    "total_cutbacks": res_art.0.total_cutbacks,
                    "max_displacement": res_art.0.fields.max_displacement,
                    "max_kappa": res_art.0.fields.max_kappa,
                });
                let slot = SLOT_SOL106_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_108" | "108" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL108_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol108AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 108 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol108RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL108_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol108ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL108_RESULT, Arc::new(Sol108ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_108",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL108_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_111" | "111" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL111_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol111AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 111 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol111RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL111_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol111ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL111_RESULT, Arc::new(Sol111ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_111",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL111_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_109" | "109" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL109_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol109AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 109 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol109RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL109_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol109ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL109_RESULT, Arc::new(Sol109ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_109",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL109_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_112" | "112" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL112_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol112AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 112 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol112RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL112_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol112ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL112_RESULT, Arc::new(Sol112ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_112",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL112_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            other => Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Unknown sol_type '{other}' in 'control.commit_attempt'"),
            )),
        }
    }
}

// ============================================================================
// 10. `solver.nonlinear_loop` (SOL 106 Incremental Newton + LineSearch + Cutback)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverNonlinearLoopOperator;

impl WorkflowOperator for SolverNonlinearLoopOperator {
    fn op_id(&self) -> &str {
        "solver.nonlinear_loop"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.nonlinear_loop' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let thread_budget = session.budget().max_threads.max(1);

        let cfg = if let Some(ov) =
            ctx.state_bag.get::<Sol106ConfigArtifact>(SLOT_SOL106_CONFIG_OVERRIDE)
        {
            ov.0.clone()
        } else {
            let load_targets: Vec<f64> = ctx
                .params
                .get("load_targets")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect())
                .filter(|v: &Vec<f64>| !v.is_empty())
                .unwrap_or_else(|| vec![1.0]);
            Sol106Config {
                load_targets,
                method: param_str(ctx.params, "method", "full_newton").to_string(),
                solver: param_str(ctx.params, "solver", "faer_lu").to_string(),
                rel_tol: param_f64(ctx.params, "rel_tol", 1e-8),
                abs_tol: param_f64(ctx.params, "abs_tol", 1e-12),
                max_iters: param_usize(ctx.params, "max_iters", 25),
                line_search: param_bool(ctx.params, "line_search", true),
                initial_step_size: param_f64(ctx.params, "initial_step_size", 0.25),
                min_step_size: param_f64(ctx.params, "min_step_size", 1e-4),
                max_step_size: param_f64(ctx.params, "max_step_size", 1.0),
                cutback_factor: param_f64(ctx.params, "cutback_factor", 0.5),
                growth_factor: param_f64(ctx.params, "growth_factor", 1.5),
                growth_iter_threshold: param_usize(ctx.params, "growth_iter_threshold", 5),
                max_cutbacks: param_usize(ctx.params, "max_cutbacks", 12),
                subcase_id: param_opt_u32(ctx.params, "subcase_id"),
                deterministic: param_bool(ctx.params, "deterministic", false),
                use_bbar: param_bool(ctx.params, "use_bbar", false),
                max_anchors: param_usize(ctx.params, "max_anchors", 3),
                nlgeom: param_bool(ctx.params, "nlgeom", false),
            }
        };

        let mut cfg = cfg;
        if let Some(ids) = ctx.params.get("subcases") {
            let ids = serde_json::from_value::<Vec<u32>>(ids.clone()).map_err(|_| {
                control_error(control_error_code::INVALID_WORKFLOW, "Expected SOL 106 subcase IDs")
            })?;
            let [id] = ids.as_slice() else {
                return Err(control_error(control_error_code::INVALID_WORKFLOW,
                    "SOL 106 returns one result. Select one independent subcase or one terminal step"));
            };
            if cfg.subcase_id.is_some_and(|selected| selected != *id) {
                return Err(control_error(control_error_code::INVALID_WORKFLOW, "Conflicting SOL 106 step selections"));
            }
            cfg.subcase_id = Some(*id);
        }
        let mut recovery = None;
        let result = run_sol106_bounded(
            case, &cfg, thread_budget, ctx.cancel, session.anchor_budget(), &mut recovery,
        );
        session.recovery_anchor = recovery;
        let res = Arc::new(result?);
        let summary = serde_json::json!({
            "final_load_factor": res.final_load_factor,
            "increments": res.increments.len(),
            "total_iterations": res.total_iterations,
            "total_cutbacks": res.total_cutbacks,
            "total_factorizations": res.total_factorizations,
            "max_displacement": res.fields.max_displacement,
            "max_kappa": res.fields.max_kappa,
            "retained_anchors": res.anchors.len(),
            "equilibrium_force_error": res.fields.equilibrium.force_error,
        });

        let out_slot = slot_out(ctx, "result", SLOT_SOL106_RESULT).to_string();
        ctx.state_bag
            .insert(out_slot, Arc::new(Sol106ResultArtifact(Arc::clone(&res))));
        ctx.state_bag
            .insert(SLOT_SOL106_RESULT, Arc::new(Sol106ResultArtifact(res)));

        Ok(summary)
    }
}

// ============================================================================
// 11. `io.smooth_stresses`
// ============================================================================

#[derive(Debug, Default)]
pub struct SmoothStressesOperator;

impl WorkflowOperator for SmoothStressesOperator {
    fn op_id(&self) -> &str {
        "io.smooth_stresses"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'io.smooth_stresses' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let result = ctx
            .state_bag
            .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
            .map(|r| Arc::clone(&r.0))
            .or_else(|| session.last_result().cloned())
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    "Operator 'io.smooth_stresses' requires a solved SOL 101 result",
                )
            })?;

        let method_raw = param_str(ctx.params, "method", "element_property")
            .trim()
            .to_ascii_lowercase();
        let per_property_group = param_bool(ctx.params, "per_property_group", true);
        let filter_sc = param_opt_u32(ctx.params, "subcase_id");

        let accum_recoveries = ctx
            .state_bag
            .get::<Sol101AccumulatorArtifact>(SLOT_SOL101_ACCUMULATOR)
            .map(|a| a.recoveries.clone())
            .unwrap_or_default();

        let mut by_subcase: BTreeMap<u32, BTreeMap<u32, FieldBuffer>> = BTreeMap::new();
        for (&sc_id, sc) in &result.subcases {
            if let Some(target) = filter_sc {
                if sc_id != target {
                    continue;
                }
            }

            let mut prop_map: BTreeMap<u32, FieldBuffer> = BTreeMap::new();
            let use_nodal_gp = matches!(
                method_raw.as_str(),
                "spr" | "superconvergent_patch_recovery" | "average" | "nodal_average"
            );

            if use_nodal_gp {
                let sm_method = if matches!(
                    method_raw.as_str(),
                    "spr" | "superconvergent_patch_recovery"
                ) {
                    SmoothingMethod::SuperconvergentPatchRecovery
                } else {
                    SmoothingMethod::NodalAverage
                };
                let rec_opt = accum_recoveries.get(&sc_id).cloned().or_else(|| {
                    let assembler =
                        build_fem_assembler(case, MatrixStorage::SymmetricLower, true, sc_id)
                            .ok()?;
                    let phys = assembler
                        .assemble_linear_subcase(case, sc_id, VersionChain::new())
                        .ok()?;
                    assembler
                        .compute_internal_forces(case, &phys, &sc.u_full)
                        .ok()
                        .map(Arc::new)
                });
                let all_continuum = rec_opt
                    .as_ref()
                    .map(|rec| {
                        !rec.blocks.is_empty()
                            && rec.blocks.iter().all(|b| b.gauss_points_per_elem > 0)
                    })
                    .unwrap_or(false);
                if let (true, Some(rec)) = (all_continuum, rec_opt) {
                    if let Ok(smoothed) = smooth_nodal_stresses(
                        case,
                        &rec,
                        &SmoothingConfig {
                            method: sm_method,
                            per_property_group,
                        },
                    ) {
                        for grp in smoothed.groups {
                            let key = grp.property_id.map(|p| p.0).unwrap_or(0);
                            let name = match grp.property_id {
                                Some(p) => format!("smoothed_stress_prop_{}", p.0),
                                None => "smoothed_stress_global".to_string(),
                            };
                            let buf = grp.to_field_buffer(name, case.mesh.units_tag.clone())?;
                            prop_map.insert(key, buf);
                        }
                    }
                }
            }

            if prop_map.is_empty() {
                if !sc.smoothed_stress_by_property.is_empty() {
                    for (&PropertyId(pid), buf) in &sc.smoothed_stress_by_property {
                        prop_map.insert(pid, buf.clone());
                    }
                } else {
                    let smoothed =
                        smooth_element_field_per_property(&case.mesh, &sc.stress_elem_field)?;
                    for (PropertyId(pid), sm) in smoothed {
                        prop_map.insert(pid, sm.field);
                    }
                }
            }
            by_subcase.insert(sc_id, prop_map);
        }

        let sc_count = by_subcase.len();
        let out_slot = slot_out(ctx, "smoothed", SLOT_SOL101_SMOOTHED).to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(SmoothedStressArtifact {
                by_subcase: by_subcase.clone(),
            }),
        );
        ctx.state_bag.insert(
            SLOT_SOL101_SMOOTHED,
            Arc::new(SmoothedStressArtifact { by_subcase }),
        );

        Ok(serde_json::json!({
            "method": method_raw,
            "per_property_group": per_property_group,
            "subcases_smoothed": sc_count,
        }))
    }
}

// ============================================================================
// 12. `io.export_vtu`
// ============================================================================

#[derive(Debug, Default)]
pub struct ExportVtuOperator;

impl WorkflowOperator for ExportVtuOperator {
    fn op_id(&self) -> &str {
        "io.export_vtu"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'io.export_vtu' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let result = ctx
            .state_bag
            .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
            .map(|r| Arc::clone(&r.0))
            .or_else(|| session.last_result().cloned())
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    "Operator 'io.export_vtu' requires a solved SOL 101 result",
                )
            })?;

        let raw_dir = ctx
            .params
            .get("output_dir")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    "Operator 'io.export_vtu' requires 'output_dir' param",
                )
            })?;
        let base_dir = ctx
            .state_bag
            .get::<BaseDirArtifact>(SLOT_WORKFLOW_BASE_DIR)
            .map(|b| b.0.as_path());
        let full_dir = match base_dir {
            Some(bd) if !Path::new(raw_dir).is_absolute() => bd.join(raw_dir),
            _ => PathBuf::from(raw_dir),
        };

        let branch_id = param_str(ctx.params, "branch_id", "main");
        let step_id = param_opt_u32(ctx.params, "step_id").unwrap_or(0);
        let include_smoothed = param_bool(ctx.params, "include_smoothed", true);
        let filter_sc = param_opt_u32(ctx.params, "subcase_id");

        let mut cfg = VtuPvdConfig::new(&full_dir);
        cfg.per_property_group_smoothing = include_smoothed;
        let mut sink = VtuPvdSink::new((*case.mesh).clone(), cfg)?;

        for (&sc_id, sc) in &result.subcases {
            if let Some(target) = filter_sc {
                if sc_id != target {
                    continue;
                }
            }
            let node_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::Node.to_tag(),
            };
            sink.write_field(&node_key, &sc.displacement_field)?;
            sink.write_field(&node_key, &sc.reaction_field)?;

            let elem_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::ElementCenter.to_tag(),
            };
            sink.write_field(&elem_key, &sc.stress_elem_field)?;
            sink.write_field(&elem_key, &sc.von_mises_elem_field)?;

            let gp_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::GaussPoint.to_tag(),
            };
            sink.write_field(&gp_key, &sc.stress_gp_field)?;
            sink.write_field(&gp_key, &sc.strain_gp_field)?;

            if include_smoothed {
                for (&PropertyId(pid), buf) in &sc.smoothed_stress_by_property {
                    let sm_key = ResultKey {
                        branch_id: branch_id.to_string(),
                        subcase_id: sc.subcase_id,
                        step_id,
                        location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{pid}")),
                    };
                    sink.write_field(&sm_key, buf)?;
                }
            }
        }
        sink.flush()?;

        let entries = sink.written_entries();
        let pvd_path = sink.pvd_path().display().to_string();
        let vtu_files: Vec<String> = entries
            .iter()
            .map(|e| e.full_path.display().to_string())
            .collect();

        Ok(serde_json::json!({
            "output_dir": full_dir.display().to_string(),
            "pvd_path": pvd_path,
            "vtu_files": vtu_files,
            "entry_count": entries.len(),
            "include_smoothed": include_smoothed,
        }))
    }
}

// ============================================================================
// 13. `fem.assemble_dynamic_load` (SOL 108 / SOL 111 Complex Harmonic Load)
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleDynamicLoadOperator;

impl WorkflowOperator for AssembleDynamicLoadOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_dynamic_load"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_dynamic_load' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol108.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_dynamic_load' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();

        let lc = &phys.load_case;
        let layout = &phys.physical.dof_layout;
        let n_dofs = layout.num_dofs();

        // 1. Resolve excitation frequencies (Hz) from FREQUENCY = sid (or first table if bulk-only).
        let freq_table = lc
            .frequency_set_id
            .and_then(|fid| case.frequency_tables.get(&fid))
            .or_else(|| case.frequency_tables.values().next())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Frequency response subcase {} has no FREQUENCY table (FREQ/FREQ1/FREQ2)",
                        lc.id
                    ),
                )
            })?;
        let frequencies_hz = freq_table.evaluate_frequencies();
        if frequencies_hz.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "FrequencyTable {} for subcase {} evaluates to 0 frequencies",
                    freq_table.id, lc.id
                ),
            ));
        }

        // 2. Resolve DLOAD / RLOAD1 / RLOAD2 active terms for this subcase.
        let dload_sid = lc.dload_set_id.or_else(|| {
            case.dload_combos
                .keys()
                .next()
                .copied()
                .or_else(|| case.rload1s.first().map(|r| r.sid))
                .or_else(|| case.rload2s.first().map(|r| r.sid))
        });

        let mut active_rload1s: Vec<(f64, &fem_ir::Rload1)> = Vec::new();
        let mut active_rload2s: Vec<(f64, &fem_ir::Rload2)> = Vec::new();
        if let Some(root_sid) = dload_sid {
            let mut visited = std::collections::BTreeSet::new();
            collect_dload_terms(
                case,
                root_sid,
                1.0,
                &mut visited,
                &mut active_rload1s,
                &mut active_rload2s,
            )?;
        }

        // 3. Assemble real spatial load vector A for each unique excite_id (DAREA, LSEQ, or LoadSet).
        let mut unique_excite_ids = std::collections::BTreeSet::new();
        for (_, r) in &active_rload1s {
            unique_excite_ids.insert(r.excite_id);
        }
        for (_, r) in &active_rload2s {
            unique_excite_ids.insert(r.excite_id);
        }

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let mut spatial_vectors: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for excite_id in unique_excite_ids {
            let mut a_vec = vec![0.0_f64; n_dofs];

            // (a) DAREA spatial point scale factors (defined in each node's local CD frame -> rotate to global).
            let mut darea_by_node: BTreeMap<fem_ir::NodeId, ([f64; 3], [f64; 3])> =
                BTreeMap::new();
            for da in case.darea_loads.iter().filter(|d| d.sid == excite_id) {
                let entry = darea_by_node
                    .entry(da.node_id)
                    .or_insert(([0.0; 3], [0.0; 3]));
                match da.dof {
                    DofKind::Tx => entry.0[0] += da.scale,
                    DofKind::Ty => entry.0[1] += da.scale,
                    DofKind::Tz => entry.0[2] += da.scale,
                    DofKind::Rx => entry.1[0] += da.scale,
                    DofKind::Ry => entry.1[1] += da.scale,
                    DofKind::Rz => entry.1[2] += da.scale,
                    other => {
                        if let Some(idx) = layout.node_dof(da.node_id, other) {
                            a_vec[idx] += da.scale;
                        }
                    }
                }
            }
            for (nid, (f_loc, m_loc)) in darea_by_node {
                let (f_glob, m_glob) = if let Some(fid) = case.mesh.node_frames.get(&nid) {
                    let basis = case.mesh.frames[fid].basis_at(case.mesh.coord(nid));
                    (
                        [
                            basis[0][0] * f_loc[0] + basis[1][0] * f_loc[1] + basis[2][0] * f_loc[2],
                            basis[0][1] * f_loc[0] + basis[1][1] * f_loc[1] + basis[2][1] * f_loc[2],
                            basis[0][2] * f_loc[0] + basis[1][2] * f_loc[1] + basis[2][2] * f_loc[2],
                        ],
                        [
                            basis[0][0] * m_loc[0] + basis[1][0] * m_loc[1] + basis[2][0] * m_loc[2],
                            basis[0][1] * m_loc[0] + basis[1][1] * m_loc[1] + basis[2][1] * m_loc[2],
                            basis[0][2] * m_loc[0] + basis[1][2] * m_loc[1] + basis[2][2] * m_loc[2],
                        ],
                    )
                } else {
                    (f_loc, m_loc)
                };
                for (dk, val) in [
                    (DofKind::Tx, f_glob[0]),
                    (DofKind::Ty, f_glob[1]),
                    (DofKind::Tz, f_glob[2]),
                    (DofKind::Rx, m_glob[0]),
                    (DofKind::Ry, m_glob[1]),
                    (DofKind::Rz, m_glob[2]),
                ] {
                    if val != 0.0 {
                        if let Some(idx) = layout.node_dof(nid, dk) {
                            a_vec[idx] += val;
                        }
                    }
                }
            }

            // (b) LSEQ static-to-dynamic mapping (if Case Control LOADSET = sid is active).
            let mut static_lids: Vec<u32> = Vec::new();
            if let Some(lsid) = lc.loadset_id {
                for lseq in case
                    .lseqs
                    .iter()
                    .filter(|l| l.sid == lsid && l.excite_id == excite_id)
                {
                    if let Some(lid) = lseq.load_set_id {
                        if case.load_sets.contains_key(&lid) && !static_lids.contains(&lid) {
                            static_lids.push(lid);
                        }
                    }
                }
            }
            // (c) Direct static LoadSet matching excite_id (FORCE/MOMENT/PLOAD* referenced directly).
            if case.load_sets.contains_key(&excite_id) && !static_lids.contains(&excite_id) {
                static_lids.push(excite_id);
            }

            for lid in static_lids {
                let ps_load = assembler.assemble_physical_system_with_thermal(
                    case,
                    Some(lid),
                    &ExtraNeumannLoads::default(),
                    lc.constraint_set_id,
                    None,
                    None,
                    phys.versions,
                )?;
                let mapped = remap_dof_vector(&ps_load.f_ext, &ps_load.dof_layout, layout);
                for (dst, &src) in a_vec.iter_mut().zip(mapped.iter()) {
                    *dst += src;
                }
            }

            spatial_vectors.insert(excite_id, a_vec);
        }

        // 4. Evaluate complex force vector F(f_k) = F_re(f_k) + i F_im(f_k) at every frequency.
        let mut forces_re_full = Vec::with_capacity(frequencies_hz.len());
        let mut forces_im_full = Vec::with_capacity(frequencies_hz.len());

        for &f_hz in &frequencies_hz {
            let mut f_re = vec![0.0_f64; n_dofs];
            let mut f_im = vec![0.0_f64; n_dofs];

            for &(scale, r1) in &active_rload1s {
                let c = r1
                    .tc_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r1.tc_const)
                    .unwrap_or(0.0);
                let d = r1
                    .td_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r1.td_const)
                    .unwrap_or(0.0);
                let angle = r1.dphase.to_radians() - 2.0 * std::f64::consts::PI * f_hz * r1.delay;
                let (sin_a, cos_a) = angle.sin_cos();
                let h_re = scale * (c * cos_a - d * sin_a);
                let h_im = scale * (c * sin_a + d * cos_a);
                if let Some(a_vec) = spatial_vectors.get(&r1.excite_id) {
                    for i in 0..n_dofs {
                        let a = a_vec[i];
                        if a != 0.0 {
                            f_re[i] += h_re * a;
                            f_im[i] += h_im * a;
                        }
                    }
                }
            }

            for &(scale, r2) in &active_rload2s {
                let b = r2
                    .tb_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r2.tb_const)
                    .unwrap_or(0.0);
                let phi_deg = r2
                    .tp_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r2.tp_const)
                    .unwrap_or(0.0);
                let angle = (phi_deg + r2.dphase).to_radians()
                    - 2.0 * std::f64::consts::PI * f_hz * r2.delay;
                let (sin_a, cos_a) = angle.sin_cos();
                let h_re = scale * b * cos_a;
                let h_im = scale * b * sin_a;
                if let Some(a_vec) = spatial_vectors.get(&r2.excite_id) {
                    for i in 0..n_dofs {
                        let a = a_vec[i];
                        if a != 0.0 {
                            f_re[i] += h_re * a;
                            f_im[i] += h_im * a;
                        }
                    }
                }
            }

            forces_re_full.push(f_re);
            forces_im_full.push(f_im);
        }

        let n_freq = frequencies_hz.len();
        let n_spatial = spatial_vectors.len();
        let out_slot = slot_out(ctx, "dynamic_load", "sol108.dynamic_load").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(DynamicLoadArtifact {
                subcase_id: lc.id,
                frequencies_hz,
                forces_re_full,
                forces_im_full,
                spatial_vectors,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "num_frequencies": n_freq,
            "num_spatial_excitations": n_spatial,
        }))
    }
}

fn collect_dload_terms<'a>(
    case: &'a fem_ir::CaseIR,
    sid: u32,
    parent_scale: f64,
    visited: &mut std::collections::BTreeSet<u32>,
    out_r1: &mut Vec<(f64, &'a fem_ir::Rload1)>,
    out_r2: &mut Vec<(f64, &'a fem_ir::Rload2)>,
) -> KernelResult<()> {
    if !visited.insert(sid) {
        return Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Cyclic DLOAD combination detected at SID {sid}"),
        ));
    }
    for r1 in case.rload1s.iter().filter(|r| r.sid == sid) {
        out_r1.push((parent_scale, r1));
    }
    for r2 in case.rload2s.iter().filter(|r| r.sid == sid) {
        out_r2.push((parent_scale, r2));
    }
    if let Some(combo) = case.dload_combos.get(&sid) {
        for &(s_i, l_i) in &combo.terms {
            collect_dload_terms(
                case,
                l_i,
                parent_scale * combo.scale * s_i,
                visited,
                out_r1,
                out_r2,
            )?;
        }
    }
    visited.remove(&sid);
    Ok(())
}

// ============================================================================
// 14. `solver.freq_direct` (SOL 108 Direct Frequency Response)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverFreqDirectOperator;

impl WorkflowOperator for SolverFreqDirectOperator {
    fn op_id(&self) -> &str {
        "solver.freq_direct"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_direct' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol108.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol108.algebraic");
        let dyn_slot = slot_in(ctx, "dynamic_load", "sol108.dynamic_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let dyn_load = ctx
            .state_bag
            .get::<DynamicLoadArtifact>(dyn_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing dynamic load in '{dyn_slot}'"),
                )
            })?
            .clone();

        let reduced_m = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_direct' requires reduced mass matrix in algebraic companion slot",
            )
        })?;

        let ov = ctx
            .state_bag
            .get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE);
        let structural_g = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let det = ov
            .map(|c| c.0.deterministic)
            .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
            || eff_threads <= 1;

        let has_damping =
            structural_g != 0.0 || rayleigh_alpha != 0.0 || rayleigh_beta != 0.0;
        let solver_cfg = ComplexSolverConfig {
            deterministic: det,
            thread_budget: eff_threads,
            ..ComplexSolverConfig::default()
        };

        let mut sweep = solvers().harmonic(SOLVER_COMPLEX_DIRECT_ID)?(
            &alg.reduced.matrix,
            reduced_m,
            None,
            has_damping,
            solver_cfg,
        )?;

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut responses = Vec::with_capacity(dyn_load.frequencies_hz.len());
        let mut max_berr = 0.0_f64;
        let mut peak_mag = 0.0_f64;
        let mut peak_freq = dyn_load.frequencies_hz.first().copied().unwrap_or(0.0);

        for (k, &f_hz) in dyn_load.frequencies_hz.iter().enumerate() {
            ctx.cancel.check()?;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let f_re_red = alg.reduce_vector_homogeneous(&dyn_load.forces_re_full[k])?;
            let f_im_red = alg.reduce_vector_homogeneous(&dyn_load.forces_im_full[k])?;

            let sol = sweep.solve_at_omega(
                omega,
                structural_g,
                rayleigh_alpha,
                rayleigh_beta,
                &f_re_red,
                &f_im_red,
            )?;

            let rec_re = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: sol.u_re,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_im = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: sol.u_im,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            let (re_field, im_field, mag_field, max_mag, max_node) = build_complex_nodal_fields(
                case,
                &phys.physical.dof_layout,
                &rec_re.u,
                &rec_im.u,
            )?;

            max_berr = max_berr.max(sol.backward_error);
            if max_mag > peak_mag {
                peak_mag = max_mag;
                peak_freq = f_hz;
            }

            responses.push(FreqResponsePoint {
                frequency_hz: f_hz,
                omega_rad_s: omega,
                u_re_full: Arc::from(rec_re.u),
                u_im_full: Arc::from(rec_im.u),
                displacement_re_field: re_field,
                displacement_im_field: im_field,
                displacement_mag_field: mag_field,
                max_displacement_mag: max_mag,
                max_displacement_ext_node: max_node,
                backward_error: sol.backward_error,
            });
        }

        let n_freq = responses.len();
        let sc_res = FreqResponseSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "direct".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: alg.companion_coupled_mass,
            num_modes_used: None,
            modal_frequencies_hz: Vec::new(),
            responses,
            max_backward_error: max_berr,
            peak_displacement_mag: peak_mag,
            peak_frequency_hz: peak_freq,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol108AccumulatorArtifact>(SLOT_SOL108_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol108AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL108_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "direct",
            "num_frequencies": n_freq,
            "max_backward_error": max_berr,
            "peak_displacement_mag": peak_mag,
            "peak_frequency_hz": peak_freq,
        }))
    }
}

// ============================================================================
// 15. `solver.freq_modal` (SOL 111 Modal Frequency Response)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverFreqModalOperator;

impl WorkflowOperator for SolverFreqModalOperator {
    fn op_id(&self) -> &str {
        "solver.freq_modal"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_modal' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol111.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol111.algebraic");
        let eig_slot = slot_in(ctx, "eigen_solution", "sol111.eigen_solution");
        let dyn_slot = slot_in(ctx, "dynamic_load", "sol111.dynamic_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let eig = ctx
            .state_bag
            .get::<EigenSolutionArtifact>(eig_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing eigen solution in '{eig_slot}'"),
                )
            })?
            .clone();
        let dyn_load = ctx
            .state_bag
            .get::<DynamicLoadArtifact>(dyn_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing dynamic load in '{dyn_slot}'"),
                )
            })?
            .clone();

        let ov = ctx
            .state_bag
            .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
        let g_global = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));

        let tabdmp = phys
            .load_case
            .sdamping_set_id
            .and_then(|sid| case.tabdmp1s.get(&sid));

        let n_red = alg.reduced.active_dof_count;
        let modes = &eig.solution.modes;
        let modal_frequencies_hz: Vec<f64> = modes.iter().map(|m| m.frequency_hz).collect();

        // Precompute per-mode (omega_j^2, omega_j, m_j, g_j, zeta_j) for exact modal projection.
        struct ModalTerm<'a> {
            phi: &'a [f64],
            omega_j: f64,
            omega_j2: f64,
            m_j: f64,
            g_j: f64,
            zeta_j: f64,
        }
        let mut modal_terms = Vec::with_capacity(modes.len());
        for m in modes {
            let omega_j2 = m.eigenvalue.max(0.0);
            let omega_j = omega_j2.sqrt();
            let f_j = omega_j / (2.0 * std::f64::consts::PI);
            let m_j = if m.generalized_norm > 0.0 {
                m.generalized_norm
            } else {
                1.0
            };
            let (g_tab, zeta_tab) = tabdmp
                .map(|t| t.evaluate_g_and_zeta(f_j))
                .unwrap_or((0.0, 0.0));
            modal_terms.push(ModalTerm {
                phi: &m.eigenvector,
                omega_j,
                omega_j2,
                m_j,
                g_j: g_global + g_tab,
                zeta_j: zeta_tab,
            });
        }

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut responses = Vec::with_capacity(dyn_load.frequencies_hz.len());
        let mut peak_mag = 0.0_f64;
        let mut peak_freq = dyn_load.frequencies_hz.first().copied().unwrap_or(0.0);

        for (k, &f_hz) in dyn_load.frequencies_hz.iter().enumerate() {
            ctx.cancel.check()?;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let omega2 = omega * omega;
            let f_re_red = alg.reduce_vector_homogeneous(&dyn_load.forces_re_full[k])?;
            let f_im_red = alg.reduce_vector_homogeneous(&dyn_load.forces_im_full[k])?;

            let mut u_re_red = vec![0.0_f64; n_red];
            let mut u_im_red = vec![0.0_f64; n_red];

            for mt in &modal_terms {
                let mut p_re = 0.0_f64;
                let mut p_im = 0.0_f64;
                for i in 0..n_red {
                    let phi_i = mt.phi[i];
                    p_re += phi_i * f_re_red[i];
                    p_im += phi_i * f_im_red[i];
                }

                // Denominator: m_j * [ ω_j^2 (1 + i g_j) - ω^2 + i ω (2 ζ_j ω_j + α + β ω_j^2) ]
                let d_re = mt.m_j * (mt.omega_j2 - omega2);
                let d_im = mt.m_j
                    * (mt.g_j * mt.omega_j2
                        + omega
                            * (2.0 * mt.zeta_j * mt.omega_j
                                + rayleigh_alpha
                                + rayleigh_beta * mt.omega_j2));
                let denom_sq = d_re * d_re + d_im * d_im;
                if denom_sq == 0.0 || !denom_sq.is_finite() {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        format!(
                            "SOL 111 undamped resonance singularity at f={f_hz:.6} Hz (mode f_j={:.6} Hz)",
                            mt.omega_j / (2.0 * std::f64::consts::PI)
                        ),
                    ));
                }
                let q_re = (p_re * d_re + p_im * d_im) / denom_sq;
                let q_im = (p_im * d_re - p_re * d_im) / denom_sq;

                for i in 0..n_red {
                    let phi_i = mt.phi[i];
                    u_re_red[i] += q_re * phi_i;
                    u_im_red[i] += q_im * phi_i;
                }
            }

            let rec_re = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_re_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_im = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_im_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            let (re_field, im_field, mag_field, max_mag, max_node) = build_complex_nodal_fields(
                case,
                &phys.physical.dof_layout,
                &rec_re.u,
                &rec_im.u,
            )?;

            if max_mag > peak_mag {
                peak_mag = max_mag;
                peak_freq = f_hz;
            }

            responses.push(FreqResponsePoint {
                frequency_hz: f_hz,
                omega_rad_s: omega,
                u_re_full: Arc::from(rec_re.u),
                u_im_full: Arc::from(rec_im.u),
                displacement_re_field: re_field,
                displacement_im_field: im_field,
                displacement_mag_field: mag_field,
                max_displacement_mag: max_mag,
                max_displacement_ext_node: max_node,
                backward_error: eig.solution.stats.max_residual,
            });
        }

        let n_freq = responses.len();
        let n_modes = modes.len();
        let sc_res = FreqResponseSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "modal".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: eig.coupled_mass,
            num_modes_used: Some(n_modes),
            modal_frequencies_hz,
            responses,
            max_backward_error: eig.solution.stats.max_residual,
            peak_displacement_mag: peak_mag,
            peak_frequency_hz: peak_freq,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol111AccumulatorArtifact>(SLOT_SOL111_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol111AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL111_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "modal",
            "num_modes_used": n_modes,
            "num_frequencies": n_freq,
            "max_eigen_residual": eig.solution.stats.max_residual,
            "peak_displacement_mag": peak_mag,
            "peak_frequency_hz": peak_freq,
        }))
    }
}

// ============================================================================
// 16. `fem.assemble_transient_load` (SOL 109 / SOL 112 Time-Dependent Load)
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleTransientLoadOperator;

impl WorkflowOperator for AssembleTransientLoadOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_transient_load"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_transient_load' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol109.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_transient_load' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();

        let lc = &phys.load_case;
        let layout = &phys.physical.dof_layout;
        let n_dofs = layout.num_dofs();

        // 1. Resolve TSTEP integration schedule.
        let tstep = lc
            .tstep_set_id
            .and_then(|sid| case.tsteps.get(&sid))
            .or_else(|| case.tsteps.values().next())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Transient subcase {} has no TSTEP time-step integration schedule",
                        lc.id
                    ),
                )
            })?;
        if tstep.segments.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("TSTEP {} for subcase {} contains 0 segments", tstep.sid, lc.id),
            ));
        }

        // 2. Resolve DLOAD / TLOAD1 / TLOAD2 terms.
        let dload_sid = lc.dload_set_id.or_else(|| {
            case.dload_combos
                .keys()
                .next()
                .copied()
                .or_else(|| case.tload1s.first().map(|t| t.sid))
                .or_else(|| case.tload2s.first().map(|t| t.sid))
        });

        let mut active_t1: Vec<(f64, Tload1)> = Vec::new();
        let mut active_t2: Vec<(f64, Tload2)> = Vec::new();
        if let Some(root_sid) = dload_sid {
            let mut visited = std::collections::BTreeSet::new();
            collect_tload_terms(case, root_sid, 1.0, &mut visited, &mut active_t1, &mut active_t2)?;
        }

        // 3. Assemble real spatial load vector A for each unique excite_id (DAREA, LSEQ, LoadSet).
        let mut unique_excite_ids = std::collections::BTreeSet::new();
        for (_, t1) in &active_t1 {
            unique_excite_ids.insert(t1.excite_id);
        }
        for (_, t2) in &active_t2 {
            unique_excite_ids.insert(t2.excite_id);
        }

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let mut spatial_vectors: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for excite_id in unique_excite_ids {
            let mut a_vec = vec![0.0_f64; n_dofs];

            let mut darea_by_node: BTreeMap<fem_ir::NodeId, ([f64; 3], [f64; 3])> =
                BTreeMap::new();
            for da in case.darea_loads.iter().filter(|d| d.sid == excite_id) {
                let entry = darea_by_node
                    .entry(da.node_id)
                    .or_insert(([0.0; 3], [0.0; 3]));
                match da.dof {
                    DofKind::Tx => entry.0[0] += da.scale,
                    DofKind::Ty => entry.0[1] += da.scale,
                    DofKind::Tz => entry.0[2] += da.scale,
                    DofKind::Rx => entry.1[0] += da.scale,
                    DofKind::Ry => entry.1[1] += da.scale,
                    DofKind::Rz => entry.1[2] += da.scale,
                    other => {
                        if let Some(idx) = layout.node_dof(da.node_id, other) {
                            a_vec[idx] += da.scale;
                        }
                    }
                }
            }
            for (nid, (f_loc, m_loc)) in darea_by_node {
                let (f_glob, m_glob) = if let Some(fid) = case.mesh.node_frames.get(&nid) {
                    let frame = &case.mesh.frames[fid];
                    let pt = case.mesh.coord(nid);
                    (
                        frame.local_to_global_vec(pt, f_loc),
                        frame.local_to_global_vec(pt, m_loc),
                    )
                } else {
                    (f_loc, m_loc)
                };
                for (dk, val) in [
                    (DofKind::Tx, f_glob[0]),
                    (DofKind::Ty, f_glob[1]),
                    (DofKind::Tz, f_glob[2]),
                    (DofKind::Rx, m_glob[0]),
                    (DofKind::Ry, m_glob[1]),
                    (DofKind::Rz, m_glob[2]),
                ] {
                    if val != 0.0 {
                        if let Some(idx) = layout.node_dof(nid, dk) {
                            a_vec[idx] += val;
                        }
                    }
                }
            }

            let mut static_lids: Vec<u32> = Vec::new();
            if let Some(lsid) = lc.loadset_id {
                for lseq in case
                    .lseqs
                    .iter()
                    .filter(|l| l.sid == lsid && l.excite_id == excite_id)
                {
                    if let Some(lid) = lseq.load_set_id {
                        if case.load_sets.contains_key(&lid) && !static_lids.contains(&lid) {
                            static_lids.push(lid);
                        }
                    }
                }
            }
            if case.load_sets.contains_key(&excite_id) && !static_lids.contains(&excite_id) {
                static_lids.push(excite_id);
            }
            for lid in static_lids {
                let ps_load = assembler.assemble_physical_system_with_thermal(
                    case,
                    Some(lid),
                    &ExtraNeumannLoads::default(),
                    lc.constraint_set_id,
                    None,
                    None,
                    phys.versions,
                )?;
                let mapped = remap_dof_vector(&ps_load.f_ext, &ps_load.dof_layout, layout);
                for (dst, &src) in a_vec.iter_mut().zip(mapped.iter()) {
                    *dst += src;
                }
            }
            spatial_vectors.insert(excite_id, a_vec);
        }

        let total_steps = tstep.total_steps();
        let n_spatial = spatial_vectors.len();
        let out_slot = slot_out(ctx, "transient_load", "sol109.transient_load").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(TransientLoadArtifact {
                subcase_id: lc.id,
                segments: tstep.segments.clone(),
                spatial_vectors,
                active_tload1s: active_t1,
                active_tload2s: active_t2,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "total_steps": total_steps,
            "num_spatial_excitations": n_spatial,
        }))
    }
}

fn collect_tload_terms(
    case: &fem_ir::CaseIR,
    sid: u32,
    parent_scale: f64,
    visited: &mut std::collections::BTreeSet<u32>,
    out_t1: &mut Vec<(f64, Tload1)>,
    out_t2: &mut Vec<(f64, Tload2)>,
) -> KernelResult<()> {
    if !visited.insert(sid) {
        return Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Cyclic DLOAD combination detected at SID {sid}"),
        ));
    }
    for t1 in case.tload1s.iter().filter(|t| t.sid == sid) {
        out_t1.push((parent_scale, t1.clone()));
    }
    for t2 in case.tload2s.iter().filter(|t| t.sid == sid) {
        out_t2.push((parent_scale, t2.clone()));
    }
    if let Some(combo) = case.dload_combos.get(&sid) {
        for &(s_i, l_i) in &combo.terms {
            collect_tload_terms(
                case,
                l_i,
                parent_scale * combo.scale * s_i,
                visited,
                out_t1,
                out_t2,
            )?;
        }
    }
    visited.remove(&sid);
    Ok(())
}

/// Evaluates reduced-space force vector `F_red(t)` from pre-reduced spatial vectors.
fn eval_reduced_transient_force(
    t: f64,
    n_red: usize,
    spatial_red: &BTreeMap<u32, Vec<f64>>,
    tload1s: &[(f64, Tload1)],
    tload2s: &[(f64, Tload2)],
    table_d1s: &BTreeMap<u32, fem_ir::TableD1>,
    out: &mut [f64],
) {
    out.fill(0.0);
    for (scale, t1) in tload1s {
        let tau = t - t1.delay;
        if tau < -1e-14 {
            continue;
        }
        let val = table_d1s
            .get(&t1.tid)
            .map(|tbl| tbl.evaluate(tau.max(0.0)))
            .unwrap_or(0.0);
        let fac = *scale * val;
        if fac != 0.0 {
            if let Some(a_vec) = spatial_red.get(&t1.excite_id) {
                for i in 0..n_red {
                    out[i] += fac * a_vec[i];
                }
            }
        }
    }
    for (scale, t2) in tload2s {
        let fac = *scale * t2.evaluate_scalar(t);
        if fac != 0.0 {
            if let Some(a_vec) = spatial_red.get(&t2.excite_id) {
                for i in 0..n_red {
                    out[i] += fac * a_vec[i];
                }
            }
        }
    }
}

/// Builds `ca * A + cb * B` as a `CscMatrix` in the requested storage format.
pub(crate) fn combine_sparse_matrices(
    a: &CscMatrix,
    ca: f64,
    b: &CscMatrix,
    cb: f64,
    out_storage: MatrixStorage,
) -> KernelResult<CscMatrix> {
    let n = a.nrows();
    let mut triplets = Vec::with_capacity(a.nnz() + b.nnz());

    let push_mat = |m: &CscMatrix, coeff: f64, out: &mut Vec<(usize, usize, f64)>| {
        if coeff == 0.0 {
            return;
        }
        let st = m.storage();
        for col in 0..m.ncols() {
            for pos in m.col_ptrs()[col]..m.col_ptrs()[col + 1] {
                let row = m.row_indices()[pos];
                let v = coeff * m.values()[pos];
                match out_storage {
                    MatrixStorage::General => {
                        out.push((row, col, v));
                        if st != MatrixStorage::General && row != col {
                            out.push((col, row, v));
                        }
                    }
                    MatrixStorage::SymmetricLower => {
                        if row >= col {
                            out.push((row, col, v));
                        } else if st == MatrixStorage::SymmetricUpper {
                            out.push((col, row, v));
                        }
                    }
                    MatrixStorage::SymmetricUpper => {
                        if row <= col {
                            out.push((row, col, v));
                        } else if st == MatrixStorage::SymmetricLower {
                            out.push((col, row, v));
                        }
                    }
                }
            }
        }
    };

    push_mat(a, ca, &mut triplets);
    push_mat(b, cb, &mut triplets);
    CscMatrix::from_triplets(n, n, out_storage, &triplets)
}

/// Factorizes `K_eff = c_k * K + c_m * M` once via `FaerLltSolver` (falling back to `FaerLuSolver`).
fn factorize_effective_stiffness(
    k_red: &CscMatrix,
    c_k: f64,
    m_red: &CscMatrix,
    c_m: f64,
    versions: VersionChain,
    det: bool,
    threads: usize,
) -> KernelResult<Box<dyn NumericFactor>> {
    let k_eff_sym = combine_sparse_matrices(k_red, c_k, m_red, c_m, MatrixStorage::SymmetricLower)?;
    let llt = solvers().direct(SOLVER_FAER_LLT_ID, SolverOptions::new(det, threads))?;
    if let Ok(sym) = llt.analyze(&k_eff_sym.pattern(), versions.pattern) {
        if let Ok(num) = llt.factorize(sym.as_ref(), &k_eff_sym, versions.numeric) {
            return Ok(num);
        }
    }
    let k_eff_gen = combine_sparse_matrices(k_red, c_k, m_red, c_m, MatrixStorage::General)?;
    let lu = solvers().direct(SOLVER_FAER_LU_ID, SolverOptions::new(det, threads))?;
    let sym = lu.analyze(&k_eff_gen.pattern(), versions.pattern)?;
    lu.factorize(sym.as_ref(), &k_eff_gen, versions.numeric)
}

/// Computes initial acceleration `a0` solving `M a0 = f0` cleanly (handling singular/lumped M).
fn compute_initial_acceleration(
    m_red: &CscMatrix,
    f0: &[f64],
    versions: VersionChain,
    det: bool,
    threads: usize,
) -> Vec<f64> {
    let n = f0.len();
    if n == 0 || f0.iter().all(|&v| v == 0.0) {
        return vec![0.0; n];
    }
    // Try SPD Cholesky on M first (exact for consistent/positive-definite mass).
    if let Ok(llt) = solvers().direct(SOLVER_FAER_LLT_ID, SolverOptions::new(det, threads)) {
        if let Ok(m_sym) = combine_sparse_matrices(m_red, 1.0, m_red, 0.0, MatrixStorage::SymmetricLower) {
            if let Ok(sym) = llt.analyze(&m_sym.pattern(), versions.pattern) {
                if let Ok(num) = llt.factorize(sym.as_ref(), &m_sym, versions.numeric) {
                    let mut a0 = vec![0.0; n];
                    if num.solve(f0, &mut a0).is_ok() && a0.iter().all(|v| v.is_finite()) {
                        return a0;
                    }
                }
            }
        }
    }
    // Fallback for singular/massless DOFs: solve on diagonal entries where M_ii > 0.
    let mut diag = vec![0.0; n];
    for col in 0..m_red.ncols() {
        for pos in m_red.col_ptrs()[col]..m_red.col_ptrs()[col + 1] {
            if m_red.row_indices()[pos] == col {
                diag[col] += m_red.values()[pos];
            }
        }
    }
    let mut a0 = vec![0.0; n];
    for i in 0..n {
        if diag[i] > 1e-30 {
            a0[i] = f0[i] / diag[i];
        }
    }
    a0
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Direct Newmark-β (`β=0.25, γ=0.5`) integrator implementing `kits::time::TimeStepper`
/// for zero-overhead chunked execution via `kits::time::run_step_chunk` (§8.1 #5).
struct DirectNewmarkStepper<'a> {
    k_red: &'a CscMatrix,
    m_red: &'a CscMatrix,
    rayleigh_alpha: f64,
    eff_beta_k: f64,
    beta: f64,
    gamma: f64,
    factor: Box<dyn NumericFactor>,
    factor_dt: f64,
    spatial_red: &'a BTreeMap<u32, Vec<f64>>,
    tload1s: &'a [(f64, Tload1)],
    tload2s: &'a [(f64, Tload2)],
    table_d1s: &'a BTreeMap<u32, fem_ir::TableD1>,
    u: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    f_buf: Vec<f64>,
    tmp1: Vec<f64>,
    tmp2: Vec<f64>,
    rhs_buf: Vec<f64>,
    u_next: Vec<f64>,
    time: f64,
    step: usize,
    no_skip: usize,
    recorded_states: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)>,
}

impl<'a> TimeStepper for DirectNewmarkStepper<'a> {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        let n = self.u.len();
        let a0 = 1.0 / (self.beta * dt * dt);
        let a1 = self.gamma / (self.beta * dt);
        let a2 = 1.0 / (self.beta * dt);
        let a3 = 1.0 / (2.0 * self.beta) - 1.0;
        let a4 = self.gamma / self.beta - 1.0;
        let a5 = 0.5 * dt * (self.gamma / self.beta - 2.0);
        let a6 = dt * (1.0 - self.gamma);
        let a7 = self.gamma * dt;

        let t_next = self.time + dt;
        eval_reduced_transient_force(
            t_next,
            n,
            self.spatial_red,
            self.tload1s,
            self.tload2s,
            self.table_d1s,
            &mut self.f_buf,
        );

        // rhs = F(t_next) + M * (a0 u + a2 v + a3 a + alpha*(a1 u + a4 v + a5 a))
        //                 + beta_k * K * (a1 u + a4 v + a5 a)
        for i in 0..n {
            let vc = a1 * self.u[i] + a4 * self.v[i] + a5 * self.a[i];
            self.tmp1[i] =
                a0 * self.u[i] + a2 * self.v[i] + a3 * self.a[i] + self.rayleigh_alpha * vc;
            self.tmp2[i] = vc;
        }
        self.rhs_buf.fill(0.0);
        self.m_red.spmv(&self.tmp1, &mut self.rhs_buf)?;
        for i in 0..n {
            self.rhs_buf[i] += self.f_buf[i];
        }
        if self.eff_beta_k != 0.0 {
            let mut k_vc = vec![0.0; n];
            self.k_red.spmv(&self.tmp2, &mut k_vc)?;
            for i in 0..n {
                self.rhs_buf[i] += self.eff_beta_k * k_vc[i];
            }
        }

        // Reuse the constant-dt segment numeric factorization (zero re-factorization per step!).
        debug_assert!((dt - self.factor_dt).abs() <= 1e-12 * self.factor_dt.max(1.0));
        self.factor.solve(&self.rhs_buf, &mut self.u_next)?;

        let mut max_u = 0.0_f64;
        for i in 0..n {
            let un = self.u_next[i];
            let an = a0 * (un - self.u[i]) - a2 * self.v[i] - a3 * self.a[i];
            let vn = self.v[i] + a6 * self.a[i] + a7 * an;
            self.u[i] = un;
            self.v[i] = vn;
            self.a[i] = an;
            max_u = max_u.max(un.abs());
        }

        self.time = t_next;
        self.step += 1;

        self.tmp1.fill(0.0);
        self.m_red.spmv(&self.v, &mut self.tmp1)?;
        let ke = 0.5 * dot_slice(&self.v, &self.tmp1);
        self.tmp2.fill(0.0);
        self.k_red.spmv(&self.u, &mut self.tmp2)?;
        let pe = 0.5 * dot_slice(&self.u, &self.tmp2);

        if self.step % self.no_skip == 0 {
            self.recorded_states.push((
                self.step,
                self.time,
                self.u.clone(),
                self.v.clone(),
                self.a.clone(),
                ke,
                pe,
            ));
        }

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(ke + pe),
            max_value: Some(max_u),
            residual_norm: None,
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { threshold, .. } => {
                let m = self.u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if m > *threshold { Some(m) } else { None }
            }
            _ => None,
        }
    }
}

// ============================================================================
// 17. `solver.transient_direct` (SOL 109 Direct Newmark-β Transient Dynamics)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverTransientDirectOperator;

impl WorkflowOperator for SolverTransientDirectOperator {
    fn op_id(&self) -> &str {
        "solver.transient_direct"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_direct' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol109.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol109.algebraic");
        let load_slot = slot_in(ctx, "transient_load", "sol109.transient_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let tr_load = ctx
            .state_bag
            .get::<TransientLoadArtifact>(load_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing transient load in '{load_slot}'"),
                )
            })?
            .clone();

        let m_red = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_direct' requires reduced mass matrix in algebraic companion slot",
            )
        })?;
        let k_red = &alg.reduced.matrix;
        let n_red = alg.reduced.active_dof_count;

        let ov = ctx
            .state_bag
            .get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE);
        let structural_g = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let newmark_beta = ov
            .map(|c| c.0.newmark_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_beta", 0.25));
        let newmark_gamma = ov
            .map(|c| c.0.newmark_gamma)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_gamma", 0.5));
        let det = ov
            .map(|c| c.0.deterministic)
            .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
            || eff_threads <= 1;

        // NASTRAN PARAM,G + PARAM,W4 (or W3): C = alpha*M + (beta_K + g/w_ref)*K.
        let w_ref = if case.param_w4 > 0.0 {
            case.param_w4
        } else if case.param_w3 > 0.0 {
            case.param_w3
        } else {
            0.0
        };
        let eff_beta_k = rayleigh_beta + if w_ref > 0.0 { structural_g / w_ref } else { 0.0 };

        // Pre-reduce spatial excitation vectors once.
        let mut spatial_red: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (&eid, f_full) in &tr_load.spatial_vectors {
            spatial_red.insert(eid, alg.reduce_vector_homogeneous(f_full)?);
        }

        // Initial state at t = 0: u0 = 0, v0 = 0, M a0 = F_red(0).
        let mut f0 = vec![0.0; n_red];
        eval_reduced_transient_force(
            0.0,
            n_red,
            &spatial_red,
            &tr_load.active_tload1s,
            &tr_load.active_tload2s,
            &case.table_d1s,
            &mut f0,
        );
        let a0_init = compute_initial_acceleration(m_red, &f0, alg.reduced.versions, det, eff_threads);

        let mut u_cur = vec![0.0; n_red];
        let mut v_cur = vec![0.0; n_red];
        let mut a_cur = a0_init;
        let mut cur_time = 0.0_f64;
        let mut cur_step = 0usize;
        let mut total_factorizations = 0usize;
        let mut recorded_raw: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> = Vec::new();
        recorded_raw.push((0, 0.0, u_cur.clone(), v_cur.clone(), a_cur.clone(), 0.0, 0.0));

        for &(n_steps, dt, no_skip) in &tr_load.segments {
            ctx.cancel.check()?;
            let a0_c = 1.0 / (newmark_beta * dt * dt);
            let a1_c = newmark_gamma / (newmark_beta * dt);
            let c_k = 1.0 + a1_c * eff_beta_k;
            let c_m = a0_c + a1_c * rayleigh_alpha;

            // Factorize K_eff ONCE per constant-dt segment!
            let factor = factorize_effective_stiffness(
                k_red,
                c_k,
                m_red,
                c_m,
                alg.reduced.versions,
                det,
                eff_threads,
            )?;
            total_factorizations += 1;

            let mut stepper = DirectNewmarkStepper {
                k_red,
                m_red,
                rayleigh_alpha,
                eff_beta_k,
                beta: newmark_beta,
                gamma: newmark_gamma,
                factor,
                factor_dt: dt,
                spatial_red: &spatial_red,
                tload1s: &tr_load.active_tload1s,
                tload2s: &tr_load.active_tload2s,
                table_d1s: &case.table_d1s,
                u: u_cur,
                v: v_cur,
                a: a_cur,
                f_buf: vec![0.0; n_red],
                tmp1: vec![0.0; n_red],
                tmp2: vec![0.0; n_red],
                rhs_buf: vec![0.0; n_red],
                u_next: vec![0.0; n_red],
                time: cur_time,
                step: cur_step,
                no_skip: no_skip.max(1),
                recorded_states: Vec::new(),
            };

            let chunk_cfg = ChunkConfig {
                max_steps: n_steps,
                until_time: None,
                dt,
                max_wall_ms: None,
            };
            let _outcome = run_step_chunk(&mut stepper, &chunk_cfg, &[], Some(ctx.cancel))?;

            recorded_raw.extend(stepper.recorded_states);
            u_cur = stepper.u;
            v_cur = stepper.v;
            a_cur = stepper.a;
            cur_time = stepper.time;
            cur_step = stepper.step;
        }

        // Ensure final step is always included even if no_skip didn't divide total_steps.
        if recorded_raw.last().map(|r| r.0) != Some(cur_step) {
            let mut mv = vec![0.0; n_red];
            m_red.spmv(&v_cur, &mut mv)?;
            let ke = 0.5 * dot_slice(&v_cur, &mv);
            let mut ku = vec![0.0; n_red];
            k_red.spmv(&u_cur, &mut ku)?;
            let pe = 0.5 * dot_slice(&u_cur, &ku);
            recorded_raw.push((cur_step, cur_time, u_cur, v_cur, a_cur, ke, pe));
        }

        // Recover full-space fields via RecoveryStack!
        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut steps_out = Vec::with_capacity(recorded_raw.len());
        let mut peak_disp = 0.0_f64;
        let mut peak_time = 0.0_f64;
        let mut peak_node: Option<i64> = None;

        for (step_idx, t, u_r, v_r, a_r, ke, pe) in recorded_raw {
            let rec_u = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_v = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: v_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_a = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: a_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (disp_field, max_u, max_node) = build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_u.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            let max_u_eff = if max_u > 0.0 {
                max_u
            } else {
                rec_u.u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
            };
            if max_u_eff >= peak_disp {
                peak_disp = max_u_eff;
                peak_time = t;
                peak_node = max_node;
            }
            steps_out.push(TransientStepPoint {
                step: step_idx,
                time: t,
                u_full: Arc::from(rec_u.u),
                v_full: Arc::from(rec_v.u),
                a_full: Arc::from(rec_a.u),
                displacement_field: disp_field,
                max_displacement: max_u_eff,
                max_displacement_ext_node: max_node,
                kinetic_energy: ke,
                potential_energy: pe,
            });
        }

        let num_rec = steps_out.len();
        let sc_res = TransientSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "direct".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: alg.companion_coupled_mass,
            num_modes_used: None,
            modal_frequencies_hz: Vec::new(),
            steps: steps_out,
            peak_displacement: peak_disp,
            peak_time,
            peak_displacement_ext_node: peak_node,
            total_steps_executed: cur_step,
            factorizations: total_factorizations,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol109AccumulatorArtifact>(SLOT_SOL109_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol109AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL109_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "direct",
            "total_steps_executed": cur_step,
            "num_recorded_steps": num_rec,
            "factorizations": total_factorizations,
            "peak_displacement": peak_disp,
            "peak_time": peak_time,
        }))
    }
}

/// Modal Newmark-β (`β=0.25, γ=0.5`) uncoupled oscillator bank implementing `kits::time::TimeStepper`
/// for chunked execution via `kits::time::run_step_chunk` (§8.1 #5).
struct ModalNewmarkStepper<'a> {
    m_j: &'a [f64],
    c_j: &'a [f64],
    k_j: &'a [f64],
    beta: f64,
    gamma: f64,
    /// Pre-projected modal spatial force vectors: `excite_id -> [phi_j^T A_red]`.
    modal_spatial: &'a BTreeMap<u32, Vec<f64>>,
    tload1s: &'a [(f64, Tload1)],
    tload2s: &'a [(f64, Tload2)],
    table_d1s: &'a BTreeMap<u32, fem_ir::TableD1>,
    q: Vec<f64>,
    qd: Vec<f64>,
    qdd: Vec<f64>,
    p_buf: Vec<f64>,
    time: f64,
    step: usize,
    no_skip: usize,
    recorded_modal: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)>,
}

impl<'a> ModalNewmarkStepper<'a> {
    fn eval_modal_force(&mut self, t: f64) {
        let nm = self.q.len();
        self.p_buf.fill(0.0);
        for (scale, t1) in self.tload1s {
            let tau = t - t1.delay;
            if tau < -1e-14 {
                continue;
            }
            let val = self
                .table_d1s
                .get(&t1.tid)
                .map(|tbl| tbl.evaluate(tau.max(0.0)))
                .unwrap_or(0.0);
            let fac = *scale * val;
            if fac != 0.0 {
                if let Some(proj) = self.modal_spatial.get(&t1.excite_id) {
                    for j in 0..nm {
                        self.p_buf[j] += fac * proj[j];
                    }
                }
            }
        }
        for (scale, t2) in self.tload2s {
            let fac = *scale * t2.evaluate_scalar(t);
            if fac != 0.0 {
                if let Some(proj) = self.modal_spatial.get(&t2.excite_id) {
                    for j in 0..nm {
                        self.p_buf[j] += fac * proj[j];
                    }
                }
            }
        }
    }
}

impl<'a> TimeStepper for ModalNewmarkStepper<'a> {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        let nm = self.q.len();
        let a0 = 1.0 / (self.beta * dt * dt);
        let a1 = self.gamma / (self.beta * dt);
        let a2 = 1.0 / (self.beta * dt);
        let a3 = 1.0 / (2.0 * self.beta) - 1.0;
        let a4 = self.gamma / self.beta - 1.0;
        let a5 = 0.5 * dt * (self.gamma / self.beta - 2.0);
        let a6 = dt * (1.0 - self.gamma);
        let a7 = self.gamma * dt;

        let t_next = self.time + dt;
        self.eval_modal_force(t_next);

        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        let mut max_q = 0.0_f64;

        for j in 0..nm {
            let mj = self.m_j[j];
            let cj = self.c_j[j];
            let kj = self.k_j[j];
            let k_eff = kj + a0 * mj + a1 * cj;
            let f_eff = self.p_buf[j]
                + mj * (a0 * self.q[j] + a2 * self.qd[j] + a3 * self.qdd[j])
                + cj * (a1 * self.q[j] + a4 * self.qd[j] + a5 * self.qdd[j]);
            let q_next = f_eff / k_eff;
            let qdd_next = a0 * (q_next - self.q[j]) - a2 * self.qd[j] - a3 * self.qdd[j];
            let qd_next = self.qd[j] + a6 * self.qdd[j] + a7 * qdd_next;
            self.q[j] = q_next;
            self.qd[j] = qd_next;
            self.qdd[j] = qdd_next;
            ke += 0.5 * mj * qd_next * qd_next;
            pe += 0.5 * kj * q_next * q_next;
            max_q = max_q.max(q_next.abs());
        }

        self.time = t_next;
        self.step += 1;

        if self.step % self.no_skip == 0 {
            self.recorded_modal.push((
                self.step,
                self.time,
                self.q.clone(),
                self.qd.clone(),
                self.qdd.clone(),
                ke,
                pe,
            ));
        }

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(ke + pe),
            max_value: Some(max_q),
            residual_norm: None,
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { threshold, .. } => {
                let m = self.q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if m > *threshold { Some(m) } else { None }
            }
            _ => None,
        }
    }
}

// ============================================================================
// 18. `solver.transient_modal` (SOL 112 Modal Transient Dynamics via SOL 103)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverTransientModalOperator;

impl WorkflowOperator for SolverTransientModalOperator {
    fn op_id(&self) -> &str {
        "solver.transient_modal"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_modal' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol112.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol112.algebraic");
        let eig_slot = slot_in(ctx, "eigen_solution", "sol112.eigen_solution");
        let load_slot = slot_in(ctx, "transient_load", "sol112.transient_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let eig = ctx
            .state_bag
            .get::<EigenSolutionArtifact>(eig_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing eigen solution in '{eig_slot}'"),
                )
            })?
            .clone();
        let tr_load = ctx
            .state_bag
            .get::<TransientLoadArtifact>(load_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing transient load in '{load_slot}'"),
                )
            })?
            .clone();

        let ov = ctx
            .state_bag
            .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);
        let g_global = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let newmark_beta = ov
            .map(|c| c.0.newmark_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_beta", 0.25));
        let newmark_gamma = ov
            .map(|c| c.0.newmark_gamma)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_gamma", 0.5));

        let tabdmp = phys
            .load_case
            .sdamping_set_id
            .and_then(|sid| case.tabdmp1s.get(&sid));

        let n_red = alg.reduced.active_dof_count;
        let modes = &eig.solution.modes;
        let nm = modes.len();
        let modal_frequencies_hz: Vec<f64> = modes.iter().map(|m| m.frequency_hz).collect();

        let mut m_j = Vec::with_capacity(nm);
        let mut c_j = Vec::with_capacity(nm);
        let mut k_j = Vec::with_capacity(nm);

        for m in modes {
            let omega_j2 = m.eigenvalue.max(0.0);
            let omega_j = omega_j2.sqrt();
            let f_j = omega_j / (2.0 * std::f64::consts::PI);
            let mj = if m.generalized_norm > 0.0 {
                m.generalized_norm
            } else {
                1.0
            };
            let (g_tab, zeta_tab) = tabdmp
                .map(|t| t.evaluate_g_and_zeta(f_j))
                .unwrap_or((0.0, 0.0));
            // NASTRAN SOL 112 modal damping: ζ_eff = ζ_tab + 0.5*(g_global + g_tab)
            // plus Rayleigh α + β ω_j^2 (and PARAM,W4/W3 equivalent viscous if set).
            let zeta_eff = zeta_tab + 0.5 * (g_global + g_tab);
            let cj = mj * (2.0 * zeta_eff * omega_j + rayleigh_alpha + rayleigh_beta * omega_j2);
            m_j.push(mj);
            c_j.push(cj);
            k_j.push(mj * omega_j2);
        }

        // Pre-project spatial excitation vectors onto modal basis: p_j = phi_j^T A_red.
        let mut modal_spatial: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (&eid, f_full) in &tr_load.spatial_vectors {
            let a_red = alg.reduce_vector_homogeneous(f_full)?;
            let mut proj = vec![0.0_f64; nm];
            for (j, m) in modes.iter().enumerate() {
                proj[j] = dot_slice(&m.eigenvector, &a_red);
            }
            modal_spatial.insert(eid, proj);
        }

        // Initial modal acceleration qdd(0) = p(0) / m_j.
        let mut q_cur = vec![0.0_f64; nm];
        let mut qd_cur = vec![0.0_f64; nm];
        let mut qdd_cur = vec![0.0_f64; nm];
        let mut init_stepper = ModalNewmarkStepper {
            m_j: &m_j,
            c_j: &c_j,
            k_j: &k_j,
            beta: newmark_beta,
            gamma: newmark_gamma,
            modal_spatial: &modal_spatial,
            tload1s: &tr_load.active_tload1s,
            tload2s: &tr_load.active_tload2s,
            table_d1s: &case.table_d1s,
            q: vec![0.0; nm],
            qd: vec![0.0; nm],
            qdd: vec![0.0; nm],
            p_buf: vec![0.0; nm],
            time: 0.0,
            step: 0,
            no_skip: 1,
            recorded_modal: Vec::new(),
        };
        init_stepper.eval_modal_force(0.0);
        for j in 0..nm {
            if m_j[j] > 1e-30 {
                qdd_cur[j] = init_stepper.p_buf[j] / m_j[j];
            }
        }

        let mut cur_time = 0.0_f64;
        let mut cur_step = 0usize;
        let mut recorded_modal: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> =
            Vec::new();
        recorded_modal.push((0, 0.0, q_cur.clone(), qd_cur.clone(), qdd_cur.clone(), 0.0, 0.0));

        for &(n_steps, dt, no_skip) in &tr_load.segments {
            ctx.cancel.check()?;
            let mut stepper = ModalNewmarkStepper {
                m_j: &m_j,
                c_j: &c_j,
                k_j: &k_j,
                beta: newmark_beta,
                gamma: newmark_gamma,
                modal_spatial: &modal_spatial,
                tload1s: &tr_load.active_tload1s,
                tload2s: &tr_load.active_tload2s,
                table_d1s: &case.table_d1s,
                q: q_cur,
                qd: qd_cur,
                qdd: qdd_cur,
                p_buf: vec![0.0; nm],
                time: cur_time,
                step: cur_step,
                no_skip: no_skip.max(1),
                recorded_modal: Vec::new(),
            };
            let chunk_cfg = ChunkConfig {
                max_steps: n_steps,
                until_time: None,
                dt,
                max_wall_ms: None,
            };
            let _outcome = run_step_chunk(&mut stepper, &chunk_cfg, &[], Some(ctx.cancel))?;

            recorded_modal.extend(stepper.recorded_modal);
            q_cur = stepper.q;
            qd_cur = stepper.qd;
            qdd_cur = stepper.qdd;
            cur_time = stepper.time;
            cur_step = stepper.step;
        }

        if recorded_modal.last().map(|r| r.0) != Some(cur_step) {
            let ke: f64 = (0..nm).map(|j| 0.5 * m_j[j] * qd_cur[j] * qd_cur[j]).sum();
            let pe: f64 = (0..nm).map(|j| 0.5 * k_j[j] * q_cur[j] * q_cur[j]).sum();
            recorded_modal.push((cur_step, cur_time, q_cur, qd_cur, qdd_cur, ke, pe));
        }

        // Modal superposition u_red(t) = Σ_j φ_j q_j(t) + full-space recovery via RecoveryStack!
        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut steps_out = Vec::with_capacity(recorded_modal.len());
        let mut peak_disp = 0.0_f64;
        let mut peak_time = 0.0_f64;
        let mut peak_node: Option<i64> = None;

        for (step_idx, t, q_v, qd_v, qdd_v, ke, pe) in recorded_modal {
            let mut u_red = vec![0.0_f64; n_red];
            let mut v_red = vec![0.0_f64; n_red];
            let mut a_red = vec![0.0_f64; n_red];
            for (j, m) in modes.iter().enumerate() {
                let qj = q_v[j];
                let qdj = qd_v[j];
                let qddj = qdd_v[j];
                for i in 0..n_red {
                    let phi_ij = m.eigenvector[i];
                    u_red[i] += phi_ij * qj;
                    v_red[i] += phi_ij * qdj;
                    a_red[i] += phi_ij * qddj;
                }
            }
            let rec_u = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_v = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: v_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_a = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: a_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (disp_field, max_u, max_node) = build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_u.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            let max_u_eff = if max_u > 0.0 {
                max_u
            } else {
                rec_u.u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
            };
            if max_u_eff >= peak_disp {
                peak_disp = max_u_eff;
                peak_time = t;
                peak_node = max_node;
            }
            steps_out.push(TransientStepPoint {
                step: step_idx,
                time: t,
                u_full: Arc::from(rec_u.u),
                v_full: Arc::from(rec_v.u),
                a_full: Arc::from(rec_a.u),
                displacement_field: disp_field,
                max_displacement: max_u_eff,
                max_displacement_ext_node: max_node,
                kinetic_energy: ke,
                potential_energy: pe,
            });
        }

        let num_rec = steps_out.len();
        let sc_res = TransientSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "modal".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: eig.coupled_mass,
            num_modes_used: Some(nm),
            modal_frequencies_hz,
            steps: steps_out,
            peak_displacement: peak_disp,
            peak_time,
            peak_displacement_ext_node: peak_node,
            total_steps_executed: cur_step,
            factorizations: 0,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol112AccumulatorArtifact>(SLOT_SOL112_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol112AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL112_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "modal",
            "num_modes_used": nm,
            "total_steps_executed": cur_step,
            "num_recorded_steps": num_rec,
            "peak_displacement": peak_disp,
            "peak_time": peak_time,
        }))
    }
}
