//! Fine-grained registered SOL operators (`OperatorRegistry`) operating on `StateBag`,
//! `SolverCache`, and transactional `attempt_id` across ALL 4 implemented SOLs
//! (`SOL 101`, `SOL 103`, `SOL 105`, `SOL 106`) (§8.5).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, KernelResult};
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use kits::variational::{
    compute_support_reactions, ConstraintRowKind, ConstraintSet, DofKind, IndependentLoadCase,
    PhysicalSystem, PropertyId, RecoveryStack, ReducedSystem, ResultKey, ResultSink, SystemPass,
    SystemSolution, UndoPayload, UndoToken,
};
use plugin_fem::{
    smooth_nodal_stresses, ExtraNeumannLoads, InternalForceRecovery, SmoothingConfig,
    SmoothingMethod,
};
use plugin_io::{smooth_element_field_per_property, VtuPvdConfig, VtuPvdSink, LOC_NODE_SMOOTHED};
use plugin_solvers::{
    AutoSpcPass, EigenConfig, EigenNormalization, EigenSolution, EigenWindow,
    EliminationConstraintPass, EquilibrationScalingPass, ExpandSymmetryPass,
    LagrangeConstraintPass, LocalFrameRotationPass, PenaltyConstraintPass, ReorderingPass,
    ShiftInvertLanczosSolver, SpcEliminationPass,
};

use crate::error::{control_error, control_error_code};
use crate::sol106::{run_sol106_incremental, Sol106Config, Sol106RunResult};
use crate::solver_runner::{
    build_fem_assembler, build_nodal_vector_field, build_reduced_nodal_blocks,
    build_stress_and_strain_fields, cached_default_plugin_registry, compute_case_equilibrium,
    constraint_structure_signature, map_norm_spec, remap_dof_vector, resolve_eigen_method,
    resolve_subcases_to_run, solve_reduced_system, validate_subcase_solve_config,
    verify_subcase_physics, CachedFactorization, ConstraintMethod, LinearSolverChoice,
    NumericCacheKey, PrecondChoice, RecoveredEigenMode, Sol101RunResult, Sol103Config,
    Sol103RunResult, Sol103SubcaseResult, Sol105Config, Sol105RunResult, Sol105SubcaseResult,
    SubcaseResult, SubcaseSolveConfig, SymbolicCacheKey,
};
use crate::state_bag::StateArtifact;
use crate::workflow::{OperatorContext, OperatorRegistry, WorkflowOperator};

// ============================================================================
// Standard `StateBag` Slot Constants
// ============================================================================

pub const SLOT_WORKFLOW_BASE_DIR: &str = "workflow.base_dir";
pub const SLOT_ACTIVE_SUBCASE: &str = "sol.active_subcase";

pub const SLOT_SOL101_OVERRIDE_CONFIGS: &str = "sol101.override_configs";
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
        self.0.increments.len() * 256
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
        Arc::new(PassApplyOperator),
        Arc::new(SolverLinearOperator),
        Arc::new(SolverEigenOperator),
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
    case: &kits::variational::CaseIR,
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
        "identity" | "none" => Ok(PrecondChoice::Identity),
        "jacobi" => Ok(PrecondChoice::Jacobi),
        "ic0" => Ok(PrecondChoice::Ic0),
        "ilu0" => Ok(PrecondChoice::Ilu0),
        other => Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Unknown preconditioner '{other}'"),
        )),
    }
}

fn parse_solver_choice(params: &serde_json::Value) -> KernelResult<LinearSolverChoice> {
    let name = param_str(params, "solver", "faer_llt").trim().to_ascii_lowercase();
    let tol = param_f64(params, "tol", 1e-10);
    let max_iters = param_usize(params, "max_iters", 1000);
    let restart = param_usize(params, "restart", 50);
    let precond = parse_precond(param_str(params, "precond", "identity"))?;
    match name.as_str() {
        "faer_llt" | "llt" => Ok(LinearSolverChoice::FaerLlt),
        "faer_lu" | "lu" => Ok(LinearSolverChoice::FaerLu),
        "pcg" => Ok(LinearSolverChoice::Pcg {
            tol,
            max_iters,
            precond,
        }),
        "gmres" => Ok(LinearSolverChoice::Gmres {
            tol,
            max_iters,
            restart,
            precond,
        }),
        "minres" => Ok(LinearSolverChoice::Minres {
            tol,
            max_iters,
            precond,
        }),
        other => Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Unknown linear solver '{other}'"),
        )),
    }
}

/// Resolves effective `SubcaseSolveConfig` for a SOL 101 subcase, honoring:
/// 1. Explicit `Sol101OverrideConfigsArtifact` (from `ControlSession::solve_sol101_with_configs`),
/// 2. Persisted `session.tree().current().solve_configs` when `respect_session_configs == true`,
/// 3. Workflow parameters + `CaseIR.auto_spc` inheritance (strictly NEVER enabling AutoSPC on Lagrange!).
fn resolve_effective_sol101_config(
    session: &crate::snapshot::ControlSession,
    state_bag: &crate::state_bag::StateBag,
    case: &kits::variational::CaseIR,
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
        && matches!(
            cfg.solver,
            LinearSolverChoice::FaerLlt | LinearSolverChoice::FaerLu
        )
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let coupled_mass = sol103_ov
            .and_then(|c| c.0.coupled_mass)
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        // `Sol103Config`/`Sol105Config` overrides when present.
        let sol103_ov = ctx
            .state_bag
            .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
        let sol105_ov = ctx
            .state_bag
            .get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);

        let applied = match pass_raw.as_str() {
            "local_rotation" | "local_frame_rotation" => {
                let enabled = if let Some(cfg) = &phys.effective_config {
                    cfg.enable_local_rotation
                } else if homogeneous {
                    if let Some(ov) = sol103_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol105_ov {
                        ov.0.enable_local_rotation
                    } else {
                        param_bool(ctx.params, "enabled", true)
                    }
                } else {
                    param_bool(ctx.params, "enabled", true)
                };
                alg.enable_local_rotation = enabled;
                if enabled && !case.mesh.node_frames.is_empty() {
                    let rot = LocalFrameRotationPass::from_mesh(
                        &case.mesh,
                        &phys.physical.dof_layout,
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
                                                SpcEliminationPass::from_constraint_set(
                                                    cs,
                                                    &phys.physical.dof_layout,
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
                                            let raw_spc = SpcEliminationPass::from_constraint_set(
                                                cs,
                                                &phys.physical.dof_layout,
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
                                    Some(cs) => Arc::new(SpcEliminationPass::from_constraint_set(
                                        cs,
                                        &phys.physical.dof_layout,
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
                        .or_else(|| param_opt_bool(ctx.params, "enabled"))
                        .unwrap_or_else(|| case.auto_spc == Some(true));
                    let t = sol103_ov
                        .map(|c| c.0.auto_spc_tol)
                        .or_else(|| sol105_ov.map(|c| c.0.auto_spc_tol))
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
                    None => matches!(
                        solver_choice,
                        LinearSolverChoice::FaerLu | LinearSolverChoice::Gmres { .. }
                    ),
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
            && matches!(
                cfg.solver,
                LinearSolverChoice::FaerLlt | LinearSolverChoice::FaerLu
            )
            && cache.get_factor(&num_key).is_some_and(|e| {
                e.reduced_matrix.nrows() == alg.reduced.active_dof_count
                    && e.reduced_matrix.nnz() == alg.reduced.matrix.nnz()
            })
        {
            let entry = cache.get_factor(&num_key).expect("checked is_some");
            cache.record_numeric_and_symbolic_hit();
            let mut u_free = vec![0.0_f64; alg.reduced.active_dof_count];
            entry.factor.solve(&alg.reduced.rhs, &mut u_free)?;
            let berr = kits::variational::linear_backward_error(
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let solver = ShiftInvertLanczosSolver::new();

        let sol = match mode.as_str() {
            "modes" | "normal_modes" | "sol_103" => {
                let ov = ctx
                    .state_bag
                    .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
                let v1_raw = ov
                    .and_then(|c| c.0.v1_hz)
                    .or_else(|| param_opt_f64(ctx.params, "v1_hz"))
                    .or_else(|| method.and_then(|m| m.v1));
                let v2_raw = ov
                    .and_then(|c| c.0.v2_hz)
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
                    .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-6));
                let shift = ov
                    .and_then(|c| c.0.shift)
                    .or_else(|| param_opt_f64(ctx.params, "shift"));
                let det = ov
                    .map(|c| c.0.deterministic)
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

                solver.solve_modes(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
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

                solver.solve_buckling(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
                let session = ctx.session.as_deref_mut().ok_or_else(|| {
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

                Ok(serde_json::json!({
                    "sol_type": "sol_103",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                }))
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

                Ok(serde_json::json!({
                    "sol_type": "sol_105",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                }))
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

                Ok(serde_json::json!({
                    "sol_type": "sol_106",
                    "final_load_factor": res_art.0.final_load_factor,
                    "increments": res_art.0.increments.len(),
                    "total_iterations": res_art.0.total_iterations,
                    "total_cutbacks": res_art.0.total_cutbacks,
                    "max_displacement": res_art.0.fields.max_displacement,
                    "max_kappa": res_art.0.fields.max_kappa,
                }))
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
            }
        };

        let res = Arc::new(run_sol106_incremental(case, &cfg, thread_budget, ctx.cancel)?);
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
        let session = ctx.session.as_deref().ok_or_else(|| {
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
