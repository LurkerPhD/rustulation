//! Built-in SOL 101 runner integrated with `plugin-fem`, `plugin-materials`, `plugin-solvers`,
//! and `plugin-io`, plus version-keyed `SolverCache` supporting symbolic reuse and safe
//! multi-subcase / RHS-only factorization reuse (§3.3, §4.3, §6.2).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use kernel::data_plane::{CscMatrix, DeviceKind, FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::{NumericVersion, PatternVersion, SolverConfigVersion, VersionChain};
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PluginRegistry, PrecondRequirement, Symmetry,
    SystemProperties,
};
use kernel::session::CancellationToken;
use kernel::telemetry::{
    DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, EventSink, KernelResult, Suggestion,
};
use continuum::Stress;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use fem_ir::{
    compute_equilibrium_metrics, compute_support_reactions, AnalysisSequence, CaseIR,
    ConstraintRowKind, ConstraintSet, DofKind, DofLayout, EigenMethodSpec, EigenNormSpec,
    EquilibriumMetrics, ExternalIdMap, IndependentLoadCase, MaterialId, NodeId, PropertyId,
    RecoveryStack, ResultKey, ResultSink, SectionSpec, SystemPass, SystemSolution, UndoPayload,
    UndoToken,
};
use plugin_fem::{
    assemble_mass_matrix, solve_inertia_relief, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig,
    InertiaReliefConfig, TieConstraintBuilder,
};
use plugin_io::{smooth_element_field_per_property, LOC_NODE_SMOOTHED};
use plugin_materials::constitutive_model_from_spec;
use plugin_solvers::{
    AutoSpcPass, EigenConfig, EigenNormalization, EigenStats, EigenTarget, EigenWindow,
    EliminationConstraintPass, EquilibrationScalingPass, ExpandSymmetryPass, SolverOptions, solvers,
    Ic0PrecondPlugin, Ilu0PrecondPlugin,
    JacobiPrecondPlugin,
    LagrangeConstraintPass, LocalFrameRotationPass,
    PenaltyConstraintPass, ReorderingPass, SOLVER_EIGEN_LANCZOS_ID, SpcEliminationPass,
    SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_MINRES_ID, SOLVER_PCG_ID,
};
use kits::algebra::{
    IdentityPreconditioner, LinearSolver, NumericFactor, Preconditioner,
};
use serde::{Deserialize, Serialize};

use crate::error::{control_error, control_error_code};

/// Constraint enforcement strategy for SOL 101 subcases.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ConstraintMethod {
    /// Exact DOF elimination (`SpcEliminationPass` for pure SPCs, `EliminationConstraintPass` when MPCs exist).
    Elimination,
    /// Penalty method (`K + alpha C^T C`, `f + alpha C^T g`).
    Penalty {
        alpha: f64,
        cond_warn_threshold: f64,
    },
    /// Exact Lagrange multiplier saddle-point augmentation.
    Lagrange,
}

impl Default for ConstraintMethod {
    fn default() -> Self {
        Self::Elimination
    }
}

pub use kits::algebra::PrecondChoice;

/// Resolved against the startup catalog. Never leak or intern caller-supplied strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct RegisteredSolverId(&'static str);

impl<'de> Deserialize<'de> for RegisteredSolverId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        let descriptor = solvers().descriptor(&name).map_err(serde::de::Error::custom)?;
        Ok(Self(&descriptor.id))
    }
}

/// Linear solver selection for SOL 101 subcases.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "solver", rename_all = "snake_case")]
pub enum LinearSolverChoice {
    RegisteredDirect { id: RegisteredSolverId },
    RegisteredIterative {
        id: RegisteredSolverId,
        tol: f64,
        max_iters: usize,
        restart: usize,
        precond: PrecondChoice,
    },
    FaerLlt,
    FaerLu,
    Pcg {
        tol: f64,
        max_iters: usize,
        precond: PrecondChoice,
    },
    Gmres {
        tol: f64,
        max_iters: usize,
        restart: usize,
        precond: PrecondChoice,
    },
    Minres {
        tol: f64,
        max_iters: usize,
        precond: PrecondChoice,
    },
}

impl Default for LinearSolverChoice {
    fn default() -> Self {
        Self::FaerLlt
    }
}

impl LinearSolverChoice {
    /// Shared by workflow, SDK and MCP. Keep existing wire names for builtins.
    pub fn from_plugin_id(
        name: &str, tol: f64, max_iters: usize, restart: usize, precond: PrecondChoice,
    ) -> KernelResult<Self> {
        let name = name.trim();
        let key = name.to_ascii_lowercase();
        let canonical = match key.as_str() {
            "faer_llt" | "llt" | "cholesky" | SOLVER_FAER_LLT_ID => SOLVER_FAER_LLT_ID,
            "faer_lu" | "lu" | SOLVER_FAER_LU_ID => SOLVER_FAER_LU_ID,
            "pcg" | "cg" | SOLVER_PCG_ID => SOLVER_PCG_ID,
            "gmres" | SOLVER_GMRES_ID => SOLVER_GMRES_ID,
            "minres" | SOLVER_MINRES_ID => SOLVER_MINRES_ID,
            _ => name,
        };
        let id = RegisteredSolverId(&solvers().descriptor(canonical)?.id);
        Ok(match (id.0, solvers().factory(canonical)?) {
            (SOLVER_FAER_LLT_ID, plugin_solvers::SolverFactory::Direct(_)) => Self::FaerLlt,
            (SOLVER_FAER_LU_ID, plugin_solvers::SolverFactory::Direct(_)) => Self::FaerLu,
            (SOLVER_PCG_ID, plugin_solvers::SolverFactory::Iterative(_)) => Self::Pcg { tol, max_iters, precond },
            (SOLVER_GMRES_ID, plugin_solvers::SolverFactory::Iterative(_)) => Self::Gmres { tol, max_iters, restart, precond },
            (SOLVER_MINRES_ID, plugin_solvers::SolverFactory::Iterative(_)) => Self::Minres { tol, max_iters, precond },
            (_, plugin_solvers::SolverFactory::Direct(_)) => Self::RegisteredDirect { id },
            (_, plugin_solvers::SolverFactory::Iterative(_)) => Self::RegisteredIterative { id, tol, max_iters, restart, precond },
            _ => return Err(control_error(control_error_code::INVALID_WORKFLOW,
                format!("'{name}' is not a real linear solver"))),
        })
    }

    pub fn is_direct(&self) -> bool {
        matches!(self, Self::FaerLu | Self::FaerLlt | Self::RegisteredDirect { .. })
    }

    pub fn requires_general_storage(&self) -> bool {
        solvers().descriptor(self.plugin_id()).ok()
            .and_then(|d| d.solver_capability.as_ref())
            .is_some_and(|cap| cap.supported_storages.contains(&MatrixStorage::General)
                && !cap.supported_storages.contains(&MatrixStorage::SymmetricLower))
    }

    pub fn plugin_id(&self) -> &'static str {
        match self {
            Self::RegisteredDirect { id } | Self::RegisteredIterative { id, .. } => id.0,
            Self::FaerLlt => SOLVER_FAER_LLT_ID,
            Self::FaerLu => SOLVER_FAER_LU_ID,
            Self::Pcg { .. } => SOLVER_PCG_ID,
            Self::Gmres { .. } => SOLVER_GMRES_ID,
            Self::Minres { .. } => SOLVER_MINRES_ID,
        }
    }

    pub fn precond_id(&self) -> Option<&'static str> {
        match self {
            Self::FaerLlt | Self::FaerLu | Self::RegisteredDirect { .. } => None,
            Self::RegisteredIterative { precond, .. } => Some(precond.plugin_id()),
            Self::Pcg { precond, .. }
            | Self::Gmres { precond, .. }
            | Self::Minres { precond, .. } => Some(precond.plugin_id()),
        }
    }
}

/// Per-subcase solver and pass pipeline configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubcaseSolveConfig {
    pub constraint_method: ConstraintMethod,
    pub solver: LinearSolverChoice,
    pub storage: MatrixStorage,
    pub deterministic: bool,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: bool,
    pub auto_spc_tol: f64,
    pub enable_scaling: bool,
    pub enable_reordering: bool,
}

impl Default for SubcaseSolveConfig {
    fn default() -> Self {
        Self {
            constraint_method: ConstraintMethod::Elimination,
            solver: LinearSolverChoice::FaerLlt,
            storage: MatrixStorage::SymmetricLower,
            deterministic: false,
            enable_local_rotation: true,
            enable_auto_spc: false,
            auto_spc_tol: 1e-12,
            enable_scaling: false,
            enable_reordering: false,
        }
    }
}

pub(crate) fn cached_default_plugin_registry() -> KernelResult<&'static PluginRegistry> {
    static REGISTRY: OnceLock<PluginRegistry> = OnceLock::new();
    if let Some(reg) = REGISTRY.get() {
        return Ok(reg);
    }
    let reg = build_default_plugin_registry()?;
    Ok(REGISTRY.get_or_init(|| reg))
}

/// Shared preflight and execution validator for `SubcaseSolveConfig`.
///
/// Single source of truth used by BOTH `preflight_analyze` and `run_sol101` / `configure_subcase`:
/// 1. Explicitly rejects `ConstraintMethod::Lagrange` combined with `enable_auto_spc == true`.
/// 2. Validates penalty parameters (`alpha > 0`, `cond_warn_threshold > 0`, finite).
/// 3. Performs Stage-2 `PluginRegistry::validate_solver_compatibility` against the exact
///    `SystemProperties` produced by `cfg.constraint_method` and `cfg.storage` (including
///    automatic `ExpandSymmetryPass` before `FaerLu`/`Gmres`), rejecting incompatible pairs
///    such as `Lagrange + faer_llt`, `Lagrange + pcg`, `Pcg + ilu0`, or `Minres + ilu0`.
pub fn validate_subcase_solve_config(cfg: &SubcaseSolveConfig) -> KernelResult<()> {
    if matches!(cfg.constraint_method, ConstraintMethod::Lagrange) && cfg.enable_auto_spc {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            "Incompatible SOL 101 configuration: ConstraintMethod::Lagrange cannot be combined \
             with enable_auto_spc = true because AutoSPC eliminates zero-diagonal rows on the \
             augmented saddle-point matrix, which would silently delete Lagrange multiplier \
             constraint equations. Use Lagrange with enable_auto_spc = false, or switch to \
             ConstraintMethod::Elimination with enable_auto_spc = true.",
        )
        .with_context_str("constraint_method", "lagrange")
        .with_context_bool("enable_auto_spc", true)
        .with_suggestion(Suggestion::new(
            "disable_auto_spc",
            "Use ConstraintMethod::Lagrange with enable_auto_spc = false",
        ))
        .with_suggestion(Suggestion::new(
            "use_constraint_method",
            "Use ConstraintMethod::Elimination with enable_auto_spc = true",
        )));
    }

    if let ConstraintMethod::Penalty {
        alpha,
        cond_warn_threshold,
    } = cfg.constraint_method
    {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!("Penalty alpha must be finite and > 0, got {alpha}"),
            ));
        }
        if !cond_warn_threshold.is_finite() || cond_warn_threshold <= 0.0 {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!(
                    "Penalty cond_warn_threshold must be finite and > 0, got {cond_warn_threshold}"
                ),
            ));
        }
    }

    match (solvers().factory(cfg.solver.plugin_id())?, cfg.solver.is_direct()) {
        (plugin_solvers::SolverFactory::Direct(_), true)
        | (plugin_solvers::SolverFactory::Iterative(_), false) => {}
        _ => return Err(DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::CAPABILITY_MISMATCH,
            "Solver choice does not match the registered linear solver type")),
    }
    // Account for automatic ExpandSymmetryPass before backends requiring General storage.
    let effective_storage = if cfg.solver.requires_general_storage() {
        MatrixStorage::General
    } else {
        cfg.storage
    };

    let props = match cfg.constraint_method {
        ConstraintMethod::Elimination | ConstraintMethod::Penalty { .. } => SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
            needs_pivoting: NeedsPivoting::No,
            precond_requirement: PrecondRequirement::Any,
            device: DeviceKind::Cpu,
            storage: effective_storage,
            dim: None,
            is_saddle_point: false,
        },
        ConstraintMethod::Lagrange => SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            needs_pivoting: NeedsPivoting::Partial,
            precond_requirement: PrecondRequirement::Any,
            device: DeviceKind::Cpu,
            storage: effective_storage,
            dim: None,
            is_saddle_point: true,
        },
    };

    let registry = cached_default_plugin_registry()?;
    registry.validate_solver_compatibility(
        &props,
        cfg.solver.plugin_id(),
        cfg.solver.precond_id(),
    )?;

    Ok(())
}

/// Telemetry counters describing `SolverCache` hit/miss and eviction activity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverCacheStats {
    pub symbolic_hits: usize,
    pub symbolic_misses: usize,
    pub numeric_hits: usize,
    pub numeric_misses: usize,
    pub evictions: usize,
}

/// Cache key for numeric factorizations strictly keyed by
/// `(PatternVersion, NumericVersion, SolverConfigVersion)` plus structural/config discriminants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NumericCacheKey {
    pub pattern: PatternVersion,
    pub numeric: NumericVersion,
    pub solver_config: SolverConfigVersion,
    pub solver_id: String,
    pub storage: MatrixStorage,
    pub constraint_signature: u64,
    pub deterministic: bool,
    pub thread_budget: usize,
}

/// Cache key for symbolic factorizations keyed by `PatternVersion` plus backend/storage/constraint
/// structure and solver options (intentionally omitting `NumericVersion`-coupled `SolverConfigVersion`
/// so numeric-only updates like changing `E` or `nu` reuse the cached AMD symbolic analysis per §3.3).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SymbolicCacheKey {
    pub pattern: PatternVersion,
    pub solver_id: String,
    pub storage: MatrixStorage,
    pub constraint_signature: u64,
    pub deterministic: bool,
    pub thread_budget: usize,
}

pub(crate) struct CachedFactorization {
    pub(crate) factor: Arc<dyn NumericFactor>,
    pub(crate) reduced_matrix: CscMatrix,
    pub(crate) physical_k: CscMatrix,
    pub(crate) physical_dof_layout: DofLayout,
    pub(crate) base_spc_token: Option<UndoToken>,
    pub(crate) estimated_bytes: usize,
}

/// Thread-safe rebuildable `SolverCache` keyed by `(PatternVersion, NumericVersion, SolverConfigVersion)`.
///
/// Supports:
/// - Symbolic analysis reuse across numeric updates (`NumericVersion` bumps with unchanged `PatternVersion`).
/// - Numeric factorization reuse across multiple `SUBCASE`s or RHS-only mutations when
///   `(PatternVersion, NumericVersion, SolverConfigVersion)` and active constraint structure match.
/// - Complete eviction (`evict_all`) by `SnapshotTree` memory governance before spilling snapshots.
#[derive(Default)]
pub struct SolverCache {
    backends: RwLock<HashMap<SymbolicCacheKey, Arc<dyn LinearSolver>>>,
    factors: RwLock<HashMap<NumericCacheKey, Arc<CachedFactorization>>>,
    symbolic_hits: AtomicUsize,
    symbolic_misses: AtomicUsize,
    numeric_hits: AtomicUsize,
    numeric_misses: AtomicUsize,
    evictions: AtomicUsize,
}

impl SolverCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns an approximate memory footprint in bytes of all rebuildable solver caches.
    pub fn estimated_bytes(&self) -> usize {
        let f_bytes: usize = self
            .factors
            .read()
            .map(|m| m.values().map(|v| v.estimated_bytes).sum())
            .unwrap_or(0);
        let b_bytes: usize = self
            .backends
            .read()
            .map(|m| m.len() * 4096)
            .unwrap_or(0);
        f_bytes + b_bytes
    }

    pub fn numeric_entry_count(&self) -> usize {
        self.factors.read().map(|m| m.len()).unwrap_or(0)
    }

    pub fn symbolic_entry_count(&self) -> usize {
        self.backends.read().map(|m| m.len()).unwrap_or(0)
    }

    pub fn stats(&self) -> SolverCacheStats {
        SolverCacheStats {
            symbolic_hits: self.symbolic_hits.load(Ordering::Acquire),
            symbolic_misses: self.symbolic_misses.load(Ordering::Acquire),
            numeric_hits: self.numeric_hits.load(Ordering::Acquire),
            numeric_misses: self.numeric_misses.load(Ordering::Acquire),
            evictions: self.evictions.load(Ordering::Acquire),
        }
    }

    /// Evicts all rebuildable symbolic and numeric caches (returns bytes freed).
    pub fn evict_all(&self) -> usize {
        let before = self.estimated_bytes();
        let mut count = 0usize;
        if let Ok(mut f) = self.factors.write() {
            count += f.len();
            f.clear();
        }
        if let Ok(mut b) = self.backends.write() {
            count += b.len();
            b.clear();
        }
        if count > 0 {
            self.evictions.fetch_add(count, Ordering::AcqRel);
        }
        before
    }

    pub(crate) fn get_factor(&self, key: &NumericCacheKey) -> Option<Arc<CachedFactorization>> {
        self.factors
            .read()
            .ok()
            .and_then(|map| map.get(key).cloned())
    }

    pub(crate) fn insert_factor(&self, key: NumericCacheKey, entry: Arc<CachedFactorization>) {
        if let Ok(mut map) = self.factors.write() {
            map.insert(key, entry);
        }
    }

    pub(crate) fn record_numeric_and_symbolic_hit(&self) {
        self.numeric_hits.fetch_add(1, Ordering::AcqRel);
        self.symbolic_hits.fetch_add(1, Ordering::AcqRel);
    }
}

/// Complete physical-space results for a single solved SOL 101 subcase.
#[derive(Debug, Clone)]
pub struct SubcaseResult {
    pub subcase_id: u32,
    /// Monotonic session solve attempt identifier (1-based when produced by `ControlSession`).
    pub attempt_id: u64,
    /// Exact solver & pass configuration that produced this result.
    pub effective_config: SubcaseSolveConfig,
    pub versions: VersionChain,
    pub units_tag: Option<String>,
    pub coord_frame: String,
    pub dof_layout: DofLayout,
    pub external_ids: ExternalIdMap,
    /// Full physical-space nodal displacement vector matching `dof_layout`.
    pub u_full: Arc<[f64]>,
    /// Full physical-space recovered support reactions matching `dof_layout`.
    pub reactions: Arc<[f64]>,
    /// Nodal displacement field buffer (`LocationKind::Node`, shape `[num_nodes, 3]`, `[Tx, Ty, Tz]`).
    pub displacement_field: FieldBuffer,
    /// Nodal support reaction field buffer (`LocationKind::Node`, shape `[num_nodes, 3]`, `[Fx, Fy, Fz]`).
    pub reaction_field: FieldBuffer,
    /// Raw Gauss-point Cauchy stress buffer (`LocationKind::GaussPoint`, shape `[total_gp, 6]`).
    pub stress_gp_field: FieldBuffer,
    /// Per-internal-element range in the actual flattened Gauss tuple stream.
    pub gp_ranges: Arc<[std::ops::Range<usize>]>,
    /// Raw Gauss-point engineering strain buffer (`LocationKind::GaussPoint`, shape `[total_gp, 6]`).
    pub strain_gp_field: FieldBuffer,
    /// Element-center averaged Cauchy stress (`LocationKind::ElementCenter`, shape `[num_elems, 6]`).
    pub stress_elem_field: FieldBuffer,
    /// Element-center von Mises equivalent stress (`LocationKind::ElementCenter`, shape `[num_elems]`).
    pub von_mises_elem_field: FieldBuffer,
    /// Per-property-group smoothed nodal Cauchy stress (never averaged across property boundaries).
    pub smoothed_stress_by_property: BTreeMap<PropertyId, FieldBuffer>,
    /// Global static force and moment equilibrium self-check (§4.3 & §7.2).
    pub equilibrium: EquilibriumMetrics,
    /// Raw nodal local-frame constraint residual `max(||C_s u_loc - g_s||_inf, ||C_m u_loc - g_m||_inf)`.
    pub max_constraint_residual: f64,
    /// Linear solver backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`.
    pub backward_error: f64,
    /// Maximum Euclidean nodal displacement magnitude and its external node ID.
    pub max_displacement: f64,
    pub max_displacement_ext_node: Option<i64>,
    /// Maximum element-center von Mises stress and its external element ID.
    pub max_von_mises: f64,
    pub max_von_mises_ext_elem: Option<i64>,
    /// Cache reuse telemetry for this solve.
    pub symbolic_reused: bool,
    pub factorization_reused: bool,
}

impl SubcaseResult {
    /// Collects all primary `FieldBuffer`s for checkpointing or memory accounting.
    pub fn field_buffers(&self) -> Vec<FieldBuffer> {
        let mut out = vec![
            self.displacement_field.clone(),
            self.reaction_field.clone(),
            self.stress_gp_field.clone(),
            self.strain_gp_field.clone(),
            self.stress_elem_field.clone(),
            self.von_mises_elem_field.clone(),
        ];
        for buf in self.smoothed_stress_by_property.values() {
            out.push(buf.clone());
        }
        out
    }

    /// Writes all fields of this subcase into a `ResultSink` (e.g., `MemoryProbeSink`, `VtuPvdSink`, `CsvSink`).
    pub fn write_to_sink(&self, branch_id: &str, step_id: u32, sink: &mut dyn ResultSink) -> KernelResult<()> {
        let node_key = ResultKey {
            branch_id: branch_id.to_string(),
            subcase_id: self.subcase_id,
            step_id,
            location: LocationKind::Node.to_tag(),
        };
        sink.write_field(&node_key, &self.displacement_field)?;
        sink.write_field(&node_key, &self.reaction_field)?;

        let elem_key = ResultKey {
            branch_id: branch_id.to_string(),
            subcase_id: self.subcase_id,
            step_id,
            location: LocationKind::ElementCenter.to_tag(),
        };
        sink.write_field(&elem_key, &self.stress_elem_field)?;
        sink.write_field(&elem_key, &self.von_mises_elem_field)?;

        let gp_key = ResultKey {
            branch_id: branch_id.to_string(),
            subcase_id: self.subcase_id,
            step_id,
            location: LocationKind::GaussPoint.to_tag(),
        };
        sink.write_field(&gp_key, &self.stress_gp_field)?;
        sink.write_field(&gp_key, &self.strain_gp_field)?;

        for (&pid, buf) in &self.smoothed_stress_by_property {
            let sm_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: self.subcase_id,
                step_id,
                location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{}", pid.0)),
            };
            sink.write_field(&sm_key, buf)?;
        }

        Ok(())
    }
}

/// Aggregated result for a SOL 101 run across one or more subcases.
#[derive(Debug, Clone)]
pub struct Sol101RunResult {
    /// Monotonic session solve attempt identifier (1-based when produced by `ControlSession`).
    pub attempt_id: u64,
    /// Per-subcase effective solver/pass configurations that produced this result.
    pub effective_configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, SubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol101RunResult {
    pub fn first_subcase(&self) -> Option<&SubcaseResult> {
        self.subcases.values().next()
    }
}

/// Builds a `PluginRegistry` populated with all built-in material, FEM, solver, and IO plugins.
pub fn build_default_plugin_registry() -> KernelResult<PluginRegistry> {
    let mut registry = PluginRegistry::new();
    plugin_materials::register_plugins(&mut registry)?;
    plugin_fem::register_plugins(&mut registry)?;
    plugin_solvers::register_plugins(&mut registry)?;
    plugin_io::register_plugins(&mut registry)?;
    registry.register(IdentityPreconditioner.descriptor())?;
    Ok(registry)
}

/// Computes a deterministic hash of a constraint set's structure (rows, terms, coefficients,
/// and constraint method) while ignoring RHS values so pure RHS changes share the same signature,
/// whereas any change to constrained DOFs / constraint equations produces a different signature.
pub(crate) fn constraint_structure_signature(
    cset: Option<&ConstraintSet>,
    config: &SubcaseSolveConfig,
    has_local_frames: bool,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match config.constraint_method {
        ConstraintMethod::Elimination => 1u8.hash(&mut hasher),
        ConstraintMethod::Penalty { alpha, .. } => {
            2u8.hash(&mut hasher);
            alpha.to_bits().hash(&mut hasher);
        }
        ConstraintMethod::Lagrange => 3u8.hash(&mut hasher),
    }
    config.enable_local_rotation.hash(&mut hasher);
    has_local_frames.hash(&mut hasher);
    config.enable_auto_spc.hash(&mut hasher);
    config.auto_spc_tol.to_bits().hash(&mut hasher);
    config.enable_scaling.hash(&mut hasher);
    config.enable_reordering.hash(&mut hasher);

    if let Some(cs) = cset {
        cs.rows.len().hash(&mut hasher);
        for row in &cs.rows {
            (row.kind == ConstraintRowKind::Support).hash(&mut hasher);
            row.terms.len().hash(&mut hasher);
            for term in &row.terms {
                term.node.0.hash(&mut hasher);
                term.dof.hash(&mut hasher);
                term.coeff.to_bits().hash(&mut hasher);
            }
        }
    } else {
        0usize.hash(&mut hasher);
    }
    hasher.finish()
}

/// Automatically expands any `*TIE` (`TieConstraintSpec`) entries on `case` via
/// [`TieConstraintBuilder`] into `InternalMpc` rows attached to every subcase's `ConstraintSet`.
pub(crate) fn expand_case_ties_if_present(case: &CaseIR) -> KernelResult<Cow<'_, CaseIR>> {
    let tie_specs = case.tie_specs();
    if tie_specs.is_empty() {
        return Ok(Cow::Borrowed(case));
    }
    let mut expanded = case.clone();
    let mut next_cid = expanded
        .constraint_sets
        .values()
        .flat_map(|cs| cs.rows.iter().map(|r| r.id.0))
        .max()
        .unwrap_or(0)
        + 1;
    let builder = TieConstraintBuilder::default();
    let mut all_tie_rows = Vec::new();
    for spec in &tie_specs {
        let out = builder.build(&expanded.mesh, spec, &mut next_cid)?;
        all_tie_rows.extend(out.rows);
    }
    if all_tie_rows.is_empty() {
        return Ok(Cow::Borrowed(case));
    }

    // Ensure every existing ConstraintSet receives the tie rows; if any subcase/step has
    // `constraint_set_id == None`, create a dedicated ConstraintSet for it.
    for cs in expanded.constraint_sets.values_mut() {
        cs.rows.extend(all_tie_rows.iter().cloned());
    }
    let needs_default_cs = match &expanded.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            cases.iter().any(|lc| lc.constraint_set_id.is_none())
        }
        AnalysisSequence::SequentialSteps(steps) => {
            steps.iter().any(|st| st.constraint_set_id.is_none())
        }
    };
    if needs_default_cs {
        let new_id = expanded.constraint_sets.keys().max().copied().unwrap_or(0) + 1;
        let mut cs = ConstraintSet::new(new_id, "TIE_AUTO");
        cs.rows = all_tie_rows;
        expanded.constraint_sets.insert(new_id, cs);
        match &mut expanded.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                for lc in cases {
                    if lc.constraint_set_id.is_none() {
                        lc.constraint_set_id = Some(new_id);
                    }
                }
            }
            AnalysisSequence::SequentialSteps(steps) => {
                for st in steps {
                    if st.constraint_set_id.is_none() {
                        st.constraint_set_id = Some(new_id);
                    }
                }
            }
        }
    }
    expanded.set_tie_specs(&[]);
    Ok(Cow::Owned(expanded))
}

/// Executes SOL 101 across requested subcases (or all subcases if `subcase_ids` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn run_sol101(
    case: &CaseIR,
    versions: VersionChain,
    subcase_ids: Option<&[u32]>,
    subcase_configs: &BTreeMap<u32, SubcaseSolveConfig>,
    default_config: &SubcaseSolveConfig,
    cache: &SolverCache,
    thread_budget: usize,
    cancel: &CancellationToken,
    event_sink: Option<&dyn EventSink>,
) -> KernelResult<Sol101RunResult> {
    let start = Instant::now();
    cancel.check()?;
    case.validate()?;

    let expanded_case = expand_case_ties_if_present(case)?;
    let case = expanded_case.as_ref();

    let registry = build_default_plugin_registry()?;
    let load_cases = resolve_subcases_to_run(case, subcase_ids)?;

    // Resolve and validate all subcase configs up front before mutating cache or running any solve.
    let mut resolved_configs = Vec::with_capacity(load_cases.len());
    let mut effective_configs = BTreeMap::new();
    for lc in &load_cases {
        let mut cfg = subcase_configs
            .get(&lc.id)
            .cloned()
            .unwrap_or_else(|| default_config.clone());
        // Inherit case-level PARAM,AUTOSPC,YES cleanly in Elimination mode when not explicitly overridden,
        // NEVER overriding P0-1's refusal on ConstraintMethod::Lagrange!
        if subcase_configs.get(&lc.id).is_none()
            && case.auto_spc == Some(true)
            && !cfg.enable_auto_spc
            && matches!(cfg.constraint_method, ConstraintMethod::Elimination)
        {
            cfg.enable_auto_spc = true;
            if let Some(eps) = case.auto_spc_eps {
                cfg.auto_spc_tol = eps;
            } else if (cfg.auto_spc_tol - 1e-12).abs() <= 1e-24 {
                cfg.auto_spc_tol = 1e-8;
            }
        }
        validate_subcase_solve_config(&cfg)?;
        effective_configs.insert(lc.id, cfg.clone());
        resolved_configs.push(cfg);
    }

    let mut subcases = BTreeMap::new();
    let mut seq = 1u64;

    for (lc, cfg) in load_cases.into_iter().zip(resolved_configs.into_iter()) {
        cancel.check()?;

        let sc_res = solve_single_subcase(
            case,
            &lc,
            versions,
            &cfg,
            cache,
            &registry,
            thread_budget.max(1),
            cancel,
            event_sink,
            &mut seq,
        )?;
        subcases.insert(lc.id, sc_res);
    }

    Ok(Sol101RunResult {
        attempt_id: 0,
        effective_configs,
        versions,
        subcases,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

pub(crate) fn resolve_subcases_to_run(
    case: &CaseIR,
    requested: Option<&[u32]>,
) -> KernelResult<Vec<IndependentLoadCase>> {
    let all_cases: Vec<IndependentLoadCase> = match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => cases.clone(),
        AnalysisSequence::SequentialSteps(steps) => steps
            .iter()
            .map(|s| IndependentLoadCase {
                id: s.id,
                name: s.name.clone(),
                load_set_id: s.load_set_id,
                constraint_set_id: s.constraint_set_id,
                temp_load_set_id: s.temp_load_set_id,
                temp_init_set_id: s.temp_init_set_id,
                method_id: None,
                statsub_id: None,
                frequency_set_id: None,
                dload_set_id: None,
                sdamping_set_id: None,
                loadset_id: None,
                tstep_set_id: None,
                nlparm_set_id: None,
            })
            .collect(),
    };

    if all_cases.is_empty() {
        return Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            "CaseIR contains no analysis load cases or steps to solve",
        ));
    }

    match requested {
        None => Ok(all_cases),
        Some(ids) => {
            let mut selected = Vec::with_capacity(ids.len());
            for &id in ids {
                let lc = all_cases
                    .iter()
                    .find(|c| c.id == id)
                    .cloned()
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("Subcase {id} not found in CaseIR"),
                        )
                    })?;
                selected.push(lc);
            }
            Ok(selected)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_single_subcase(
    case: &CaseIR,
    lc: &IndependentLoadCase,
    versions: VersionChain,
    cfg: &SubcaseSolveConfig,
    cache: &SolverCache,
    registry: &PluginRegistry,
    thread_budget: usize,
    cancel: &CancellationToken,
    event_sink: Option<&dyn EventSink>,
    event_seq: &mut u64,
) -> KernelResult<SubcaseResult> {
    cancel.check()?;
    let sc_start = Instant::now();

    // Build material models from CaseIR specs.
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: cfg.storage,
        deterministic: cfg.deterministic || thread_budget <= 1,
        subcase_id: lc.id,
    });
    for (&mat_id, spec) in &case.materials {
        match constitutive_model_from_spec(spec) {
            Ok(model) => {
                assembler.register_material(mat_id, model);
            }
            Err(err) => {
                // Single-constant MAT1 (e.g. E-only for 1D rods/bars) is valid when used
                // strictly by 1D structural sections, which read (E, G) directly from MaterialSpec.
                if material_used_by_continuum(case, mat_id) {
                    return Err(err);
                }
            }
        }
    }

    let cset = match lc.constraint_set_id {
        Some(cid) => Some(case.constraint_sets.get(&cid).ok_or_else(|| {
            domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!("ConstraintSet {cid} not found"),
            )
        })?),
        None => None,
    };

    let suport_dofs = case.effective_suport_dofs(lc.id);
    let is_inertia_relief = !suport_dofs.is_empty();

    let has_local_frames = !case.mesh.node_frames.is_empty();
    let is_pure_spc = cset
        .map(|cs| cs.rows.iter().all(|r| r.kind == ConstraintRowKind::Support && r.terms.len() == 1))
        .unwrap_or(true);
    let can_use_rhs_only_fast_path = !is_inertia_relief
        && matches!(cfg.constraint_method, ConstraintMethod::Elimination)
        && cfg.solver.is_direct()
        && is_pure_spc
        && !has_local_frames
        && !cfg.enable_auto_spc
        && !cfg.enable_scaling
        && !cfg.enable_reordering;

    let c_sig = constraint_structure_signature(cset, cfg, has_local_frames);
    let num_key = NumericCacheKey {
        pattern: versions.pattern,
        numeric: versions.numeric,
        solver_config: versions.solver_config,
        solver_id: cfg.solver.plugin_id().to_string(),
        storage: cfg.storage,
        constraint_signature: c_sig,
        deterministic: cfg.deterministic || thread_budget <= 1,
        thread_budget,
    };
    let sym_key = SymbolicCacheKey {
        pattern: versions.pattern,
        solver_id: cfg.solver.plugin_id().to_string(),
        storage: cfg.storage,
        constraint_signature: c_sig,
        deterministic: cfg.deterministic || thread_budget <= 1,
        thread_budget,
    };

    // Fast path: reuse cached numeric factorization when (PatternVersion, NumericVersion,
    // SolverConfigVersion) and constraint structure match!
    let cached_hit = if can_use_rhs_only_fast_path {
        cache
            .factors
            .read()
            .ok()
            .and_then(|map| map.get(&num_key).cloned())
    } else {
        None
    };

    let (
        physical,
        u_full_vec,
        recovered_lambda_mpc,
        elim_mpc_for_mult,
        rot_pass,
        backward_error,
        symbolic_reused,
        factorization_reused,
        support_dof_mask,
    ) = if is_inertia_relief {
        cancel.check()?;
        let mut ir_assembler = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::General,
            deterministic: cfg.deterministic || thread_budget <= 1,
            subcase_id: lc.id,
        });
        for (&mat_id, spec) in &case.materials {
            if let Ok(model) = constitutive_model_from_spec(spec) {
                ir_assembler.register_material(mat_id, model);
            }
        }
        let mut physical = ir_assembler.assemble_physical_system_with_thermal(
            case,
            lc.load_set_id,
            &ExtraNeumannLoads::default(),
            lc.constraint_set_id,
            lc.temp_load_set_id,
            lc.temp_init_set_id,
            versions,
        )?;
        let mass = assemble_mass_matrix(
            case,
            &physical.dof_layout,
            MatrixStorage::General,
            case.coupled_mass,
        )?;
        let lu = plugin_solvers::faer_lu::FaerLuSolver::new(
            plugin_solvers::faer_lu::FaerLuConfig::default(),
        )?;
        let ir_res = solve_inertia_relief(
            &physical,
            &mass,
            &suport_dofs,
            &lu,
            InertiaReliefConfig::default(),
        )?;
        // Replace f_ext with the self-equilibrated d'Alembert load `f_eq = f_ext - M a`
        // so physical-space equilibrium and zero SUPORT reactions (`< 1e-10`) verify cleanly!
        physical.f_ext = ir_res.f_equilibrated;
        let mut support_dof_mask = vec![false; physical.dof_layout.num_dofs()];
        for &d in &ir_res.suport_dof_indices {
            if d < support_dof_mask.len() {
                support_dof_mask[d] = true;
            }
        }
        (
            physical,
            ir_res.u,
            None,
            None,
            None,
            ir_res.residual_error,
            false,
            false,
            support_dof_mask,
        )
    } else if let Some(entry) = cached_hit {
            cancel.check()?;
            cache.numeric_hits.fetch_add(1, Ordering::AcqRel);
            cache.symbolic_hits.fetch_add(1, Ordering::AcqRel);

            // Re-assemble physical system RHS/constraints cleanly (or reuse physical_k + new f_ext).
            // Building the physical system guarantees exact f_ext for this subcase's load_set_id.
            let mut phys_sub = assembler.assemble_physical_system_with_thermal(
                case,
                lc.load_set_id,
                &ExtraNeumannLoads::default(),
                lc.constraint_set_id,
                lc.temp_load_set_id,
                lc.temp_init_set_id,
                versions,
            )?;
            // Preserve identical stiffness Arc from cached entry.
            phys_sub.stiffness = entry.physical_k.clone();
            phys_sub.dof_layout = entry.physical_dof_layout.clone();

            let base_token = entry.base_spc_token.as_ref().expect("fast path has base token");
            let current_spc = match cset {
                Some(cs) => Arc::new(SpcEliminationPass::try_new(
                    fem_ir::extract_spc_prescribed(cs, &phys_sub.dof_layout)?,
                )?),
                None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
            };

            let mut mask = vec![false; phys_sub.dof_layout.num_dofs()];
            for &(d, _) in current_spc.prescribed() {
                mask[d] = true;
            }

            let (rhs_f, sc_token) = current_spc.transform_rhs_only(
                &phys_sub.stiffness,
                &phys_sub.f_ext,
                base_token,
                lc.id,
                phys_sub.versions,
            )?;

            let mut u_free = vec![0.0; rhs_f.len()];
            entry.factor.solve(&rhs_f, &mut u_free)?;
            let berr = fem_ir::linear_backward_error(
                &entry.reduced_matrix,
                &u_free,
                &rhs_f,
            )?;

            let mut stack = RecoveryStack::new();
            stack.push(current_spc, sc_token.clone());
            let recovered = stack.recover(SystemSolution {
                versions: sc_token.after_versions,
                subcase_id: lc.id,
                u: u_free,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            (phys_sub, recovered.u, None, None, None, berr, true, true, mask)
        } else {
            cancel.check()?;
            let physical = assembler.assemble_physical_system_with_thermal(
                case,
                lc.load_set_id,
                &ExtraNeumannLoads::default(),
                lc.constraint_set_id,
                lc.temp_load_set_id,
                lc.temp_init_set_id,
                versions,
            )?;
            cancel.check()?;

            let n_dofs = physical.dof_layout.num_dofs();
            let mut support_dof_mask = vec![false; n_dofs];
            if let Some(cs) = cset {
                for row in cs.support_rows() {
                    for term in &row.terms {
                        if let Some(idx) = physical.dof_layout.node_dof(term.node, term.dof) {
                            support_dof_mask[idx] = true;
                        }
                    }
                }
            }

            let mut reduced = physical.into_initial_reduced();
            let mut stack = RecoveryStack::new();

            // 1. Optional local coordinate frame rotation pass (rotates active Tx/Ty/Tz and Rx/Ry/Rz
            //    blocks into nodal CD frames: K_loc = T^T K_glob T, f_loc = T^T f_glob).
            let rot_pass = if cfg.enable_local_rotation && !case.mesh.node_frames.is_empty() {
                let pass = LocalFrameRotationPass::try_new(
                    fem_ir::extract_local_frame_blocks(&case.mesh, &physical.dof_layout)?,
                )?;
                if !pass.is_empty() {
                    let rot_arc = Arc::new(pass);
                    let (next, tok) = rot_arc.forward(reduced)?;
                    reduced = next;
                    stack.push(Arc::clone(&rot_arc) as Arc<dyn SystemPass>, tok);
                    Some(rot_arc)
                } else {
                    None
                }
            } else {
                None
            };

            // 2. Constraint pass (Elimination / Penalty / Lagrange).
            let mut spc_pass_for_cache: Option<(Arc<SpcEliminationPass>, UndoToken)> = None;
            let mut elim_mpc_for_mult: Option<(Arc<EliminationConstraintPass>, UndoToken)> = None;

            match cfg.constraint_method {
                ConstraintMethod::Elimination => {
                    if is_pure_spc {
                        let pass = match cset {
                            Some(cs) => Arc::new(SpcEliminationPass::try_new(
                                fem_ir::extract_spc_prescribed(cs, &physical.dof_layout)?,
                            )?),
                            None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                        };
                        let (next, tok) = pass.forward(reduced)?;
                        reduced = next;
                        spc_pass_for_cache = Some((Arc::clone(&pass), tok.clone()));
                        stack.push(pass, tok);
                    } else {
                        let pass = Arc::new(EliminationConstraintPass::try_new(
                            physical.constraints_support.clone(),
                            physical.constraints_mpc.clone(),
                        )?);
                        let (next, tok) = pass.forward(reduced)?;
                        reduced = next;
                        elim_mpc_for_mult = Some((Arc::clone(&pass), tok.clone()));
                        stack.push(pass, tok);
                    }
                }
                ConstraintMethod::Penalty {
                    alpha,
                    cond_warn_threshold,
                } => {
                    let pass = Arc::new(PenaltyConstraintPass::with_threshold(
                        alpha,
                        cond_warn_threshold,
                        physical.constraints_support.clone(),
                        physical.constraints_mpc.clone(),
                    )?);
                    let (next, tok) = pass.forward(reduced)?;
                    reduced = next;
                    stack.push(pass, tok);
                }
                ConstraintMethod::Lagrange => {
                    let pass = Arc::new(LagrangeConstraintPass::try_new(
                        physical.constraints_support.clone(),
                        physical.constraints_mpc.clone(),
                    )?);
                    let (next, tok) = pass.forward(reduced)?;
                    reduced = next;
                    stack.push(pass, tok);
                }
            }

            // 3. Optional AutoSPC, scaling, reordering passes.
            if cfg.enable_auto_spc {
                let reduced_to_full: Option<Vec<usize>> = if let Some((_, ref tok)) = spc_pass_for_cache
                {
                    match &tok.payload {
                        UndoPayload::DofElimination { free_to_full, .. } => {
                            Some(free_to_full.clone())
                        }
                        _ => None,
                    }
                } else if let Some((_, ref tok)) = elim_mpc_for_mult {
                    EliminationConstraintPass::master_to_full_dofs(tok)
                } else {
                    None
                };

                let nodal_blocks = reduced_to_full
                    .as_deref()
                    .map(|r2f| build_reduced_nodal_blocks(&physical.dof_layout, r2f))
                    .unwrap_or_default();

                let ratio_tol = case.auto_spc_eps.unwrap_or(cfg.auto_spc_tol.max(1e-8));
                let mut pass_obj = AutoSpcPass::try_new(cfg.auto_spc_tol)?;
                if !nodal_blocks.is_empty() {
                    pass_obj = pass_obj.with_nodal_blocks(nodal_blocks, ratio_tol);
                }
                let pass = Arc::new(pass_obj);
                let (next, tok) = pass.forward(reduced)?;
                if let (Some(report), Some(r2f)) = (pass.last_report(), reduced_to_full.as_deref())
                {
                    for &(red_dof, _) in &report.constrained_dofs {
                        if let Some(&phys_dof) = r2f.get(red_dof) {
                            if phys_dof < support_dof_mask.len() {
                                support_dof_mask[phys_dof] = true;
                            }
                        }
                    }
                }
                reduced = next;
                stack.push(pass, tok);
            }
            if cfg.enable_scaling {
                let pass = Arc::new(EquilibrationScalingPass::try_new(1e-30)?);
                let (next, tok) = pass.forward(reduced)?;
                reduced = next;
                stack.push(pass, tok);
            }
            if cfg.enable_reordering {
                let pass = Arc::new(ReorderingPass::new());
                let (next, tok) = pass.forward(reduced)?;
                reduced = next;
                stack.push(pass, tok);
            }

            // 4. Explicit ExpandSymmetryPass when backend requires General storage (§3.2).
            let needs_general = cfg.solver.requires_general_storage();
            if needs_general && reduced.matrix.storage() != MatrixStorage::General {
                let exp = Arc::new(ExpandSymmetryPass::new());
                let (next, tok) = exp.forward(reduced)?;
                reduced = next;
                stack.push(exp, tok);
            }

            // 5 & 6. Stage 2 capability negotiation (§3.1) and reduced linear solve.
            // Fully constrained kinematic models (0 free DOFs) have an empty reduced solution
            // `[]`; full prescribed `u` is restored via `RecoveryStack` and exact reactions
            // `r = f_int(u) - f_ext` are recovered in physical space.
            let (u_red, berr, sym_reused, cached_factor_opt) = if reduced.active_dof_count == 0 {
                (Vec::new(), 0.0, false, None)
            } else {
                registry.validate_solver_compatibility(
                    &reduced.properties,
                    cfg.solver.plugin_id(),
                    cfg.solver.precond_id(),
                )?;

                cancel.check()?;

                let mut u_red = vec![0.0; reduced.active_dof_count];
                let (berr, sym_reused, cached_factor_opt) = solve_reduced_system(
                    &reduced,
                    versions,
                    cfg,
                    &sym_key,
                    cache,
                    thread_budget,
                    &mut u_red,
                )?;
                (u_red, berr, sym_reused, cached_factor_opt)
            };

            // Cache numeric factorization for RHS-only / multi-subcase reuse!
            if can_use_rhs_only_fast_path {
                if let (Some(factor_arc), Some((_spc_arc, base_tok))) =
                    (cached_factor_opt, spc_pass_for_cache)
                {
                    let est_bytes = reduced.matrix.nnz() * 24 + physical.stiffness.nnz() * 16 + 4096;
                    let entry = Arc::new(CachedFactorization {
                        factor: factor_arc,
                        reduced_matrix: reduced.matrix.clone(),
                        physical_k: physical.stiffness.clone(),
                        physical_dof_layout: physical.dof_layout.clone(),
                        base_spc_token: Some(base_tok),
                        estimated_bytes: est_bytes,
                    });
                    if let Ok(mut map) = cache.factors.write() {
                        map.insert(num_key, entry);
                    }
                }
            }

            // 7. Recover full physical-space displacements & multipliers via RecoveryStack.
            let recovered = stack.recover(SystemSolution {
                versions: reduced.versions,
                subcase_id: reduced.subcase_id,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            (
                physical,
                recovered.u,
                recovered.lambda_mpc,
                elim_mpc_for_mult,
                rot_pass,
                berr,
                sym_reused,
                false,
                support_dof_mask,
            )
        };

    cancel.check()?;

    kits::algebra::verify_linear_backward_error(backward_error)?;

    // Physical-space internal force, Gauss-point stress/strain, and frame-consistent reaction recovery.
    // Constraints (C_s, C_m) live in nodal local CD coordinates (after LocalFrameRotationPass), so:
    //   1. Transform global f_int, f_ext -> local CD: f_int_loc = T^T f_int, f_ext_loc = T^T f_ext.
    //   2. Recover MPC multipliers and local support reactions R_s_loc = (f_int_loc - f_ext_loc) + C_m^T lambda_m.
    //   3. Rotate full reactions R_s_glob = T * R_s_loc back to global Cartesian coordinates.
    //   4. Mask support DOFs in local CD space BEFORE rotating back to global so partial-DOF
    //      rotated SPCs (e.g. local Tz fixed at 45 deg CD) contribute their full global reaction
    //      vector Q_cd * R_local (both forces and moments) to global equilibrium!
    let recovery = assembler.compute_internal_forces_with_thermal(
        case,
        &physical,
        &u_full_vec,
        lc.temp_load_set_id,
        lc.temp_init_set_id,
    )?;
    // `physical.f_ext` holds the full linear RHS `f_mech + f_th`, whereas `recovery.f_int`
    // holds the physical thermal-subtracted internal force `∫ B^T D(B u - ε_th) dV = K u - f_th`.
    // Recover pure mechanical external force `f_mech = f_rhs - f_th` so support reactions
    // `R_s = f_int - f_mech + C_m^T lambda_m` and global equilibrium `Σ(f_mech + R_s) = 0`
    // are exact (`< 1e-12`) even for pure thermal expansion with zero mechanical loads!
    let mut f_mech_glob: Vec<f64> = if lc.temp_load_set_id.is_some() {
        let f_th = assembler.assemble_thermal_load_vector(
            case,
            &physical.dof_layout,
            lc.temp_load_set_id,
            lc.temp_init_set_id,
        )?;
        physical
            .f_ext
            .iter()
            .zip(f_th.iter())
            .map(|(&fe, &ft)| fe - ft)
            .collect()
    } else {
        physical.f_ext.clone()
    };
    if case.has_initial_stresses() {
        let f_init = assembler.assemble_initial_stress_load_vector(case, &physical.dof_layout)?;
        for (fm, &fi) in f_mech_glob.iter_mut().zip(f_init.iter()) {
            *fm -= fi;
        }
    }
    let (f_int_loc, f_ext_loc) = match &rot_pass {
        Some(rot) => (
            rot.global_to_local(&recovery.f_int)?,
            rot.global_to_local(&f_mech_glob)?,
        ),
        None => (recovery.f_int.clone(), f_mech_glob.clone()),
    };
    let lambda_mpc = if let Some((elim_pass, tok)) = elim_mpc_for_mult {
        let (_ls, lm) = elim_pass.recover_multipliers(&f_int_loc, &f_ext_loc, &tok)?;
        lm
    } else {
        recovered_lambda_mpc
    };
    let r_s_loc = compute_support_reactions(
        &f_int_loc,
        &f_ext_loc,
        physical.constraints_mpc.as_ref().map(|(c, _)| c),
        lambda_mpc.as_deref(),
    )?;
    let reactions_vec = match &rot_pass {
        Some(rot) => rot.local_to_global(&r_s_loc)?,
        None => r_s_loc.clone(),
    };
    let r_s_support_loc: Vec<f64> = r_s_loc
        .iter()
        .zip(support_dof_mask.iter())
        .map(|(&val, &is_sup)| if is_sup { val } else { 0.0 })
        .collect();
    let r_s_support_glob = match &rot_pass {
        Some(rot) => rot.local_to_global(&r_s_support_loc)?,
        None => r_s_support_loc.clone(),
    };

    // Account for elastic support reactions from grounded springs/bushings (G2/GB == 0)
    // and non-geometric scalar CELAS couples (which in NASTRAN can connect mismatched CD
    // frames or non-collinear grids without generating frame-invariant 3D couples).
    let r_discrete_all = assembler.compute_discrete_ground_reactions(
        case,
        &physical.dof_layout,
        &u_full_vec,
        true,
    )?;
    let r_s_with_ground_glob: Vec<f64> = r_s_support_glob
        .iter()
        .zip(r_discrete_all.iter())
        .map(|(&rs, &rg)| rs + rg)
        .collect();

    // Global static equilibrium self-check (§4.3 & §7.2).
    let equilibrium = compute_case_equilibrium(
        case,
        &physical.dof_layout,
        &physical.stiffness,
        &u_full_vec,
        &f_mech_glob,
        &r_s_with_ground_glob,
    )?;

    // Also compute constraint-inclusive equilibrium (f_ext + R_s + q_m + R_discrete_scalar,
    // where q_m = -C_m^T lambda_m) so non-rigid general MPCs satisfy exact total static
    // equilibrium while broken solves are rejected.
    let equilibrium_with_mpc = if let (Some((cm, _)), Some(lm)) =
        (physical.constraints_mpc.as_ref(), lambda_mpc.as_deref())
    {
        let mut cm_t_lm = vec![0.0_f64; f_int_loc.len()];
        cm.spmv_transpose(lm, &mut cm_t_lm)?;
        let total_reac_loc: Vec<f64> = r_s_support_loc
            .iter()
            .zip(cm_t_lm.iter())
            .map(|(&rs, &cm_l)| rs - cm_l)
            .collect();
        let mut total_reac_glob = match &rot_pass {
            Some(rot) => rot.local_to_global(&total_reac_loc)?,
            None => total_reac_loc,
        };
        for (dst, &rd) in total_reac_glob.iter_mut().zip(r_discrete_all.iter()) {
            *dst += rd;
        }
        compute_case_equilibrium(
            case,
            &physical.dof_layout,
            &physical.stiffness,
            &u_full_vec,
            &f_mech_glob,
            &total_reac_glob,
        )?
    } else {
        equilibrium
    };

    // Post-solve raw constraint residual in nodal local CD coordinates where C_s and C_m live,
    // plus mandatory finiteness, exact-constraint, and equilibrium verification gate.
    let u_loc_owned = match &rot_pass {
        Some(rot) => Some(rot.global_to_local(&u_full_vec)?),
        None => None,
    };
    let u_loc: &[f64] = u_loc_owned.as_deref().unwrap_or(&u_full_vec);
    let max_constraint_residual = verify_subcase_physics(
        lc.id,
        cfg,
        &u_full_vec,
        u_loc,
        &reactions_vec,
        physical.constraints_support.as_ref(),
        physical.constraints_mpc.as_ref(),
        &equilibrium_with_mpc,
    )?;

    // Build zero-copy self-describing FieldBuffers & extrema summaries.
    let (displacement_field, max_displacement, max_displacement_ext_node) =
        build_nodal_vector_field(
            "displacement",
            case,
            &physical.dof_layout,
            &u_full_vec,
            &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
        )?;
    let (reaction_field, _, _) = build_nodal_vector_field(
        "reaction",
        case,
        &physical.dof_layout,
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

    // Per-property-group smoothed nodal stresses (never crossing material/property boundaries!).
    let smoothed = smooth_element_field_per_property(&case.mesh, &stress_elem_field)?;
    let mut smoothed_stress_by_property = BTreeMap::new();
    for (pid, sm) in smoothed {
        smoothed_stress_by_property.insert(pid, sm.field);
    }

    if let Some(sink) = event_sink {
        let now_ms = sc_start.elapsed().as_millis() as u64;
        sink.emit(Event {
            seq: *event_seq,
            timestamp_ms: now_ms,
            source: "control.sol101".to_string(),
            kind: EventKind::Metric {
                name: "equilibrium.force_error".to_string(),
                value: equilibrium.force_error,
                unit: None,
                tags: BTreeMap::from([("subcase".to_string(), lc.id.to_string())]),
            },
        });
        *event_seq += 1;
        sink.emit(Event {
            seq: *event_seq,
            timestamp_ms: now_ms,
            source: "control.sol101".to_string(),
            kind: EventKind::Timing {
                name: format!("sol101.subcase_{}", lc.id),
                duration_ms: sc_start.elapsed().as_secs_f64() * 1000.0,
            },
        });
        *event_seq += 1;
    }

    Ok(SubcaseResult {
        subcase_id: lc.id,
        attempt_id: 0,
        effective_config: cfg.clone(),
        versions,
        units_tag: case.mesh.units_tag.clone(),
        coord_frame: "Global".to_string(),
        dof_layout: physical.dof_layout,
        external_ids: case.mesh.external_ids.clone(),
        u_full: Arc::from(u_full_vec),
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
        backward_error,
        max_displacement,
        max_displacement_ext_node,
        max_von_mises,
        max_von_mises_ext_elem,
        symbolic_reused,
        factorization_reused,
    })
}

fn compute_constraint_block_residual_inf(
    c: &CscMatrix,
    u_loc: &[f64],
    g: &[f64],
) -> KernelResult<(f64, f64)> {
    let m = c.nrows();
    let n = c.ncols();
    if g.len() != m || u_loc.len() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "Constraint residual dimension mismatch: C is {}x{}, u_loc len {}, g len {}",
                m,
                n,
                u_loc.len(),
                g.len()
            ),
        ));
    }
    let mut cu = vec![0.0_f64; m];
    for col in 0..n {
        let u_col = u_loc[col];
        if u_col == 0.0 {
            continue;
        }
        for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
            let row = c.row_indices()[idx];
            cu[row] += c.values()[idx] * u_col;
        }
    }
    let mut max_res = 0.0_f64;
    let mut max_g = 0.0_f64;
    for i in 0..m {
        let r = (cu[i] - g[i]).abs();
        if !r.is_finite() {
            return Ok((f64::INFINITY, f64::INFINITY));
        }
        max_res = max_res.max(r);
        max_g = max_g.max(g[i].abs());
    }
    Ok((max_res, max_g))
}

/// Computes raw nodal local-frame constraint residual `max(||C_s u_loc - g_s||_inf, ||C_m u_loc - g_m||_inf)`
/// and enforces post-solve physical verification gates before accepting a SOL 101 result:
/// 1. Displacements `u_full` and support reactions `reactions` must be 100% finite.
/// 2. For exact constraint enforcement (`Elimination`, `Lagrange`), fails with `NUMERICAL_FAILURE`
///    if `max_constraint_residual > 1e-6 * max(1.0, ||g||_inf, ||u||_inf)`.
///    (Penalty method is exempt from the exact `1e-6` constraint gate because `Cu - g = O(1/alpha)`.)
/// 3. Total constraint-inclusive static equilibrium (`equilibrium_with_mpc`) must be finite and
///    within numerical tolerance.
#[allow(clippy::too_many_arguments)]
pub fn verify_subcase_physics(
    subcase_id: u32,
    cfg: &SubcaseSolveConfig,
    u_full: &[f64],
    u_loc: &[f64],
    reactions: &[f64],
    constraints_support: Option<&(CscMatrix, Vec<f64>)>,
    constraints_mpc: Option<&(CscMatrix, Vec<f64>)>,
    equilibrium_with_mpc: &EquilibriumMetrics,
) -> KernelResult<f64> {
    if let Some((idx, &val)) = u_full.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "Subcase {} post-solve verification failed: non-finite displacement {} at DOF {}",
                subcase_id, val, idx
            ),
        )
        .with_context_u64("subcase_id", subcase_id as u64)
        .with_context_usize("dof_index", idx));
    }
    if let Some((idx, &val)) = reactions.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "Subcase {} post-solve verification failed: non-finite reaction {} at DOF {}",
                subcase_id, val, idx
            ),
        )
        .with_context_u64("subcase_id", subcase_id as u64)
        .with_context_usize("dof_index", idx));
    }

    let mut max_constraint_residual = 0.0_f64;
    let mut g_inf = 0.0_f64;
    if let Some((cs, gs)) = constraints_support {
        let (res, gn) = compute_constraint_block_residual_inf(cs, u_loc, gs)?;
        max_constraint_residual = max_constraint_residual.max(res);
        g_inf = g_inf.max(gn);
    }
    if let Some((cm, gm)) = constraints_mpc {
        let (res, gn) = compute_constraint_block_residual_inf(cm, u_loc, gm)?;
        max_constraint_residual = max_constraint_residual.max(res);
        g_inf = g_inf.max(gn);
    }

    if !max_constraint_residual.is_finite() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "Subcase {} post-solve verification failed: non-finite constraint residual",
                subcase_id
            ),
        )
        .with_context_u64("subcase_id", subcase_id as u64));
    }

    let u_inf = u_loc.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let exact_constraints = matches!(
        cfg.constraint_method,
        ConstraintMethod::Elimination | ConstraintMethod::Lagrange
    );
    if exact_constraints {
        let constraint_scale = 1.0_f64.max(g_inf).max(u_inf);
        let constraint_tol = 1e-6 * constraint_scale;
        if max_constraint_residual > constraint_tol {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "Subcase {} post-solve constraint verification failed: raw ||Cu - g||_inf = {:.3e} \
                     exceeds tolerance {:.3e} (scale = {:.3e}, ||g||_inf = {:.3e}, ||u||_inf = {:.3e})",
                    subcase_id,
                    max_constraint_residual,
                    constraint_tol,
                    constraint_scale,
                    g_inf,
                    u_inf
                ),
            )
            .with_context_u64("subcase_id", subcase_id as u64)
            .with_context_f64("max_constraint_residual", max_constraint_residual)
            .with_context_f64("constraint_tol", constraint_tol)
            .with_context_f64("g_inf", g_inf)
            .with_context_f64("u_inf", u_inf));
        }
    }

    // Penalty is approximate. Give it a separate acceptance band (one
    // per mille of the displacement scale) instead of the exact SPC gate.
    if let ConstraintMethod::Penalty { alpha, .. } = cfg.constraint_method {
        let limit = 1e-3 * u_inf.max(g_inf).max(1.0);
        if max_constraint_residual > limit {
            return Err(DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::NUMERICAL_FAILURE,
                format!("Penalty constraint residual {max_constraint_residual:e} exceeds {limit:e} for alpha={alpha:e}"))
                .with_context_f64("max_constraint_residual", max_constraint_residual)
                .with_context_f64("constraint_tol", limit)
                .with_context_f64("alpha", alpha));
        }
    }

    let eq_tol = match cfg.solver {
        LinearSolverChoice::RegisteredIterative { tol, .. }
        | LinearSolverChoice::Pcg { tol, .. }
        | LinearSolverChoice::Gmres { tol, .. }
        | LinearSolverChoice::Minres { tol, .. } => (1e3 * tol).max(1e-3),
        LinearSolverChoice::FaerLlt | LinearSolverChoice::FaerLu | LinearSolverChoice::RegisteredDirect { .. } => 1e-3,
    };
    if !equilibrium_with_mpc.force_error.is_finite()
        || !equilibrium_with_mpc.moment_error.is_finite()
        || equilibrium_with_mpc.force_error > eq_tol
        || equilibrium_with_mpc.moment_error > eq_tol
    {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "Subcase {} post-solve equilibrium verification failed: total force_error = {:.3e}, \
                 moment_error = {:.3e} (tolerance {:.3e})",
                subcase_id,
                equilibrium_with_mpc.force_error,
                equilibrium_with_mpc.moment_error,
                eq_tol
            ),
        )
        .with_context_u64("subcase_id", subcase_id as u64)
        .with_context_f64("force_error", equilibrium_with_mpc.force_error)
        .with_context_f64("moment_error", equilibrium_with_mpc.moment_error)
        .with_context_f64("eq_tol", eq_tol));
    }

    Ok(max_constraint_residual)
}

pub(crate) fn solve_reduced_system(
    reduced: &fem_ir::ReducedSystem,
    case_versions: VersionChain,
    cfg: &SubcaseSolveConfig,
    sym_key: &SymbolicCacheKey,
    cache: &SolverCache,
    thread_budget: usize,
    u_out: &mut [f64],
) -> KernelResult<(f64, bool, Option<Arc<dyn NumericFactor>>)> {
    let deterministic = cfg.deterministic || thread_budget <= 1;
    if reduced.active_dof_count == 0 {
        return Ok((0.0, false, None));
    }
    let mut options = SolverOptions::new(deterministic, thread_budget);
    let id = cfg.solver.plugin_id();
    cache.numeric_misses.fetch_add(1, Ordering::AcqRel);
    let factor = match cfg.solver {
        LinearSolverChoice::FaerLlt | LinearSolverChoice::FaerLu | LinearSolverChoice::RegisteredDirect { .. } => {
            let cached = cache.backends.read().ok().and_then(|map| map.get(sym_key).cloned());
            let solver = match cached {
                Some(instance) => instance,
                None => {
                    let instance: Arc<dyn LinearSolver> = solvers().direct(id, options)?.into();
                    if let Ok(mut map) = cache.backends.write() {
                        map.insert(sym_key.clone(), instance.clone());
                    }
                    instance
                }
            };
            let before = solver.symbolic_analyze_count();
            let symbolic = {
                let mut _ps = kernel::profiler::ProfileScope::enter("solver", "direct.analyze");
                _ps.set_counter("dofs", reduced.active_dof_count as f64);
                _ps.set_counter("nnz", reduced.matrix.nnz() as f64);
                solver.analyze(&reduced.matrix.pattern(), case_versions.pattern)?
            };
            let reused = before.is_some() && before == solver.symbolic_analyze_count();
            let counter = if reused { &cache.symbolic_hits } else { &cache.symbolic_misses };
            counter.fetch_add(1, Ordering::AcqRel);
            let factor = {
                let mut _ps = kernel::profiler::ProfileScope::enter("solver", "direct.factorize");
                _ps.set_counter("dofs", reduced.active_dof_count as f64);
                _ps.set_counter("nnz", reduced.matrix.nnz() as f64);
                _ps.set_counter("symbolic_reused", if reused { 1.0 } else { 0.0 });
                solver.factorize(symbolic.as_ref(), &reduced.matrix, case_versions.numeric)?
            };
            {
                let mut _ps = kernel::profiler::ProfileScope::enter("solver", "direct.solve");
                _ps.set_counter("dofs", reduced.active_dof_count as f64);
                factor.solve(&reduced.rhs, u_out)?;
            }
            Some((reused, Arc::from(factor)))
        }
        LinearSolverChoice::RegisteredIterative { tol, precond, max_iters, .. }
        | LinearSolverChoice::Pcg { tol, max_iters, precond }
        | LinearSolverChoice::Gmres { tol, max_iters, precond, .. }
        | LinearSolverChoice::Minres { tol, max_iters, precond } => {
            if let LinearSolverChoice::Gmres { restart, .. } | LinearSolverChoice::RegisteredIterative { restart, .. } = cfg.solver {
                options.restart = restart;
            }
            let solver = solvers().iterative(id, options)?;
            let pc = {
                let mut _ps = kernel::profiler::ProfileScope::enter("solver", "precond.setup");
                _ps.set_counter("dofs", reduced.active_dof_count as f64);
                _ps.set_counter("nnz", reduced.matrix.nnz() as f64);
                build_preconditioner(precond, &reduced.matrix)?
            };
            let mut _ps = kernel::profiler::ProfileScope::enter("solver", "iterative.solve");
            _ps.set_counter("dofs", reduced.active_dof_count as f64);
            let stats = solver.solve_assembled(&reduced.matrix, pc.map(Arc::from), &reduced.rhs, u_out, tol, max_iters)?;
            _ps.set_counter("iterations", stats.iterations as f64);
            stats.require_convergence(tol)?;
            None
        }
    };
    let error = {
        let _ps = kernel::profiler::ProfileScope::enter("verify", "linear_backward_error");
        fem_ir::linear_backward_error(&reduced.matrix, u_out, &reduced.rhs)?
    };
    kits::algebra::verify_linear_backward_error(error)?;
    Ok(match factor {
        Some((reused, factor)) => (error, reused, Some(factor)),
        None => (error, false, None),
    })
}

pub(crate) fn build_preconditioner(
    choice: PrecondChoice,
    matrix: &CscMatrix,
) -> KernelResult<Option<Box<dyn Preconditioner>>> {
    match choice {
        PrecondChoice::Identity => Ok(Some(Box::new(IdentityPreconditioner))),
        PrecondChoice::Jacobi => Ok(Some(Box::new(JacobiPrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Ic0 => Ok(Some(Box::new(Ic0PrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Ilu0 => Ok(Some(Box::new(Ilu0PrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Amg => Ok(Some(Box::new(plugin_solvers::AmgPrecondPlugin::try_from_csc(
            matrix,
            plugin_solvers::AmgConfig::default(),
        )?))),
    }
}

pub(crate) fn compute_case_equilibrium(
    case: &CaseIR,
    layout: &DofLayout,
    stiffness: &CscMatrix,
    u_full: &[f64],
    f_ext: &[f64],
    support_reactions_global: &[f64],
) -> KernelResult<EquilibriumMetrics> {
    let mut actions = Vec::with_capacity(case.mesh.num_nodes() * 2);
    let mut max_f = 0.0_f64;
    let mut max_m = 0.0_f64;
    let mut max_f_ext = 0.0_f64;
    let mut max_m_ext = 0.0_f64;

    let mut is_scalar_point = vec![false; case.mesh.num_nodes()];
    for &sp in &case.scalar_points {
        if sp.0 < is_scalar_point.len() {
            is_scalar_point[sp.0] = true;
        }
    }

    for nid in 0..case.mesh.num_nodes() {
        if is_scalar_point[nid] {
            continue;
        }
        let pos = case.mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut me = [0.0; 3];
        let mut re = [0.0; 3];
        let mut mr = [0.0; 3];
        let mut has_fe = false;
        let mut has_re = false;

        for (k, dof_kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    fe[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    re[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        for (k, dof_kind) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    me[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    mr[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        if has_fe {
            let fe_mag = (fe[0] * fe[0] + fe[1] * fe[1] + fe[2] * fe[2]).sqrt();
            let me_mag = (me[0] * me[0] + me[1] * me[1] + me[2] * me[2]).sqrt();
            max_f = max_f.max(fe_mag);
            max_m = max_m.max(me_mag);
            max_f_ext = max_f_ext.max(fe_mag);
            max_m_ext = max_m_ext.max(me_mag);
            actions.push((pos, fe, me));
        }
        if has_re {
            let re_mag = (re[0] * re[0] + re[1] * re[1] + re[2] * re[2]).sqrt();
            let mr_mag = (mr[0] * mr[0] + mr[1] * mr[1] + mr[2] * mr[2]).sqrt();
            max_f = max_f.max(re_mag);
            max_m = max_m.max(mr_mag);
            actions.push((pos, re, mr));
        }
    }

    let char_len = crate::registry::BoundingBox::from_mesh(&case.mesh)
        .map(|bb| {
            let dx = bb.max[0] - bb.min[0];
            let dy = bb.max[1] - bb.min[1];
            let dz = bb.max[2] - bb.min[2];
            (dx * dx + dy * dy + dz * dz).sqrt().max(1.0)
        })
        .unwrap_or(1.0);

    // For zero-external-load rigid-body motion (where both f_ext == 0 and exact reactions == 0,
    // so numerical reactions are purely floating-point cancellation noise of order
    // eps * ||K||_inf * ||u||_inf), use the physical stiffness-displacement force scale
    // ||K||_inf * ||u||_inf so §7.2 relative equilibrium is not artificially inflated by a 1.0 floor.
    let u_inf = u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let k_u_scale = stiffness.norm_inf() * u_inf;
    let char_force = if max_f_ext == 0.0
        && max_m_ext == 0.0
        && k_u_scale > 0.0
        && max_f <= 1e-8 * k_u_scale
    {
        k_u_scale.max(1.0)
    } else {
        max_f.max(max_m / char_len).max(1.0)
    };

    compute_equilibrium_metrics([0.0, 0.0, 0.0], &actions, char_force, char_len)
}

pub(crate) fn build_nodal_vector_field(
    name: &str,
    case: &CaseIR,
    layout: &DofLayout,
    vec: &[f64],
    dofs: &[DofKind; 3],
) -> KernelResult<(FieldBuffer, f64, Option<i64>)> {
    let n_nodes = case.mesh.num_nodes();
    let mut flat = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = -1.0_f64;
    let mut max_ext_node = None;

    for nid in 0..n_nodes {
        let mut comp = [0.0_f64; 3];
        for (k, &dk) in dofs.iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), dk) {
                comp[k] = vec[idx];
            }
        }
        flat[nid * 3] = comp[0];
        flat[nid * 3 + 1] = comp[1];
        flat[nid * 3 + 2] = comp[2];
        let mag = (comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2]).sqrt();
        if mag > max_mag {
            max_mag = mag;
            max_ext_node = case.mesh.external_ids.external_node_id(NodeId(nid));
        }
    }

    let field = FieldBuffer::new_f64(
        name,
        vec![n_nodes, 3],
        LocationKind::Node.to_tag(),
        case.mesh.units_tag.clone(),
        flat,
    )?;
    Ok((field, max_mag.max(0.0), max_ext_node))
}

pub(crate) fn build_stress_and_strain_fields(
    case: &CaseIR,
    recovery: &plugin_fem::InternalForceRecovery,
) -> KernelResult<(FieldBuffer, FieldBuffer, FieldBuffer, FieldBuffer, f64, Option<i64>, Arc<[std::ops::Range<usize>]>)> {
    let total_gp: usize = recovery.blocks.iter().map(|b| b.stresses.len()).sum();
    let total_elems: usize = case.mesh.num_elements();

    let mut gp_stress_flat = Vec::with_capacity(total_gp * 6);
    let mut gp_strain_flat = Vec::with_capacity(total_gp * 6);
    let mut gp_ranges = vec![0..0; total_elems];
    let mut elem_stress_flat = Vec::with_capacity(total_elems * 6);
    let mut elem_vm_flat = Vec::with_capacity(total_elems);

    let mut max_vm = -1.0_f64;
    let mut max_vm_ext_elem = None;

    for blk in &recovery.blocks {
        let start = gp_stress_flat.len() / 6;
        let count = blk.gauss_points_per_elem;
        if blk.elem_ids.len().checked_mul(count) != Some(blk.stresses.len())
            || blk.strains.len() != blk.stresses.len()
        {
            return Err(domain_error(DOMAIN_VARIATIONAL, DomainErrorCode::InvalidTopology,
                "Inconsistent element and Gauss field lengths"));
        }
        for (local, elem) in blk.elem_ids.iter().enumerate() {
            let range = gp_ranges.get_mut(elem.0).ok_or_else(|| domain_error(
                DOMAIN_VARIATIONAL, DomainErrorCode::InvalidTopology, "Invalid recovered element ID"))?;
            if range.start != range.end {
                return Err(domain_error(DOMAIN_VARIATIONAL, DomainErrorCode::InvalidTopology,
                    "Duplicate recovered element ID"));
            }
            let offset = start + local * count;
            *range = offset..offset + count;
        }
        for s in &blk.stresses {
            gp_stress_flat.extend_from_slice(&s.0);
        }
        for e in &blk.strains {
            gp_strain_flat.extend_from_slice(&e.0);
        }
        let gpe = blk.gauss_points_per_elem.max(1);
        for local_e in 0..blk.elem_ids.len() {
            let (_eps_slice, sig_slice) = blk.element_slice(local_e);
            let mut avg = [0.0_f64; 6];
            for s in sig_slice {
                for k in 0..6 {
                    avg[k] += s.0[k] / (gpe as f64);
                }
            }
            elem_stress_flat.extend_from_slice(&avg);
            let vm = Stress(avg).q();
            elem_vm_flat.push(vm);
            if vm > max_vm {
                max_vm = vm;
                max_vm_ext_elem = blk.external_elem_ids[local_e];
            }
        }
    }

    let stress_gp = FieldBuffer::new_f64(
        "stress",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_stress_flat,
    )?;
    let strain_gp = FieldBuffer::new_f64(
        "strain",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_strain_flat,
    )?;
    let stress_elem = FieldBuffer::new_f64(
        "stress_elem",
        vec![total_elems, 6],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_stress_flat,
    )?;
    let vm_elem = FieldBuffer::new_f64(
        "von_mises",
        vec![total_elems],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_vm_flat,
    )?;

    Ok((
        stress_gp,
        strain_gp,
        stress_elem,
        vm_elem,
        max_vm.max(0.0),
        max_vm_ext_elem,
        gp_ranges.into(),
    ))
}

fn material_used_by_continuum(case: &CaseIR, mat_id: MaterialId) -> bool {
    for prop in case.properties.values() {
        if prop.section.is_1d() {
            continue;
        }
        if prop.material_id == mat_id {
            return true;
        }
        match &prop.section {
            SectionSpec::Shell {
                membrane_material_id,
                bending_material_id,
                shear_material_id,
                coupling_material_id,
                ..
            } => {
                if *membrane_material_id == Some(mat_id)
                    || *bending_material_id == Some(mat_id)
                    || *shear_material_id == Some(mat_id)
                    || *coupling_material_id == Some(mat_id)
                {
                    return true;
                }
            }
            SectionSpec::CompositeShell { plies, .. } => {
                if plies.iter().any(|p| p.material_id == mat_id) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Groups surviving free DOFs (indexed in the reduced system) into per-node translational
/// `[Tx, Ty, Tz]` and rotational `[Rx, Ry, Rz]` blocks for NASTRAN GPST singularity checks.
pub(crate) fn build_reduced_nodal_blocks(
    layout: &DofLayout,
    reduced_to_full: &[usize],
) -> Vec<Vec<usize>> {
    use fem_ir::DofOwner;
    let mut node_trans: BTreeMap<NodeId, Vec<(u8, usize)>> = BTreeMap::new();
    let mut node_rot: BTreeMap<NodeId, Vec<(u8, usize)>> = BTreeMap::new();
    for (red_idx, &full_idx) in reduced_to_full.iter().enumerate() {
        let Some(key) = layout.key(full_idx) else {
            continue;
        };
        let DofOwner::Node(nid) = key.owner else {
            continue;
        };
        match key.kind {
            DofKind::Tx => node_trans.entry(nid).or_default().push((0, red_idx)),
            DofKind::Ty => node_trans.entry(nid).or_default().push((1, red_idx)),
            DofKind::Tz => node_trans.entry(nid).or_default().push((2, red_idx)),
            DofKind::Rx => node_rot.entry(nid).or_default().push((0, red_idx)),
            DofKind::Ry => node_rot.entry(nid).or_default().push((1, red_idx)),
            DofKind::Rz => node_rot.entry(nid).or_default().push((2, red_idx)),
            _ => {}
        }
    }
    let mut blocks = Vec::with_capacity(node_trans.len() + node_rot.len());
    for mut entries in node_trans.into_values() {
        if entries.len() >= 2 {
            entries.sort_by_key(|&(c, _)| c);
            blocks.push(entries.into_iter().map(|(_, idx)| idx).collect());
        }
    }
    for mut entries in node_rot.into_values() {
        if entries.len() >= 2 {
            entries.sort_by_key(|&(c, _)| c);
            blocks.push(entries.into_iter().map(|(_, idx)| idx).collect());
        }
    }
    blocks
}

// ============================================================================
// SOL 103 (Real Normal Modes) & SOL 105 (Linear Buckling) Drivers
// ============================================================================

/// Configuration overrides for `run_sol103` (Normal Modes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol103Config {
    /// Optional override for number of modes `ND` (otherwise uses `EIGRL`/`EIGR` or default `10`).
    pub num_modes: Option<usize>,
    /// Optional lower frequency bound in Hz (overrides `EIGRL`/`EIGR` `V1`).
    pub v1_hz: Option<f64>,
    /// Optional upper frequency bound in Hz (overrides `EIGRL`/`EIGR` `V2`).
    pub v2_hz: Option<f64>,
    /// Optional explicit spectral shift `σ` (default `None` = scale-aware automatic shift).
    pub shift: Option<f64>,
    /// Optional coupled/consistent mass override (`None` inherits `CaseIR.coupled_mass`).
    pub coupled_mass: Option<bool>,
    /// Per-mode residual convergence tolerance (default `1e-9`).
    pub tol: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol103Config {
    fn default() -> Self {
        Self {
            num_modes: None,
            v1_hz: None,
            v2_hz: None,
            shift: None,
            coupled_mass: None,
            tol: 1e-6,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Configuration overrides for `run_sol105` (Linear Buckling).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol105Config {
    /// Optional override for number of buckling modes `ND` (otherwise uses `EIGB`/`EIGRL` or default `5`).
    pub num_modes: Option<usize>,
    /// Optional lower buckling load factor bound (overrides `EIGB`/`EIGRL` `V1`).
    pub v1: Option<f64>,
    /// Optional upper buckling load factor bound (overrides `EIGB`/`EIGRL` `V2`).
    pub v2: Option<f64>,
    /// Optional explicit spectral shift `σ` (default `None` = automatic).
    pub shift: Option<f64>,
    /// Per-mode residual convergence tolerance (default `1e-9`).
    pub tol: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol105Config {
    fn default() -> Self {
        Self {
            num_modes: None,
            v1: None,
            v2: None,
            shift: None,
            tol: 1e-6,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Single full-space recovered eigenmode (for both `SOL 103` and `SOL 105`).
#[derive(Debug, Clone)]
pub struct RecoveredEigenMode {
    pub mode_number: usize,
    /// Generalized eigenvalue `λ` (`ω²` for `SOL 103`, critical buckling load factor for `SOL 105`).
    pub eigenvalue: f64,
    /// Natural frequency `f = sqrt(max(λ, 0)) / (2π)` in Hz (`0.0` for `SOL 105`).
    pub frequency_hz: f64,
    /// Generalized mass `φ^T M φ` (`SOL 103`) or stiffness norm `φ^T K φ` (`SOL 105`).
    pub generalized_mass: f64,
    /// Per-mode normalized residual `||K_red φ_red - λ B_red φ_red||`.
    pub residual: f64,
    /// Wilkinson/Tisseur generalized backward error.
    pub backward_error: f64,
    /// Full physical-space mode shape matching `dof_layout`.
    pub phi_full: Arc<[f64]>,
    /// Nodal translational mode shape buffer (`LocationKind::Node`, shape `[num_nodes, 3]`).
    pub mode_shape_field: FieldBuffer,
}

/// Full results for a single solved `SOL 103` Normal Modes subcase.
#[derive(Debug, Clone)]
pub struct Sol103SubcaseResult {
    pub subcase_id: u32,
    pub dof_layout: DofLayout,
    pub external_ids: ExternalIdMap,
    pub coupled_mass: bool,
    pub modes: Vec<RecoveredEigenMode>,
    pub eigen_stats: EigenStats,
    pub max_eigen_residual: f64,
}

impl Sol103SubcaseResult {
    pub fn frequencies_hz(&self) -> Vec<f64> {
        self.modes.iter().map(|m| m.frequency_hz).collect()
    }

    pub fn eigenvalues(&self) -> Vec<f64> {
        self.modes.iter().map(|m| m.eigenvalue).collect()
    }
}

/// Aggregated results for a `SOL 103` Normal Modes run across one or more subcases.
#[derive(Debug, Clone)]
pub struct Sol103RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, Sol103SubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol103RunResult {
    pub fn first_subcase(&self) -> Option<&Sol103SubcaseResult> {
        self.subcases.values().next()
    }
}

/// Full results for a single solved `SOL 105` Linear Buckling subcase.
#[derive(Debug, Clone)]
pub struct Sol105SubcaseResult {
    pub subcase_id: u32,
    pub preload_subcase_id: u32,
    pub dof_layout: DofLayout,
    pub external_ids: ExternalIdMap,
    pub preload_result: SubcaseResult,
    pub modes: Vec<RecoveredEigenMode>,
    pub eigen_stats: EigenStats,
    pub max_eigen_residual: f64,
}

impl Sol105SubcaseResult {
    pub fn buckling_factors(&self) -> Vec<f64> {
        self.modes.iter().map(|m| m.eigenvalue).collect()
    }
}

/// Aggregated results for a `SOL 105` Linear Buckling run across one or more buckling subcases.
#[derive(Debug, Clone)]
pub struct Sol105RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, Sol105SubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol105RunResult {
    pub fn first_subcase(&self) -> Option<&Sol105SubcaseResult> {
        self.subcases.values().next()
    }
}

/// Configuration overrides for `SOL 108` (Direct Frequency Response).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol108Config {
    /// Optional coupled/consistent mass override (`None` inherits `CaseIR.coupled_mass`).
    pub coupled_mass: Option<bool>,
    /// Optional uniform structural damping `g` override (`None` inherits `CaseIR.param_g`).
    pub structural_damping_g: Option<f64>,
    /// Rayleigh mass-proportional viscous damping `α` (`C = α M + β K`, default `0.0`).
    pub rayleigh_alpha: f64,
    /// Rayleigh stiffness-proportional viscous damping `β` (`C = α M + β K`, default `0.0`).
    pub rayleigh_beta: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol108Config {
    fn default() -> Self {
        Self {
            coupled_mass: None,
            structural_damping_g: None,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Configuration overrides for `SOL 111` (Modal Frequency Response).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol111Config {
    /// Optional override for number of modes `ND` (otherwise uses `EIGRL`/`EIGR` or default `10`).
    pub num_modes: Option<usize>,
    /// Optional lower frequency bound in Hz for modal extraction.
    pub v1_hz: Option<f64>,
    /// Optional upper frequency bound in Hz for modal extraction.
    pub v2_hz: Option<f64>,
    /// Optional explicit spectral shift `σ` for modal extraction.
    pub shift: Option<f64>,
    /// Optional coupled/consistent mass override (`None` inherits `CaseIR.coupled_mass`).
    pub coupled_mass: Option<bool>,
    /// Per-mode eigenvalue residual convergence tolerance (default `1e-6`).
    pub eigen_tol: f64,
    /// Optional uniform structural damping `g` override (`None` inherits `CaseIR.param_g`).
    pub structural_damping_g: Option<f64>,
    /// Rayleigh mass-proportional viscous damping `α` (default `0.0`).
    pub rayleigh_alpha: f64,
    /// Rayleigh stiffness-proportional viscous damping `β` (default `0.0`).
    pub rayleigh_beta: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol111Config {
    fn default() -> Self {
        Self {
            num_modes: None,
            v1_hz: None,
            v2_hz: None,
            shift: None,
            coupled_mass: None,
            eigen_tol: 1e-6,
            structural_damping_g: None,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Complex harmonic displacement response at a single excitation frequency `f` (Hz).
#[derive(Debug, Clone)]
pub struct FreqResponsePoint {
    pub frequency_hz: f64,
    pub omega_rad_s: f64,
    /// Full physical-space real displacement vector matching `dof_layout`.
    pub u_re_full: Arc<[f64]>,
    /// Full physical-space imaginary displacement vector matching `dof_layout`.
    pub u_im_full: Arc<[f64]>,
    /// Nodal translational real displacement field (`[num_nodes, 3]`).
    pub displacement_re_field: FieldBuffer,
    /// Nodal translational imaginary displacement field (`[num_nodes, 3]`).
    pub displacement_im_field: FieldBuffer,
    /// Nodal translational displacement magnitude field (`[num_nodes, 3]`, `|u_c| = hypot(re, im)`).
    pub displacement_mag_field: FieldBuffer,
    /// Maximum nodal complex displacement magnitude `max_i sqrt(|ux|^2 + |uy|^2 + |uz|^2)`.
    pub max_displacement_mag: f64,
    pub max_displacement_ext_node: Option<i64>,
    /// Complex linear solver backward error (`SOL 108`) or `0.0` (`SOL 111`).
    pub backward_error: f64,
}

impl FreqResponsePoint {
    /// Returns `(re, im)` for `(node, dof)` in full physical space.
    pub fn dof_complex(
        &self,
        layout: &DofLayout,
        node: fem_ir::NodeId,
        dof: DofKind,
    ) -> Option<(f64, f64)> {
        let idx = layout.node_dof(node, dof)?;
        Some((self.u_re_full[idx], self.u_im_full[idx]))
    }

    /// Returns `(amplitude, phase_deg)` for `(node, dof)` in full physical space.
    pub fn dof_amp_phase_deg(
        &self,
        layout: &DofLayout,
        node: fem_ir::NodeId,
        dof: DofKind,
    ) -> Option<(f64, f64)> {
        let (re, im) = self.dof_complex(layout, node, dof)?;
        Some((re.hypot(im), im.atan2(re).to_degrees()))
    }
}

/// Full frequency-sweep results for a single `SOL 108` or `SOL 111` subcase.
#[derive(Debug, Clone)]
pub struct FreqResponseSubcaseResult {
    pub subcase_id: u32,
    /// `"direct"` for `SOL 108`, `"modal"` for `SOL 111`.
    pub method: String,
    pub dof_layout: DofLayout,
    pub external_ids: ExternalIdMap,
    pub coupled_mass: bool,
    pub num_modes_used: Option<usize>,
    pub modal_frequencies_hz: Vec<f64>,
    pub responses: Vec<FreqResponsePoint>,
    pub max_backward_error: f64,
    pub peak_displacement_mag: f64,
    pub peak_frequency_hz: f64,
}

impl FreqResponseSubcaseResult {
    pub fn frequencies_hz(&self) -> Vec<f64> {
        self.responses.iter().map(|r| r.frequency_hz).collect()
    }
}

/// Aggregated results for a `SOL 108` Direct Frequency Response run.
#[derive(Debug, Clone)]
pub struct Sol108RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, FreqResponseSubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol108RunResult {
    pub fn first_subcase(&self) -> Option<&FreqResponseSubcaseResult> {
        self.subcases.values().next()
    }
}

/// Aggregated results for a `SOL 111` Modal Frequency Response run.
#[derive(Debug, Clone)]
pub struct Sol111RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, FreqResponseSubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol111RunResult {
    pub fn first_subcase(&self) -> Option<&FreqResponseSubcaseResult> {
        self.subcases.values().next()
    }
}

/// Configuration overrides for `SOL 109` (Direct Transient Response via Newmark-β).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol109Config {
    /// Optional coupled/consistent mass override (`None` inherits `CaseIR.coupled_mass`).
    pub coupled_mass: Option<bool>,
    /// Optional uniform structural damping `g` override (`None` inherits `CaseIR.param_g`,
    /// mapped to stiffness-proportional damping `(g / w4) K` or `(g / w3) K`).
    pub structural_damping_g: Option<f64>,
    /// Rayleigh mass-proportional viscous damping `α` (`C = α M + β K`, default `0.0`).
    pub rayleigh_alpha: f64,
    /// Rayleigh stiffness-proportional viscous damping `β` (`C = α M + β K`, default `0.0`).
    pub rayleigh_beta: f64,
    /// Newmark-β integration parameter `β` (default `0.25` average acceleration).
    pub newmark_beta: f64,
    /// Newmark-β integration parameter `γ` (default `0.5` average acceleration).
    pub newmark_gamma: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol109Config {
    fn default() -> Self {
        Self {
            coupled_mass: None,
            structural_damping_g: None,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            newmark_beta: 0.25,
            newmark_gamma: 0.5,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Configuration overrides for `SOL 112` (Modal Transient Response via SOL 103 modes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol112Config {
    /// Optional override for number of modes `ND` (otherwise uses `EIGRL`/`EIGR` or default `10`).
    pub num_modes: Option<usize>,
    /// Optional lower frequency bound in Hz for modal extraction.
    pub v1_hz: Option<f64>,
    /// Optional upper frequency bound in Hz for modal extraction.
    pub v2_hz: Option<f64>,
    /// Optional explicit spectral shift `σ` for modal extraction.
    pub shift: Option<f64>,
    /// Optional coupled/consistent mass override (`None` inherits `CaseIR.coupled_mass`).
    pub coupled_mass: Option<bool>,
    /// Per-mode eigenvalue residual convergence tolerance (default `1e-6`).
    pub eigen_tol: f64,
    /// Optional uniform structural damping `g` override (`None` inherits `CaseIR.param_g`,
    /// mapped to modal critical damping ratio `ζ_j = g / 2`).
    pub structural_damping_g: Option<f64>,
    /// Rayleigh mass-proportional viscous damping `α` (default `0.0`).
    pub rayleigh_alpha: f64,
    /// Rayleigh stiffness-proportional viscous damping `β` (default `0.0`).
    pub rayleigh_beta: f64,
    /// Newmark-β integration parameter `β` (default `0.25` average acceleration).
    pub newmark_beta: f64,
    /// Newmark-β integration parameter `γ` (default `0.5` average acceleration).
    pub newmark_gamma: f64,
    pub enable_local_rotation: bool,
    pub enable_auto_spc: Option<bool>,
    pub auto_spc_tol: f64,
    pub deterministic: bool,
}

impl Default for Sol112Config {
    fn default() -> Self {
        Self {
            num_modes: None,
            v1_hz: None,
            v2_hz: None,
            shift: None,
            coupled_mass: None,
            eigen_tol: 1e-6,
            structural_damping_g: None,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            newmark_beta: 0.25,
            newmark_gamma: 0.5,
            enable_local_rotation: true,
            enable_auto_spc: None,
            auto_spc_tol: 1e-15,
            deterministic: true,
        }
    }
}

/// Full-space physical response snapshot at a single recorded transient time step.
#[derive(Debug, Clone)]
pub struct TransientStepPoint {
    pub step: usize,
    pub time: f64,
    /// Full physical-space displacement vector matching `dof_layout`.
    pub u_full: Arc<[f64]>,
    /// Full physical-space velocity vector matching `dof_layout`.
    pub v_full: Arc<[f64]>,
    /// Full physical-space acceleration vector matching `dof_layout`.
    pub a_full: Arc<[f64]>,
    /// Nodal translational displacement field (`[num_nodes, 3]`).
    pub displacement_field: FieldBuffer,
    /// Maximum Euclidean nodal displacement magnitude at this step.
    pub max_displacement: f64,
    pub max_displacement_ext_node: Option<i64>,
    pub kinetic_energy: f64,
    pub potential_energy: f64,
}

impl TransientStepPoint {
    /// Returns displacement component for `(node, dof)` in full physical space.
    pub fn dof_displacement(
        &self,
        layout: &DofLayout,
        node: fem_ir::NodeId,
        dof: DofKind,
    ) -> Option<f64> {
        let idx = layout.node_dof(node, dof)?;
        Some(self.u_full[idx])
    }
}

/// Complete transient time-history results for a single `SOL 109` or `SOL 112` subcase.
#[derive(Debug, Clone)]
pub struct TransientSubcaseResult {
    pub subcase_id: u32,
    /// `"direct"` for `SOL 109`, `"modal"` for `SOL 112`.
    pub method: String,
    pub dof_layout: DofLayout,
    pub external_ids: ExternalIdMap,
    pub coupled_mass: bool,
    pub num_modes_used: Option<usize>,
    pub modal_frequencies_hz: Vec<f64>,
    pub steps: Vec<TransientStepPoint>,
    pub peak_displacement: f64,
    pub peak_time: f64,
    pub peak_displacement_ext_node: Option<i64>,
    pub total_steps_executed: usize,
    pub factorizations: usize,
}

impl TransientSubcaseResult {
    pub fn times(&self) -> Vec<f64> {
        self.steps.iter().map(|s| s.time).collect()
    }

    pub fn dof_history(
        &self,
        node: fem_ir::NodeId,
        dof: DofKind,
    ) -> Option<Vec<f64>> {
        let idx = self.dof_layout.node_dof(node, dof)?;
        Some(self.steps.iter().map(|s| s.u_full[idx]).collect())
    }
}

/// Aggregated results for a `SOL 109` Direct Transient Response run.
#[derive(Debug, Clone)]
pub struct Sol109RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, TransientSubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol109RunResult {
    pub fn first_subcase(&self) -> Option<&TransientSubcaseResult> {
        self.subcases.values().next()
    }
}

/// Aggregated results for a `SOL 112` Modal Transient Response run.
#[derive(Debug, Clone)]
pub struct Sol112RunResult {
    pub versions: VersionChain,
    pub subcases: BTreeMap<u32, TransientSubcaseResult>,
    pub elapsed_ms: f64,
}

impl Sol112RunResult {
    pub fn first_subcase(&self) -> Option<&TransientSubcaseResult> {
        self.subcases.values().next()
    }
}

/// Builds `(re_field, im_field, mag_field, max_mag, max_ext_node)` from full physical-space
/// complex displacement vectors `(u_re, u_im)`.
pub(crate) fn build_complex_nodal_fields(
    case: &CaseIR,
    layout: &DofLayout,
    u_re: &[f64],
    u_im: &[f64],
) -> KernelResult<(FieldBuffer, FieldBuffer, FieldBuffer, f64, Option<i64>)> {
    let n_nodes = case.mesh.num_nodes();
    let dofs = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
    let mut re_data = vec![0.0_f64; n_nodes * 3];
    let mut im_data = vec![0.0_f64; n_nodes * 3];
    let mut mag_data = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = 0.0_f64;
    let mut max_node: Option<i64> = None;

    for i in 0..n_nodes {
        let nid = fem_ir::NodeId(i);
        let mut sq = 0.0_f64;
        for (c, &dk) in dofs.iter().enumerate() {
            let (vr, vi) = layout
                .node_dof(nid, dk)
                .map(|idx| (u_re[idx], u_im[idx]))
                .unwrap_or((0.0, 0.0));
            re_data[i * 3 + c] = vr;
            im_data[i * 3 + c] = vi;
            mag_data[i * 3 + c] = vr.hypot(vi);
            sq += vr * vr + vi * vi;
        }
        let mag = sq.sqrt();
        if mag > max_mag || max_node.is_none() {
            max_mag = mag;
            max_node = case.mesh.external_ids.external_node_id(nid);
        }
    }

    // Fallback to rotational DOFs if translational magnitude is zero (e.g. pure torsion/rotation model).
    if max_mag == 0.0 {
        for (&r, &im) in u_re.iter().zip(u_im.iter()) {
            max_mag = max_mag.max(r.hypot(im));
        }
    }

    let loc = kits::diagnostics::LocationKind::Node.to_tag();
    let units = case.mesh.units_tag.clone();
    let re_field = FieldBuffer::new_f64(
        "displacement_re",
        vec![n_nodes, 3],
        loc.clone(),
        units.clone(),
        re_data,
    )?;
    let im_field = FieldBuffer::new_f64(
        "displacement_im",
        vec![n_nodes, 3],
        loc.clone(),
        units.clone(),
        im_data,
    )?;
    let mag_field = FieldBuffer::new_f64(
        "displacement_mag",
        vec![n_nodes, 3],
        loc,
        units,
        mag_data,
    )?;
    Ok((re_field, im_field, mag_field, max_mag, max_node))
}

/// Builds a `FemAssembler` with all valid continuum constitutive models registered.
pub(crate) fn build_fem_assembler(
    case: &CaseIR,
    storage: MatrixStorage,
    deterministic: bool,
    subcase_id: u32,
) -> KernelResult<FemAssembler> {
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage,
        deterministic,
        subcase_id,
    });
    for (&mat_id, spec) in &case.materials {
        match constitutive_model_from_spec(spec) {
            Ok(model) => {
                assembler.register_material(mat_id, model);
            }
            Err(err) => {
                if material_used_by_continuum(case, mat_id) {
                    return Err(err);
                }
            }
        }
    }
    Ok(assembler)
}

/// Applies the exact reduced-space algebraic transform pipeline (`LocalFrameRotationPass` ->
/// homogeneous `SpcEliminationPass` / `EliminationConstraintPass` -> optional `AutoSpcPass`)
/// simultaneously to BOTH `K` and a secondary symmetric matrix `B` (`M` or `K_g`), returning
/// `(reduced_k, reduced_b, recovery_stack)`.
///
/// All constraint RHS values are zeroed (`g = 0`) so `stack.recover(phi_red)` always produces
/// exact homogeneous eigenmode shapes `φ_full = Z φ_red` satisfying `C φ_loc = 0`.
#[allow(clippy::too_many_arguments)]
fn reduce_eigen_pair(
    case: &CaseIR,
    physical: &fem_ir::PhysicalSystem,
    cset: Option<&ConstraintSet>,
    secondary: &CscMatrix,
    enable_local_rotation: bool,
    enable_auto_spc: bool,
    auto_spc_tol: f64,
) -> KernelResult<(fem_ir::ReducedSystem, CscMatrix, RecoveryStack)> {
    let mut reduced_k = physical.into_initial_reduced();
    let mut reduced_b = secondary.clone();
    let mut stack = RecoveryStack::new();

    // 1. Local CD coordinate frame rotation (K' = T^T K T, B' = T^T B T)
    if enable_local_rotation && !case.mesh.node_frames.is_empty() {
        let rot = LocalFrameRotationPass::try_new(
            fem_ir::extract_local_frame_blocks(&case.mesh, &physical.dof_layout)?,
        )?;
        if !rot.is_empty() {
            let rot_arc = Arc::new(rot);
            let (next_k, tok) = rot_arc.forward(reduced_k)?;
            reduced_b = rot_arc.transform_matrix(&reduced_b)?;
            reduced_k = next_k;
            stack.push(rot_arc as Arc<dyn SystemPass>, tok);
        }
    }

    // 2. Homogeneous constraint elimination (SPC / MPC / RBE2 / RBE3)
    let is_pure_spc = cset
        .map(|cs| {
            cs.rows
                .iter()
                .all(|r| r.kind == ConstraintRowKind::Support && r.terms.len() == 1)
        })
        .unwrap_or(true);

    let mut spc_tok: Option<UndoToken> = None;
    let mut mpc_tok: Option<UndoToken> = None;

    if is_pure_spc {
        let prescribed_zero: Vec<(usize, f64)> = match cset {
            Some(cs) => {
                let raw_spc = SpcEliminationPass::try_new(
                    fem_ir::extract_spc_prescribed(cs, &physical.dof_layout)?,
                )?;
                raw_spc.prescribed().iter().map(|&(d, _)| (d, 0.0)).collect()
            }
            None => Vec::new(),
        };
        let pass = Arc::new(SpcEliminationPass::try_new(prescribed_zero)?);
        let (next_k, tok) = pass.forward(reduced_k)?;
        reduced_b = pass.transform_matrix(&reduced_b, &tok)?;
        reduced_k = next_k;
        spc_tok = Some(tok.clone());
        stack.push(pass, tok);
    } else {
        let zero_sup = physical
            .constraints_support
            .as_ref()
            .map(|(c, g)| (c.clone(), vec![0.0; g.len()]));
        let zero_mpc = physical
            .constraints_mpc
            .as_ref()
            .map(|(c, g)| (c.clone(), vec![0.0; g.len()]));
        let pass = Arc::new(EliminationConstraintPass::try_new(zero_sup, zero_mpc)?);
        let (next_k, tok) = pass.forward(reduced_k)?;
        reduced_b = pass.transform_matrix(&reduced_b, &tok)?;
        reduced_k = next_k;
        mpc_tok = Some(tok.clone());
        stack.push(pass, tok);
    }

    // 3. Optional AutoSpcPass (restricts both K_red and B_red to kept DOFs)
    if enable_auto_spc {
        let reduced_to_full: Option<Vec<usize>> = if let Some(ref tok) = spc_tok {
            match &tok.payload {
                UndoPayload::DofElimination { free_to_full, .. } => Some(free_to_full.clone()),
                _ => None,
            }
        } else if let Some(ref tok) = mpc_tok {
            EliminationConstraintPass::master_to_full_dofs(tok)
        } else {
            None
        };
        let nodal_blocks = reduced_to_full
            .as_deref()
            .map(|r2f| build_reduced_nodal_blocks(&physical.dof_layout, r2f))
            .unwrap_or_default();
        let ratio_tol = case.auto_spc_eps.unwrap_or(auto_spc_tol.max(1e-8));
        let mut pass_obj = AutoSpcPass::try_new(auto_spc_tol)?;
        if !nodal_blocks.is_empty() {
            pass_obj = pass_obj.with_nodal_blocks(nodal_blocks, ratio_tol);
        }
        let pass = Arc::new(pass_obj);
        let (next_k, tok) = pass.forward(reduced_k)?;
        reduced_b = pass.transform_matrix(&reduced_b, &tok)?;
        reduced_k = next_k;
        stack.push(pass, tok);
    }

    Ok((reduced_k, reduced_b, stack))
}

pub(crate) fn resolve_eigen_method<'a>(
    case: &'a CaseIR,
    lc: &IndependentLoadCase,
) -> Option<&'a EigenMethodSpec> {
    lc.method_id
        .and_then(|id| case.eigen_methods.get(&id))
        .or_else(|| case.eigen_methods.values().next())
}

pub(crate) fn map_norm_spec(norm: EigenNormSpec) -> EigenNormalization {
    match norm {
        EigenNormSpec::Mass => EigenNormalization::MassNormalized,
        EigenNormSpec::Max => EigenNormalization::MaxNormalized,
    }
}

/// Executes `SOL 103` (Real Normal Modes) across requested subcases (or all subcases if `None`).
pub fn run_sol103(
    case: &CaseIR,
    versions: VersionChain,
    subcase_ids: Option<&[u32]>,
    config: &Sol103Config,
    thread_budget: usize,
    cancel: &CancellationToken,
    event_sink: Option<&dyn EventSink>,
) -> KernelResult<Sol103RunResult> {
    let start = Instant::now();
    cancel.check()?;
    case.validate()?;

    let load_cases = resolve_subcases_to_run(case, subcase_ids)?;
    let coupled_mass = config.coupled_mass.unwrap_or(case.coupled_mass);
    let eff_auto_spc = config
        .enable_auto_spc
        .unwrap_or_else(|| case.auto_spc == Some(true));
    let eff_auto_spc_tol = config.auto_spc_tol;
    let eff_threads = thread_budget.max(1);
    let deterministic = config.deterministic || eff_threads <= 1;

    let mut subcases = BTreeMap::new();
    let mut seq = 1u64;

    for lc in load_cases {
        cancel.check()?;
        let sc_start = Instant::now();

        let assembler = build_fem_assembler(
            case,
            MatrixStorage::SymmetricLower,
            deterministic,
            lc.id,
        )?;
        let physical = assembler.assemble_physical_system_with_thermal(
            case,
            None,
            &ExtraNeumannLoads::default(),
            lc.constraint_set_id,
            None,
            None,
            versions,
        )?;
        let mass_full = assembler.assemble_mass(case, &physical.dof_layout, coupled_mass)?;
        let cset = lc
            .constraint_set_id
            .and_then(|cid| case.constraint_sets.get(&cid));

        let (reduced_k, reduced_m, stack) = reduce_eigen_pair(
            case,
            &physical,
            cset,
            &mass_full,
            config.enable_local_rotation,
            eff_auto_spc,
            eff_auto_spc_tol,
        )?;

        if reduced_k.active_dof_count == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("SOL 103 subcase {} has 0 free DOFs after constraints", lc.id),
            ));
        }

        let method = resolve_eigen_method(case, &lc);
        let v1_raw = config.v1_hz.or_else(|| method.and_then(|m| m.v1));
        let v2_raw = config.v2_hz.or_else(|| method.and_then(|m| m.v2));
        // NASTRAN EIGRL/EIGR commonly uses V1 <= 0 (e.g. -0.1) to retain 0 Hz rigid-body modes.
        let min_hz = v1_raw.and_then(|v| if v <= 0.0 { None } else { Some(v) });
        let max_hz = v2_raw.map(|v| v.max(0.0));
        let window = if min_hz.is_some() || max_hz.is_some() {
            EigenWindow::FrequencyHz { min_hz, max_hz }
        } else {
            EigenWindow::Unbounded
        };

        let requested_nd = config
            .num_modes
            .or_else(|| method.and_then(|m| m.nd))
            .or_else(|| if max_hz.is_some() { None } else { Some(10) });
        let clamped_nd = requested_nd.map(|nd| nd.min(reduced_k.active_dof_count).max(1));

        let norm = method
            .map(|m| map_norm_spec(m.norm))
            .unwrap_or(EigenNormalization::MassNormalized);

        let mut eigen_cfg = EigenConfig::normal_modes(clamped_nd.unwrap_or(10))
            .with_num_modes(clamped_nd)
            .with_window(window)
            .with_normalization(norm)
            .with_tol(config.tol);
        eigen_cfg.shift = config.shift;
        eigen_cfg.deterministic = deterministic;
        eigen_cfg.thread_budget = eff_threads;

        let solver = solvers().eigen(SOLVER_EIGEN_LANCZOS_ID)?;
        let sol = solver.solve(&reduced_k.matrix, &reduced_m, &eigen_cfg)?;

        let mut recovered_modes = Vec::with_capacity(sol.modes.len());
        for (idx, m) in sol.modes.into_iter().enumerate() {
            let rec = stack.recover(SystemSolution {
                versions: reduced_k.versions,
                subcase_id: reduced_k.subcase_id,
                u: m.eigenvector,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (field, _, _) = build_nodal_vector_field(
                &format!("mode_{}", idx + 1),
                case,
                &physical.dof_layout,
                &rec.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            recovered_modes.push(RecoveredEigenMode {
                mode_number: idx + 1,
                eigenvalue: m.eigenvalue,
                frequency_hz: m.frequency_hz,
                generalized_mass: m.generalized_norm,
                residual: m.residual,
                backward_error: m.backward_error,
                phi_full: Arc::from(rec.u),
                mode_shape_field: field,
            });
        }

        let max_eigen_residual = sol.stats.max_residual;
        if let Some(sink) = event_sink {
            let now_ms = sc_start.elapsed().as_millis() as u64;
            sink.emit(Event {
                seq,
                timestamp_ms: now_ms,
                source: "control.sol103".to_string(),
                kind: EventKind::Metric {
                    name: "eigen.max_residual".to_string(),
                    value: max_eigen_residual,
                    unit: None,
                    tags: BTreeMap::from([("subcase".to_string(), lc.id.to_string())]),
                },
            });
            seq += 1;
        }

        subcases.insert(
            lc.id,
            Sol103SubcaseResult {
                subcase_id: lc.id,
                dof_layout: physical.dof_layout,
                external_ids: case.mesh.external_ids.clone(),
                coupled_mass,
                modes: recovered_modes,
                eigen_stats: sol.stats,
                max_eigen_residual,
            },
        );
    }

    Ok(Sol103RunResult {
        versions,
        subcases,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Maps a displacement vector `u_src` from `src_layout` onto `dst_layout` by `DofKey`.
pub(crate) fn remap_dof_vector(
    u_src: &[f64],
    src_layout: &DofLayout,
    dst_layout: &DofLayout,
) -> Vec<f64> {
    if src_layout == dst_layout {
        return u_src.to_vec();
    }
    let mut out = vec![0.0_f64; dst_layout.num_dofs()];
    for (src_idx, &val) in u_src.iter().enumerate() {
        if val != 0.0 {
            if let Some(key) = src_layout.key(src_idx) {
                if let Some(dst_idx) = dst_layout.local_index(key.owner, key.kind) {
                    out[dst_idx] = val;
                }
            }
        }
    }
    out
}

/// Executes `SOL 105` (Linear Buckling) across buckling subcases (resolving `STATSUB` or
/// implicit static preload subcases cleanly).
#[allow(clippy::too_many_arguments)]
pub fn run_sol105(
    case: &CaseIR,
    versions: VersionChain,
    subcase_ids: Option<&[u32]>,
    config: &Sol105Config,
    cache: &SolverCache,
    thread_budget: usize,
    cancel: &CancellationToken,
    event_sink: Option<&dyn EventSink>,
) -> KernelResult<Sol105RunResult> {
    let start = Instant::now();
    cancel.check()?;
    case.validate()?;

    let all_cases = resolve_subcases_to_run(case, None)?;
    let eff_threads = thread_budget.max(1);
    let deterministic = config.deterministic || eff_threads <= 1;

    // Identify target buckling subcases:
    // - If caller passed explicit subcase_ids, solve those as buckling subcases.
    // - Otherwise, select subcases with `method_id.is_some()` (excluding pure static preload
    //   subcases that only have LOAD/TEMP when other subcases have METHOD).
    let buckling_cases: Vec<IndependentLoadCase> = match subcase_ids {
        Some(ids) => resolve_subcases_to_run(case, Some(ids))?,
        None => {
            let explicit_buck: Vec<IndependentLoadCase> = all_cases
                .iter()
                .filter(|lc| {
                    lc.method_id.is_some()
                        && (lc.statsub_id.is_some()
                            || (lc.load_set_id.is_none() && lc.temp_load_set_id.is_none()))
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

    let eff_auto_spc = config
        .enable_auto_spc
        .unwrap_or_else(|| case.auto_spc == Some(true));
    let eff_auto_spc_tol = config.auto_spc_tol;

    let static_cfg = SubcaseSolveConfig {
        deterministic,
        enable_local_rotation: config.enable_local_rotation,
        enable_auto_spc: eff_auto_spc,
        auto_spc_tol: eff_auto_spc_tol,
        ..SubcaseSolveConfig::default()
    };

    // Cache static preload results by preload subcase ID (handles shared STATSUB cleanly).
    let mut preload_cache: BTreeMap<u32, (IndependentLoadCase, SubcaseResult)> = BTreeMap::new();
    let mut subcases = BTreeMap::new();
    let mut seq = 1u64;

    for buck_lc in buckling_cases {
        cancel.check()?;
        let sc_start = Instant::now();

        // Resolve preload subcase: explicit STATSUB -> else first static subcase with LOAD/TEMP
        // -> else first non-method subcase -> else self.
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

        let preload_id = preload_lc.id;
        if !preload_cache.contains_key(&preload_id) {
            let static_run = run_sol101(
                case,
                versions,
                Some(&[preload_id]),
                &BTreeMap::new(),
                &static_cfg,
                cache,
                eff_threads,
                cancel,
                event_sink,
            )?;
            let preload_res = static_run
                .subcases
                .get(&preload_id)
                .cloned()
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("SOL 105 preload subcase {preload_id} produced no result"),
                    )
                })?;
            preload_cache.insert(preload_id, (preload_lc.clone(), preload_res));
        }
        let (resolved_preload_lc, preload_res) = preload_cache[&preload_id].clone();

        // Assemble buckling elastic stiffness K and geometric stiffness K_g(u_static) on buck_lc's layout.
        let assembler = build_fem_assembler(
            case,
            MatrixStorage::SymmetricLower,
            deterministic,
            buck_lc.id,
        )?;
        let physical = assembler.assemble_physical_system_with_thermal(
            case,
            None,
            &ExtraNeumannLoads::default(),
            buck_lc.constraint_set_id,
            None,
            None,
            versions,
        )?;
        let u_static_mapped = remap_dof_vector(
            &preload_res.u_full,
            &preload_res.dof_layout,
            &physical.dof_layout,
        );
        let k_g_full = assembler.assemble_geometric_stiffness_with_thermal(
            case,
            &physical.dof_layout,
            &u_static_mapped,
            resolved_preload_lc.temp_load_set_id,
            resolved_preload_lc.temp_init_set_id,
        )?;

        let cset = buck_lc
            .constraint_set_id
            .and_then(|cid| case.constraint_sets.get(&cid));
        let (reduced_k, reduced_kg, stack) = reduce_eigen_pair(
            case,
            &physical,
            cset,
            &k_g_full,
            config.enable_local_rotation,
            eff_auto_spc,
            eff_auto_spc_tol,
        )?;

        if reduced_k.active_dof_count == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("SOL 105 subcase {} has 0 free DOFs after constraints", buck_lc.id),
            ));
        }

        let method = resolve_eigen_method(case, &buck_lc);
        let v1 = config.v1.or_else(|| method.and_then(|m| m.v1));
        let v2 = config.v2.or_else(|| method.and_then(|m| m.v2));
        let window = if v1.is_some() || v2.is_some() {
            EigenWindow::Eigenvalue { min: v1, max: v2 }
        } else {
            EigenWindow::Unbounded
        };

        let requested_nd = config
            .num_modes
            .or_else(|| method.and_then(|m| m.nd))
            .or_else(|| if v2.is_some() { None } else { Some(5) });
        let clamped_nd = requested_nd.map(|nd| nd.min(reduced_k.active_dof_count).max(1));

        let norm = method
            .map(|m| map_norm_spec(m.norm))
            .unwrap_or(EigenNormalization::MaxNormalized);

        let mut eigen_cfg = EigenConfig::linear_buckling(clamped_nd.unwrap_or(5))
            .with_num_modes(clamped_nd)
            .with_window(window)
            .with_normalization(norm)
            .with_tol(config.tol);
        eigen_cfg.shift = config.shift;
        eigen_cfg.deterministic = deterministic;
        eigen_cfg.thread_budget = eff_threads;

        let solver = solvers().eigen(SOLVER_EIGEN_LANCZOS_ID)?;
        let prefer_positive = v1.map_or(true, |lo| lo >= 0.0)
            && v2.map_or(true, |hi| hi > 0.0)
            && config.shift.map_or(true, |s| s >= 0.0);
        let sol = if prefer_positive {
            let mut pos_cfg = eigen_cfg.clone().with_target(EigenTarget::SmallestPositive);
            pos_cfg.require_convergence = false;
            match solver.solve(&reduced_k.matrix, &reduced_kg, &pos_cfg) {
                Ok(pos_sol) if !pos_sol.modes.is_empty() && pos_sol.stats.converged => pos_sol,
                _ => solver.solve(&reduced_k.matrix, &reduced_kg, &eigen_cfg)?,
            }
        } else {
            solver.solve(&reduced_k.matrix, &reduced_kg, &eigen_cfg)?
        };

        let mut recovered_modes = Vec::with_capacity(sol.modes.len());
        for (idx, m) in sol.modes.into_iter().enumerate() {
            let rec = stack.recover(SystemSolution {
                versions: reduced_k.versions,
                subcase_id: reduced_k.subcase_id,
                u: m.eigenvector,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (field, _, _) = build_nodal_vector_field(
                &format!("buckling_mode_{}", idx + 1),
                case,
                &physical.dof_layout,
                &rec.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            recovered_modes.push(RecoveredEigenMode {
                mode_number: idx + 1,
                eigenvalue: m.eigenvalue,
                frequency_hz: 0.0,
                generalized_mass: m.generalized_norm,
                residual: m.residual,
                backward_error: m.backward_error,
                phi_full: Arc::from(rec.u),
                mode_shape_field: field,
            });
        }

        let max_eigen_residual = sol.stats.max_residual;
        if let Some(sink) = event_sink {
            let now_ms = sc_start.elapsed().as_millis() as u64;
            sink.emit(Event {
                seq,
                timestamp_ms: now_ms,
                source: "control.sol105".to_string(),
                kind: EventKind::Metric {
                    name: "buckling.max_residual".to_string(),
                    value: max_eigen_residual,
                    unit: None,
                    tags: BTreeMap::from([("subcase".to_string(), buck_lc.id.to_string())]),
                },
            });
            seq += 1;
        }

        subcases.insert(
            buck_lc.id,
            Sol105SubcaseResult {
                subcase_id: buck_lc.id,
                preload_subcase_id: preload_id,
                dof_layout: physical.dof_layout,
                external_ids: case.mesh.external_ids.clone(),
                preload_result: preload_res,
                modes: recovered_modes,
                eigen_stats: sol.stats,
                max_eigen_residual,
            },
        );
    }

    Ok(Sol105RunResult {
        versions,
        subcases,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}
