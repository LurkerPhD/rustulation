//! Sparse direct LU linear solver adapter with partial pivoting backed by `faer 0.24.4`.
//!
//! Strictly quarantined behind Cargo feature `backend-faer`.
//!
//! ## Safety & Numerical Invariants
//! - Accepts `MatrixStorage::General` ONLY (rejects `SymmetricLower`/`SymmetricUpper` with
//!   `CAPABILITY_MISMATCH` and suggests inserting `pass.expand_symmetry`, per §3.2).
//! - Handles symmetric indefinite / Lagrange saddle-point systems and general unsymmetric systems.
//! - Uses low-level `factorize_symbolic_lu` + `SymbolicLu::factorize_numeric_lu` with explicit
//!   `Par::Seq` / `Par::rayon(k)` and symbolic reuse keyed by `(PatternVersion, SolverConfigVersion, config_epoch, supernodal_mode)`.
//! - Guards against `faer_lu`'s silent numerical singularity pitfall (#5):
//!   - Maps `LuError::SymbolicSingular { index }` to `RuntimeNumericalDiagnostic::ZeroPivot` (structural).
//!   - Runs a fast deterministic singularity probe immediately after `factorize_numeric_lu`:
//!     non-finite probe output -> `RuntimeNumericalDiagnostic::ZeroPivot` (numerical zero U-pivot),
//!     excessive probe backward error -> `RuntimeNumericalDiagnostic::SingularFactorSuspected`.
//!   - Verifies post-solve finiteness and computes §7.2 `linear_backward_error` in `SolveStats`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::lu::{
    factorize_symbolic_lu, LuRef, LuSymbolicParams, NumericLu, SymbolicLu,
};
use faer::sparse::linalg::LuError;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion, SolverConfigVersion};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    RuntimeNumericalDiagnostic, SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use kits::variational::system::linear_backward_error;
use serde::{Deserialize, Serialize};

use crate::faer_llt::{SupernodalMode, LINEAR_SOLVER_SLOT};
use crate::ooc::{validate_ooc_scratch_dir, SolverResourceConfig};
use crate::passes::PASS_EXPAND_SYMMETRY_ID;
use crate::SolveStats;

/// Canonical plugin identifier for the `faer` sparse partial-pivoting LU direct solver.
pub const SOLVER_FAER_LU_ID: &str = "solver.faer_lu";

/// Configuration for `FaerLuSolver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaerLuConfig {
    /// Forces `Par::Seq` deterministic execution regardless of `thread_budget` (§3.6).
    pub deterministic: bool,
    /// Thread budget allocated to this solver (`>= 1`, §3.4).
    pub thread_budget: usize,
    /// Supernodal vs simplicial symbolic threshold selection.
    pub supernodal_mode: SupernodalMode,
    /// Maximum tolerated backward error on the post-factorization numerical singularity probe.
    /// Matrices whose probe backward error exceeds this threshold are reported via
    /// `RuntimeNumericalDiagnostic::SingularFactorSuspected`.
    pub singularity_residual_tol: f64,
    /// Resource and Out-of-Core (OOC) scratch-directory passthrough configuration.
    #[serde(default)]
    pub resources: SolverResourceConfig,
}

impl Default for FaerLuConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            thread_budget: 1,
            supernodal_mode: SupernodalMode::Auto,
            singularity_residual_tol: 1e-6,
            resources: SolverResourceConfig::default(),
        }
    }
}

impl FaerLuConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if self.thread_budget == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::INVALID_ARGUMENT,
                "FaerLuConfig thread_budget must be >= 1",
            ));
        }
        if !self.singularity_residual_tol.is_finite() || self.singularity_residual_tol <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FaerLuConfig singularity_residual_tol must be finite and > 0, got {}",
                    self.singularity_residual_tol
                ),
            ));
        }
        let _ = validate_ooc_scratch_dir(&self.resources)?;
        Ok(())
    }

    /// Computes explicit `faer::Par` honoring `deterministic` and `thread_budget`.
    pub fn effective_par(&self) -> Par {
        if self.deterministic || self.thread_budget <= 1 {
            Par::Seq
        } else {
            Par::rayon(self.thread_budget)
        }
    }
}

/// Returns the static `PluginDescriptor` for `solver.faer_lu` per §3.1.
pub fn faer_lu_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_FAER_LU_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Sparse direct LU solver with partial pivoting backed by faer 0.24 (General storage; supports indefinite & Lagrange saddle-point systems)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "deterministic": { "type": "boolean", "default": false },
            "thread_budget": { "type": "integer", "minimum": 1, "default": 1 },
            "supernodal_mode": {
                "type": "string",
                "enum": ["Auto", "ForceSimplicial", "ForceSupernodal"],
                "default": "Auto"
            },
            "singularity_residual_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-6 },
            "resources": {
                "type": "object",
                "properties": {
                    "scratch_dir": { "type": ["string", "null"], "default": null },
                    "ooc_memory_mb": { "type": ["integer", "null"], "minimum": 1, "default": null },
                    "allow_ooc": { "type": "boolean", "default": false }
                },
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        LINEAR_SOLVER_SLOT.to_string(),
        SOLVER_FAER_LU_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Unsymmetric, Symmetry::Symmetric],
        supported_definiteness: vec![
            ExpectedDefiniteness::PositiveDefinite,
            ExpectedDefiniteness::PositiveSemiDefinite,
            ExpectedDefiniteness::Indefinite,
            ExpectedDefiniteness::Unknown,
        ],
        supports_partial_pivoting: true,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::None,
        supported_storages: vec![MatrixStorage::General],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: false,
    });
    desc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LuSymbolicCacheKey {
    pattern_version: PatternVersion,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    supernodal_mode: SupernodalMode,
}

struct CachedLuSymbolic {
    pattern_version: PatternVersion,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    supernodal_mode: SupernodalMode,
    input_pattern: SparsityPattern,
    faer_symbolic: Option<Arc<SymbolicLu<usize>>>,
    factorize_uses: AtomicUsize,
}

/// Reusable symbolic LU handle produced by `FaerLuSolver::analyze`.
pub struct FaerLuSymbolicFactor {
    inner: Arc<CachedLuSymbolic>,
}

impl FaerLuSymbolicFactor {
    pub fn dim(&self) -> usize {
        self.inner.input_pattern.nrows()
    }

    pub fn config_version(&self) -> Option<SolverConfigVersion> {
        self.inner.config_version
    }

    pub fn factorize_use_count(&self) -> usize {
        self.inner.factorize_uses.load(Ordering::Acquire)
    }
}

impl SymbolicFactor for FaerLuSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.inner.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_FAER_LU_ID
    }
}

/// Reusable numeric partial-pivoting LU factorization handle produced by `FaerLuSolver::factorize`.
pub struct FaerLuNumericFactor {
    numeric_version: NumericVersion,
    symbolic: Option<Arc<SymbolicLu<usize>>>,
    numeric: Option<NumericLu<usize, f64>>,
    matrix: CscMatrix,
    par: Par,
    symbolic_reused: bool,
    last_stats: Mutex<Option<SolveStats>>,
}

impl FaerLuNumericFactor {
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    pub fn symbolic_reused(&self) -> bool {
        self.symbolic_reused
    }

    pub fn last_solve_stats(&self) -> Option<SolveStats> {
        self.last_stats.lock().ok().and_then(|g| *g)
    }

    /// Solves `A x = rhs` and returns structured `SolveStats` including §7.2 backward error.
    pub fn solve_with_stats(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<SolveStats> {
        let n = self.matrix.nrows();
        if rhs.len() != n || out.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FaerLuSolver solve dimension mismatch: matrix is {}x{}, rhs len {}, out len {}",
                    n,
                    n,
                    rhs.len(),
                    out.len()
                ),
            ));
        }

        if let Some((idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite RHS entry ({}) at index {}", v, idx),
            )
            .with_context_usize("index", idx));
        }

        if n == 0 {
            let stats = SolveStats {
                backward_error: 0.0,
                dim: 0,
                nrhs: 1,
                symbolic_reused: self.symbolic_reused,
            };
            self.record_stats(stats);
            return Ok(stats);
        }

        let (sym, num) = match (&self.symbolic, &self.numeric) {
            (Some(s), Some(nu)) => (s, nu),
            _ => {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "Missing LU factors for non-empty matrix",
                ));
            }
        };

        out.copy_from_slice(rhs);
        let req = sym.solve_in_place_scratch::<f64>(1, self.par);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        let lu_ref = LuRef::new_unchecked(sym.as_ref(), num);
        let rhs_mat = MatMut::from_column_major_slice_mut(out, n, 1);
        lu_ref.solve_in_place_with_conj(Conj::No, rhs_mat, self.par, stack);

        let (candidate_indices, total_non_finite) = collect_non_finite_candidates(out);
        if let Some(&idx) = candidate_indices.first() {
            let v = out[idx];
            let mut ctx = BTreeMap::new();
            ctx.insert(
                "pivot_kind".to_string(),
                serde_json::Value::String("numerical_zero_pivot_or_overflow".to_string()),
            );
            ctx.insert("output_value".to_string(), serde_json::json!(v.to_string()));
            ctx.insert(
                "diagnostic_source".to_string(),
                serde_json::Value::String("faer_lu_solve_backsub".to_string()),
            );
            ctx.insert(
                "index_space".to_string(),
                serde_json::Value::String("solver_active_space".to_string()),
            );
            ctx.insert(
                "localization_confidence".to_string(),
                serde_json::Value::String("low_backsub_propagation".to_string()),
            );
            ctx.insert(
                "candidate_indices".to_string(),
                serde_json::json!(candidate_indices),
            );
            ctx.insert(
                "total_non_finite_count".to_string(),
                serde_json::json!(total_non_finite),
            );
            ctx.insert(
                "localization_note".to_string(),
                serde_json::Value::String(
                    "Non-finite entries observed during triangular back-substitution in solver active space; indices may reflect downstream propagation rather than a unique root zero pivot or original GRID."
                        .to_string(),
                ),
            );
            return Err(RuntimeNumericalDiagnostic::ZeroPivot {
                backend: SOLVER_FAER_LU_ID.to_string(),
                pivot_index: idx,
                value: 0.0,
                entity_context: ctx,
            }
            .into_diagnostic_error());
        }

        let backward_error = linear_backward_error(&self.matrix, out, rhs)?;
        let stats = SolveStats {
            backward_error,
            dim: n,
            nrhs: 1,
            symbolic_reused: self.symbolic_reused,
        };
        self.record_stats(stats);
        Ok(stats)
    }

    /// Solves `A X = B` for multiple RHS columns simultaneously in one triangular solve.
    pub fn solve_multi_with_stats(
        &self,
        rhs_cols: &[&[f64]],
        out_cols: &mut [&mut [f64]],
    ) -> KernelResult<Vec<SolveStats>> {
        if rhs_cols.len() != out_cols.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "solve_multi column count mismatch: {} rhs vs {} out",
                    rhs_cols.len(),
                    out_cols.len()
                ),
            ));
        }

        let nrhs = rhs_cols.len();
        let n = self.matrix.nrows();
        if nrhs == 0 {
            return Ok(Vec::new());
        }

        for (col_idx, (rhs, out)) in rhs_cols.iter().zip(out_cols.iter()).enumerate() {
            if rhs.len() != n || out.len() != n {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "solve_multi column {} dimension mismatch: matrix is {}x{}, rhs len {}, out len {}",
                        col_idx,
                        n,
                        n,
                        rhs.len(),
                        out.len()
                    ),
                ));
            }
            if let Some((row_idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "Non-finite RHS entry ({}) at column {}, index {}",
                        v, col_idx, row_idx
                    ),
                )
                .with_context_usize("column", col_idx)
                .with_context_usize("index", row_idx));
            }
        }

        if n == 0 {
            let stats_vec: Vec<SolveStats> = (0..nrhs)
                .map(|_| SolveStats {
                    backward_error: 0.0,
                    dim: 0,
                    nrhs,
                    symbolic_reused: self.symbolic_reused,
                })
                .collect();
            self.record_stats(stats_vec[0]);
            return Ok(stats_vec);
        }

        let (sym, num) = match (&self.symbolic, &self.numeric) {
            (Some(s), Some(nu)) => (s, nu),
            _ => {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "Missing LU factors for non-empty matrix",
                ));
            }
        };

        let mut work = vec![0.0_f64; n * nrhs];
        for (col_idx, rhs) in rhs_cols.iter().enumerate() {
            work[col_idx * n..(col_idx + 1) * n].copy_from_slice(rhs);
        }

        let req = sym.solve_in_place_scratch::<f64>(nrhs, self.par);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        let lu_ref = LuRef::new_unchecked(sym.as_ref(), num);
        let rhs_mat = MatMut::from_column_major_slice_mut(&mut work, n, nrhs);
        lu_ref.solve_in_place_with_conj(Conj::No, rhs_mat, self.par, stack);

        let mut per_col_stats = Vec::with_capacity(nrhs);
        let mut max_berr = 0.0_f64;
        for col_idx in 0..nrhs {
            let col_slice = &work[col_idx * n..(col_idx + 1) * n];
            let (candidate_indices, total_non_finite) = collect_non_finite_candidates(col_slice);
            if let Some(&row_idx) = candidate_indices.first() {
                let v = col_slice[row_idx];
                let mut ctx = BTreeMap::new();
                ctx.insert("column".to_string(), serde_json::json!(col_idx));
                ctx.insert("output_value".to_string(), serde_json::json!(v.to_string()));
                ctx.insert(
                    "diagnostic_source".to_string(),
                    serde_json::Value::String("faer_lu_solve_backsub".to_string()),
                );
                ctx.insert(
                    "index_space".to_string(),
                    serde_json::Value::String("solver_active_space".to_string()),
                );
                ctx.insert(
                    "localization_confidence".to_string(),
                    serde_json::Value::String("low_backsub_propagation".to_string()),
                );
                ctx.insert(
                    "candidate_indices".to_string(),
                    serde_json::json!(candidate_indices),
                );
                ctx.insert(
                    "total_non_finite_count".to_string(),
                    serde_json::json!(total_non_finite),
                );
                return Err(RuntimeNumericalDiagnostic::ZeroPivot {
                    backend: SOLVER_FAER_LU_ID.to_string(),
                    pivot_index: row_idx,
                    value: 0.0,
                    entity_context: ctx,
                }
                .into_diagnostic_error());
            }
            out_cols[col_idx].copy_from_slice(col_slice);
            let berr = linear_backward_error(&self.matrix, out_cols[col_idx], rhs_cols[col_idx])?;
            max_berr = max_berr.max(berr);
            per_col_stats.push(SolveStats {
                backward_error: berr,
                dim: n,
                nrhs,
                symbolic_reused: self.symbolic_reused,
            });
        }

        self.record_stats(SolveStats {
            backward_error: max_berr,
            dim: n,
            nrhs,
            symbolic_reused: self.symbolic_reused,
        });
        Ok(per_col_stats)
    }

    fn record_stats(&self, stats: SolveStats) {
        if let Ok(mut guard) = self.last_stats.lock() {
            *guard = Some(stats);
        }
    }
}

impl NumericFactor for FaerLuNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_FAER_LU_ID
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.solve_with_stats(rhs, out)?;
        Ok(())
    }

    fn solve_multi(&self, rhs_cols: &[&[f64]], out_cols: &mut [&mut [f64]]) -> KernelResult<()> {
        self.solve_multi_with_stats(rhs_cols, out_cols)?;
        Ok(())
    }
}

/// Three-stage sparse direct LU solver with partial pivoting backed by `faer 0.24.4`.
pub struct FaerLuSolver {
    config: FaerLuConfig,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    symbolic_cache: RwLock<HashMap<LuSymbolicCacheKey, Arc<CachedLuSymbolic>>>,
    symbolic_analyze_count: AtomicUsize,
    symbolic_reuse_count: AtomicUsize,
    factorize_count: AtomicUsize,
}

impl Default for FaerLuSolver {
    fn default() -> Self {
        Self::new(FaerLuConfig::default()).expect("default FaerLuConfig is valid")
    }
}

impl FaerLuSolver {
    pub fn new(config: FaerLuConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            config_version: None,
            config_epoch: 1,
            symbolic_cache: RwLock::new(HashMap::new()),
            symbolic_analyze_count: AtomicUsize::new(0),
            symbolic_reuse_count: AtomicUsize::new(0),
            factorize_count: AtomicUsize::new(0),
        })
    }

    pub fn with_config_version(mut self, version: SolverConfigVersion) -> Self {
        self.config_version = Some(version);
        self
    }

    pub fn set_config_version(&mut self, version: SolverConfigVersion) {
        self.config_version = Some(version);
    }

    pub fn set_config(&mut self, config: FaerLuConfig) -> KernelResult<()> {
        config.validate()?;
        if config.supernodal_mode != self.config.supernodal_mode {
            self.config_epoch += 1;
        }
        self.config = config;
        Ok(())
    }

    pub fn config(&self) -> &FaerLuConfig {
        &self.config
    }

    pub fn symbolic_analyze_count(&self) -> usize {
        self.symbolic_analyze_count.load(Ordering::Acquire)
    }

    pub fn symbolic_reuse_count(&self) -> usize {
        self.symbolic_reuse_count.load(Ordering::Acquire)
    }

    pub fn factorize_count(&self) -> usize {
        self.factorize_count.load(Ordering::Acquire)
    }

    fn cache_key(&self, pattern_version: PatternVersion) -> LuSymbolicCacheKey {
        LuSymbolicCacheKey {
            pattern_version,
            config_version: self.config_version,
            config_epoch: self.config_epoch,
            supernodal_mode: self.config.supernodal_mode,
        }
    }

    pub fn analyze_typed(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<FaerLuSymbolicFactor> {
        validate_pattern_for_lu(pattern)?;

        let key = self.cache_key(pattern_version);
        if let Ok(cache) = self.symbolic_cache.read() {
            if let Some(existing) = cache.get(&key) {
                if existing.input_pattern != *pattern {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PASS,
                        ErrorCode::VERSION_MISMATCH,
                        format!(
                            "SparsityPattern changed without bumping PatternVersion ({})",
                            pattern_version.id
                        ),
                    ));
                }
                self.symbolic_reuse_count.fetch_add(1, Ordering::AcqRel);
                return Ok(FaerLuSymbolicFactor {
                    inner: Arc::clone(existing),
                });
            }
        }

        let n = pattern.nrows();
        let faer_symbolic = if n == 0 {
            None
        } else {
            let mut params = LuSymbolicParams::default();
            params.supernodal_flop_ratio_threshold = self.config.supernodal_mode.threshold();

            let sym_ref = SymbolicSparseColMatRef::new_checked(
                n,
                n,
                pattern.col_ptrs(),
                None,
                pattern.row_indices(),
            );
            let sym = factorize_symbolic_lu(sym_ref, params).map_err(|e| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("faer symbolic LU failed: {:?}", e),
                )
                .with_context_str("backend", SOLVER_FAER_LU_ID)
            })?;
            Some(Arc::new(sym))
        };

        self.symbolic_analyze_count.fetch_add(1, Ordering::AcqRel);

        let entry = Arc::new(CachedLuSymbolic {
            pattern_version,
            config_version: self.config_version,
            config_epoch: self.config_epoch,
            supernodal_mode: self.config.supernodal_mode,
            input_pattern: pattern.clone(),
            faer_symbolic,
            factorize_uses: AtomicUsize::new(0),
        });

        if let Ok(mut cache) = self.symbolic_cache.write() {
            cache.insert(key, Arc::clone(&entry));
        }

        Ok(FaerLuSymbolicFactor { inner: entry })
    }

    pub fn factorize_typed(
        &self,
        symbolic: &FaerLuSymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<FaerLuNumericFactor> {
        if symbolic.inner.config_version != self.config_version
            || symbolic.inner.config_epoch != self.config_epoch
            || symbolic.inner.supernodal_mode != self.config.supernodal_mode
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "SymbolicFactor SolverConfigVersion or solver configuration does not match current FaerLuSolver; re-run analyze",
            )
            .with_context_str("backend", SOLVER_FAER_LU_ID));
        }
        self.factorize_with_cached(&symbolic.inner, matrix, numeric_version)
    }

    fn factorize_with_cached(
        &self,
        cached: &CachedLuSymbolic,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<FaerLuNumericFactor> {
        if numeric_version.pattern_id != cached.pattern_version.id {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "NumericVersion pattern_id ({}) does not match SymbolicFactor PatternVersion ({})",
                    numeric_version.pattern_id, cached.pattern_version.id
                ),
            ));
        }
        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!("FaerLuSolver supports CPU only, got {:?}", matrix.device()),
            ));
        }
        if matrix.storage() != MatrixStorage::General {
            return Err(reject_non_general_storage(matrix.storage()));
        }
        if matrix.pattern() != cached.input_pattern {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "Matrix sparsity pattern does not match analyzed LU SymbolicFactor",
            )
            .with_context_str("backend", SOLVER_FAER_LU_ID));
        }
        if let Some((idx, &v)) = matrix.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite matrix entry ({}) at CSC value index {}", v, idx),
            )
            .with_context_str("backend", SOLVER_FAER_LU_ID)
            .with_context_usize("csc_value_index", idx));
        }

        let n = matrix.nrows();
        let par = self.config.effective_par();
        if n == 0 {
            let prev_uses = cached.factorize_uses.fetch_add(1, Ordering::AcqRel);
            let symbolic_reused = prev_uses > 0;
            if symbolic_reused {
                self.symbolic_reuse_count.fetch_add(1, Ordering::AcqRel);
            }
            self.factorize_count.fetch_add(1, Ordering::AcqRel);
            return Ok(FaerLuNumericFactor {
                numeric_version,
                symbolic: None,
                numeric: None,
                matrix: matrix.clone(),
                par,
                symbolic_reused,
                last_stats: Mutex::new(None),
            });
        }

        let sym = cached.faer_symbolic.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Missing cached symbolic LU factor",
            )
        })?;

        let sym_ref = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            matrix.col_ptrs(),
            None,
            matrix.row_indices(),
        );
        let mat_ref = SparseColMatRef::new(sym_ref, matrix.values());

        let mut numeric = NumericLu::new();
        let req = sym.factorize_numeric_lu_scratch::<f64>(par, Default::default());
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        if let Err(err) =
            sym.factorize_numeric_lu(&mut numeric, mat_ref, par, stack, Default::default())
        {
            return Err(map_faer_lu_error(err, sym.as_ref()));
        }

        // Guard against faer_lu's silent numerical singularity pitfall (#5):
        // run a fast O(nnz(L+U)) deterministic probe solve to detect zero U-pivots
        // (`NaN`/`Inf`) and numerically singular factors (`probe_berr > tol`) at factorize time.
        verify_lu_numerical_nonsingularity(
            sym.as_ref(),
            &numeric,
            matrix,
            par,
            self.config.singularity_residual_tol,
        )?;

        let prev_uses = cached.factorize_uses.fetch_add(1, Ordering::AcqRel);
        let symbolic_reused = prev_uses > 0;
        if symbolic_reused {
            self.symbolic_reuse_count.fetch_add(1, Ordering::AcqRel);
        }
        self.factorize_count.fetch_add(1, Ordering::AcqRel);

        Ok(FaerLuNumericFactor {
            numeric_version,
            symbolic: Some(Arc::clone(sym)),
            numeric: Some(numeric),
            matrix: matrix.clone(),
            par,
            symbolic_reused,
            last_stats: Mutex::new(None),
        })
    }
}

impl LinearSolver for FaerLuSolver {
    fn symbolic_analyze_count(&self) -> Option<usize> {
        Some(self.symbolic_analyze_count())
    }

    fn descriptor(&self) -> PluginDescriptor {
        let mut desc = faer_lu_descriptor();
        desc.deterministic = self.config.deterministic || self.config.thread_budget <= 1;
        desc
    }

    fn analyze(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<Box<dyn SymbolicFactor>> {
        Ok(Box::new(self.analyze_typed(pattern, pattern_version)?))
    }

    fn factorize(
        &self,
        symbolic: &dyn SymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<Box<dyn NumericFactor>> {
        if symbolic.backend_id() != SOLVER_FAER_LU_ID {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "SymbolicFactor belongs to backend '{}', incompatible with '{}'",
                    symbolic.backend_id(),
                    SOLVER_FAER_LU_ID
                ),
            ));
        }

        let key = self.cache_key(symbolic.pattern_version());
        let cached = {
            let cache = self.symbolic_cache.read().map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "FaerLuSolver symbolic cache lock poisoned",
                )
            })?;
            cache.get(&key).cloned()
        };

        let cached = cached.ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "No cached symbolic LU analysis for PatternVersion {} under current SolverConfigVersion/config; re-run analyze",
                    symbolic.pattern_version().id
                ),
            )
            .with_context_str("backend", SOLVER_FAER_LU_ID)
        })?;

        Ok(Box::new(
            self.factorize_with_cached(&cached, matrix, numeric_version)?,
        ))
    }
}

fn reject_non_general_storage(storage: MatrixStorage) -> DiagnosticError {
    DiagnosticError::new(
        ErrorDomain::PLUGIN,
        ErrorCode::CAPABILITY_MISMATCH,
        format!(
            "solver.faer_lu requires MatrixStorage::General, got {:?}; insert ExpandSymmetryPass explicitly (§3.2)",
            storage
        ),
    )
    .with_context_str("backend", SOLVER_FAER_LU_ID)
    .with_suggestion(
        Suggestion::new(
            "insert_pass",
            format!(
                "Insert ExpandSymmetryPass to convert {:?} storage to General for '{}'",
                storage, SOLVER_FAER_LU_ID
            ),
        )
        .with_plugin(PASS_EXPAND_SYMMETRY_ID),
    )
}

fn validate_pattern_for_lu(pattern: &SparsityPattern) -> KernelResult<()> {
    if pattern.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("FaerLuSolver supports CPU only, got {:?}", pattern.device()),
        ));
    }
    if pattern.nrows() != pattern.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "FaerLuSolver requires a square matrix, got {}x{}",
                pattern.nrows(),
                pattern.ncols()
            ),
        ));
    }
    if pattern.storage() != MatrixStorage::General {
        return Err(reject_non_general_storage(pattern.storage()));
    }
    Ok(())
}

/// Maximum number of non-finite solver-space candidate indices recorded in diagnostics.
const MAX_DIAGNOSTIC_CANDIDATES: usize = 8;

/// Collects up to `MAX_DIAGNOSTIC_CANDIDATES` non-finite indices along with the total count.
fn collect_non_finite_candidates(values: &[f64]) -> (Vec<usize>, usize) {
    let mut candidates = Vec::new();
    let mut total = 0usize;
    for (idx, v) in values.iter().enumerate() {
        if !v.is_finite() {
            total += 1;
            if candidates.len() < MAX_DIAGNOSTIC_CANDIDATES {
                candidates.push(idx);
            }
        }
    }
    (candidates, total)
}

fn map_faer_lu_error(err: LuError, symbolic: &SymbolicLu<usize>) -> DiagnosticError {
    match err {
        LuError::SymbolicSingular { index } => {
            let orig_col = symbolic
                .col_perm()
                .arrays()
                .0
                .get(index)
                .copied()
                .unwrap_or(index);
            let mut ctx = BTreeMap::new();
            ctx.insert(
                "faer_error".to_string(),
                serde_json::Value::String("SymbolicSingular".to_string()),
            );
            ctx.insert(
                "pivot_kind".to_string(),
                serde_json::Value::String("structural_zero_pivot".to_string()),
            );
            ctx.insert("permuted_col".to_string(), serde_json::json!(index));
            ctx.insert("original_col".to_string(), serde_json::json!(orig_col));
            ctx.insert(
                "diagnostic_source".to_string(),
                serde_json::Value::String("faer_lu_symbolic_analysis".to_string()),
            );
            ctx.insert(
                "index_space".to_string(),
                serde_json::Value::String("solver_active_space".to_string()),
            );
            ctx.insert(
                "localization_confidence".to_string(),
                serde_json::Value::String("high_direct_pivot".to_string()),
            );
            ctx.insert(
                "candidate_indices".to_string(),
                serde_json::json!([orig_col]),
            );
            RuntimeNumericalDiagnostic::ZeroPivot {
                backend: SOLVER_FAER_LU_ID.to_string(),
                pivot_index: orig_col,
                value: 0.0,
                entity_context: ctx,
            }
            .into_diagnostic_error()
        }
        LuError::Generic(e) => DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("faer LU factorization failed: {:?}", e),
        )
        .with_context_str("backend", SOLVER_FAER_LU_ID),
    }
}

fn verify_lu_numerical_nonsingularity(
    sym: &SymbolicLu<usize>,
    numeric: &NumericLu<usize, f64>,
    matrix: &CscMatrix,
    par: Par,
    residual_tol: f64,
) -> KernelResult<()> {
    let n = matrix.nrows();
    if n == 0 {
        return Ok(());
    }

    // Deterministic non-constant probe RHS to expose exact zero U-pivots (`NaN`/`Inf`)
    // and numerical rank deficiency (`probe_berr > residual_tol`).
    // NOTE: `faer 0.24` keeps `NumericLu`'s internal U factor private, so probe back-substitution
    // is used and explicitly labeled with `diagnostic_source = "faer_lu_probe_backsub"` and
    // bounded localization confidence rather than claiming a unique original GRID or direct U-pivot.
    let probe_rhs: Vec<f64> = (0..n)
        .map(|i| {
            let mag = ((i % 7) as f64) + 1.0;
            if i % 2 == 0 {
                mag
            } else {
                -0.73 * mag
            }
        })
        .collect();
    let mut probe_sol = probe_rhs.clone();

    let req = sym.solve_in_place_scratch::<f64>(1, par);
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    let lu_ref = LuRef::new_unchecked(sym, numeric);
    let rhs_mat = MatMut::from_column_major_slice_mut(&mut probe_sol, n, 1);
    lu_ref.solve_in_place_with_conj(Conj::No, rhs_mat, par, stack);

    let (candidate_indices, total_non_finite) = collect_non_finite_candidates(&probe_sol);
    if let Some(&idx) = candidate_indices.first() {
        let val = probe_sol[idx];
        let mut ctx = BTreeMap::new();
        ctx.insert(
            "pivot_kind".to_string(),
            serde_json::Value::String("numerical_zero_u_pivot".to_string()),
        );
        ctx.insert("probe_value".to_string(), serde_json::json!(val.to_string()));
        ctx.insert(
            "diagnostic_source".to_string(),
            serde_json::Value::String("faer_lu_probe_backsub".to_string()),
        );
        ctx.insert(
            "index_space".to_string(),
            serde_json::Value::String("solver_active_space".to_string()),
        );
        ctx.insert(
            "localization_confidence".to_string(),
            serde_json::Value::String("low_backsub_propagation".to_string()),
        );
        ctx.insert(
            "candidate_indices".to_string(),
            serde_json::json!(candidate_indices),
        );
        ctx.insert(
            "total_non_finite_count".to_string(),
            serde_json::json!(total_non_finite),
        );
        ctx.insert(
            "localization_note".to_string(),
            serde_json::Value::String(
                "Detected via probe back-substitution because faer NumericLu does not expose U-diagonal directly; candidate indices are in solver active space and may include back-substitution propagation rather than a single root pivot or original GRID."
                    .to_string(),
            ),
        );
        return Err(RuntimeNumericalDiagnostic::ZeroPivot {
            backend: SOLVER_FAER_LU_ID.to_string(),
            pivot_index: idx,
            value: 0.0,
            entity_context: ctx,
        }
        .into_diagnostic_error());
    }

    let probe_berr = linear_backward_error(matrix, &probe_sol, &probe_rhs)?;
    if probe_berr > residual_tol {
        let mut ctx = BTreeMap::new();
        ctx.insert(
            "pivot_kind".to_string(),
            serde_json::Value::String("numerical_singularity".to_string()),
        );
        ctx.insert("probe_backward_error".to_string(), serde_json::json!(probe_berr));
        ctx.insert("tolerance".to_string(), serde_json::json!(residual_tol));
        ctx.insert(
            "diagnostic_source".to_string(),
            serde_json::Value::String("faer_lu_probe_backsub".to_string()),
        );
        ctx.insert(
            "index_space".to_string(),
            serde_json::Value::String("solver_active_space".to_string()),
        );
        ctx.insert(
            "localization_confidence".to_string(),
            serde_json::Value::String("unknown".to_string()),
        );
        ctx.insert("candidate_indices".to_string(), serde_json::json!([]));
        ctx.insert(
            "localization_note".to_string(),
            serde_json::Value::String(
                "Elevated probe backward error indicates numerical singularity or severe ill-conditioning; no specific pivot index or original GRID can be localized from probe residual alone."
                    .to_string(),
            ),
        );
        return Err(RuntimeNumericalDiagnostic::SingularFactorSuspected {
            backend: SOLVER_FAER_LU_ID.to_string(),
            index: 0,
            details: format!(
                "LU numerical singularity probe backward error ({:.3e}) exceeded tolerance ({:.3e})",
                probe_berr, residual_tol
            ),
            entity_context: ctx,
        }
        .into_diagnostic_error());
    }

    Ok(())
}
