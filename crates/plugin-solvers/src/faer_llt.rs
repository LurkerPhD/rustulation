//! Sparse direct Cholesky (`LL^T`) linear solver adapter backed by `faer 0.24.4`.
//!
//! Strictly quarantined behind Cargo feature `backend-faer`.
//!
//! ## Safety & Numerical Invariants
//! - Uses low-level `factorize_symbolic_cholesky` with `SymmetricOrdering::Amd`
//!   (NEVER `SymmetricOrdering::Identity` with `Side::Lower`, avoiding an upstream panic bug).
//! - Explicitly passes `Par::Seq` (when `deterministic = true` or `thread_budget <= 1`)
//!   or `Par::rayon(thread_budget)` per §3.4 / §3.6.
//! - Reuses symbolic factorization across `factorize` calls when `PatternVersion` and
//!   solver configuration (`SolverConfigVersion` / config epoch) match (§3.3).
//! - Enforces symmetry for `MatrixStorage::General` inputs before extracting the lower triangle;
//!   uses zero-copy views for `SymmetricLower` and `SymmetricUpper`.
//! - Rejects non-finite matrix entries, non-finite RHS/outputs, and reports `NonPositivePivot`
//!   via structured `RuntimeNumericalDiagnostic::NotPositiveDefinite` (`ErrorCode::NUMERICAL_FAILURE`).
//! - Computes linear backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)` in `SolveStats` (§7.2).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{LltError as DenseLltError, LltRegularization};
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LltRef, SymbolicCholesky,
    SymbolicCholeskyRaw, SymmetricOrdering,
};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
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

use crate::ooc::{validate_ooc_scratch_dir, SolverResourceConfig};
use crate::SolveStats;

/// Canonical plugin identifier for the `faer` sparse Cholesky (`LL^T`) direct solver.
pub const SOLVER_FAER_LLT_ID: &str = "solver.faer_llt";

/// Canonical plugin slot name for linear solvers.
pub const LINEAR_SOLVER_SLOT: &str = "linear_solver";

/// Supernodal vs simplicial dispatch policy passed to `faer` symbolic Cholesky.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SupernodalMode {
    #[default]
    Auto,
    ForceSimplicial,
    ForceSupernodal,
}

impl SupernodalMode {
    pub(crate) fn threshold(self) -> SupernodalThreshold {
        match self {
            Self::Auto => SupernodalThreshold::AUTO,
            Self::ForceSimplicial => SupernodalThreshold::FORCE_SIMPLICIAL,
            Self::ForceSupernodal => SupernodalThreshold::FORCE_SUPERNODAL,
        }
    }
}

/// Configuration for `FaerLltSolver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaerLltConfig {
    /// Forces `Par::Seq` deterministic execution regardless of `thread_budget` (§3.6).
    pub deterministic: bool,
    /// Thread budget allocated to this solver (`>= 1`, §3.4).
    /// Effective parallelism is `Par::Seq` when `deterministic || thread_budget <= 1`,
    /// otherwise `Par::rayon(thread_budget)`.
    pub thread_budget: usize,
    /// Supernodal vs simplicial symbolic threshold selection.
    pub supernodal_mode: SupernodalMode,
    /// Symmetry check tolerance `|A_ij - A_ji| <= tol * (1 + max(|A_ij|, |A_ji|))`
    /// applied to `MatrixStorage::General` matrices.
    pub symmetry_tol: f64,
    /// Resource and Out-of-Core (OOC) scratch-directory passthrough configuration.
    #[serde(default)]
    pub resources: SolverResourceConfig,
}

impl Default for FaerLltConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            thread_budget: 1,
            supernodal_mode: SupernodalMode::Auto,
            symmetry_tol: 1e-12,
            resources: SolverResourceConfig::default(),
        }
    }
}

impl FaerLltConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if self.thread_budget == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::INVALID_ARGUMENT,
                "FaerLltConfig thread_budget must be >= 1",
            ));
        }
        if !self.symmetry_tol.is_finite() || self.symmetry_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FaerLltConfig symmetry_tol must be finite and non-negative, got {}",
                    self.symmetry_tol
                ),
            ));
        }
        let _ = validate_ooc_scratch_dir(&self.resources)?;
        Ok(())
    }

    /// Computes the explicit `faer::Par` honoring `deterministic` and `thread_budget`.
    pub fn effective_par(&self) -> Par {
        if self.deterministic || self.thread_budget <= 1 {
            Par::Seq
        } else {
            Par::rayon(self.thread_budget)
        }
    }
}

/// Returns the static `PluginDescriptor` for `solver.faer_llt` per §3.1.
pub fn faer_llt_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_FAER_LLT_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Sparse direct Cholesky (LL^T) linear solver backed by faer 0.24 (AMD ordering, SPD symmetric systems only)",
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
            "symmetry_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 },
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
        SOLVER_FAER_LLT_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric],
        supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
        supports_partial_pivoting: false,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::None,
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: false,
    });
    desc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SymbolicCacheKey {
    pattern_version: PatternVersion,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    supernodal_mode: SupernodalMode,
}

struct CachedSymbolic {
    pattern_version: PatternVersion,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    supernodal_mode: SupernodalMode,
    input_pattern: SparsityPattern,
    /// Extracted lower-triangle pattern when input storage is `MatrixStorage::General`.
    /// `None` for `SymmetricLower` and `SymmetricUpper` (zero-copy directly into `faer`).
    lower_pattern: Option<SparsityPattern>,
    /// `None` only for empty `0x0` matrices.
    faer_symbolic: Option<Arc<SymbolicCholesky<usize>>>,
    factorize_uses: AtomicUsize,
}

impl CachedSymbolic {
    fn faer_side(&self) -> Side {
        match self.input_pattern.storage() {
            MatrixStorage::SymmetricLower | MatrixStorage::General => Side::Lower,
            MatrixStorage::SymmetricUpper => Side::Upper,
        }
    }
}

/// Reusable symbolic Cholesky analysis handle produced by `FaerLltSolver::analyze`.
pub struct FaerSymbolicFactor {
    inner: Arc<CachedSymbolic>,
}

impl FaerSymbolicFactor {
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

impl SymbolicFactor for FaerSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.inner.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_FAER_LLT_ID
    }
}

/// Reusable numeric Cholesky (`LL^T`) factorization handle produced by `FaerLltSolver::factorize`.
pub struct FaerNumericFactor {
    numeric_version: NumericVersion,
    symbolic: Option<Arc<SymbolicCholesky<usize>>>,
    l_values: Vec<f64>,
    matrix: CscMatrix,
    par: Par,
    symbolic_reused: bool,
    last_stats: Mutex<Option<SolveStats>>,
}

impl FaerNumericFactor {
    /// Returns the dimension `n` of the factorized `n x n` system.
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Returns `true` if the underlying symbolic factorization was reused from an earlier
    /// factorization on the same `PatternVersion` and solver configuration.
    pub fn symbolic_reused(&self) -> bool {
        self.symbolic_reused
    }

    /// Returns the `SolveStats` computed during the most recent `solve` or `solve_multi` call.
    pub fn last_solve_stats(&self) -> Option<SolveStats> {
        self.last_stats
            .lock()
            .ok()
            .and_then(|guard| *guard)
    }

    /// Solves `A x = rhs` and returns structured `SolveStats` including §7.2 backward error.
    pub fn solve_with_stats(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<SolveStats> {
        let n = self.matrix.nrows();
        if rhs.len() != n || out.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FaerLltSolver solve dimension mismatch: matrix is {}x{}, rhs len {}, out len {}",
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

        let sym = self.symbolic.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Missing symbolic Cholesky factor for non-empty matrix",
            )
        })?;

        out.copy_from_slice(rhs);
        let req = sym.solve_in_place_scratch::<f64>(1, self.par);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        let llt_ref = LltRef::new(sym.as_ref(), &self.l_values);
        let rhs_mat = MatMut::from_column_major_slice_mut(out, n, 1);
        llt_ref.solve_in_place_with_conj(Conj::No, rhs_mat, self.par, stack);

        if let Some((idx, &v)) = out.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "Non-finite solution entry ({}) produced by '{}' at index {}",
                    v, SOLVER_FAER_LLT_ID, idx
                ),
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID)
            .with_context_usize("index", idx));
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

    /// Solves `A X = B` for multiple RHS columns simultaneously in a single triangular solve,
    /// returning per-column `SolveStats` (and recording the worst-case backward error in
    /// `last_solve_stats()`).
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

        let sym = self.symbolic.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Missing symbolic Cholesky factor for non-empty matrix",
            )
        })?;

        // Pack all RHS columns into a single column-major dense buffer for batched triangular solve.
        let mut work = vec![0.0; n * nrhs];
        for (col_idx, rhs) in rhs_cols.iter().enumerate() {
            work[col_idx * n..(col_idx + 1) * n].copy_from_slice(rhs);
        }

        let req = sym.solve_in_place_scratch::<f64>(nrhs, self.par);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        let llt_ref = LltRef::new(sym.as_ref(), &self.l_values);
        let rhs_mat = MatMut::from_column_major_slice_mut(&mut work, n, nrhs);
        llt_ref.solve_in_place_with_conj(Conj::No, rhs_mat, self.par, stack);

        let mut per_col_stats = Vec::with_capacity(nrhs);
        let mut max_berr = 0.0_f64;

        for col_idx in 0..nrhs {
            let col_slice = &work[col_idx * n..(col_idx + 1) * n];
            if let Some((row_idx, &v)) = col_slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "Non-finite solution entry ({}) produced by '{}' at column {}, index {}",
                        v, SOLVER_FAER_LLT_ID, col_idx, row_idx
                    ),
                )
                .with_context_str("backend", SOLVER_FAER_LLT_ID)
                .with_context_usize("column", col_idx)
                .with_context_usize("index", row_idx));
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

impl NumericFactor for FaerNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_FAER_LLT_ID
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

/// Three-stage sparse direct Cholesky (`LL^T`) linear solver backed by `faer 0.24.4`.
///
/// Caches symbolic factorizations keyed by `(PatternVersion, SolverConfigVersion, config_epoch)`
/// so multiple numeric updates sharing the same sparsity pattern reuse AMD ordering and
/// elimination-tree analysis without recomputation.
pub struct FaerLltSolver {
    config: FaerLltConfig,
    config_version: Option<SolverConfigVersion>,
    config_epoch: u64,
    symbolic_cache: RwLock<HashMap<SymbolicCacheKey, Arc<CachedSymbolic>>>,
    symbolic_analyze_count: AtomicUsize,
    symbolic_reuse_count: AtomicUsize,
    factorize_count: AtomicUsize,
}

impl Default for FaerLltSolver {
    fn default() -> Self {
        Self::new(FaerLltConfig::default()).expect("default FaerLltConfig is valid")
    }
}

impl FaerLltSolver {
    /// Creates a new `FaerLltSolver` after validating configuration parameters.
    pub fn new(config: FaerLltConfig) -> KernelResult<Self> {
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

    /// Pins an explicit `SolverConfigVersion` to this solver instance.
    ///
    /// Symbolic factorizations are reused only when both `PatternVersion` and
    /// `SolverConfigVersion` match.
    pub fn with_config_version(mut self, version: SolverConfigVersion) -> Self {
        self.config_version = Some(version);
        self
    }

    /// Updates the pinned `SolverConfigVersion`. Changing it prevents reuse of symbolic
    /// factorizations analyzed under a different `SolverConfigVersion`.
    pub fn set_config_version(&mut self, version: SolverConfigVersion) {
        self.config_version = Some(version);
    }

    /// Updates solver configuration; bumps internal `config_epoch` when symbolic-affecting
    /// options change so stale symbolic handles are not silently reused.
    pub fn set_config(&mut self, config: FaerLltConfig) -> KernelResult<()> {
        config.validate()?;
        if config.supernodal_mode != self.config.supernodal_mode {
            self.config_epoch += 1;
        }
        self.config = config;
        Ok(())
    }

    pub fn config(&self) -> &FaerLltConfig {
        &self.config
    }

    pub fn config_version(&self) -> Option<SolverConfigVersion> {
        self.config_version
    }

    /// Number of times `factorize_symbolic_cholesky` was actually executed.
    pub fn symbolic_analyze_count(&self) -> usize {
        self.symbolic_analyze_count.load(Ordering::Acquire)
    }

    /// Number of symbolic reuse hits across `analyze` cache hits and subsequent `factorize` calls.
    pub fn symbolic_reuse_count(&self) -> usize {
        self.symbolic_reuse_count.load(Ordering::Acquire)
    }

    /// Total number of completed numeric factorizations.
    pub fn factorize_count(&self) -> usize {
        self.factorize_count.load(Ordering::Acquire)
    }

    fn cache_key(&self, pattern_version: PatternVersion) -> SymbolicCacheKey {
        SymbolicCacheKey {
            pattern_version,
            config_version: self.config_version,
            config_epoch: self.config_epoch,
            supernodal_mode: self.config.supernodal_mode,
        }
    }

    /// Concrete typed variant of `LinearSolver::analyze`.
    pub fn analyze_typed(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<FaerSymbolicFactor> {
        validate_pattern_for_llt(pattern)?;

        let key = self.cache_key(pattern_version);
        if let Ok(cache) = self.symbolic_cache.read() {
            if let Some(existing) = cache.get(&key) {
                if existing.input_pattern != *pattern {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PASS,
                        ErrorCode::VERSION_MISMATCH,
                        format!(
                            "SparsityPattern structure changed without bumping PatternVersion ({})",
                            pattern_version.id
                        ),
                    ));
                }
                self.symbolic_reuse_count.fetch_add(1, Ordering::AcqRel);
                return Ok(FaerSymbolicFactor {
                    inner: Arc::clone(existing),
                });
            }
        }

        let n = pattern.nrows();
        let (lower_pattern, faer_symbolic) = if n == 0 {
            (None, None)
        } else {
            let mut params = CholeskySymbolicParams::default();
            params.supernodal_flop_ratio_threshold = self.config.supernodal_mode.threshold();

            match pattern.storage() {
                MatrixStorage::SymmetricLower => {
                    let sym_ref = SymbolicSparseColMatRef::new_checked(
                        n,
                        n,
                        pattern.col_ptrs(),
                        None,
                        pattern.row_indices(),
                    );
                    // Strictly use SymmetricOrdering::Amd (NEVER Identity with Side::Lower).
                    let sym = factorize_symbolic_cholesky(
                        sym_ref,
                        Side::Lower,
                        SymmetricOrdering::Amd,
                        params,
                    )
                    .map_err(|e| {
                        DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            format!("faer symbolic Cholesky failed: {:?}", e),
                        )
                        .with_context_str("backend", SOLVER_FAER_LLT_ID)
                    })?;
                    (None, Some(Arc::new(sym)))
                }
                MatrixStorage::SymmetricUpper => {
                    let sym_ref = SymbolicSparseColMatRef::new_checked(
                        n,
                        n,
                        pattern.col_ptrs(),
                        None,
                        pattern.row_indices(),
                    );
                    let sym = factorize_symbolic_cholesky(
                        sym_ref,
                        Side::Upper,
                        SymmetricOrdering::Amd,
                        params,
                    )
                    .map_err(|e| {
                        DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            format!("faer symbolic Cholesky failed: {:?}", e),
                        )
                        .with_context_str("backend", SOLVER_FAER_LLT_ID)
                    })?;
                    (None, Some(Arc::new(sym)))
                }
                MatrixStorage::General => {
                    let lower_pat = extract_lower_pattern_from_general(pattern)?;
                    let sym_ref = SymbolicSparseColMatRef::new_checked(
                        n,
                        n,
                        lower_pat.col_ptrs(),
                        None,
                        lower_pat.row_indices(),
                    );
                    // Strictly use SymmetricOrdering::Amd with Side::Lower.
                    let sym = factorize_symbolic_cholesky(
                        sym_ref,
                        Side::Lower,
                        SymmetricOrdering::Amd,
                        params,
                    )
                    .map_err(|e| {
                        DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            format!("faer symbolic Cholesky failed: {:?}", e),
                        )
                        .with_context_str("backend", SOLVER_FAER_LLT_ID)
                    })?;
                    (Some(lower_pat), Some(Arc::new(sym)))
                }
            }
        };

        self.symbolic_analyze_count.fetch_add(1, Ordering::AcqRel);

        let entry = Arc::new(CachedSymbolic {
            pattern_version,
            config_version: self.config_version,
            config_epoch: self.config_epoch,
            supernodal_mode: self.config.supernodal_mode,
            input_pattern: pattern.clone(),
            lower_pattern,
            faer_symbolic,
            factorize_uses: AtomicUsize::new(0),
        });

        if let Ok(mut cache) = self.symbolic_cache.write() {
            cache.insert(key, Arc::clone(&entry));
        }

        Ok(FaerSymbolicFactor { inner: entry })
    }

    /// Concrete typed variant of `LinearSolver::factorize`.
    pub fn factorize_typed(
        &self,
        symbolic: &FaerSymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<FaerNumericFactor> {
        if symbolic.inner.config_version != self.config_version
            || symbolic.inner.config_epoch != self.config_epoch
            || symbolic.inner.supernodal_mode != self.config.supernodal_mode
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "SymbolicFactor SolverConfigVersion or solver configuration does not match current FaerLltSolver; re-run analyze",
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID));
        }
        self.factorize_with_cached(&symbolic.inner, matrix, numeric_version)
    }

    fn factorize_with_cached(
        &self,
        cached: &CachedSymbolic,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<FaerNumericFactor> {
        if numeric_version.pattern_id != cached.pattern_version.id {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "NumericVersion pattern_id ({}) does not match SymbolicFactor PatternVersion ({})",
                    numeric_version.pattern_id, cached.pattern_version.id
                ),
            )
            .with_context_u64("numeric_pattern_id", numeric_version.pattern_id)
            .with_context_u64("symbolic_pattern_id", cached.pattern_version.id));
        }

        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "FaerLltSolver supports CPU only, got {:?}",
                    matrix.device()
                ),
            ));
        }

        // Verify matrix structure matches the analyzed sparsity pattern.
        if matrix.pattern() != cached.input_pattern {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "Matrix sparsity pattern or storage does not match analyzed SymbolicFactor",
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID));
        }

        // Reject any NaN / Inf matrix entries before touching faer.
        if let Some((idx, &v)) = matrix.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite matrix entry ({}) at CSC value index {}", v, idx),
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID)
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
            return Ok(FaerNumericFactor {
                numeric_version,
                symbolic: None,
                l_values: Vec::new(),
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
                "Cached symbolic Cholesky factor missing for non-empty matrix",
            )
        })?;

        let side = cached.faer_side();
        let mut l_values = vec![0.0_f64; sym.len_val()];
        let req = sym.factorize_numeric_llt_scratch::<f64>(par, Default::default());
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

        let factor_result = match matrix.storage() {
            MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper => {
                let sym_ref = SymbolicSparseColMatRef::new_checked(
                    n,
                    n,
                    matrix.col_ptrs(),
                    None,
                    matrix.row_indices(),
                );
                let mat_ref = SparseColMatRef::new(sym_ref, matrix.values());
                sym.factorize_numeric_llt(
                    &mut l_values,
                    mat_ref,
                    side,
                    LltRegularization::default(),
                    par,
                    stack,
                    Default::default(),
                )
                .map(|_| ())
            }
            MatrixStorage::General => {
                let lower_pat = cached.lower_pattern.as_ref().ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        "Missing lower-triangle pattern for General matrix",
                    )
                })?;
                let lower_vals =
                    extract_and_verify_symmetric_lower(matrix, lower_pat, self.config.symmetry_tol)?;
                let sym_ref = SymbolicSparseColMatRef::new_checked(
                    n,
                    n,
                    lower_pat.col_ptrs(),
                    None,
                    lower_pat.row_indices(),
                );
                let mat_ref = SparseColMatRef::new(sym_ref, &lower_vals);
                sym.factorize_numeric_llt(
                    &mut l_values,
                    mat_ref,
                    Side::Lower,
                    LltRegularization::default(),
                    par,
                    stack,
                    Default::default(),
                )
                .map(|_| ())
            }
        };

        if let Err(err) = factor_result {
            return Err(map_faer_llt_error(err, sym.as_ref(), matrix));
        }

        if let Some((idx, &v)) = l_values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "Non-finite Cholesky factor entry ({}) produced by '{}' at L value index {}",
                    v, SOLVER_FAER_LLT_ID, idx
                ),
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID)
            .with_context_usize("factor_value_index", idx));
        }

        let prev_uses = cached.factorize_uses.fetch_add(1, Ordering::AcqRel);
        let symbolic_reused = prev_uses > 0;
        if symbolic_reused {
            self.symbolic_reuse_count.fetch_add(1, Ordering::AcqRel);
        }
        self.factorize_count.fetch_add(1, Ordering::AcqRel);

        Ok(FaerNumericFactor {
            numeric_version,
            symbolic: Some(Arc::clone(sym)),
            l_values,
            matrix: matrix.clone(),
            par,
            symbolic_reused,
            last_stats: Mutex::new(None),
        })
    }
}

impl LinearSolver for FaerLltSolver {
    fn symbolic_analyze_count(&self) -> Option<usize> {
        Some(self.symbolic_analyze_count())
    }

    fn descriptor(&self) -> PluginDescriptor {
        let mut desc = faer_llt_descriptor();
        desc.deterministic = self.config.deterministic || self.config.thread_budget <= 1;
        desc
    }

    fn analyze(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<Box<dyn SymbolicFactor>> {
        let sym = self.analyze_typed(pattern, pattern_version)?;
        Ok(Box::new(sym))
    }

    fn factorize(
        &self,
        symbolic: &dyn SymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<Box<dyn NumericFactor>> {
        if symbolic.backend_id() != SOLVER_FAER_LLT_ID {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "SymbolicFactor belongs to backend '{}', incompatible with '{}'",
                    symbolic.backend_id(),
                    SOLVER_FAER_LLT_ID
                ),
            )
            .with_context_str("symbolic_backend", symbolic.backend_id())
            .with_context_str("solver_backend", SOLVER_FAER_LLT_ID));
        }

        let key = self.cache_key(symbolic.pattern_version());
        let cached = {
            let cache = self.symbolic_cache.read().map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "FaerLltSolver symbolic cache lock poisoned",
                )
            })?;
            cache.get(&key).cloned()
        };

        let cached = cached.ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "No cached symbolic analysis for PatternVersion {} under current SolverConfigVersion/config; re-run analyze",
                    symbolic.pattern_version().id
                ),
            )
            .with_context_str("backend", SOLVER_FAER_LLT_ID)
            .with_context_u64("pattern_version_id", symbolic.pattern_version().id)
        })?;

        let fac = self.factorize_with_cached(&cached, matrix, numeric_version)?;
        Ok(Box::new(fac))
    }
}

fn validate_pattern_for_llt(pattern: &SparsityPattern) -> KernelResult<()> {
    if pattern.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!(
                "FaerLltSolver supports CPU only, got {:?}",
                pattern.device()
            ),
        ));
    }
    if pattern.nrows() != pattern.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "FaerLltSolver requires a square matrix, got {}x{}",
                pattern.nrows(),
                pattern.ncols()
            ),
        ));
    }
    Ok(())
}

/// Extracts the lower-triangle (`row >= col`) sparsity pattern of the symmetric union
/// `pattern U pattern^T` from a square `MatrixStorage::General` pattern.
fn extract_lower_pattern_from_general(pattern: &SparsityPattern) -> KernelResult<SparsityPattern> {
    let n = pattern.nrows();
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];
    for j in 0..n {
        for &r in &pattern.row_indices()[pattern.col_ptrs()[j]..pattern.col_ptrs()[j + 1]] {
            if r >= j {
                cols[j].push(r);
            } else {
                cols[r].push(j);
            }
        }
    }

    let mut col_ptrs = Vec::with_capacity(n + 1);
    col_ptrs.push(0usize);
    let mut row_indices = Vec::new();
    for col in &mut cols {
        col.sort_unstable();
        col.dedup();
        row_indices.extend_from_slice(col);
        col_ptrs.push(row_indices.len());
    }

    SparsityPattern::try_new(
        n,
        n,
        MatrixStorage::SymmetricLower,
        pattern.device(),
        col_ptrs,
        row_indices,
    )
}

fn lookup_csc_value(matrix: &CscMatrix, row: usize, col: usize) -> f64 {
    let start = matrix.col_ptrs()[col];
    let end = matrix.col_ptrs()[col + 1];
    let rows = &matrix.row_indices()[start..end];
    match rows.binary_search(&row) {
        Ok(offset) => matrix.values()[start + offset],
        Err(_) => 0.0,
    }
}

/// Verifies numerical symmetry of a `MatrixStorage::General` matrix within `sym_tol`
/// and extracts the lower-triangle values corresponding to `lower_pattern`.
fn extract_and_verify_symmetric_lower(
    matrix: &CscMatrix,
    lower_pattern: &SparsityPattern,
    sym_tol: f64,
) -> KernelResult<Vec<f64>> {
    let n = matrix.nrows();
    let mut lower_values = Vec::with_capacity(lower_pattern.nnz());

    for j in 0..n {
        let start = lower_pattern.col_ptrs()[j];
        let end = lower_pattern.col_ptrs()[j + 1];
        for &r in &lower_pattern.row_indices()[start..end] {
            if r == j {
                lower_values.push(lookup_csc_value(matrix, r, j));
            } else {
                let a_rj = lookup_csc_value(matrix, r, j);
                let a_jr = lookup_csc_value(matrix, j, r);
                let diff = (a_rj - a_jr).abs();
                let scale = 1.0 + a_rj.abs().max(a_jr.abs());
                if diff > sym_tol * scale {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::CAPABILITY_MISMATCH,
                        format!(
                            "General matrix failed symmetry check for '{}' at ({}, {}): A_ij={} vs A_ji={} (diff={}, tol={})",
                            SOLVER_FAER_LLT_ID, r, j, a_rj, a_jr, diff, sym_tol
                        ),
                    )
                    .with_context_str("backend", SOLVER_FAER_LLT_ID)
                    .with_context_usize("row", r)
                    .with_context_usize("col", j)
                    .with_context_f64("a_ij", a_rj)
                    .with_context_f64("a_ji", a_jr)
                    .with_context_f64("diff", diff)
                    .with_suggestion(
                        Suggestion::new(
                            "use_plugin",
                            "Switch to general LU solver 'solver.faer_lu' for unsymmetric matrices",
                        )
                        .with_slot(LINEAR_SOLVER_SLOT)
                        .with_plugin("solver.faer_lu"),
                    ));
                }
                lower_values.push(0.5 * (a_rj + a_jr));
            }
        }
    }

    Ok(lower_values)
}

fn map_faer_llt_error(
    err: DenseLltError,
    symbolic: &SymbolicCholesky<usize>,
    matrix: &CscMatrix,
) -> DiagnosticError {
    match err {
        DenseLltError::NonPositivePivot { index } => {
            let n = matrix.nrows();
            // Simplicial sparse Cholesky in faer 0.24 reports 1-based pivot index (`k + 1`),
            // while supernodal dense block Cholesky reports 0-based pivot index (`index + s_start`).
            let perm_index = match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => index.saturating_sub(1),
                SymbolicCholeskyRaw::Supernodal(_) => index,
            };
            let orig_dof = symbolic
                .perm()
                .and_then(|perm| perm.arrays().0.get(perm_index).copied())
                .unwrap_or(perm_index);
            let diag_val = if orig_dof < n {
                lookup_csc_value(matrix, orig_dof, orig_dof)
            } else {
                0.0
            };

            let mut entity_context = BTreeMap::new();
            entity_context.insert(
                "faer_error".to_string(),
                serde_json::Value::String("NonPositivePivot".to_string()),
            );
            entity_context.insert("faer_pivot_index".to_string(), serde_json::json!(index));
            entity_context.insert("permuted_index".to_string(), serde_json::json!(perm_index));
            entity_context.insert("original_dof".to_string(), serde_json::json!(orig_dof));
            entity_context.insert(
                "ordering".to_string(),
                serde_json::Value::String("amd".to_string()),
            );

            RuntimeNumericalDiagnostic::NotPositiveDefinite {
                backend: SOLVER_FAER_LLT_ID.to_string(),
                index: orig_dof,
                value: diag_val,
                entity_context,
            }
            .into_diagnostic_error()
            .with_suggestion(
                Suggestion::new(
                    "use_plugin",
                    "Matrix is not symmetric positive definite; switch to partial-pivoting LU ('solver.faer_lu') for indefinite or saddle-point systems",
                )
                .with_slot(LINEAR_SOLVER_SLOT)
                .with_plugin("solver.faer_lu"),
            )
        }
    }
}
