//! Sparse direct LU linear solver adapter backed by SuperLU (`solver.superlu`, BSD-3-Clause).
//!
//! Strictly quarantined behind Cargo feature `backend-superlu`.
//!
//! ## Safety & Numerical Invariants
//! - Accepts `MatrixStorage::General` ONLY (rejects `SymmetricLower`/`SymmetricUpper` with
//!   `CAPABILITY_MISMATCH` and suggests inserting `pass.expand_symmetry`).
//! - Operates directly on native 0-based CSC (`SLU_NC`), zero matrix transpose overhead.
//! - Isolates SuperLU struct layouts (`SuperMatrix`, `superlu_options_t`, `SuperLUStat_t`,
//!   `GlobalLU_t`) on the C side (`src/superlu_bridge.c`).
//! - Reuses `MMD_AT_PLUS_A` column ordering `perm_c` and elimination tree `etree` across
//!   factorizations of the same sparsity pattern.

use std::collections::BTreeSet;
use std::ffi::{c_double, c_int};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

use crate::passes::PASS_EXPAND_SYMMETRY_ID;

const LINEAR_SOLVER_SLOT: &str = "linear_solver";

/// Canonical plugin identifier for the BSD-3-Clause SuperLU direct solver (`backend-superlu`).
pub const SOLVER_SUPERLU_ID: &str = "solver.superlu";

#[repr(C)]
struct RsSuperluSymbolic {
    _opaque: [u8; 0],
}

#[repr(C)]
struct RsSuperluNumeric {
    _opaque: [u8; 0],
}

extern "C" {
    fn rs_superlu_analyze(
        n: c_int,
        nnz: c_int,
        col_ptrs: *const c_int,
        row_indices: *const c_int,
    ) -> *mut RsSuperluSymbolic;
    fn rs_superlu_destroy_symbolic(sym: *mut RsSuperluSymbolic);
    fn rs_superlu_factor(
        sym: *const RsSuperluSymbolic,
        values: *const c_double,
        out_num: *mut *mut RsSuperluNumeric,
    ) -> c_int;
    fn rs_superlu_solve(num: *mut RsSuperluNumeric, rhs_and_out: *mut c_double) -> c_int;
    fn rs_superlu_destroy_numeric(num: *mut RsSuperluNumeric);
}

/// Returns the static `PluginDescriptor` for `solver.superlu`.
pub fn descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_SUPERLU_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Sparse direct supernodal LU solver backed by SuperLU (BSD-3-Clause; native 0-based CSC)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    });
    desc.provides = vec![
        LINEAR_SOLVER_SLOT.to_string(),
        SOLVER_SUPERLU_ID.to_string(),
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

struct OwnedSymbolic {
    raw: Option<NonNull<RsSuperluSymbolic>>,
}

// SAFETY: `RsSuperluSymbolic` is read-only after `rs_superlu_analyze` and freed once in `Drop`.
unsafe impl Send for OwnedSymbolic {}
unsafe impl Sync for OwnedSymbolic {}

impl Drop for OwnedSymbolic {
    fn drop(&mut self) {
        if let Some(p) = self.raw.take() {
            // SAFETY: Allocated by `rs_superlu_analyze`.
            unsafe { rs_superlu_destroy_symbolic(p.as_ptr()) };
        }
    }
}

/// Reusable SuperLU symbolic ordering handle (`perm_c`, `etree`).
pub struct SuperluSymbolicFactor {
    pattern_version: PatternVersion,
    pattern: SparsityPattern,
    owned: Arc<OwnedSymbolic>,
}

impl SymbolicFactor for SuperluSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_SUPERLU_ID
    }
}

struct OwnedNumeric {
    raw: Option<NonNull<RsSuperluNumeric>>,
}

// SAFETY: Guarded by a `Mutex` inside `SuperluNumericFactor` and freed once in `Drop`.
unsafe impl Send for OwnedNumeric {}

impl Drop for OwnedNumeric {
    fn drop(&mut self) {
        if let Some(p) = self.raw.take() {
            // SAFETY: Allocated by `rs_superlu_factor`.
            unsafe { rs_superlu_destroy_numeric(p.as_ptr()) };
        }
    }
}

/// Reusable SuperLU numeric LU factorization handle (`L`, `U`, `perm_c`, `perm_r`).
pub struct SuperluNumericFactor {
    numeric_version: NumericVersion,
    n: usize,
    owned: Mutex<OwnedNumeric>,
}

impl NumericFactor for SuperluNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_SUPERLU_ID
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "SuperLU solve length mismatch: rhs={}, out={}, expected={}",
                    rhs.len(),
                    out.len(),
                    self.n
                ),
            ));
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in RHS passed to solver.superlu",
            ));
        }
        if self.n == 0 {
            return Ok(());
        }
        out.copy_from_slice(rhs);
        let guard = self.owned.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "SuperLU numeric factor mutex poisoned",
            )
        })?;
        let ptr = guard.raw.ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "SuperLU numeric factor handle missing",
            )
        })?;
        // SAFETY: `ptr` is a live `RsSuperluNumeric` matching `out.len() == self.n`.
        let info = unsafe { rs_superlu_solve(ptr.as_ptr(), out.as_mut_ptr()) };
        if info != 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("SuperLU triangular solve failed with info={info}"),
            )
            .with_context_i64("superlu_info", i64::from(info)));
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "SuperLU solve produced non-finite output",
            ));
        }
        Ok(())
    }
}

/// BSD-3-Clause SuperLU sparse direct LU solver plugin (`solver.superlu`).
#[derive(Default)]
pub struct SuperluSolver {
    analyze_count: AtomicUsize,
}

impl SuperluSolver {
    pub fn new() -> Self {
        Self::default()
    }
}

fn validate_storage(storage: MatrixStorage) -> KernelResult<()> {
    if storage != MatrixStorage::General {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!("solver.superlu requires MatrixStorage::General, got {storage:?}"),
        )
        .with_suggestion(
            Suggestion::new(
                "insert_pass",
                format!(
                    "Insert ExpandSymmetryPass to convert {storage:?} storage to General for '{SOLVER_SUPERLU_ID}'"
                ),
            )
            .with_plugin(PASS_EXPAND_SYMMETRY_ID),
        ));
    }
    Ok(())
}

impl LinearSolver for SuperluSolver {
    fn symbolic_analyze_count(&self) -> Option<usize> {
        Some(self.analyze_count.load(Ordering::Acquire))
    }

    fn descriptor(&self) -> PluginDescriptor {
        descriptor()
    }

    fn analyze(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<Box<dyn SymbolicFactor>> {
        validate_storage(pattern.storage())?;
        let n = pattern.nrows();
        if pattern.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "solver.superlu requires a square matrix, got {}x{}",
                    pattern.nrows(),
                    pattern.ncols()
                ),
            ));
        }
        let n_i32 = c_int::try_from(n).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("solver.superlu dimension n={n} exceeds c_int::MAX"),
            )
        })?;
        let nnz_i32 = c_int::try_from(pattern.nnz()).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("solver.superlu nnz={} exceeds c_int::MAX", pattern.nnz()),
            )
        })?;

        let raw = if n == 0 {
            None
        } else {
            let col_ptrs: Vec<c_int> = pattern.col_ptrs().iter().map(|&v| v as c_int).collect();
            let row_indices: Vec<c_int> = pattern.row_indices().iter().map(|&v| v as c_int).collect();
            let row_ptr = if row_indices.is_empty() {
                std::ptr::null()
            } else {
                row_indices.as_ptr()
            };
            // SAFETY: Valid CSC index slices matching `(n_i32, nnz_i32)`.
            let ptr = unsafe { rs_superlu_analyze(n_i32, nnz_i32, col_ptrs.as_ptr(), row_ptr) };
            let non_null = NonNull::new(ptr).ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "SuperLU symbolic analysis failed to allocate ordering state",
                )
            })?;
            Some(non_null)
        };
        self.analyze_count.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(SuperluSymbolicFactor {
            pattern_version,
            pattern: pattern.clone(),
            owned: Arc::new(OwnedSymbolic { raw }),
        }))
    }

    fn factorize(
        &self,
        symbolic: &dyn SymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<Box<dyn NumericFactor>> {
        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!("solver.superlu supports CPU only, got {:?}", matrix.device()),
            ));
        }
        validate_storage(matrix.storage())?;
        let sym = (symbolic as &dyn std::any::Any)
            .downcast_ref::<SuperluSymbolicFactor>()
            .ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "SymbolicFactor from backend '{}' is incompatible with '{}'",
                        symbolic.backend_id(),
                        SOLVER_SUPERLU_ID
                    ),
                )
            })?;
        let n = sym.pattern.nrows();
        if matrix.nrows() != n || matrix.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Matrix dimension {}x{} != analyzed {}x{}",
                    matrix.nrows(),
                    matrix.ncols(),
                    n,
                    n
                ),
            ));
        }
        if matrix.col_ptrs() != sym.pattern.col_ptrs()
            || matrix.row_indices() != sym.pattern.row_indices()
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                "Matrix sparsity pattern does not match analyzed SuperLU SymbolicFactor",
            ));
        }
        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in matrix passed to solver.superlu",
            ));
        }
        if n == 0 {
            return Ok(Box::new(SuperluNumericFactor {
                numeric_version,
                n: 0,
                owned: Mutex::new(OwnedNumeric { raw: None }),
            }));
        }

        let sym_ptr = sym.owned.raw.ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "SuperLU symbolic handle missing for non-empty matrix",
            )
        })?;
        let vals_ptr = if matrix.values().is_empty() {
            std::ptr::null()
        } else {
            matrix.values().as_ptr()
        };
        let mut out_num: *mut RsSuperluNumeric = std::ptr::null_mut();
        // SAFETY: `sym_ptr` matches `matrix` sparsity pattern; `vals_ptr` has length `nnz`.
        let info = unsafe { rs_superlu_factor(sym_ptr.as_ptr(), vals_ptr, &mut out_num) };
        if info != 0 || out_num.is_null() {
            let detail = if info > 0 && (info as usize) <= n {
                format!("exact zero U-pivot at column {info} (singular matrix)")
            } else {
                format!("SuperLU dgstrf failure (info={info})")
            };
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("SuperLU factorization failed: {detail}"),
            )
            .with_context_i64("superlu_info", i64::from(info)));
        }

        Ok(Box::new(SuperluNumericFactor {
            numeric_version,
            n,
            owned: Mutex::new(OwnedNumeric {
                raw: NonNull::new(out_num),
            }),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kits::variational::system::linear_backward_error;

    fn pv(id: u64) -> PatternVersion {
        PatternVersion {
            id,
            parent: None,
            dof_layout_id: 1,
        }
    }

    fn nv(id: u64, pattern_id: u64) -> NumericVersion {
        NumericVersion {
            id,
            parent: None,
            pattern_id,
        }
    }

    #[test]
    fn superlu_solves_unsymmetric_saddle_and_reuses_symbolic_ordering() {
        let solver = SuperluSolver::new();

        let unsym = CscMatrix::from_triplets(
            4,
            4,
            MatrixStorage::General,
            &[
                (0, 0, 10.0),
                (0, 1, 7.0),
                (0, 3, -2.0),
                (1, 0, -1.0),
                (1, 1, 8.0),
                (1, 2, 5.0),
                (2, 1, -2.0),
                (2, 2, 9.0),
                (2, 3, 4.0),
                (3, 0, 3.0),
                (3, 2, -1.0),
                (3, 3, 11.0),
            ],
        )
        .unwrap();
        let sym = solver.analyze(&unsym.pattern(), pv(1)).unwrap();
        let fac1 = solver.factorize(sym.as_ref(), &unsym, nv(1, 1)).unwrap();
        let b = vec![1.0, 2.0, -3.0, 4.0];
        let mut x1 = vec![0.0; 4];
        fac1.solve(&b, &mut x1).unwrap();
        let berr1 = linear_backward_error(&unsym, &x1, &b).unwrap();
        assert!(berr1 < 1e-13, "SuperLU unsymmetric backward error: {berr1:e}");

        // Second factorization reuses symbolic ordering (analyze_count stays 1)
        let unsym2 = unsym
            .with_updated_values(unsym.values().iter().map(|v| v * 3.0).collect())
            .unwrap();
        let fac2 = solver.factorize(sym.as_ref(), &unsym2, nv(2, 1)).unwrap();
        let mut x2 = vec![0.0; 4];
        fac2.solve(&b, &mut x2).unwrap();
        assert_eq!(solver.symbolic_analyze_count(), Some(1));
        let berr2 = linear_backward_error(&unsym2, &x2, &b).unwrap();
        assert!(berr2 < 1e-13, "SuperLU reused backward error: {berr2:e}");

        // Indefinite saddle-point system [K C^T; C 0]
        let saddle = CscMatrix::from_triplets(
            4,
            4,
            MatrixStorage::General,
            &[
                (0, 0, 2.0),
                (0, 1, -1.0),
                (1, 0, -1.0),
                (1, 1, 2.0),
                (2, 2, 3.0),
                (0, 3, 1.0),
                (3, 0, 1.0),
                (2, 3, -1.0),
                (3, 2, -1.0),
            ],
        )
        .unwrap();
        let sym_s = solver.analyze(&saddle.pattern(), pv(2)).unwrap();
        let fac_s = solver.factorize(sym_s.as_ref(), &saddle, nv(3, 2)).unwrap();
        let rhs_s = vec![1.0, 2.0, 3.0, 0.5];
        let mut out_s = vec![0.0; 4];
        fac_s.solve(&rhs_s, &mut out_s).unwrap();
        let berr_s = linear_backward_error(&saddle, &out_s, &rhs_s).unwrap();
        assert!(berr_s < 1e-13, "SuperLU saddle backward error: {berr_s:e}");
    }

    #[test]
    fn superlu_rejects_singular_and_registers_in_catalog() {
        let catalog = crate::SolverCatalog::builtins().unwrap();
        assert_eq!(
            catalog.descriptor(SOLVER_SUPERLU_ID).unwrap().id,
            SOLVER_SUPERLU_ID
        );
        let solver = catalog
            .direct(SOLVER_SUPERLU_ID, crate::SolverOptions::new(true, 1))
            .unwrap();

        let singular = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::General,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
        )
        .unwrap();
        let sym = solver.analyze(&singular.pattern(), pv(1)).unwrap();
        let err = solver
            .factorize(sym.as_ref(), &singular, nv(1, 1))
            .err()
            .unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    }
}
