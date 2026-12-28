//! Runtime `dlopen` sparse direct LU solver plugin backed by SuiteSparse UMFPACK
//! (`solver.umfpack`, native 0-based CSC multifrontal LU).
//!
//! ## Zero GPL Build Dependency
//! This module contains 100% pure Apache-2.0 Rust and never links SuiteSparse/UMFPACK at
//! compile time. At runtime it loads the user-supplied `libumfpack.so` (via `UMFPACK_LIB_PATH`,
//! standard linker search paths, or explicit `UmfpackSolver::from_library_path`) via POSIX
//! `dlopen` and binds the stable pointer-only `umfpack_di_*` C ABI.

use std::collections::BTreeSet;
use std::ffi::{c_double, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

use crate::dynlib::DynLib;
use crate::passes::PASS_EXPAND_SYMMETRY_ID;

const LINEAR_SOLVER_SLOT: &str = "linear_solver";

/// Canonical plugin identifier for runtime-loaded SuiteSparse UMFPACK.
pub const SOLVER_UMFPACK_ID: &str = "solver.umfpack";

/// Environment variable overriding the path to `libumfpack.so`.
pub const UMFPACK_LIB_PATH_ENV: &str = "UMFPACK_LIB_PATH";

const UMFPACK_CONTROL_LEN: usize = 20;
const UMFPACK_INFO_LEN: usize = 90;
const UMFPACK_A: c_int = 0;
const UMFPACK_OK: c_int = 0;
const UMFPACK_WARNING_SINGULAR_MATRIX: c_int = 1;

type UmfpackDefaultsFn = unsafe extern "C" fn(control: *mut c_double);
type UmfpackSymbolicFn = unsafe extern "C" fn(
    n_row: c_int,
    n_col: c_int,
    ap: *const c_int,
    ai: *const c_int,
    ax: *const c_double,
    symbolic: *mut *mut c_void,
    control: *const c_double,
    info: *mut c_double,
) -> c_int;
type UmfpackNumericFn = unsafe extern "C" fn(
    ap: *const c_int,
    ai: *const c_int,
    ax: *const c_double,
    symbolic: *mut c_void,
    numeric: *mut *mut c_void,
    control: *const c_double,
    info: *mut c_double,
) -> c_int;
type UmfpackSolveFn = unsafe extern "C" fn(
    sys: c_int,
    ap: *const c_int,
    ai: *const c_int,
    ax: *const c_double,
    x: *mut c_double,
    b: *const c_double,
    numeric: *mut c_void,
    control: *const c_double,
    info: *mut c_double,
) -> c_int;
type UmfpackFreeFn = unsafe extern "C" fn(obj: *mut *mut c_void);

struct UmfpackApi {
    _lib: Arc<DynLib>,
    defaults: UmfpackDefaultsFn,
    symbolic: UmfpackSymbolicFn,
    numeric: UmfpackNumericFn,
    solve: UmfpackSolveFn,
    free_symbolic: UmfpackFreeFn,
    free_numeric: UmfpackFreeFn,
}

impl UmfpackApi {
    fn from_lib(lib: Arc<DynLib>) -> KernelResult<Arc<Self>> {
        let p_def = lib.symbol_raw("umfpack_di_defaults")?;
        let p_sym = lib.symbol_raw("umfpack_di_symbolic")?;
        let p_num = lib.symbol_raw("umfpack_di_numeric")?;
        let p_sol = lib.symbol_raw("umfpack_di_solve")?;
        let p_fsym = lib.symbol_raw("umfpack_di_free_symbolic")?;
        let p_fnum = lib.symbol_raw("umfpack_di_free_numeric")?;
        // SAFETY: Signatures match SuiteSparse `umfpack.h` `umfpack_di_*` C ABI.
        Ok(Arc::new(Self {
            _lib: lib,
            defaults: unsafe { std::mem::transmute(p_def) },
            symbolic: unsafe { std::mem::transmute(p_sym) },
            numeric: unsafe { std::mem::transmute(p_num) },
            solve: unsafe { std::mem::transmute(p_sol) },
            free_symbolic: unsafe { std::mem::transmute(p_fsym) },
            free_numeric: unsafe { std::mem::transmute(p_fnum) },
        }))
    }

    fn load_default() -> KernelResult<Arc<Self>> {
        if let Ok(val) = std::env::var(UMFPACK_LIB_PATH_ENV) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Self::from_lib(DynLib::open_path(Path::new(trimmed), false)?);
            }
        }
        static CACHED: OnceLock<Arc<UmfpackApi>> = OnceLock::new();
        if let Some(api) = CACHED.get() {
            return Ok(Arc::clone(api));
        }
        let mut extra = Vec::new();
        if let Ok(conda) = std::env::var("CONDA_PREFIX") {
            extra.push(PathBuf::from(&conda).join("lib/libumfpack.so.6"));
            extra.push(PathBuf::from(&conda).join("lib/libumfpack.so"));
        }
        let lib = DynLib::open_candidates(
            UMFPACK_LIB_PATH_ENV,
            &[
                "libumfpack.so.6",
                "libumfpack.so.5",
                "libumfpack.so",
                "/usr/lib/x86_64-linux-gnu/libumfpack.so.6",
                "/usr/lib/x86_64-linux-gnu/libumfpack.so",
            ],
            &extra,
            false,
        )?;
        let api = Self::from_lib(lib)?;
        let _ = CACHED.set(Arc::clone(&api));
        Ok(api)
    }

    fn load_path(path: &Path) -> KernelResult<Arc<Self>> {
        Self::from_lib(DynLib::open_path(path, false)?)
    }
}

/// Returns the static `PluginDescriptor` for `solver.umfpack`.
pub fn descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_UMFPACK_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Runtime-loaded SuiteSparse UMFPACK multifrontal sparse LU direct solver (dlopen libumfpack, zero GPL link dep)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    });
    desc.provides = vec![
        LINEAR_SOLVER_SLOT.to_string(),
        SOLVER_UMFPACK_ID.to_string(),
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

/// Reusable UMFPACK symbolic handle (`umfpack_di_symbolic`).
pub struct UmfpackSymbolicFactor {
    api: Arc<UmfpackApi>,
    pattern_version: PatternVersion,
    pattern: SparsityPattern,
    ap: Vec<c_int>,
    ai: Vec<c_int>,
    raw: *mut c_void,
}

// SAFETY: UMFPACK `Symbolic` object is read-only after `umfpack_di_symbolic` and freed only in `Drop`.
unsafe impl Send for UmfpackSymbolicFactor {}
unsafe impl Sync for UmfpackSymbolicFactor {}

impl Drop for UmfpackSymbolicFactor {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `umfpack_di_symbolic`.
            unsafe {
                (self.api.free_symbolic)(&mut self.raw);
            }
        }
    }
}

impl SymbolicFactor for UmfpackSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_UMFPACK_ID
    }
}

/// Reusable UMFPACK numeric LU handle (`umfpack_di_numeric`).
pub struct UmfpackNumericFactor {
    api: Arc<UmfpackApi>,
    numeric_version: NumericVersion,
    n: usize,
    ap: Vec<c_int>,
    ai: Vec<c_int>,
    ax: Vec<c_double>,
    raw: *mut c_void,
}

// SAFETY: UMFPACK `Numeric` object is read-only during `umfpack_di_solve` and freed only in `Drop`.
unsafe impl Send for UmfpackNumericFactor {}
unsafe impl Sync for UmfpackNumericFactor {}

impl Drop for UmfpackNumericFactor {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `umfpack_di_numeric`.
            unsafe {
                (self.api.free_numeric)(&mut self.raw);
            }
        }
    }
}

impl NumericFactor for UmfpackNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_UMFPACK_ID
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "UMFPACK solve length mismatch: rhs={}, out={}, expected={}",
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
                "Non-finite entry in RHS passed to solver.umfpack",
            ));
        }
        if self.n == 0 {
            return Ok(());
        }
        let mut control = [0.0_f64; UMFPACK_CONTROL_LEN];
        let mut info = [0.0_f64; UMFPACK_INFO_LEN];
        // SAFETY: All slices have verified lengths matching `self.n` and `self.raw` is live.
        let status = unsafe {
            (self.api.defaults)(control.as_mut_ptr());
            (self.api.solve)(
                UMFPACK_A,
                self.ap.as_ptr(),
                self.ai.as_ptr(),
                self.ax.as_ptr(),
                out.as_mut_ptr(),
                rhs.as_ptr(),
                self.raw,
                control.as_ptr(),
                info.as_mut_ptr(),
            )
        };
        if status != UMFPACK_OK {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("UMFPACK solve failed with status={status}"),
            )
            .with_context_i64("umfpack_status", i64::from(status)));
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "UMFPACK solve produced non-finite output",
            ));
        }
        Ok(())
    }
}

/// Runtime-loaded SuiteSparse UMFPACK sparse direct solver (`solver.umfpack`).
pub struct UmfpackSolver {
    api: Arc<UmfpackApi>,
    analyze_count: AtomicUsize,
}

impl UmfpackSolver {
    pub fn load_default() -> KernelResult<Self> {
        Ok(Self {
            api: UmfpackApi::load_default()?,
            analyze_count: AtomicUsize::new(0),
        })
    }

    pub fn from_library_path(path: &Path) -> KernelResult<Self> {
        Ok(Self {
            api: UmfpackApi::load_path(path)?,
            analyze_count: AtomicUsize::new(0),
        })
    }
}

fn validate_storage(storage: MatrixStorage) -> KernelResult<()> {
    if storage != MatrixStorage::General {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!("solver.umfpack requires MatrixStorage::General, got {storage:?}"),
        )
        .with_suggestion(
            Suggestion::new(
                "insert_pass",
                format!(
                    "Insert ExpandSymmetryPass to convert {storage:?} storage to General for '{SOLVER_UMFPACK_ID}'"
                ),
            )
            .with_plugin(PASS_EXPAND_SYMMETRY_ID),
        ));
    }
    Ok(())
}

impl LinearSolver for UmfpackSolver {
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
                    "solver.umfpack requires a square matrix, got {}x{}",
                    pattern.nrows(),
                    pattern.ncols()
                ),
            ));
        }
        let n_i32 = c_int::try_from(n).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("solver.umfpack dimension n={n} exceeds c_int::MAX"),
            )
        })?;
        let _ = c_int::try_from(pattern.nnz()).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("solver.umfpack nnz={} exceeds c_int::MAX", pattern.nnz()),
            )
        })?;

        let ap: Vec<c_int> = pattern.col_ptrs().iter().map(|&v| v as c_int).collect();
        let ai: Vec<c_int> = pattern.row_indices().iter().map(|&v| v as c_int).collect();
        let mut raw = std::ptr::null_mut();

        if n > 0 {
            let mut control = [0.0_f64; UMFPACK_CONTROL_LEN];
            let mut info = [0.0_f64; UMFPACK_INFO_LEN];
            // SAFETY: `ap`/`ai` are valid 0-based CSC arrays; `ax = NULL` requests symbolic-only analysis.
            let status = unsafe {
                (self.api.defaults)(control.as_mut_ptr());
                (self.api.symbolic)(
                    n_i32,
                    n_i32,
                    ap.as_ptr(),
                    ai.as_ptr(),
                    std::ptr::null(),
                    &mut raw,
                    control.as_ptr(),
                    info.as_mut_ptr(),
                )
            };
            if status != UMFPACK_OK || raw.is_null() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("UMFPACK symbolic analysis failed with status={status}"),
                )
                .with_context_i64("umfpack_status", i64::from(status)));
            }
        }
        self.analyze_count.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(UmfpackSymbolicFactor {
            api: Arc::clone(&self.api),
            pattern_version,
            pattern: pattern.clone(),
            ap,
            ai,
            raw,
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
                format!("solver.umfpack supports CPU only, got {:?}", matrix.device()),
            ));
        }
        validate_storage(matrix.storage())?;
        let sym = (symbolic as &dyn std::any::Any)
            .downcast_ref::<UmfpackSymbolicFactor>()
            .ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "SymbolicFactor from backend '{}' is incompatible with '{}'",
                        symbolic.backend_id(),
                        SOLVER_UMFPACK_ID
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
                "Matrix sparsity pattern does not match analyzed UMFPACK SymbolicFactor",
            ));
        }
        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in matrix passed to solver.umfpack",
            ));
        }
        let ax = matrix.values().to_vec();
        let mut raw = std::ptr::null_mut();
        if n > 0 {
            let mut control = [0.0_f64; UMFPACK_CONTROL_LEN];
            let mut info = [0.0_f64; UMFPACK_INFO_LEN];
            // SAFETY: `sym.raw` is a live UMFPACK symbolic handle matching `sym.ap`/`sym.ai`.
            let status = unsafe {
                (self.api.defaults)(control.as_mut_ptr());
                (self.api.numeric)(
                    sym.ap.as_ptr(),
                    sym.ai.as_ptr(),
                    ax.as_ptr(),
                    sym.raw,
                    &mut raw,
                    control.as_ptr(),
                    info.as_mut_ptr(),
                )
            };
            if status == UMFPACK_WARNING_SINGULAR_MATRIX {
                if !raw.is_null() {
                    unsafe { (self.api.free_numeric)(&mut raw) };
                }
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "UMFPACK numeric factorization detected a singular matrix (status=1)",
                )
                .with_context_i64("umfpack_status", i64::from(status)));
            }
            if status != UMFPACK_OK || raw.is_null() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("UMFPACK numeric factorization failed with status={status}"),
                )
                .with_context_i64("umfpack_status", i64::from(status)));
            }
        }
        Ok(Box::new(UmfpackNumericFactor {
            api: Arc::clone(&self.api),
            numeric_version,
            n,
            ap: sym.ap.clone(),
            ai: sym.ai.clone(),
            ax,
            raw,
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

    fn try_solver() -> Option<UmfpackSolver> {
        if let Ok(s) = UmfpackSolver::load_default() {
            return Some(s);
        }
        let local = Path::new("/tmp/rustulation-solvers/umfpack/usr/lib/x86_64-linux-gnu/libumfpack.so.6");
        if local.exists() {
            return UmfpackSolver::from_library_path(local).ok();
        }
        None
    }

    #[test]
    fn umfpack_rejects_missing_library_cleanly() {
        let err = UmfpackSolver::from_library_path(Path::new("/nonexistent/libumfpack.so"))
            .err()
            .unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    }

    #[test]
    fn umfpack_solves_unsymmetric_saddle_and_detects_singularity_when_present() {
        let Some(solver) = try_solver() else {
            return;
        };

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
        let fac = solver.factorize(sym.as_ref(), &unsym, nv(1, 1)).unwrap();
        let b = vec![1.0, 2.0, -3.0, 4.0];
        let mut x = vec![0.0; 4];
        fac.solve(&b, &mut x).unwrap();
        let berr = linear_backward_error(&unsym, &x, &b).unwrap();
        assert!(berr < 1e-13, "UMFPACK unsymmetric backward error: {berr:e}");

        // Reject singular matrix cleanly
        let singular = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::General,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
        )
        .unwrap();
        let sym_s = solver.analyze(&singular.pattern(), pv(2)).unwrap();
        let err = solver
            .factorize(sym_s.as_ref(), &singular, nv(2, 2))
            .err()
            .unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    }
}
