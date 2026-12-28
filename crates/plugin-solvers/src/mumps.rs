//! Sparse direct LU linear solver adapter backed by sequential MUMPS (`dmumps_seq`)
//! with native out-of-core (OOC) disk factorization (`ICNTL(22)=1`, `ooc_tmpdir`).
//!
//! Strictly quarantined behind Cargo feature `backend-mumps`.
//!
//! ## Safety & Numerical Invariants
//! - Accepts `MatrixStorage::General` ONLY (rejects `SymmetricLower`/`SymmetricUpper` with
//!   `CAPABILITY_MISMATCH` and suggests inserting `pass.expand_symmetry`, matching `solver.faer_lu`).
//! - Handles SPD, symmetric indefinite / Lagrange saddle-point, and general unsymmetric systems.
//! - Passes `SolverResourceConfig` (`allow_ooc`, `scratch_dir`, `ooc_memory_mb`) directly to
//!   MUMPS' native OOC engine (`ooc_tmpdir`, `ICNTL(22)=1`, `ICNTL(23)=ooc_memory_mb`) after
//!   eager writability validation via `validate_ooc_scratch_dir`.
//! - Keeps 1-based COO index arrays (`irn`, `jcn`) and numeric values pinned in heap allocations
//!   for the full lifetime of the `DMUMPS_STRUC_C` handle, and guards all C calls behind a `Mutex`
//!   so `MumpsSolver`, `MumpsSymbolicFactor`, and `MumpsNumericFactor` are soundly `Send + Sync`.
//! - Recycles the analyzed `DMUMPS_STRUC_C` handle back to `MumpsSymbolicFactor` on drop for
//!   zero-reanalysis sequential refactorization (e.g. Newton / SOL 106), while allocating an
//!   independent instance if multiple `MumpsNumericFactor` handles are held concurrently.

use std::collections::BTreeSet;
use std::ffi::{c_char, c_double, c_int, c_void, CString};
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

use crate::ooc::{validate_ooc_scratch_dir, SolverResourceConfig};
use crate::passes::PASS_EXPAND_SYMMETRY_ID;

/// Canonical plugin slot name for linear solvers (kept self-contained for `--no-default-features`).
const LINEAR_SOLVER_SLOT: &str = "linear_solver";

/// Canonical plugin identifier for the sequential MUMPS direct solver (`backend-mumps`).
pub const SOLVER_MUMPS_ID: &str = "solver.mumps";

/// Error code returned by `mumps_bridge.c` when `ooc_tmpdir` exceeds MUMPS' buffer length.
const BRIDGE_ERR_DIR_TOO_LONG: c_int = -10001;

/// Process-global serialization lock for sequential `libdmumps_seq` FFI calls.
///
/// Sequential MUMPS (`dmumps_seq`) maintains non-reentrant Fortran module globals (e.g.
/// `mumps_load.F::load_flops`) inside `dmumps_c`, so concurrent invocations from multiple threads
/// corrupt global Fortran state even on distinct `DMUMPS_STRUC_C` handles. Serializing all C
/// calls behind `MUMPS_FFI_LOCK` makes `MumpsSolver`, `MumpsSymbolicFactor`, and
/// `MumpsNumericFactor` soundly `Send + Sync`.
static MUMPS_FFI_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
struct DmumpsStruc {
    _opaque: [u8; 0],
}

extern "C" {
    fn rs_dmumps_init() -> *mut DmumpsStruc;
    fn rs_dmumps_analyze(
        s: *mut DmumpsStruc,
        n: c_int,
        nz: c_int,
        row: *mut c_int,
        col: *mut c_int,
        dir: *const c_char,
        memory_mb: c_int,
    ) -> c_int;
    fn rs_dmumps_factor(s: *mut DmumpsStruc, values: *mut c_double) -> c_int;
    fn rs_dmumps_solve(s: *mut DmumpsStruc, rhs: *mut c_double) -> c_int;
    fn rs_dmumps_destroy(s: *mut DmumpsStruc);
}

/// Returns the static `PluginDescriptor` for `solver.mumps`.
pub fn descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_MUMPS_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Sparse direct LU solver backed by sequential MUMPS (dmumps_seq) with native disk Out-of-Core (OOC) factorization",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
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
        SOLVER_MUMPS_ID.to_string(),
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

/// Owned, heap-pinned sequential MUMPS session keeping `irn`, `jcn`, and `values` alive for the
/// lifetime of the `DMUMPS_STRUC_C` pointer.
struct MumpsInstance {
    handle: NonNull<DmumpsStruc>,
    n: usize,
    // Heap-pinned 1-based COO indices read by MUMPS across job=1 and job=2.
    irn: Box<[c_int]>,
    jcn: Box<[c_int]>,
    // Heap-pinned entry values read by MUMPS during job=2 (and kept alive until next factor/drop).
    values: Box<[c_double]>,
    // Retained for error reporting.
    ooc_dir: Option<PathBuf>,
}

// SAFETY: Every MUMPS C call on a `MumpsInstance` is serialized by owning it uniquely or wrapping
// it in a `Mutex`. `DMUMPS_STRUC_C` is a sequential (`libdmumps_seq`) heap struct with no
// thread-local ownership requirement across synchronized calls.
unsafe impl Send for MumpsInstance {}

impl Drop for MumpsInstance {
    fn drop(&mut self) {
        let _ffi = MUMPS_FFI_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: `self.handle` was allocated by `rs_dmumps_init` and is destroyed exactly once
        // under `MUMPS_FFI_LOCK`.
        unsafe {
            rs_dmumps_destroy(self.handle.as_ptr());
        }
    }
}

impl MumpsInstance {
    fn init_and_analyze(
        n: usize,
        irn: Vec<c_int>,
        jcn: Vec<c_int>,
        ooc_dir: Option<PathBuf>,
        ooc_memory_mb: Option<usize>,
    ) -> KernelResult<Self> {
        let n_i32 = c_int::try_from(n).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("MUMPS dimension n={n} exceeds c_int::MAX"),
            )
        })?;
        let nz_i32 = c_int::try_from(irn.len()).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("MUMPS nnz={} exceeds c_int::MAX", irn.len()),
            )
        })?;
        let mem_mb_i32 = match ooc_memory_mb {
            Some(mb) => c_int::try_from(mb).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("MUMPS ooc_memory_mb={mb} exceeds c_int::MAX"),
                )
            })?,
            None => 0,
        };

        let dir_cstr = match &ooc_dir {
            Some(p) => {
                let s = p.to_str().ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::BUDGET,
                        "OOC_SCRATCH_INVALID",
                        format!("MUMPS ooc_tmpdir '{}' is not valid UTF-8", p.display()),
                    )
                })?;
                Some(CString::new(s).map_err(|_| {
                    DiagnosticError::new(
                        ErrorDomain::BUDGET,
                        "OOC_SCRATCH_INVALID",
                        format!("MUMPS ooc_tmpdir '{}' contains NUL byte", p.display()),
                    )
                })?)
            }
            None => None,
        };

        let _ffi = MUMPS_FFI_LOCK.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MUMPS process-global FFI lock poisoned",
            )
        })?;

        // SAFETY: `rs_dmumps_init` returns a newly initialized heap `DMUMPS_STRUC_C` or NULL
        // under `MUMPS_FFI_LOCK`.
        let raw = unsafe { rs_dmumps_init() };
        let handle = NonNull::new(raw).ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MUMPS rs_dmumps_init failed to initialize sequential DMUMPS instance",
            )
        })?;

        let mut instance = Self {
            handle,
            n,
            irn: irn.into_boxed_slice(),
            jcn: jcn.into_boxed_slice(),
            values: Vec::new().into_boxed_slice(),
            ooc_dir,
        };

        let dir_ptr = dir_cstr
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr());

        // SAFETY: `irn` and `jcn` are heap-pinned inside `instance` and outlive `handle`;
        // `dir_ptr` is copied into `s->ooc_tmpdir` inside `rs_dmumps_analyze`.
        let status = unsafe {
            rs_dmumps_analyze(
                instance.handle.as_ptr(),
                n_i32,
                nz_i32,
                instance.irn.as_mut_ptr(),
                instance.jcn.as_mut_ptr(),
                dir_ptr,
                mem_mb_i32,
            )
        };
        drop(_ffi);
        if status == BRIDGE_ERR_DIR_TOO_LONG {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                "OOC_SCRATCH_INVALID",
                format!(
                    "MUMPS ooc_tmpdir '{}' exceeds MUMPS fixed ooc_tmpdir path buffer",
                    instance
                        .ooc_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default()
                ),
            ));
        }
        if status < 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("MUMPS symbolic analysis failed with INFOG(1)={status}"),
            )
            .with_context_i64("mumps_infog1", i64::from(status)));
        }

        Ok(instance)
    }

    fn factorize(&mut self, values: Vec<f64>) -> KernelResult<()> {
        if values.len() != self.irn.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MUMPS value count {} does not match analyzed nnz {}",
                    values.len(),
                    self.irn.len()
                ),
            ));
        }
        self.values = values.into_boxed_slice();
        let status = {
            let _ffi = MUMPS_FFI_LOCK.lock().map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "MUMPS process-global FFI lock poisoned",
                )
            })?;
            // SAFETY: `self.values` is heap-pinned inside `self` and matches `self.irn.len()`.
            unsafe { rs_dmumps_factor(self.handle.as_ptr(), self.values.as_mut_ptr()) }
        };
        if status < 0 {
            let detail = match status {
                -10 => "numerically singular matrix (INFOG(1)=-10)",
                -6 => "structurally singular matrix (INFOG(1)=-6)",
                -8 | -9 => "insufficient MUMPS workspace memory",
                _ => "MUMPS numeric factorization error",
            };
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("MUMPS factorization failed: {detail} (INFOG(1)={status})"),
            )
            .with_context_i64("mumps_infog1", i64::from(status)));
        }
        Ok(())
    }

    fn solve_in_place(&mut self, rhs_and_out: &mut [f64]) -> KernelResult<()> {
        if rhs_and_out.len() != self.n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MUMPS solve vector length {} does not match matrix dimension {}",
                    rhs_and_out.len(),
                    self.n
                ),
            ));
        }
        let status = {
            let _ffi = MUMPS_FFI_LOCK.lock().map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "MUMPS process-global FFI lock poisoned",
                )
            })?;
            // SAFETY: `rhs_and_out` has length `self.n` matching `s->n`.
            unsafe { rs_dmumps_solve(self.handle.as_ptr(), rhs_and_out.as_mut_ptr()) }
        };
        if status < 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("MUMPS triangular solve failed with INFOG(1)={status}"),
            )
            .with_context_i64("mumps_infog1", i64::from(status)));
        }
        Ok(())
    }
}

/// Ensure `_opaque` import is used cleanly without warning on platforms where `c_void` is preferred.
const _: fn(*mut c_void) = |_| {};

struct SymbolicSlot {
    pattern_version: PatternVersion,
    pattern: SparsityPattern,
    irn: Vec<c_int>,
    jcn: Vec<c_int>,
    ooc_dir: Option<PathBuf>,
    ooc_memory_mb: Option<usize>,
    /// Reusable pre-analyzed MUMPS instance returned on `MumpsNumericFactor::drop`.
    reusable_instance: Mutex<Option<MumpsInstance>>,
}

/// Reusable symbolic analysis handle produced by [`MumpsSolver::analyze`].
pub struct MumpsSymbolicFactor {
    inner: Arc<SymbolicSlot>,
}

impl SymbolicFactor for MumpsSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.inner.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_MUMPS_ID
    }
}

/// Reusable numeric factorization handle produced by [`MumpsSolver::factorize`].
pub struct MumpsNumericFactor {
    numeric_version: NumericVersion,
    n: usize,
    instance: Mutex<Option<MumpsInstance>>,
    recycle_target: Weak<SymbolicSlot>,
}

impl Drop for MumpsNumericFactor {
    fn drop(&mut self) {
        if let Some(inst) = self.instance.get_mut().ok().and_then(Option::take) {
            if let Some(slot) = self.recycle_target.upgrade() {
                if let Ok(mut guard) = slot.reusable_instance.lock() {
                    if guard.is_none() {
                        *guard = Some(inst);
                        return;
                    }
                }
            }
            // Otherwise `inst` drops here and calls `rs_dmumps_destroy`.
            drop(inst);
        }
    }
}

impl NumericFactor for MumpsNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_MUMPS_ID
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MUMPS solve dimension mismatch: rhs={}, out={}, expected={}",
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
                "Non-finite entry in RHS passed to solver.mumps",
            ));
        }
        if self.n == 0 {
            return Ok(());
        }
        out.copy_from_slice(rhs);
        let mut guard = self.instance.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MUMPS numeric factor mutex poisoned",
            )
        })?;
        let inst = guard.as_mut().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MUMPS numeric factor instance missing",
            )
        })?;
        inst.solve_in_place(out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MUMPS solve produced non-finite solution entry",
            ));
        }
        Ok(())
    }
}

/// Sequential MUMPS sparse direct LU solver plugin (`solver.mumps`) with native disk OOC support.
pub struct MumpsSolver {
    resources: SolverResourceConfig,
    ooc_dir: Option<PathBuf>,
    analyze_count: AtomicUsize,
}

impl MumpsSolver {
    /// Creates a validated `MumpsSolver` with optional native disk OOC spill configuration.
    pub fn new(resources: SolverResourceConfig) -> KernelResult<Self> {
        let ooc_dir = validate_ooc_scratch_dir(&resources)?;
        Ok(Self {
            resources,
            ooc_dir,
            analyze_count: AtomicUsize::new(0),
        })
    }

    /// Returns the configured [`SolverResourceConfig`].
    pub fn resources(&self) -> &SolverResourceConfig {
        &self.resources
    }
}

fn validate_pattern_storage(storage: MatrixStorage) -> KernelResult<()> {
    if storage != MatrixStorage::General {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!(
                "solver.mumps requires MatrixStorage::General, got {storage:?}"
            ),
        )
        .with_suggestion(
            Suggestion::new(
                "insert_pass",
                format!(
                    "Insert ExpandSymmetryPass to convert {storage:?} storage to General for '{SOLVER_MUMPS_ID}'"
                ),
            )
            .with_plugin(PASS_EXPAND_SYMMETRY_ID),
        ));
    }
    Ok(())
}

fn pattern_to_one_based_coo(pattern: &SparsityPattern) -> KernelResult<(Vec<c_int>, Vec<c_int>)> {
    let n = pattern.nrows();
    if pattern.ncols() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "solver.mumps requires a square matrix, got {}x{}",
                pattern.nrows(),
                pattern.ncols()
            ),
        ));
    }
    let nnz = pattern.nnz();
    let _ = c_int::try_from(n).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("solver.mumps dimension n={n} exceeds c_int::MAX"),
        )
    })?;
    let _ = c_int::try_from(nnz).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("solver.mumps nnz={nnz} exceeds c_int::MAX"),
        )
    })?;

    let mut irn = Vec::with_capacity(nnz);
    let mut jcn = Vec::with_capacity(nnz);
    for col in 0..n {
        let col_1 = (col + 1) as c_int;
        for idx in pattern.col_ptrs()[col]..pattern.col_ptrs()[col + 1] {
            let row_1 = (pattern.row_indices()[idx] + 1) as c_int;
            irn.push(row_1);
            jcn.push(col_1);
        }
    }
    Ok((irn, jcn))
}

impl LinearSolver for MumpsSolver {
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
        validate_pattern_storage(pattern.storage())?;
        let (irn, jcn) = pattern_to_one_based_coo(pattern)?;
        let n = pattern.nrows();

        let reusable = if n == 0 {
            None
        } else {
            let ooc_dir = validate_ooc_scratch_dir(&self.resources)?;
            Some(MumpsInstance::init_and_analyze(
                n,
                irn.clone(),
                jcn.clone(),
                ooc_dir,
                self.resources.ooc_memory_mb,
            )?)
        };
        self.analyze_count.fetch_add(1, Ordering::AcqRel);

        let slot = Arc::new(SymbolicSlot {
            pattern_version,
            pattern: pattern.clone(),
            irn,
            jcn,
            ooc_dir: self.ooc_dir.clone(),
            ooc_memory_mb: self.resources.ooc_memory_mb,
            reusable_instance: Mutex::new(reusable),
        });
        Ok(Box::new(MumpsSymbolicFactor { inner: slot }))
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
                format!(
                    "solver.mumps supports CPU only, got {:?}",
                    matrix.device()
                ),
            ));
        }
        validate_pattern_storage(matrix.storage())?;

        let sym = (symbolic as &dyn std::any::Any)
            .downcast_ref::<MumpsSymbolicFactor>()
            .ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "SymbolicFactor from backend '{}' is incompatible with '{}'",
                        symbolic.backend_id(),
                        SOLVER_MUMPS_ID
                    ),
                )
            })?;

        let n = sym.inner.pattern.nrows();
        if matrix.nrows() != n || matrix.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Matrix dimension {}x{} does not match analyzed pattern {}x{}",
                    matrix.nrows(),
                    matrix.ncols(),
                    n,
                    n
                ),
            ));
        }
        if matrix.col_ptrs() != sym.inner.pattern.col_ptrs()
            || matrix.row_indices() != sym.inner.pattern.row_indices()
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                "Matrix sparsity pattern does not match analyzed MUMPS SymbolicFactor",
            ));
        }
        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in matrix passed to solver.mumps",
            ));
        }

        if n == 0 {
            return Ok(Box::new(MumpsNumericFactor {
                numeric_version,
                n: 0,
                instance: Mutex::new(None),
                recycle_target: Arc::downgrade(&sym.inner),
            }));
        }

        let taken = sym
            .inner
            .reusable_instance
            .lock()
            .map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "MUMPS symbolic slot mutex poisoned",
                )
            })?
            .take();

        let mut inst = match taken {
            Some(inst) => inst,
            None => MumpsInstance::init_and_analyze(
                n,
                sym.inner.irn.clone(),
                sym.inner.jcn.clone(),
                sym.inner.ooc_dir.clone(),
                sym.inner.ooc_memory_mb,
            )?,
        };

        inst.factorize(matrix.values().to_vec())?;

        Ok(Box::new(MumpsNumericFactor {
            numeric_version,
            n,
            instance: Mutex::new(Some(inst)),
            recycle_target: Arc::downgrade(&sym.inner),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::data_plane::CscMatrix;
    use kernel::pass::{NumericVersion, PatternVersion};
    use kits::variational::system::linear_backward_error;

    fn tridiag_general(n: usize, diag: f64, off: f64) -> CscMatrix {
        let mut triplets = Vec::with_capacity(3 * n);
        for i in 0..n {
            triplets.push((i, i, diag));
            if i > 0 {
                triplets.push((i, i - 1, off));
                triplets.push((i - 1, i, off));
            }
        }
        CscMatrix::from_triplets(n, n, MatrixStorage::General, &triplets).unwrap()
    }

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
    fn mumps_solves_spd_indefinite_and_reuses_symbolic_analysis() {
        let solver = MumpsSolver::new(SolverResourceConfig::default()).unwrap();
        let a1 = tridiag_general(64, 4.0, -1.0);
        let sym = solver.analyze(&a1.pattern(), pv(1)).unwrap();
        assert_eq!(solver.symbolic_analyze_count(), Some(1));

        // 1. First solve on SPD matrix
        let b1: Vec<f64> = (0..64).map(|i| (i + 1) as f64).collect();
        let mut x1 = vec![0.0; 64];
        {
            let fac1 = solver.factorize(sym.as_ref(), &a1, nv(1, 1)).unwrap();
            fac1.solve(&b1, &mut x1).unwrap();
        }
        let berr1 = linear_backward_error(&a1, &x1, &b1).unwrap();
        assert!(berr1 < 1e-13, "expected backward error < 1e-13, got {berr1:e}");

        // 2. Drop recycled instance -> second factorize reuses symbolic analysis (count stays 1)
        let a2 = tridiag_general(64, 6.0, -1.5);
        let mut x2 = vec![0.0; 64];
        {
            let fac2 = solver.factorize(sym.as_ref(), &a2, nv(2, 1)).unwrap();
            fac2.solve(&b1, &mut x2).unwrap();
        }
        assert_eq!(solver.symbolic_analyze_count(), Some(1));
        let berr2 = linear_backward_error(&a2, &x2, &b1).unwrap();
        assert!(berr2 < 1e-13, "expected backward error < 1e-13, got {berr2:e}");

        // 3. Indefinite saddle-point system [K C^T; C 0]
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
        let fac_s = solver
            .factorize(sym_s.as_ref(), &saddle, nv(3, 2))
            .unwrap();
        let rhs_s = vec![1.0, 2.0, 3.0, 0.5];
        let mut out_s = vec![0.0; 4];
        fac_s.solve(&rhs_s, &mut out_s).unwrap();
        let berr_s = linear_backward_error(&saddle, &out_s, &rhs_s).unwrap();
        assert!(
            berr_s < 1e-13,
            "saddle-point backward error too large: {berr_s:e}"
        );
    }

    #[test]
    fn mumps_native_disk_ooc_factorizes_solves_and_cleans_scratch_dir() {
        let scratch = std::env::temp_dir().join(format!(
            "rustulation_mumps_ooc_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();

        let cfg = SolverResourceConfig {
            scratch_dir: Some(scratch.clone()),
            ooc_memory_mb: Some(1),
            allow_ooc: true,
        };
        let n = 400;
        // 2D 20x20 5-point Laplacian (wider bandwidth to exercise real MUMPS OOC factor files)
        let side = 20usize;
        let mut triplets = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let id = r * side + c;
                triplets.push((id, id, 4.0));
                if r > 0 {
                    triplets.push((id, (r - 1) * side + c, -1.0));
                }
                if r + 1 < side {
                    triplets.push((id, (r + 1) * side + c, -1.0));
                }
                if c > 0 {
                    triplets.push((id, r * side + (c - 1), -1.0));
                }
                if c + 1 < side {
                    triplets.push((id, r * side + (c + 1), -1.0));
                }
            }
        }
        let a = CscMatrix::from_triplets(n, n, MatrixStorage::General, &triplets).unwrap();
        let b: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 3.0).collect();
        let mut x = vec![0.0; n];
        let saw_ooc_files;

        {
            let solver = MumpsSolver::new(cfg).unwrap();
            let sym = solver.analyze(&a.pattern(), pv(1)).unwrap();
            let fac = solver
                .factorize(sym.as_ref(), &a, nv(1, 1))
                .unwrap();

            // Inspect scratch directory while numeric factor is live: MUMPS writes OOC files there.
            let live_entries: Vec<_> = std::fs::read_dir(&scratch)
                .unwrap()
                .filter_map(Result::ok)
                .collect();
            saw_ooc_files = !live_entries.is_empty();

            fac.solve(&b, &mut x).unwrap();
        }

        let berr = linear_backward_error(&a, &x, &b).unwrap();
        assert!(
            berr < 1e-13,
            "OOC MUMPS backward error too large: {berr:e}"
        );
        assert!(
            saw_ooc_files,
            "expected MUMPS ICNTL(22)=1 to create real OOC factor files inside scratch_dir"
        );

        // After dropping solver/symbolic/factor, MUMPS must clean up all temporary OOC files.
        let leftover: Vec<_> = std::fs::read_dir(&scratch)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        let _ = std::fs::remove_dir_all(&scratch);
        assert!(
            leftover.is_empty(),
            "MUMPS left temporary OOC files behind after drop: {leftover:?}"
        );
    }

    #[test]
    fn mumps_rejects_singular_and_symmetric_storage() {
        let solver = MumpsSolver::new(SolverResourceConfig::default()).unwrap();

        // Reject SymmetricLower with CAPABILITY_MISMATCH
        let sym_mat = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 2.0), (1, 0, -1.0), (1, 1, 2.0)],
        )
        .unwrap();
        let err = solver.analyze(&sym_mat.pattern(), pv(1)).err().unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

        // Reject structurally/numerically singular matrix with NUMERICAL_FAILURE
        let singular = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::General,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
        )
        .unwrap();
        let sym = solver.analyze(&singular.pattern(), pv(2)).unwrap();
        let err = solver
            .factorize(sym.as_ref(), &singular, nv(1, 2))
            .err()
            .unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    }

    #[test]
    fn mumps_registers_in_catalog_and_honors_set_direct_resources_ooc() {
        let scratch = std::env::temp_dir().join(format!(
            "rustulation_mumps_catalog_ooc_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();

        let mut catalog = crate::SolverCatalog::builtins().unwrap();
        assert_eq!(catalog.descriptor(SOLVER_MUMPS_ID).unwrap().id, SOLVER_MUMPS_ID);
        catalog
            .set_direct_resources(
                SOLVER_MUMPS_ID,
                SolverResourceConfig {
                    scratch_dir: Some(scratch.clone()),
                    ooc_memory_mb: Some(1),
                    allow_ooc: true,
                },
            )
            .unwrap();

        let solver = catalog
            .direct(SOLVER_MUMPS_ID, crate::SolverOptions::new(true, 1))
            .unwrap();
        let a = tridiag_general(128, 4.0, -1.0);
        let b: Vec<f64> = (0..128).map(|i| (i + 1) as f64).collect();
        let mut x = vec![0.0; 128];
        {
            let sym = solver.analyze(&a.pattern(), pv(10)).unwrap();
            let fac = solver.factorize(sym.as_ref(), &a, nv(10, 10)).unwrap();
            fac.solve(&b, &mut x).unwrap();
        }
        let berr = linear_backward_error(&a, &x, &b).unwrap();
        let _ = std::fs::remove_dir_all(&scratch);
        assert!(berr < 1e-13, "catalog OOC MUMPS backward error: {berr:e}");
    }
}
