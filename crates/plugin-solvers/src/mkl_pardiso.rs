//! Runtime `dlopen` sparse direct LU solver plugin backed by Intel oneMKL PARDISO
//! (`solver.mkl_pardiso`) with native multi-threading and disk Out-of-Core (`IPARM(60)=2`).
//!
//! ## Zero Closed-Source Build Dependency
//! This module contains 100% pure Apache-2.0 Rust and never links Intel MKL at compile time.
//! At runtime it loads the user-supplied `libmkl_rt.so` (via `MKL_RT_PATH`, standard dynamic
//! linker paths, or explicit `MklPardisoSolver::from_library_path`) via POSIX `dlopen` and
//! binds the stable C ABI symbols `pardiso`, `pardisoinit`, and `mkl_set_num_threads_local`.
//!
//! ## CSC Without Matrix Transpose
//! Rustulation's `CscMatrix` stores `A` in Compressed Sparse Column format, which is bit-for-bit
//! identical to `A^T` in Compressed Sparse Row (CSR) format. We pass 1-based CSR arrays of `A^T`
//! into PARDISO (`mtype = 11`, real unsymmetric) during `phase = 11/22`, and set `iparm[11] = 2`
//! (`IPARM(12) = 2`, transposed solve) during `phase = 33`, solving `(A^T)^T x = A x = b` with
//! zero matrix transpose overhead.

use std::collections::BTreeSet;
use std::ffi::{c_double, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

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
use crate::ooc::{validate_ooc_scratch_dir, SolverResourceConfig};
use crate::passes::PASS_EXPAND_SYMMETRY_ID;

const LINEAR_SOLVER_SLOT: &str = "linear_solver";

/// Canonical plugin identifier for runtime-loaded Intel oneMKL PARDISO.
pub const SOLVER_MKL_PARDISO_ID: &str = "solver.mkl_pardiso";

/// Environment variable overriding the path to `libmkl_rt.so`.
pub const MKL_RT_PATH_ENV: &str = "MKL_RT_PATH";

const MTYPE_REAL_UNSYMMETRIC: c_int = 11;
const PHASE_ANALYZE: c_int = 11;
const PHASE_FACTORIZE: c_int = 22;
const PHASE_SOLVE: c_int = 33;
const PHASE_RELEASE_ALL: c_int = -1;

static OOC_CFG_SEQ: AtomicU64 = AtomicU64::new(0);
static OOC_ENV_LOCK: Mutex<()> = Mutex::new(());

type PardisoInitFn = unsafe extern "C" fn(pt: *mut *mut c_void, mtype: *const c_int, iparm: *mut c_int);
type PardisoFn = unsafe extern "C" fn(
    pt: *mut *mut c_void,
    maxfct: *const c_int,
    mnum: *const c_int,
    mtype: *const c_int,
    phase: *const c_int,
    n: *const c_int,
    a: *const c_double,
    ia: *const c_int,
    ja: *const c_int,
    perm: *mut c_int,
    nrhs: *const c_int,
    iparm: *mut c_int,
    msglvl: *const c_int,
    b: *mut c_double,
    x: *mut c_double,
    error: *mut c_int,
);
// Note: lowercase `mkl_set_num_threads_local` in `libmkl_rt.so` uses the Fortran pass-by-pointer
// ABI (`int mkl_set_num_threads_local(const int *nt)`), whereas CamelCase `MKL_Set_Num_Threads_Local`
// uses pass-by-value. We bind lowercase Fortran ABI with `*const c_int` which is always exported.
type MklSetThreadsLocalFn = unsafe extern "C" fn(nt: *const c_int) -> c_int;

struct MklPardisoApi {
    _lib: Arc<DynLib>,
    pardisoinit: PardisoInitFn,
    pardiso: PardisoFn,
    set_num_threads_local: Option<MklSetThreadsLocalFn>,
}

impl MklPardisoApi {
    fn from_lib(lib: Arc<DynLib>) -> KernelResult<Arc<Self>> {
        let init_ptr = lib.symbol_raw("pardisoinit")?;
        let pardiso_ptr = lib.symbol_raw("pardiso")?;
        let threads_ptr = lib.symbol_raw("mkl_set_num_threads_local").ok();
        // SAFETY: Symbol names and C signatures match Intel oneMKL `mkl_pardiso.h` & `mkl_service.h`.
        let pardisoinit: PardisoInitFn = unsafe { std::mem::transmute(init_ptr) };
        let pardiso: PardisoFn = unsafe { std::mem::transmute(pardiso_ptr) };
        let set_num_threads_local: Option<MklSetThreadsLocalFn> =
            threads_ptr.map(|p| unsafe { std::mem::transmute(p) });
        Ok(Arc::new(Self {
            _lib: lib,
            pardisoinit,
            pardiso,
            set_num_threads_local,
        }))
    }

    fn load_default() -> KernelResult<Arc<Self>> {
        // Respect explicit MKL_RT_PATH directly (without caching a different library).
        if let Ok(val) = std::env::var(MKL_RT_PATH_ENV) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Self::from_lib(DynLib::open_path(Path::new(trimmed), true)?);
            }
        }
        static CACHED: OnceLock<Arc<MklPardisoApi>> = OnceLock::new();
        if let Some(api) = CACHED.get() {
            return Ok(Arc::clone(api));
        }
        let mut extra = Vec::new();
        if let Ok(conda) = std::env::var("CONDA_PREFIX") {
            extra.push(PathBuf::from(&conda).join("lib/libmkl_rt.so.2"));
            extra.push(PathBuf::from(&conda).join("lib/libmkl_rt.so"));
        }
        if let Ok(mklroot) = std::env::var("MKLROOT") {
            extra.push(PathBuf::from(&mklroot).join("lib/intel64/libmkl_rt.so.2"));
            extra.push(PathBuf::from(&mklroot).join("lib/intel64/libmkl_rt.so"));
            extra.push(PathBuf::from(&mklroot).join("lib/libmkl_rt.so.2"));
            extra.push(PathBuf::from(&mklroot).join("lib/libmkl_rt.so"));
        }
        let lib = DynLib::open_candidates(
            MKL_RT_PATH_ENV,
            &[
                "libmkl_rt.so.2",
                "libmkl_rt.so",
                "/opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so",
                "/opt/intel/oneapi/mkl/latest/lib/libmkl_rt.so",
                "/usr/lib/x86_64-linux-gnu/libmkl_rt.so",
            ],
            &extra,
            true,
        )?;
        let api = Self::from_lib(lib)?;
        let _ = CACHED.set(Arc::clone(&api));
        Ok(api)
    }

    fn load_path(path: &Path) -> KernelResult<Arc<Self>> {
        Self::from_lib(DynLib::open_path(path, true)?)
    }

    fn apply_threads(&self, deterministic: bool, thread_budget: usize) {
        if let Some(f) = self.set_num_threads_local {
            let nt = if deterministic || thread_budget <= 1 {
                1
            } else {
                c_int::try_from(thread_budget).unwrap_or(c_int::MAX)
            };
            // SAFETY: Fortran-ABI `mkl_set_num_threads_local(&nt)` takes a valid `*const c_int`.
            unsafe {
                let _ = f(&nt);
            }
        }
    }
}

/// Returns the static `PluginDescriptor` for `solver.mkl_pardiso`.
pub fn descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_MKL_PARDISO_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Runtime-loaded Intel oneMKL PARDISO sparse direct LU solver (dlopen libmkl_rt, zero compile-time MKL dep, native IPARM(60) disk OOC)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "deterministic": { "type": "boolean", "default": false },
            "thread_budget": { "type": "integer", "minimum": 1, "default": 1 },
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
        SOLVER_MKL_PARDISO_ID.to_string(),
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

fn pardiso_error_message(code: c_int) -> &'static str {
    match code {
        -1 => "input inconsistent",
        -2 => "not enough memory",
        -3 => "reordering problem",
        -4 => "zero pivot, numerical factorization or iterative refinement problem",
        -5 => "unclassified internal error",
        -6 => "reordering failed (matrix types 11 and 13)",
        -7 => "diagonal matrix is singular",
        -8 => "32-bit integer overflow",
        -9 => "not enough memory for OOC",
        -10 => "error opening OOC files",
        -11 => "read/write error with OOC files",
        _ => "unknown PARDISO error",
    }
}

struct PardisoInstance {
    api: Arc<MklPardisoApi>,
    pt: [*mut c_void; 64],
    iparm: [c_int; 64],
    n: usize,
    ia: Box<[c_int]>,
    ja: Box<[c_int]>,
    values: Box<[c_double]>,
    deterministic: bool,
    thread_budget: usize,
    ooc_cfg_file: Option<PathBuf>,
    ooc_data_prefix: Option<PathBuf>,
}

// SAFETY: All accesses to `pt` / `iparm` are serialized via unique ownership or a `Mutex`.
unsafe impl Send for PardisoInstance {}

impl Drop for PardisoInstance {
    fn drop(&mut self) {
        let maxfct: c_int = 1;
        let mnum: c_int = 1;
        let mtype: c_int = MTYPE_REAL_UNSYMMETRIC;
        let phase: c_int = PHASE_RELEASE_ALL;
        let n_i32 = self.n as c_int;
        let nrhs: c_int = 1;
        let msglvl: c_int = 0;
        let mut error: c_int = 0;
        let mut dummy: c_double = 0.0;
        let mut perm: c_int = 0;
        // SAFETY: Releases all internal PARDISO memory and OOC files for `self.pt`.
        unsafe {
            (self.api.pardiso)(
                self.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &mtype,
                &phase,
                &n_i32,
                std::ptr::null(),
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                &mut perm,
                &nrhs,
                self.iparm.as_mut_ptr(),
                &msglvl,
                &mut dummy,
                &mut dummy,
                &mut error,
            );
        }
        if let Some(cfg_path) = &self.ooc_cfg_file {
            let _ = std::fs::remove_file(cfg_path);
        }
        if let Some(prefix) = &self.ooc_data_prefix {
            if let (Some(parent), Some(stem)) = (prefix.parent(), prefix.file_name()) {
                let stem_str = stem.to_string_lossy();
                if let Ok(entries) = std::fs::read_dir(parent) {
                    for entry in entries.flatten() {
                        if entry.file_name().to_string_lossy().starts_with(stem_str.as_ref()) {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    }
}

impl PardisoInstance {
    fn init_and_analyze(
        api: Arc<MklPardisoApi>,
        n: usize,
        ia: Vec<c_int>,
        ja: Vec<c_int>,
        deterministic: bool,
        thread_budget: usize,
        ooc_dir: Option<PathBuf>,
        ooc_memory_mb: Option<usize>,
    ) -> KernelResult<Self> {
        let n_i32 = c_int::try_from(n).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("PARDISO dimension n={n} exceeds c_int::MAX"),
            )
        })?;

        let mut pt = [std::ptr::null_mut(); 64];
        let mut iparm = [0 as c_int; 64];
        let mtype = MTYPE_REAL_UNSYMMETRIC;

        api.apply_threads(deterministic, thread_budget);
        // SAFETY: `pt` and `iparm` are valid 64-element buffers for `pardisoinit`.
        unsafe {
            (api.pardisoinit)(pt.as_mut_ptr(), &mtype, iparm.as_mut_ptr());
        }
        iparm[0] = 1; // Use non-default iparm values
        iparm[1] = 2; // METIS fill-reducing ordering
        iparm[7] = 2; // Standard MKL 2-step iterative refinement (matches OOC & in-core accuracy)
        iparm[9] = 13; // Perturb small pivots 1e-13 (standard unsymmetric MKL default)
        // Pattern-only symbolic analysis (`LinearSolver::analyze(&SparsityPattern)`) has no
        // numeric values yet; per Intel MKL manual, scaling (`iparm[10]`) and weighted matching
        // (`iparm[12]`) require actual values during `phase=11`, so keep them disabled here.
        iparm[10] = 0;
        iparm[12] = 0;
        iparm[34] = 0; // Standard 1-based indexing (most robust for MKL OOC)

        let (ooc_cfg_file, ooc_data_prefix) = if let Some(dir) = ooc_dir {
            let seq = OOC_CFG_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let prefix = dir.join(format!("rustulation_pardiso_ooc_{pid}_{seq}"));
            let cfg_path = dir.join(format!("rustulation_pardiso_ooc_{pid}_{seq}.cfg"));
            let max_core = ooc_memory_mb.unwrap_or(512).max(1);
            let cfg_text = format!(
                "MKL_PARDISO_OOC_PATH = {}\nMKL_PARDISO_OOC_MAX_CORE_SIZE = {}\nMKL_PARDISO_OOC_KEEP_FILE = 0\n",
                prefix.display(),
                max_core
            );
            std::fs::write(&cfg_path, cfg_text).map_err(|e| {
                DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    "OOC_SCRATCH_UNWRITABLE",
                    format!("Failed to write MKL PARDISO OOC config '{}': {e}", cfg_path.display()),
                )
            })?;
            // IPARM(60) = 2 forces out-of-core storage of LU factors on disk in MKL_PARDISO_OOC_PATH.
            iparm[59] = 2;
            (Some(cfg_path), Some(prefix))
        } else {
            iparm[59] = 0; // In-core mode
            (None, None)
        };

        let mut inst = Self {
            api,
            pt,
            iparm,
            n,
            ia: ia.into_boxed_slice(),
            ja: ja.into_boxed_slice(),
            values: vec![1.0_f64; 0].into_boxed_slice(),
            deterministic,
            thread_budget,
            ooc_cfg_file,
            ooc_data_prefix,
        };

        let maxfct: c_int = 1;
        let mnum: c_int = 1;
        let phase: c_int = PHASE_ANALYZE;
        let nrhs: c_int = 1;
        let msglvl: c_int = 0;
        let mut error: c_int = 0;
        let mut dummy: c_double = 0.0;
        let mut perm = vec![0 as c_int; n.max(1)];
        // Provide a valid non-null dummy values array during phase=11 so MKL scaling/matching
        // options never dereference NULL even on unsymmetric mtype=11.
        let dummy_a = vec![1.0_f64; inst.ja.len().max(1)];

        {
            // Serialize env var mutation only when configuring OOC config file path.
            let _env_guard = if let Some(cfg_path) = &inst.ooc_cfg_file {
                let g = OOC_ENV_LOCK
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let prev = std::env::var_os("MKL_PARDISO_OOC_CFG_FILE");
                std::env::set_var("MKL_PARDISO_OOC_CFG_FILE", cfg_path);
                Some((g, prev))
            } else {
                None
            };

            // SAFETY: `ia` and `ja` are 1-based CSR arrays for `A^T`, heap-pinned inside `inst`.
            unsafe {
                (inst.api.pardiso)(
                    inst.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &n_i32,
                    dummy_a.as_ptr(),
                    inst.ia.as_ptr(),
                    inst.ja.as_ptr(),
                    perm.as_mut_ptr(),
                    &nrhs,
                    inst.iparm.as_mut_ptr(),
                    &msglvl,
                    &mut dummy,
                    &mut dummy,
                    &mut error,
                );
            }

            if let Some((_g, prev)) = _env_guard {
                match prev {
                    Some(v) => std::env::set_var("MKL_PARDISO_OOC_CFG_FILE", v),
                    None => std::env::remove_var("MKL_PARDISO_OOC_CFG_FILE"),
                }
            }
        }

        if error != 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "MKL PARDISO symbolic analysis failed (error={error}: {})",
                    pardiso_error_message(error)
                ),
            )
            .with_context_i64("pardiso_error", i64::from(error)));
        }

        Ok(inst)
    }

    fn factorize(&mut self, values: Vec<f64>) -> KernelResult<()> {
        if values.len() != self.ja.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "PARDISO value count {} != analyzed nnz {}",
                    values.len(),
                    self.ja.len()
                ),
            ));
        }
        self.values = values.into_boxed_slice();
        self.api.apply_threads(self.deterministic, self.thread_budget);

        let maxfct: c_int = 1;
        let mnum: c_int = 1;
        let mtype: c_int = MTYPE_REAL_UNSYMMETRIC;
        let phase: c_int = PHASE_FACTORIZE;
        let n_i32 = self.n as c_int;
        let nrhs: c_int = 1;
        let msglvl: c_int = 0;
        let mut error: c_int = 0;
        let mut dummy: c_double = 0.0;
        let mut perm: c_int = 0;

        // SAFETY: `self.ia`, `self.ja`, `self.values` are pinned and match `self.n`.
        unsafe {
            (self.api.pardiso)(
                self.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &mtype,
                &phase,
                &n_i32,
                self.values.as_ptr(),
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                &mut perm,
                &nrhs,
                self.iparm.as_mut_ptr(),
                &msglvl,
                &mut dummy,
                &mut dummy,
                &mut error,
            );
        }
        if error != 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "MKL PARDISO numeric factorization failed (error={error}: {})",
                    pardiso_error_message(error)
                ),
            )
            .with_context_i64("pardiso_error", i64::from(error)));
        }
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.api.apply_threads(self.deterministic, self.thread_budget);
        // Since we passed CSC of A (= CSR of A^T), IPARM(12)=2 solves (A^T)^T x = A x = b!
        self.iparm[11] = 2;

        let maxfct: c_int = 1;
        let mnum: c_int = 1;
        let mtype: c_int = MTYPE_REAL_UNSYMMETRIC;
        let phase: c_int = PHASE_SOLVE;
        let n_i32 = self.n as c_int;
        let nrhs: c_int = 1;
        let msglvl: c_int = 0;
        let mut error: c_int = 0;
        let mut perm: c_int = 0;
        let mut rhs_buf = rhs.to_vec();

        // SAFETY: `rhs_buf` and `out` have length `self.n`; `values`/`ia`/`ja` are live.
        unsafe {
            (self.api.pardiso)(
                self.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &mtype,
                &phase,
                &n_i32,
                self.values.as_ptr(),
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                &mut perm,
                &nrhs,
                self.iparm.as_mut_ptr(),
                &msglvl,
                rhs_buf.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut error,
            );
        }
        if error != 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "MKL PARDISO solve failed (error={error}: {})",
                    pardiso_error_message(error)
                ),
            )
            .with_context_i64("pardiso_error", i64::from(error)));
        }
        Ok(())
    }
}

struct SymbolicSlot {
    api: Arc<MklPardisoApi>,
    pattern_version: PatternVersion,
    pattern: SparsityPattern,
    ia: Vec<c_int>,
    ja: Vec<c_int>,
    deterministic: bool,
    thread_budget: usize,
    ooc_dir: Option<PathBuf>,
    ooc_memory_mb: Option<usize>,
    reusable: Mutex<Option<PardisoInstance>>,
}

/// Reusable symbolic analysis handle produced by [`MklPardisoSolver::analyze`].
pub struct MklPardisoSymbolicFactor {
    inner: Arc<SymbolicSlot>,
}

impl SymbolicFactor for MklPardisoSymbolicFactor {
    fn pattern_version(&self) -> PatternVersion {
        self.inner.pattern_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_MKL_PARDISO_ID
    }
}

/// Reusable numeric factorization handle produced by [`MklPardisoSolver::factorize`].
pub struct MklPardisoNumericFactor {
    numeric_version: NumericVersion,
    n: usize,
    instance: Mutex<Option<PardisoInstance>>,
    recycle_target: Weak<SymbolicSlot>,
}

impl Drop for MklPardisoNumericFactor {
    fn drop(&mut self) {
        if let Some(inst) = self.instance.get_mut().ok().and_then(Option::take) {
            if let Some(slot) = self.recycle_target.upgrade() {
                if let Ok(mut guard) = slot.reusable.lock() {
                    if guard.is_none() {
                        *guard = Some(inst);
                        return;
                    }
                }
            }
            drop(inst);
        }
    }
}

impl NumericFactor for MklPardisoNumericFactor {
    fn numeric_version(&self) -> NumericVersion {
        self.numeric_version
    }

    fn backend_id(&self) -> &str {
        SOLVER_MKL_PARDISO_ID
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MKL PARDISO solve length mismatch: rhs={}, out={}, expected={}",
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
                "Non-finite entry in RHS passed to solver.mkl_pardiso",
            ));
        }
        if self.n == 0 {
            return Ok(());
        }
        let mut guard = self.instance.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MKL PARDISO numeric factor mutex poisoned",
            )
        })?;
        let inst = guard.as_mut().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MKL PARDISO numeric factor instance missing",
            )
        })?;
        inst.solve(rhs, out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "MKL PARDISO solve produced non-finite output",
            ));
        }
        Ok(())
    }
}

/// Runtime-loaded Intel oneMKL PARDISO direct solver (`solver.mkl_pardiso`).
pub struct MklPardisoSolver {
    api: Arc<MklPardisoApi>,
    deterministic: bool,
    thread_budget: usize,
    resources: SolverResourceConfig,
    ooc_dir: Option<PathBuf>,
    analyze_count: AtomicUsize,
}

impl MklPardisoSolver {
    /// Loads `libmkl_rt.so` via `MKL_RT_PATH` or standard linker search paths.
    pub fn load_default(
        deterministic: bool,
        thread_budget: usize,
        resources: SolverResourceConfig,
    ) -> KernelResult<Self> {
        let ooc_dir = validate_ooc_scratch_dir(&resources)?;
        let api = MklPardisoApi::load_default()?;
        Ok(Self {
            api,
            deterministic,
            thread_budget: thread_budget.max(1),
            resources,
            ooc_dir,
            analyze_count: AtomicUsize::new(0),
        })
    }

    /// Loads an explicit `libmkl_rt.so` shared library path.
    pub fn from_library_path(
        path: &Path,
        deterministic: bool,
        thread_budget: usize,
        resources: SolverResourceConfig,
    ) -> KernelResult<Self> {
        let ooc_dir = validate_ooc_scratch_dir(&resources)?;
        let api = MklPardisoApi::load_path(path)?;
        Ok(Self {
            api,
            deterministic,
            thread_budget: thread_budget.max(1),
            resources,
            ooc_dir,
            analyze_count: AtomicUsize::new(0),
        })
    }

    /// Returns the loaded shared library path/label.
    pub fn library_label(&self) -> &str {
        self.api._lib.label()
    }
}

fn validate_storage(storage: MatrixStorage) -> KernelResult<()> {
    if storage != MatrixStorage::General {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!("solver.mkl_pardiso requires MatrixStorage::General, got {storage:?}"),
        )
        .with_suggestion(
            Suggestion::new(
                "insert_pass",
                format!(
                    "Insert ExpandSymmetryPass to convert {storage:?} storage to General for '{SOLVER_MKL_PARDISO_ID}'"
                ),
            )
            .with_plugin(PASS_EXPAND_SYMMETRY_ID),
        ));
    }
    Ok(())
}

fn pattern_to_one_based_csr_of_transpose(pattern: &SparsityPattern) -> KernelResult<(Vec<c_int>, Vec<c_int>)> {
    let n = pattern.nrows();
    if pattern.ncols() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "solver.mkl_pardiso requires a square matrix, got {}x{}",
                pattern.nrows(),
                pattern.ncols()
            ),
        ));
    }
    let nnz = pattern.nnz();
    let _ = c_int::try_from(n + 1).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("solver.mkl_pardiso dimension n={n} exceeds c_int::MAX"),
        )
    })?;
    let _ = c_int::try_from(nnz + 1).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("solver.mkl_pardiso nnz={nnz} exceeds c_int::MAX"),
        )
    })?;
    let ia: Vec<c_int> = pattern.col_ptrs().iter().map(|&p| (p + 1) as c_int).collect();
    let ja: Vec<c_int> = pattern.row_indices().iter().map(|&r| (r + 1) as c_int).collect();
    Ok((ia, ja))
}

impl LinearSolver for MklPardisoSolver {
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
        let (ia, ja) = pattern_to_one_based_csr_of_transpose(pattern)?;
        let n = pattern.nrows();
        let reusable = if n == 0 {
            None
        } else {
            let ooc_dir = validate_ooc_scratch_dir(&self.resources)?;
            Some(PardisoInstance::init_and_analyze(
                Arc::clone(&self.api),
                n,
                ia.clone(),
                ja.clone(),
                self.deterministic,
                self.thread_budget,
                ooc_dir,
                self.resources.ooc_memory_mb,
            )?)
        };
        self.analyze_count.fetch_add(1, Ordering::AcqRel);
        let slot = Arc::new(SymbolicSlot {
            api: Arc::clone(&self.api),
            pattern_version,
            pattern: pattern.clone(),
            ia,
            ja,
            deterministic: self.deterministic,
            thread_budget: self.thread_budget,
            ooc_dir: self.ooc_dir.clone(),
            ooc_memory_mb: self.resources.ooc_memory_mb,
            reusable: Mutex::new(reusable),
        });
        Ok(Box::new(MklPardisoSymbolicFactor { inner: slot }))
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
                    "solver.mkl_pardiso supports CPU only, got {:?}",
                    matrix.device()
                ),
            ));
        }
        validate_storage(matrix.storage())?;
        let sym = (symbolic as &dyn std::any::Any)
            .downcast_ref::<MklPardisoSymbolicFactor>()
            .ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "SymbolicFactor from backend '{}' is incompatible with '{}'",
                        symbolic.backend_id(),
                        SOLVER_MKL_PARDISO_ID
                    ),
                )
            })?;
        let n = sym.inner.pattern.nrows();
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
        if matrix.col_ptrs() != sym.inner.pattern.col_ptrs()
            || matrix.row_indices() != sym.inner.pattern.row_indices()
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                "Matrix sparsity pattern does not match analyzed MKL PARDISO SymbolicFactor",
            ));
        }
        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in matrix passed to solver.mkl_pardiso",
            ));
        }
        if n == 0 {
            return Ok(Box::new(MklPardisoNumericFactor {
                numeric_version,
                n: 0,
                instance: Mutex::new(None),
                recycle_target: Arc::downgrade(&sym.inner),
            }));
        }

        let taken = sym
            .inner
            .reusable
            .lock()
            .map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "MKL PARDISO symbolic slot mutex poisoned",
                )
            })?
            .take();

        let mut inst = match taken {
            Some(i) => i,
            None => PardisoInstance::init_and_analyze(
                Arc::clone(&sym.inner.api),
                n,
                sym.inner.ia.clone(),
                sym.inner.ja.clone(),
                sym.inner.deterministic,
                sym.inner.thread_budget,
                sym.inner.ooc_dir.clone(),
                sym.inner.ooc_memory_mb,
            )?,
        };
        inst.factorize(matrix.values().to_vec())?;
        Ok(Box::new(MklPardisoNumericFactor {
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

    fn try_solver(resources: SolverResourceConfig) -> Option<MklPardisoSolver> {
        if let Ok(s) = MklPardisoSolver::load_default(true, 1, resources.clone()) {
            return Some(s);
        }
        let conda = Path::new("/home/lurker/miniconda3/lib/libmkl_rt.so");
        if conda.exists() {
            return MklPardisoSolver::from_library_path(conda, true, 1, resources).ok();
        }
        None
    }

    #[test]
    fn mkl_pardiso_rejects_missing_library_cleanly() {
        let err = MklPardisoSolver::from_library_path(
            Path::new("/nonexistent/libmkl_rt.so"),
            true,
            1,
            SolverResourceConfig::default(),
        )
        .err()
        .unwrap();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    }

    #[test]
    fn mkl_pardiso_solves_unsymmetric_saddle_point_and_ooc_when_present() {
        let Some(solver) = try_solver(SolverResourceConfig::default()) else {
            return;
        };

        // 1. Strongly UNSYMMETRIC matrix (proves IPARM(12)=2 solves A x = b, NOT A^T x = b!)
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
        let b = vec![1.0, 2.0, -3.0, 4.0];
        let mut x = vec![0.0; 4];
        let sym = solver.analyze(&unsym.pattern(), pv(1)).unwrap();
        {
            let fac = solver.factorize(sym.as_ref(), &unsym, nv(1, 1)).unwrap();
            fac.solve(&b, &mut x).unwrap();
        }
        let berr = linear_backward_error(&unsym, &x, &b).unwrap();
        assert!(berr < 1e-13, "unsymmetric PARDISO backward error: {berr:e}");

        // 2. Second factorization reuses symbolic analysis (count stays 1)
        let unsym2 = unsym
            .with_updated_values(unsym.values().iter().map(|v| v * 2.0).collect())
            .unwrap();
        let mut x2 = vec![0.0; 4];
        {
            let fac2 = solver.factorize(sym.as_ref(), &unsym2, nv(2, 1)).unwrap();
            fac2.solve(&b, &mut x2).unwrap();
        }
        assert_eq!(solver.symbolic_analyze_count(), Some(1));
        let berr2 = linear_backward_error(&unsym2, &x2, &b).unwrap();
        assert!(berr2 < 1e-13, "reused PARDISO backward error: {berr2:e}");

        // 3. Indefinite Lagrange saddle-point [K C^T; C 0]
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
        assert!(berr_s < 1e-13, "saddle PARDISO backward error: {berr_s:e}");

        // 4. Native disk OOC (IPARM(60)=2) with scratch_dir cleanup
        let scratch = std::env::temp_dir().join(format!(
            "rustulation_pardiso_ooc_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let ooc_solver = try_solver(SolverResourceConfig {
            scratch_dir: Some(scratch.clone()),
            ooc_memory_mb: Some(1),
            allow_ooc: true,
        })
        .unwrap();
        let side = 20usize;
        let n = side * side;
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
        let lap = CscMatrix::from_triplets(n, n, MatrixStorage::General, &triplets).unwrap();
        let rhs_lap: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 3.0).collect();
        let mut sol_lap = vec![0.0; n];
        {
            let sym_ooc = ooc_solver.analyze(&lap.pattern(), pv(3)).unwrap();
            let fac_ooc = ooc_solver.factorize(sym_ooc.as_ref(), &lap, nv(4, 3)).unwrap();
            fac_ooc.solve(&rhs_lap, &mut sol_lap).unwrap();
        }
        let berr_ooc = linear_backward_error(&lap, &sol_lap, &rhs_lap).unwrap();
        let leftover: Vec<_> = std::fs::read_dir(&scratch)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        let _ = std::fs::remove_dir_all(&scratch);
        assert!(berr_ooc < 1e-13, "OOC PARDISO backward error: {berr_ooc:e}");
        assert!(
            leftover.is_empty(),
            "PARDISO OOC left temporary files behind: {leftover:?}"
        );
    }
}
