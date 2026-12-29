//! Zero-dependency POSIX `dlopen`/`dlsym` dynamic library loader for optional runtime solver
//! backends (`solver.mkl_pardiso`, `solver.umfpack`).
//!
//! Keeping dynamic loading inside pure Apache-2.0 Rust avoids any compile-time or link-time
//! dependency on closed-source (Intel oneMKL) or copyleft (SuiteSparse UMFPACK) libraries.

#[cfg(unix)]
mod imp {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

    const RTLD_NOW: c_int = 0x2;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const RTLD_GLOBAL: c_int = 0x8;
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    const RTLD_GLOBAL: c_int = 0x100;

    #[cfg_attr(any(target_os = "linux", target_os = "android"), link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    fn dl_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    unsafe fn last_dlerror() -> String {
        let ptr = dlerror();
        if ptr.is_null() {
            "unknown dynamic linker error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    /// Process-resident dynamic library handle opened via POSIX `dlopen`.
    ///
    /// Intentionally does not call `dlclose` on drop because native numerical runtimes
    /// (such as Intel MKL / OpenMP `libiomp5`) register process-lifetime thread pools that
    /// are unsafe to unload while a process is still running.
    #[derive(Debug)]
    pub(crate) struct DynLib {
        raw: *mut c_void,
        label: String,
    }

    // SAFETY: Opaque process-wide `dlopen` token; all `dlopen`/`dlsym`/`dlerror` calls are
    // serialized via `dl_lock()`.
    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    impl DynLib {
        pub(crate) fn open_name(name: &str, global: bool) -> KernelResult<Arc<Self>> {
            let c_name = CString::new(name).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Dynamic library name '{name}' contains interior NUL byte"),
                )
            })?;
            let flags = RTLD_NOW | if global { RTLD_GLOBAL } else { RTLD_LOCAL };
            let _guard = dl_lock();
            // SAFETY: `c_name` is a valid NUL-terminated string; `dl_lock` serializes `dlerror`.
            let raw = unsafe {
                let _ = dlerror();
                dlopen(c_name.as_ptr(), flags)
            };
            if raw.is_null() {
                let detail = unsafe { last_dlerror() };
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!("Failed to load runtime solver library '{name}': {detail}"),
                )
                .with_context_str("library", name)
                .with_context_str("dlerror", detail));
            }
            Ok(Arc::new(Self {
                raw,
                label: name.to_string(),
            }))
        }

        pub(crate) fn open_path(path: &Path, global: bool) -> KernelResult<Arc<Self>> {
            let s = path.to_str().ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Dynamic library path '{}' is not valid UTF-8", path.display()),
                )
            })?;
            Self::open_name(s, global)
        }

        /// Tries an explicit environment override first, then candidate SONAMEs/paths in order.
        pub(crate) fn open_candidates(
            env_var: &str,
            candidates: &[&str],
            extra_paths: &[PathBuf],
            global: bool,
        ) -> KernelResult<Arc<Self>> {
            let mut errors = Vec::new();
            if let Ok(override_path) = std::env::var(env_var) {
                let trimmed = override_path.trim();
                if !trimmed.is_empty() {
                    return Self::open_name(trimmed, global);
                }
            }
            for p in extra_paths {
                if p.exists() {
                    match Self::open_path(p, global) {
                        Ok(lib) => return Ok(lib),
                        Err(e) => errors.push(format!("{}: {}", p.display(), e.message)),
                    }
                }
            }
            for &cand in candidates {
                match Self::open_name(cand, global) {
                    Ok(lib) => return Ok(lib),
                    Err(e) => errors.push(format!("{cand}: {}", e.message)),
                }
            }
            Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Unable to locate runtime solver library (set {env_var} to its full path). Tried: {}",
                    errors.join("; ")
                ),
            )
            .with_context_str("env_var", env_var))
        }

        pub(crate) fn symbol_raw(&self, name: &str) -> KernelResult<*mut c_void> {
            let c_name = CString::new(name).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Symbol '{name}' contains interior NUL byte"),
                )
            })?;
            let _guard = dl_lock();
            // SAFETY: `self.raw` is a live process-resident `dlopen` handle.
            let (sym, err_ptr) = unsafe {
                let _ = dlerror();
                let sym = dlsym(self.raw, c_name.as_ptr());
                let err_ptr = dlerror();
                (sym, err_ptr)
            };
            if !err_ptr.is_null() {
                let detail = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "Missing symbol '{name}' in runtime solver library '{}': {detail}",
                        self.label
                    ),
                )
                .with_context_str("symbol", name));
            }
            if sym.is_null() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "Symbol '{name}' resolved to NULL in runtime solver library '{}'",
                        self.label
                    ),
                )
                .with_context_str("symbol", name));
            }
            Ok(sym)
        }

        pub(crate) fn label(&self) -> &str {
            &self.label
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

    #[derive(Debug)]
    pub(crate) struct DynLib;

    impl DynLib {
        pub(crate) fn open_path(path: &Path, _global: bool) -> KernelResult<Arc<Self>> {
            Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Runtime dlopen solver loading is only supported on Unix (requested '{}')",
                    path.display()
                ),
            ))
        }

        pub(crate) fn open_candidates(
            env_var: &str,
            _candidates: &[&str],
            _extra_paths: &[PathBuf],
            _global: bool,
        ) -> KernelResult<Arc<Self>> {
            Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!("Runtime dlopen solver loading ({env_var}) is only supported on Unix"),
            ))
        }

        pub(crate) fn symbol_raw(&self, _name: &str) -> KernelResult<*mut c_void> {
            unreachable!("DynLib cannot be constructed on non-Unix")
        }

        pub(crate) fn label(&self) -> &str {
            ""
        }
    }
}

pub(crate) use imp::DynLib;
