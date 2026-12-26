//! Safe, zero-external-dependency Unix dynamic `.so` C-ABI plugin hot-loader (Track C2).
//!
//! Loads an external shared library exporting two versioned C symbols:
//! - `rustulation_plugin_header() -> *const PluginAbiHeader`
//! - `rustulation_constitutive_eval(*const ConstitutiveBatchAbiArgs) -> i32`
//!
//! Ownership of the OS dynamic-library handle is reference-counted via
//! `Arc<DynamicLibraryHandle>` and closed via `dlclose` on `Drop` strictly after every
//! `DynamicCAbiConstitutive` adapter referencing its symbols has been dropped.

use std::path::Path;
use std::sync::Arc;

use kernel::abi::{
    validate_abi_header, ConstitutiveBatchAbiFn, PluginAbiHeader, RUSTULATION_C_ABI_VERSION,
};
use kernel::plugin::PluginDescriptor;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::continuum::{
    ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel, MaterialStateLayout,
};

use crate::c_abi::CAbiConstitutiveAdapter;

/// Exported C symbol returning `*const PluginAbiHeader`.
pub const SYMBOL_PLUGIN_HEADER: &str = "rustulation_plugin_header";

/// Exported C symbol matching [`ConstitutiveBatchAbiFn`].
pub const SYMBOL_CONSTITUTIVE_EVAL: &str = "rustulation_constitutive_eval";

/// Expected `PluginAbiHeader.slot_id` for dynamically loaded constitutive `.so` plugins.
pub const DYNAMIC_CONSTITUTIVE_SLOT_ID: &str = "constitutive";

#[cfg(unix)]
mod unix_dl {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

    // POSIX `dlopen` flags: resolve all undefined symbols eagerly and keep symbols private.
    const RTLD_NOW: c_int = 0x2;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    const RTLD_LOCAL: c_int = 0x0;

    #[cfg_attr(any(target_os = "linux", target_os = "android"), link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    fn dl_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Reads the last `dlerror()` message while `DL_LOCK` is held.
    unsafe fn last_dlerror_string() -> String {
        let ptr = dlerror();
        if ptr.is_null() {
            "unknown dynamic linker error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    /// RAII handle for a POSIX `dlopen` shared library.
    ///
    /// Wrapped in `Arc<DynamicLibraryHandle>` inside [`super::DynamicCAbiConstitutive`] so
    /// `dlclose` is invoked ONLY when the final adapter referencing the library is dropped.
    #[derive(Debug)]
    pub struct DynamicLibraryHandle {
        raw: *mut c_void,
        path: PathBuf,
    }

    // SAFETY: POSIX dynamic library handles are opaque process-wide tokens. All `dlopen` /
    // `dlsym` / `dlclose` / `dlerror` calls are serialized via `dl_lock()`, and `dlclose`
    // only executes in `Drop` when the `Arc` reference count reaches zero.
    unsafe impl Send for DynamicLibraryHandle {}
    unsafe impl Sync for DynamicLibraryHandle {}

    impl DynamicLibraryHandle {
        /// Opens a shared library at `path` via `dlopen(path, RTLD_NOW | RTLD_LOCAL)`.
        pub fn open(path: &Path) -> KernelResult<Arc<Self>> {
            if !path.exists() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Dynamic plugin library not found: '{}'", path.display()),
                )
                .with_context_str("path", path.display().to_string()));
            }

            let path_bytes = path.as_os_str().as_encoded_bytes();
            let c_path = CString::new(path_bytes).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Dynamic plugin path contains interior NUL byte: '{}'",
                        path.display()
                    ),
                )
                .with_context_str("path", path.display().to_string())
            })?;

            let _guard = dl_lock();
            // SAFETY: `c_path` is a valid NUL-terminated string; `dl_lock` serializes `dlerror`.
            let raw = unsafe {
                let _ = dlerror();
                dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL)
            };
            if raw.is_null() {
                let detail = unsafe { last_dlerror_string() };
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Failed to load dynamic plugin '{}': {detail}",
                        path.display()
                    ),
                )
                .with_context_str("path", path.display().to_string())
                .with_context_str("dlerror", detail));
            }

            Ok(Arc::new(Self {
                raw,
                path: path.to_path_buf(),
            }))
        }

        /// Looks up a raw C symbol address by exact name using `dlsym`.
        pub fn symbol(&self, name: &str) -> KernelResult<*mut c_void> {
            let c_name = CString::new(name).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Symbol name '{name}' contains interior NUL byte"),
                )
                .with_context_str("symbol", name)
            })?;

            let _guard = dl_lock();
            // SAFETY: `self.raw` is a live `dlopen` handle for `&self`, and `c_name` is a
            // valid NUL-terminated C string. `dlerror()` is cleared before `dlsym` per POSIX.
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
                        "Missing required symbol '{name}' in dynamic plugin '{}': {detail}",
                        self.path.display()
                    ),
                )
                .with_context_str("path", self.path.display().to_string())
                .with_context_str("symbol", name)
                .with_context_str("dlerror", detail));
            }
            if sym.is_null() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "Symbol '{name}' resolved to NULL in dynamic plugin '{}'",
                        self.path.display()
                    ),
                )
                .with_context_str("path", self.path.display().to_string())
                .with_context_str("symbol", name));
            }

            Ok(sym)
        }

        /// Returns the filesystem path from which this shared library was loaded.
        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for DynamicLibraryHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                let _guard = dl_lock();
                // SAFETY: `self.raw` was opened by `dlopen` and `Drop` runs strictly once
                // when the final `Arc<DynamicLibraryHandle>` is dropped.
                unsafe {
                    let _ = dlclose(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(unix))]
mod unix_dl {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

    /// Stub handle on non-Unix targets where POSIX `dlopen` is unavailable.
    #[derive(Debug)]
    pub struct DynamicLibraryHandle {
        path: PathBuf,
    }

    impl DynamicLibraryHandle {
        pub fn open(path: &Path) -> KernelResult<Arc<Self>> {
            Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Dynamic .so loading ('{}') is only supported on Unix targets",
                    path.display()
                ),
            )
            .with_context_str("path", path.display().to_string()))
        }

        pub fn path(&self) -> &Path {
            &self.path
        }
    }
}

pub use unix_dl::DynamicLibraryHandle;

/// Prefix layout guaranteed at the start of `PluginAbiHeader` for safe pre-dereference
/// version and struct-size inspection before reading the full header struct.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PluginAbiHeaderPrefix {
    abi_version: u32,
    struct_size: u32,
}

type PluginHeaderAbiFn = unsafe extern "C" fn() -> *const PluginAbiHeader;

// Compile-time invariants verifying function-pointer transmute and prefix offset soundness.
const _: () = {
    assert!(std::mem::size_of::<*mut std::ffi::c_void>() == std::mem::size_of::<PluginHeaderAbiFn>());
    assert!(
        std::mem::size_of::<*mut std::ffi::c_void>()
            == std::mem::size_of::<ConstitutiveBatchAbiFn>()
    );
    assert!(std::mem::size_of::<PluginAbiHeaderPrefix>() <= std::mem::size_of::<PluginAbiHeader>());
    assert!(
        std::mem::align_of::<PluginAbiHeaderPrefix>() <= std::mem::align_of::<PluginAbiHeader>()
    );
};

/// Hot-loaded external `.so` C-ABI constitutive model implementing [`ConstitutiveModel`].
///
/// Field declaration order guarantees `adapter` is dropped BEFORE `library`, so `dlclose`
/// never executes while any live adapter still holds a function pointer into the `.so`.
#[derive(Debug, Clone)]
pub struct DynamicCAbiConstitutive {
    adapter: CAbiConstitutiveAdapter,
    library: Arc<DynamicLibraryHandle>,
}

impl DynamicCAbiConstitutive {
    /// Dynamically loads a stateless constitutive `.so` plugin from `path`, validates its
    /// [`PluginAbiHeader`] (`abi_version`, `struct_size`, UTF-8 `slot_id == "constitutive"`,
    /// `plugin_id`), and resolves `rustulation_constitutive_eval`.
    pub fn load_so(path: impl AsRef<Path>) -> KernelResult<Self> {
        Self::load_so_with_state_layout(path, MaterialStateLayout::stateless())
    }

    /// Dynamically loads a constitutive `.so` plugin from `path` with an explicit SoA
    /// [`MaterialStateLayout`].
    #[cfg(unix)]
    pub fn load_so_with_state_layout(
        path: impl AsRef<Path>,
        state_layout: MaterialStateLayout,
    ) -> KernelResult<Self> {
        let path = path.as_ref();
        // Wrapped in `Arc` immediately: any early error return drops `library` and calls `dlclose`.
        let library = DynamicLibraryHandle::open(path)?;

        let header_sym = library.symbol(SYMBOL_PLUGIN_HEADER)?;
        // SAFETY: POSIX guarantees `dlsym` function symbols can be converted to `extern "C" fn`
        // pointers of matching size (verified by compile-time assertion above).
        let header_fn: PluginHeaderAbiFn = unsafe { std::mem::transmute(header_sym) };

        // SAFETY: Calling the plugin's zero-argument header entrypoint while `library` is loaded.
        let header_ptr = unsafe { header_fn() };
        if header_ptr.is_null() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Dynamic plugin '{}' returned NULL from '{SYMBOL_PLUGIN_HEADER}'",
                    path.display()
                ),
            )
            .with_context_str("path", path.display().to_string())
            .with_context_str("symbol", SYMBOL_PLUGIN_HEADER));
        }
        if !(header_ptr as usize).is_multiple_of(std::mem::align_of::<PluginAbiHeaderPrefix>()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Dynamic plugin '{}' returned misaligned PluginAbiHeader pointer",
                    path.display()
                ),
            )
            .with_context_str("path", path.display().to_string()));
        }

        // Inspect `(abi_version, struct_size)` prefix BEFORE dereferencing the full
        // `PluginAbiHeader`, preventing out-of-bounds reads if a foreign `.so` was compiled
        // against a smaller header struct.
        // SAFETY: `header_ptr` is non-null and aligned for `PluginAbiHeaderPrefix` (8 bytes).
        let prefix = unsafe { std::ptr::read(header_ptr.cast::<PluginAbiHeaderPrefix>()) };
        if prefix.abi_version != RUSTULATION_C_ABI_VERSION {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::PROTOCOL_VERSION_MISMATCH,
                format!(
                    "Dynamic plugin '{}' C-ABI version mismatch: plugin reports v{}, kernel requires v{}",
                    path.display(),
                    prefix.abi_version,
                    RUSTULATION_C_ABI_VERSION
                ),
            )
            .with_context_str("path", path.display().to_string())
            .with_context_u64("plugin_abi_version", u64::from(prefix.abi_version))
            .with_context_u64("expected_abi_version", u64::from(RUSTULATION_C_ABI_VERSION)));
        }

        let expected_size = std::mem::size_of::<PluginAbiHeader>() as u32;
        if prefix.struct_size != expected_size {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::PROTOCOL_VERSION_MISMATCH,
                format!(
                    "Dynamic plugin '{}' PluginAbiHeader struct_size mismatch: plugin reports {} bytes, kernel expects {} bytes",
                    path.display(),
                    prefix.struct_size,
                    expected_size
                ),
            )
            .with_context_str("path", path.display().to_string())
            .with_context_u64("plugin_struct_size", u64::from(prefix.struct_size))
            .with_context_u64("expected_struct_size", u64::from(expected_size)));
        }

        if !(header_ptr as usize).is_multiple_of(std::mem::align_of::<PluginAbiHeader>()) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Dynamic plugin '{}' returned misaligned PluginAbiHeader pointer",
                    path.display()
                ),
            )
            .with_context_str("path", path.display().to_string()));
        }

        // SAFETY: `header_ptr` is non-null, aligned, and its `struct_size` matches
        // `size_of::<PluginAbiHeader>()` while `library` stays loaded.
        let header = unsafe { &*header_ptr };
        let (slot_id, plugin_id) = validate_abi_header(header)?;
        if slot_id != DYNAMIC_CONSTITUTIVE_SLOT_ID {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "DynamicCAbiConstitutive requires slot_id='{DYNAMIC_CONSTITUTIVE_SLOT_ID}', got '{slot_id}'"
                ),
            )
            .with_context_str("path", path.display().to_string())
            .with_context_str("slot_id", slot_id)
            .with_context_str("plugin_id", plugin_id));
        }

        let eval_sym = library.symbol(SYMBOL_CONSTITUTIVE_EVAL)?;
        // SAFETY: POSIX guarantees `dlsym` function symbols can be converted to `extern "C" fn`
        // pointers of matching size.
        let eval_fn: ConstitutiveBatchAbiFn = unsafe { std::mem::transmute(eval_sym) };

        let adapter = CAbiConstitutiveAdapter::try_new(header, eval_fn, state_layout)?;
        Ok(Self { adapter, library })
    }

    #[cfg(not(unix))]
    pub fn load_so_with_state_layout(
        path: impl AsRef<Path>,
        _state_layout: MaterialStateLayout,
    ) -> KernelResult<Self> {
        let _ = DynamicLibraryHandle::open(path.as_ref())?;
        unreachable!("DynamicLibraryHandle::open always returns Err on non-Unix")
    }

    /// Returns the filesystem path of the loaded `.so` library.
    pub fn library_path(&self) -> &Path {
        self.library.path()
    }

    /// Returns the validated slot ID reported by the plugin header.
    pub fn slot_id(&self) -> &str {
        self.adapter.slot_id()
    }

    /// Returns the capability bitmask reported by the plugin header.
    pub fn flags(&self) -> u32 {
        self.adapter.flags()
    }

    /// Returns the underlying `CAbiConstitutiveAdapter` (preserving all safety guards).
    pub fn adapter(&self) -> &CAbiConstitutiveAdapter {
        &self.adapter
    }

    /// Builds a `PluginDescriptor` suitable for registration in `kernel::plugin::PluginRegistry`.
    pub fn descriptor(&self) -> PluginDescriptor {
        self.adapter.descriptor()
    }

    /// Returns the number of live strong references sharing the underlying `dlopen` handle.
    pub fn strong_handle_count(&self) -> usize {
        Arc::strong_count(&self.library)
    }
}

impl ConstitutiveModel for DynamicCAbiConstitutive {
    fn id(&self) -> &str {
        self.adapter.id()
    }

    fn state_layout(&self) -> MaterialStateLayout {
        self.adapter.state_layout()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        self.adapter.evaluate_batch(input, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn dynamic_types_are_send_sync() {
        assert_send_sync::<DynamicLibraryHandle>();
        assert_send_sync::<DynamicCAbiConstitutive>();
    }

    #[test]
    fn missing_file_returns_structured_diagnostic_error() {
        let missing = std::env::temp_dir().join(format!(
            "rustulation_nonexistent_plugin_{}.so",
            std::process::id()
        ));
        let err = DynamicCAbiConstitutive::load_so(&missing).unwrap_err();
        assert_eq!(err.domain.as_str(), ErrorDomain::PLUGIN);
        assert_eq!(err.code.as_str(), ErrorCode::INVALID_ARGUMENT);
        assert!(err.message.contains("not found"));
    }

    #[cfg(unix)]
    #[test]
    fn corrupt_non_elf_file_returns_structured_diagnostic_error() {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let bogus = std::env::temp_dir().join(format!(
            "rustulation_corrupt_plugin_{}_{seq}.so",
            std::process::id()
        ));
        fs::write(&bogus, b"not a valid shared library").unwrap();
        let err = DynamicCAbiConstitutive::load_so(&bogus).unwrap_err();
        let _ = fs::remove_file(&bogus);
        assert_eq!(err.domain.as_str(), ErrorDomain::PLUGIN);
        assert_eq!(err.code.as_str(), ErrorCode::INVALID_ARGUMENT);
        assert!(err.context.contains_key("dlerror"));
    }
}
