//! Versioned C-ABI dynamic plugin protocol (§8.2 #4 & §8.4 P2).
//!
//! Pure Rust `#[repr(C)]` ABI definitions with zero external platform/FFI crate
//! dependencies so dynamic shared-library plugins (`.so`/`.dylib`/`.dll`) and
//! statically linked `extern "C"` callbacks share one version-checked binary contract.

use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Current C-ABI protocol version for dynamic native plugins.
pub const RUSTULATION_C_ABI_VERSION: u32 = 1;

/// Maximum byte length allowed for ABI slot/plugin identifier strings.
pub const MAX_ABI_IDENT_LEN: usize = 256;

/// Standard C-ABI return status codes.
pub const ABI_OK: i32 = 0;
pub const ABI_ERR_INVALID_ARGS: i32 = -1;
pub const ABI_ERR_NON_FINITE: i32 = -2;
pub const ABI_ERR_UNSUPPORTED_MODE: i32 = -3;
pub const ABI_ERR_NUMERICAL_FAILURE: i32 = -4;

/// C-ABI analysis mode discriminants passed in `ConstitutiveBatchAbiArgs::analysis_mode`.
pub const ABI_MODE_PLANE_STRESS: u32 = 0;
pub const ABI_MODE_PLANE_STRAIN: u32 = 1;
pub const ABI_MODE_SOLID_3D: u32 = 2;

/// Capability flags bitmask carried in `PluginAbiHeader::flags`.
pub const ABI_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const ABI_FLAG_THREAD_SAFE: u32 = 1 << 1;
pub const ABI_FLAG_SYMMETRIC_TANGENT: u32 = 1 << 2;

/// Stable `#[repr(C)]` header exported by every native dynamic plugin entrypoint.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PluginAbiHeader {
    /// Must equal [`RUSTULATION_C_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `std::mem::size_of::<PluginAbiHeader>() as u32`.
    pub struct_size: u32,
    /// Non-null pointer to UTF-8 slot identifier bytes (not required to be NUL-terminated).
    pub slot_id_ptr: *const u8,
    /// Byte length of `slot_id_ptr`.
    pub slot_id_len: usize,
    /// Non-null pointer to UTF-8 plugin identifier bytes (not required to be NUL-terminated).
    pub plugin_id_ptr: *const u8,
    /// Byte length of `plugin_id_ptr`.
    pub plugin_id_len: usize,
    /// Bitmask of `ABI_FLAG_*` capability bits.
    pub flags: u32,
}

impl PluginAbiHeader {
    /// Constructs a valid `PluginAbiHeader` referencing static UTF-8 slot and plugin IDs.
    pub const fn from_static(slot_id: &'static str, plugin_id: &'static str, flags: u32) -> Self {
        Self {
            abi_version: RUSTULATION_C_ABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            slot_id_ptr: slot_id.as_ptr(),
            slot_id_len: slot_id.len(),
            plugin_id_ptr: plugin_id.as_ptr(),
            plugin_id_len: plugin_id.len(),
            flags,
        }
    }
}

/// Zero-copy SoA batch evaluation argument block for C-ABI constitutive plugins.
///
/// Layout contract:
/// - `strains_ptr`: contiguous `num_points * 6` `f64` input vector components per point.
/// - `committed_state_ptr`: optional (may be null when `state_vars == 0`), contiguous
///   `state_vars * num_points` SoA `f64` array.
/// - `stresses_out_ptr`: contiguous `num_points * 6` `f64` output array.
/// - `tangents_out_ptr`: optional (null if tangents are not requested), contiguous
///   `num_points * 36` row-major 6x6 `f64` output array.
/// - `trial_state_out_ptr`: optional (null when `state_vars == 0` or not requested),
///   contiguous `state_vars * num_points` SoA `f64` output array.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConstitutiveBatchAbiArgs {
    pub num_points: usize,
    pub analysis_mode: u32,
    pub thickness: f64,
    pub strains_ptr: *const f64,
    pub committed_state_ptr: *const f64,
    pub state_vars: usize,
    pub stresses_out_ptr: *mut f64,
    pub tangents_out_ptr: *mut f64,
    pub trial_state_out_ptr: *mut f64,
}

/// Function pointer type for C-ABI batch constitutive evaluation callbacks.
///
/// Returns `ABI_OK` (`0`) on success, or a negative `ABI_ERR_*` status code on failure.
pub type ConstitutiveBatchAbiFn = unsafe extern "C" fn(*const ConstitutiveBatchAbiArgs) -> i32;

/// Validates a `PluginAbiHeader` and extracts its `(slot_id, plugin_id)` UTF-8 slices.
///
/// Checks:
/// 1. `abi_version == RUSTULATION_C_ABI_VERSION`
/// 2. `struct_size == size_of::<PluginAbiHeader>()`
/// 3. Non-null, non-empty, length-bounded `slot_id` and `plugin_id` pointers
/// 4. Valid UTF-8 encoding for both identifiers
///
/// # Safety invariant for callers constructing `PluginAbiHeader`
/// Non-null `slot_id_ptr` and `plugin_id_ptr` must point to readable memory valid for
/// `slot_id_len` and `plugin_id_len` bytes respectively for the lifetime of `header`.
pub fn validate_abi_header<'a>(header: &'a PluginAbiHeader) -> KernelResult<(&'a str, &'a str)> {
    if header.abi_version != RUSTULATION_C_ABI_VERSION {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::PROTOCOL_VERSION_MISMATCH,
            format!(
                "C-ABI version mismatch: plugin reports v{}, kernel requires v{}",
                header.abi_version, RUSTULATION_C_ABI_VERSION
            ),
        )
        .with_context_u64("plugin_abi_version", u64::from(header.abi_version))
        .with_context_u64("expected_abi_version", u64::from(RUSTULATION_C_ABI_VERSION)));
    }

    let expected_size = std::mem::size_of::<PluginAbiHeader>() as u32;
    if header.struct_size != expected_size {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::PROTOCOL_VERSION_MISMATCH,
            format!(
                "PluginAbiHeader struct_size mismatch: plugin reports {} bytes, kernel expects {} bytes",
                header.struct_size, expected_size
            ),
        )
        .with_context_u64("plugin_struct_size", u64::from(header.struct_size))
        .with_context_u64("expected_struct_size", u64::from(expected_size)));
    }

    let slot_id = decode_abi_utf8("slot_id", header.slot_id_ptr, header.slot_id_len)?;
    let plugin_id = decode_abi_utf8("plugin_id", header.plugin_id_ptr, header.plugin_id_len)?;
    Ok((slot_id, plugin_id))
}

fn decode_abi_utf8<'a>(field: &str, ptr: *const u8, len: usize) -> KernelResult<&'a str> {
    if ptr.is_null() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("PluginAbiHeader.{field}_ptr must not be null"),
        )
        .with_context_str("field", field));
    }
    if len == 0 || len > MAX_ABI_IDENT_LEN {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "PluginAbiHeader.{field}_len must be in 1..={MAX_ABI_IDENT_LEN}, got {len}"
            ),
        )
        .with_context_str("field", field)
        .with_context_usize("len", len));
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` readable bytes for lifetime `'a`
    // once non-null and bounded length checks pass.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("PluginAbiHeader.{field} is not valid UTF-8: {e}"),
        )
        .with_context_str("field", field)
    })
}

/// Maps a C-ABI return status code (`0` = ok, negative = error) into `KernelResult<()>`.
pub fn map_abi_return_code(code: i32, plugin_id: &str) -> KernelResult<()> {
    match code {
        ABI_OK => Ok(()),
        ABI_ERR_INVALID_ARGS => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("C-ABI plugin '{plugin_id}' rejected batch arguments (code {code})"),
        )
        .with_context_str("plugin_id", plugin_id)
        .with_context_i64("abi_code", i64::from(code))),
        ABI_ERR_NON_FINITE => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("C-ABI plugin '{plugin_id}' encountered non-finite values (code {code})"),
        )
        .with_context_str("plugin_id", plugin_id)
        .with_context_i64("abi_code", i64::from(code))),
        ABI_ERR_UNSUPPORTED_MODE => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!("C-ABI plugin '{plugin_id}' does not support requested analysis mode (code {code})"),
        )
        .with_context_str("plugin_id", plugin_id)
        .with_context_i64("abi_code", i64::from(code))),
        ABI_ERR_NUMERICAL_FAILURE => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("C-ABI plugin '{plugin_id}' reported numerical failure (code {code})"),
        )
        .with_context_str("plugin_id", plugin_id)
        .with_context_i64("abi_code", i64::from(code))),
        other => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("C-ABI plugin '{plugin_id}' returned unknown error code {other}"),
        )
        .with_context_str("plugin_id", plugin_id)
        .with_context_i64("abi_code", i64::from(other))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_abi_header_extracts_slot_and_plugin_ids() {
        let header = PluginAbiHeader::from_static(
            "material",
            "mat.c_abi_elastic",
            ABI_FLAG_DETERMINISTIC | ABI_FLAG_THREAD_SAFE,
        );
        let (slot, plugin) = validate_abi_header(&header).expect("valid ABI header");
        assert_eq!(slot, "material");
        assert_eq!(plugin, "mat.c_abi_elastic");
    }

    #[test]
    fn abi_header_rejects_version_size_null_and_invalid_utf8() {
        let mut bad_ver = PluginAbiHeader::from_static("material", "mat.custom", 0);
        bad_ver.abi_version = RUSTULATION_C_ABI_VERSION + 1;
        let err = validate_abi_header(&bad_ver).unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::PROTOCOL_VERSION_MISMATCH);

        let mut bad_size = PluginAbiHeader::from_static("material", "mat.custom", 0);
        bad_size.struct_size = 4;
        let err_sz = validate_abi_header(&bad_size).unwrap_err();
        assert_eq!(err_sz.code.as_str(), ErrorCode::PROTOCOL_VERSION_MISMATCH);

        let mut null_slot = PluginAbiHeader::from_static("material", "mat.custom", 0);
        null_slot.slot_id_ptr = std::ptr::null();
        assert_eq!(
            validate_abi_header(&null_slot).unwrap_err().code.as_str(),
            ErrorCode::INVALID_ARGUMENT
        );

        let bad_utf8: [u8; 3] = [0xFF, 0xFE, 0xFD];
        let invalid_utf8 = PluginAbiHeader {
            abi_version: RUSTULATION_C_ABI_VERSION,
            struct_size: std::mem::size_of::<PluginAbiHeader>() as u32,
            slot_id_ptr: b"material".as_ptr(),
            slot_id_len: 8,
            plugin_id_ptr: bad_utf8.as_ptr(),
            plugin_id_len: bad_utf8.len(),
            flags: 0,
        };
        assert_eq!(
            validate_abi_header(&invalid_utf8).unwrap_err().code.as_str(),
            ErrorCode::INVALID_ARGUMENT
        );
    }

    #[test]
    fn abi_return_codes_map_cleanly() {
        assert!(map_abi_return_code(ABI_OK, "mat.x").is_ok());
        assert_eq!(
            map_abi_return_code(ABI_ERR_INVALID_ARGS, "mat.x")
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::INVALID_ARGUMENT
        );
        assert_eq!(
            map_abi_return_code(ABI_ERR_UNSUPPORTED_MODE, "mat.x")
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::CAPABILITY_MISMATCH
        );
        assert_eq!(
            map_abi_return_code(ABI_ERR_NON_FINITE, "mat.x")
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::NUMERICAL_FAILURE
        );
    }
}
