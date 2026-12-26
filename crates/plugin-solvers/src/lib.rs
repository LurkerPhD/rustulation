//! Constraint passes and third-party solver adapters plugin crate (M1+ implementation target).

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
