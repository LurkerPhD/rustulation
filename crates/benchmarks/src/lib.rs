//! Verification and benchmark suite crate (M0 protocol gates, M1+ physics benchmarks).

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
