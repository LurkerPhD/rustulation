//! Standalone bidirectional CAE deck conversion and mesh inspection subsystem (`rdeck`).
//!
//! Strictly depends only on `kernel` and `kits` (zero solver, constitutive, or FEM plugin deps).

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
