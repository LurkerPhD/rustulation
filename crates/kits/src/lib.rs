//! L2 Domain Protocol Kits for Rustulation (`algebra` + `continuum` + `expr` + `time` + `variational`).
//!
//! Depends strictly on `kernel`, `serde`, and `thiserror` — zero third-party solvers,
//! IO crates, or mesh converters.

pub mod algebra;
pub mod continuum;
pub mod diagnostics;
pub mod expr;
pub mod time;
pub mod transfer;
pub mod variational;
