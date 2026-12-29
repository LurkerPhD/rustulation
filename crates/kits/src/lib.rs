//! L2/L3 Domain-Agnostic Math & Continuum Protocol Kits (`algebra` + `continuum` + `expr` + `time` + `transfer`).
//!
//! Depends strictly on `kernel`, `serde`, and `thiserror` — zero FEM IR (`MeshIR`/`CaseIR`),
//! zero third-party solvers, IO crates, or mesh converters.

pub mod algebra;
pub mod continuum;
pub mod diagnostics;
pub mod expr;
pub mod time;
pub mod transfer;
