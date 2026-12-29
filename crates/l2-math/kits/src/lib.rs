//! L2 Pure Math Protocol Kits (`algebra` + `diagnostics` + `expr` + `time` + `transfer`).
//!
//! Depends strictly on L1 `kernel`, `serde`, and `thiserror` — zero continuum physics,
//! zero FEM IR (`MeshIR`/`CaseIR`), zero third-party solvers, IO crates, or mesh converters.

pub mod algebra;
pub mod diagnostics;
pub mod expr;
pub mod spatial;
pub mod time;
pub mod transfer;
