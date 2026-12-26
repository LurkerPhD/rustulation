//! Cell-Centered Finite Volume Method (FVM) vertical physical closure plugin (`plugin-fvm`).
//!
//! Reuses `kernel` (`FieldBuffer`, `CscMatrix`, `SparsityPattern`, `LocationTag`),
//! `kits::algebra` (`LinearSolver`, `IterativeLinearSolver`, `Preconditioner` via `FaerLu`,
//! `KrystPcg`, `KrystGmres`), and `control` (`StateArtifact`, `StateBag`, `DomainAdapter`,
//! `WorkflowOperator`, `PortableExecutor`) with ZERO dependency on `plugin-fem`, `deck`,
//! or `kits::variational`.

pub mod discretize;
pub mod mesh;
pub mod solver;

use kernel::telemetry::DiagnosticError;

/// Error domain identifier for `plugin-fvm`.
pub const DOMAIN_FVM: &str = "plugin.fvm";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn fvm_error(code: impl Into<String>, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_FVM, code, message)
}

pub use discretize::{
    assemble_scalar_transport, compute_flux_balance, green_gauss_gradient, AssembledFvSystem,
    BoundaryCondition, ConvectionScheme, FluxBalanceReport, ScalarTransportSpec, TransientTerm,
};
pub use mesh::{BoundaryPatch, CsrGraph, FvMesh};
pub use solver::{
    register_fvm_operators, solve_scalar_transport, FvmCaseArtifact, FvmDomainAdapter,
    FvmLinearSolverChoice, FvmResultArtifact, FvmSolveResult, FvmSolveScalarTransportOperator,
    OP_FVM_SOLVE_SCALAR_TRANSPORT, SLOT_FVM_CASE, SLOT_FVM_RESULT,
};
