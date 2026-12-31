//! Cell-Centered Finite Volume Method (FVM) vertical physical closure plugin (`plugin-fvm`).
//!
//! Reuses L1 `kernel` (`FieldBuffer`, `CscMatrix`, `SparsityPattern`, `LocationTag`,
//! `StateArtifact`, `StateBag`, `DomainAdapter`, `WorkflowOperator`) and L2 `kits` /
//! `plugin-solvers` (`LinearSolver`, `IterativeLinearSolver`, `Preconditioner`, `transfer`)
//! with ZERO direct or transitive dependency on `plugin-fem`, `control`, `deck`, or `kits::variational`.

pub mod discretize;
pub mod mesh;
pub mod navier_stokes;
pub mod openfoam_case;
pub mod solver;
pub mod turbulence;
pub mod vof;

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
    assemble_scalar_transport, assemble_scalar_transport_with_state, compute_flux_balance,
    compute_gradient, green_gauss_gradient, least_squares_gradient, over_relaxed_decomposition,
    AssembledFvSystem, BoundaryCondition, ConvectionScheme, FluxBalanceReport, GradientScheme,
    ScalarTransportSpec, TransientTerm, TvdLimiter,
};
pub use mesh::{BoundaryPatch, CsrGraph, FvMesh};
pub use navier_stokes::{
    solve_navier_stokes, solve_piso, solve_simple, FvmNavierStokesCaseArtifact,
    FvmNavierStokesResultArtifact, FvmSolveNavierStokesOperator, IterationResidual,
    NavierStokesResult, NavierStokesSpec, PressureBc, PressureVelocityAlgorithm, VelocityBc,
    OP_FVM_SOLVE_NAVIER_STOKES, SLOT_FVM_NS_CASE, SLOT_FVM_NS_RESULT,
};
pub use openfoam_case::{
    parse_control_dict, parse_foam_dict, parse_fv_schemes, parse_fv_solution,
    parse_openfoam_p_field, parse_openfoam_u_field, parse_transport_properties, ControlDict,
    FoamEntry, FvLinearSolverEntry, FvSchemes, FvSolution, OpenFoamCase, OpenFoamInternalField,
    OpenFoamScalarField, OpenFoamVectorField, TransportProperties,
};
pub use solver::{
    register_fvm_operators, solve_scalar_transport, solve_scalar_transport_with_gradient,
    FvmCaseArtifact, FvmDomainAdapter, FvmLinearSolverChoice, FvmResultArtifact, FvmSolveResult,
    FvmSolveScalarTransportOperator, OP_FVM_SOLVE_SCALAR_TRANSPORT, SLOT_FVM_CASE,
    SLOT_FVM_RESULT,
};
pub use turbulence::{
    compute_wall_distance, solve_rans_turbulence, wall_law_u_plus, RansModelKind,
    RansTurbulenceResult, RansTurbulenceSpec,
};
pub use vof::{evaluate_vof_state, step_vof_advection, VofConfig, VofState};
