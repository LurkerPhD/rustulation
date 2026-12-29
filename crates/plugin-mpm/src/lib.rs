//! Explicit APIC Material Point Method (MPM) vertical physical closure plugin (`plugin-mpm`).
//!
//! Reuses L1 `kernel` (`FieldBuffer`, `LocationTag`, `StateArtifact`, `StateBag`,
//! `DomainAdapter`, `WorkflowOperator`), L2 `kits::time` (`TimeStepper` / `run_step_chunk`),
//! and L3 `kits::continuum` + `plugin-materials` (`Elastic` & `DruckerPrager`)
//! with ZERO direct or transitive dependency on `plugin-fem`, `control`, or `deck`.

pub mod apic;
pub mod grid;
pub mod particles;
pub mod stepper;

use kernel::telemetry::DiagnosticError;

/// Error domain identifier for `plugin-mpm`.
pub const DOMAIN_MPM: &str = "plugin.mpm";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn mpm_error(code: impl Into<String>, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_MPM, code, message)
}

pub use apic::{apic_step, bspline_quadratic_1d, ApicStepScratch, ApicStepStats, BSpline1D};
pub use grid::{BackgroundGrid, WallBoundary, WallConditions};
pub use particles::ParticleCloud;
pub use stepper::{
    register_mpm_operators, MpmChunkResultArtifact, MpmDomainAdapter, MpmMaterial,
    MpmStateArtifact, MpmStepChunkOperator, MpmStepper, OP_MPM_STEP_CHUNK, SLOT_MPM_RESULT,
    SLOT_MPM_STATE,
};
