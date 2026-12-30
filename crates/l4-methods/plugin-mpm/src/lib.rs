//! Explicit MLS-MPM (Hu et al. 2018) / APIC Material Point Method vertical physical closure
//! plugin (`plugin-mpm`) targeting Anura3D / Taichi MLS-MPM standards.
//!
//! Reuses L1 `kernel` (`FieldBuffer`, `LocationTag`, `StateArtifact`, `StateBag`,
//! `DomainAdapter`, `WorkflowOperator`), L2 `kits::time` (`TimeStepper` / `run_step_chunk`),
//! and L3 `continuum` + `plugin-materials` (`Elastic`, `NeoHookean`, `DruckerPrager`, `J2Plastic`)
//! with ZERO direct or transitive dependency on `fem-ir`, `plugin-fem`, `plugin-fvm`,
//! `plugin-io`, `control`, or `deck`.

pub mod apic;
pub mod constitutive;
pub mod grid;
pub mod mpm3d;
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

pub use apic::{
    apic_step, bspline_quadratic_1d, mls_mpm_step, mpm_step_with_scheme, ApicStepScratch,
    ApicStepStats, BSpline1D, TransferScheme,
};
pub use constitutive::{
    svd_2x2, DruckerPragerCone, FiniteDruckerPragerParams, FinitePlasticPointResult, Svd2x2,
    FINITE_PLASTIC_NUM_STATE_VARS,
};
pub use grid::{
    project_boundary_velocity, suggest_dt, BackgroundGrid, RigidObstacle, WallBoundary,
    WallConditions,
};
pub use mpm3d::{
    det_3x3, mat3_mul, mls_mpm_step_3d, project_boundary_velocity_3d, reconstruct_svd_3x3,
    reconstruct_sym_3x3, suggest_dt_3d, svd_3x3, BackgroundGrid3D, FinitePlasticPointResult3D,
    MpmMaterial3D, MpmStepStats3D, MpmStepper3D, ParticleCloud3D, RigidObstacle3D, Svd3x3,
    WallConditions3D,
};
pub use particles::ParticleCloud;
pub use stepper::{
    register_mpm_operators, MpmChunkResultArtifact, MpmDomainAdapter, MpmMaterial,
    MpmStateArtifact, MpmStepChunkOperator, MpmStepper, OP_MPM_STEP_CHUNK, SLOT_MPM_RESULT,
    SLOT_MPM_STATE,
};
