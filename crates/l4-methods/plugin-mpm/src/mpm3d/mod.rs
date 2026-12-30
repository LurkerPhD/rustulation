//! Native 3D explicit Hu et al. (2018) MLS-MPM engine (`mpm3d`).
//!
//! Provides 3D quadratic B-spline 27-node (`3×3×3`) fused affine momentum + Kirchhoff stress
//! transfers (`D_p^{-1} = (4/dx^2) I`), 6-face frictional domain boundaries, analytical 3D rigid
//! obstacles (`HalfSpace`, `Sphere`, `Box3D`), and 3D finite-strain constitutive updates
//! (Compressible Neo-Hookean, Hencky Drucker-Prager granular plasticity, Simo multiplicative J2
//! von Mises plasticity) reusing L3 `continuum::symmetric_eigen_3x3`.

pub mod constitutive;
pub mod grid;
pub mod particles;
pub mod stepper;

pub use constitutive::{
    det_3x3, evaluate_finite_drucker_prager_3d_batch, evaluate_finite_j2_3d_batch,
    evaluate_neo_hookean_3d_batch, finite_drucker_prager_3d_return_point,
    finite_j2_3d_return_point, hencky_3d_total_strain_energy, mat3_mul,
    neo_hookean_3d_evaluate_point, neo_hookean_3d_total_strain_energy, reconstruct_svd_3x3,
    reconstruct_sym_3x3, svd_3x3, FinitePlasticPointResult3D, MpmMaterial3D, Svd3x3,
};
pub use grid::{
    project_boundary_velocity_3d, suggest_dt_3d, BackgroundGrid3D, RigidObstacle3D,
    WallConditions3D,
};
pub use particles::ParticleCloud3D;
pub use stepper::{mls_mpm_step_3d, MpmStepStats3D, MpmStepper3D};
