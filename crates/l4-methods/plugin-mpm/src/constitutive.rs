//! Finite-strain hyperelastic and multiplicative elastoplastic constitutive kernels for 2D MLS-MPM.
//!
//! Reuses L3 `continuum` (`AnalysisMode`, `DeformationGradient`, `Stress`) and L3 `plugin-materials`
//! parameter models (`NeoHookean`, `DruckerPrager`, `J2Plastic`) with ZERO L4 sibling dependencies.
//!
//! ## Formulations
//! 1. **Compressible Neo-Hookean Hyperelasticity**:
//!    - Strain energy density: $\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2$
//!    - Exact Kirchhoff stress: $\boldsymbol{\tau} = \mu(\mathbf{F}\mathbf{F}^T - \mathbf{I}) + \lambda \ln(J) \mathbf{I}$
//! 2. **Finite-Strain Drucker-Prager Granular Plasticity** (Klár et al. 2016 / Anura3D Hencky space):
//!    - Exact signed 2×2 SVD $\mathbf{F}^e_{2\times 2} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ with out-of-plane $\varepsilon^e_{zz} = \ln F^e_{zz}$
//!    - Return mapping in principal logarithmic (Hencky) strain space with friction angle $\phi$,
//!      cohesion $c$, dilatancy $\psi$, isotropic hardening $H$, and tension cutoff $p_t$
//!    - Supports both Plane-Strain Mohr-Coulomb matching (Bui et al. 2008 / Anura3D) and Triaxial Compression matching
//! 3. **Finite-Strain Multiplicative J2 von Mises Elastoplasticity** (Simo 1992 / Hu et al. 2018):
//!    - Multiplicative radial return mapping in principal Hencky stretch space with yield stress $\sigma_y$
//!      and linear isotropic hardening $H$, preserving exact plastic incompressibility ($\det \mathbf{F}^p = 1$).
//!
//! ## Finite-Strain Plasticity SoA State Layout (`FINITE_PLASTIC_NUM_STATE_VARS = 4`)
//! All four per-particle variables are zero-initialized at the undeformed stress-free state:
//! - slot `0`: `eps_zz_e = ln(F^e_zz)` (0.0 corresponds to $F^e_{zz} = 1$)
//! - slot `1`: `kappa` (equivalent plastic strain $\kappa \ge 0$)
//! - slot `2`: `plastic_dissipation` (cumulative plastic dissipation per unit reference volume $V_p^0$)
//! - slot `3`: `ln_jp = ln(J^p)` (0.0 corresponds to $J^p = 1$)

use continuum::{AnalysisMode, DeformationGradient, FiniteStrainConstitutiveModel, Stress};
use kernel::telemetry::{ErrorCode, KernelResult};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use serde::{Deserialize, Serialize};

use crate::mpm_error;

/// Number of per-particle SoA history variables for finite-strain plasticity models
/// (`FiniteDruckerPrager` and `FiniteJ2Plastic`).
pub const FINITE_PLASTIC_NUM_STATE_VARS: usize = 4;

/// Minimum admissible principal stretch safeguard before logarithm evaluation.
const MIN_STRETCH: f64 = 1e-6;

/// Parallel chunking threshold for deterministic `std::thread::scope` particle loops.
pub(crate) const PARALLEL_PARTICLE_THRESHOLD: usize = 4096;

/// Signed 2×2 Singular Value Decomposition `F = U * diag(sigma[0], sigma[1]) * V^T`
/// with proper rotations `det(U) = det(V) = +1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svd2x2 {
    /// 2×2 left rotation matrix `U` in row-major order `[U00, U01, U10, U11]`.
    pub u: [f64; 4],
    /// Signed singular values `[sigma_1, sigma_2]`.
    pub sigma: [f64; 2],
    /// 2×2 right rotation matrix `V` in row-major order `[V00, V01, V10, V11]`.
    pub v: [f64; 4],
}

/// Computes the exact analytical signed 2×2 SVD `F = U * diag(sigma) * V^T` with `det(U) = det(V) = +1`.
///
/// Uses closed-form polar decomposition `F = R S` followed by Jacobi diagonalization of symmetric `S = V Σ V^T`,
/// requiring zero iterations and handling repeated singular values without singularity.
#[inline]
pub fn svd_2x2(f: [f64; 4]) -> Svd2x2 {
    let [f00, f01, f10, f11] = f;

    // 1. Polar rotation R = [[cr, -sr], [sr, cr]] such that S = R^T F is symmetric.
    let e = 0.5 * (f00 + f11);
    let g = 0.5 * (f10 - f01);
    let r_angle = g.atan2(e);
    let (sr, cr) = r_angle.sin_cos();

    // S = R^T F (symmetric 2x2)
    let s00 = cr * f00 + sr * f10;
    let s01 = cr * f01 + sr * f11;
    let s11 = -sr * f01 + cr * f11;

    // 2. Diagonalize symmetric S = V diag(sigma) V^T
    let v_angle = 0.5 * (2.0 * s01).atan2(s00 - s11);
    let (sv, cv) = v_angle.sin_cos();

    let c2 = cv * cv;
    let s2 = sv * sv;
    let two_cs = 2.0 * cv * sv;
    let sigma0 = c2 * s00 + two_cs * s01 + s2 * s11;
    let sigma1 = s2 * s00 - two_cs * s01 + c2 * s11;

    // U = R * V (composition of 2D rotations = rotation by r_angle + v_angle)
    let u_angle = r_angle + v_angle;
    let (su, cu) = u_angle.sin_cos();

    Svd2x2 {
        u: [cu, -su, su, cu],
        sigma: [sigma0, sigma1],
        v: [cv, -sv, sv, cv],
    }
}

/// Reconstructs a 2×2 matrix `U * diag(d0, d1) * V^T` in row-major order.
#[inline]
pub fn reconstruct_svd_2x2(u: [f64; 4], d0: f64, d1: f64, v: [f64; 4]) -> [f64; 4] {
    let ud00 = u[0] * d0;
    let ud01 = u[1] * d1;
    let ud10 = u[2] * d0;
    let ud11 = u[3] * d1;
    [
        ud00 * v[0] + ud01 * v[1],
        ud00 * v[2] + ud01 * v[3],
        ud10 * v[0] + ud11 * v[1],
        ud10 * v[2] + ud11 * v[3],
    ]
}

/// Reconstructs a symmetric 2×2 tensor `U * diag(t0, t1) * U^T` as `(t_xx, t_yy, t_xy)`.
#[inline]
pub fn reconstruct_sym_2x2(u: [f64; 4], t0: f64, t1: f64) -> (f64, f64, f64) {
    let txx = u[0] * u[0] * t0 + u[1] * u[1] * t1;
    let tyy = u[2] * u[2] * t0 + u[3] * u[3] * t1;
    let txy = u[0] * u[2] * t0 + u[1] * u[3] * t1;
    (txx, tyy, txy)
}

/// Drucker-Prager cone matching convention against Mohr-Coulomb `(c, phi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DruckerPragerCone {
    /// Plane-strain Mohr-Coulomb matching (Bui et al. 2008 / Anura3D standard for 2D geomechanics):
    /// `eta = 3 tan(phi) / sqrt(9 + 12 tan^2(phi))`, `xi = 3 / sqrt(9 + 12 tan^2(phi))`.
    #[default]
    PlaneStrain,
    /// 3D triaxial compression (circumscribed) matching (matches `plugin_materials::DruckerPrager` / Klár et al. 2016):
    /// `eta = 6 sin(phi) / (sqrt(3) (3 - sin(phi)))`, `xi = 6 cos(phi) / (sqrt(3) (3 - sin(phi)))`.
    TriaxialCompression,
}

/// Finite-strain Drucker-Prager granular plasticity parameters wrapping `plugin_materials::DruckerPrager`
/// with cone-matching mode and optional tension cutoff `p_max` (tension-positive mean Kirchhoff stress limit).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FiniteDruckerPragerParams {
    pub model: DruckerPrager,
    /// Optional tension cutoff `p_t >= 0` capping mean tensile stress `p <= p_t`.
    /// When `None`, the natural Drucker-Prager cone apex `p_apex = xi * c / eta` caps tension
    /// (which is identically `0.0` for cohesionless sand `c = 0`).
    pub tension_cutoff: Option<f64>,
    pub cone: DruckerPragerCone,
}

impl FiniteDruckerPragerParams {
    /// Creates finite-strain Drucker-Prager parameters using Plane-Strain Mohr-Coulomb matching
    /// (recommended for 2D Anura3D / Bui et al. 2008 granular benchmarks).
    pub fn plane_strain(model: DruckerPrager) -> Self {
        Self {
            model,
            tension_cutoff: None,
            cone: DruckerPragerCone::PlaneStrain,
        }
    }

    /// Creates finite-strain Drucker-Prager parameters using 3D Triaxial-Compression matching
    /// (matches Klár et al. 2016 and `plugin_materials::DruckerPrager::eta()`).
    pub fn triaxial_compression(model: DruckerPrager) -> Self {
        Self {
            model,
            tension_cutoff: None,
            cone: DruckerPragerCone::TriaxialCompression,
        }
    }

    /// Sets an explicit tension cutoff `p_t >= 0` (tension-positive mean stress ceiling).
    pub fn with_tension_cutoff(mut self, p_max: f64) -> KernelResult<Self> {
        if !p_max.is_finite() || p_max < 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Tension cutoff must be finite and >= 0, got {p_max}"),
            ));
        }
        self.tension_cutoff = Some(p_max);
        Ok(self)
    }

    /// Yield cone pressure sensitivity `eta`.
    #[inline]
    pub fn eta(&self) -> f64 {
        match self.cone {
            DruckerPragerCone::PlaneStrain => {
                let t = self.model.phi_deg().to_radians().tan();
                3.0 * t / (9.0 + 12.0 * t * t).sqrt()
            }
            DruckerPragerCone::TriaxialCompression => self.model.eta(),
        }
    }

    /// Plastic potential dilatancy slope `eta_bar`.
    #[inline]
    pub fn eta_bar(&self) -> f64 {
        match self.cone {
            DruckerPragerCone::PlaneStrain => {
                let t = self.model.psi_deg().to_radians().tan();
                3.0 * t / (9.0 + 12.0 * t * t).sqrt()
            }
            DruckerPragerCone::TriaxialCompression => self.model.eta_bar(),
        }
    }

    /// Cohesion multiplier `xi`.
    #[inline]
    pub fn xi(&self) -> f64 {
        match self.cone {
            DruckerPragerCone::PlaneStrain => {
                let t = self.model.phi_deg().to_radians().tan();
                3.0 / (9.0 + 12.0 * t * t).sqrt()
            }
            DruckerPragerCone::TriaxialCompression => self.model.xi(),
        }
    }
}

// ============================================================================
// 1. Compressible Neo-Hookean Hyperelasticity
// ============================================================================

/// Evaluates exact compressible Neo-Hookean Kirchhoff stress, Cauchy stress, Jacobian, and
/// strain energy density for a single 2D particle deformation gradient `f = [F00, F01, F10, F11]`:
///
/// $$\boldsymbol{\tau} = \mu (\mathbf{F}\mathbf{F}^T - \mathbf{I}) + \lambda \ln(J) \mathbf{I}$$
/// $$\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln(J) + \frac{\lambda}{2}(\ln J)^2$$
#[inline]
pub fn neo_hookean_evaluate_point(
    nh: &NeoHookean,
    f: [f64; 4],
    mode: AnalysisMode,
) -> KernelResult<(Stress, f64, f64)> {
    let mu = nh.shear_modulus();
    let lambda = nh.lame_lambda();
    let j2d = f[0] * f[3] - f[1] * f[2];
    if !j2d.is_finite() || j2d <= 1e-12 {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("NeoHookean non-positive 2D Jacobian det(F) = {j2d:.6e}"),
        ));
    }

    let f33 = match mode {
        AnalysisMode::PlaneStrain | AnalysisMode::Solid3D => 1.0,
        AnalysisMode::PlaneStress { .. } => {
            let f3d = DeformationGradient([f[0], f[1], 0.0, f[2], f[3], 0.0, 0.0, 0.0, 1.0]);
            nh.plane_stress_f33(f3d)?
        }
    };
    let j = j2d * f33;
    let ln_j = j.ln();

    // Left Cauchy-Green tensor b = F F^T
    let bxx = f[0] * f[0] + f[1] * f[1];
    let byy = f[2] * f[2] + f[3] * f[3];
    let bxy = f[0] * f[2] + f[1] * f[3];
    let bzz = f33 * f33;

    // Exact Kirchhoff stress tau = mu * (b - I) + lambda * ln(J) * I
    let lam_ln_j = lambda * ln_j;
    let txx = mu * (bxx - 1.0) + lam_ln_j;
    let tyy = mu * (byy - 1.0) + lam_ln_j;
    let tzz = match mode {
        AnalysisMode::PlaneStress { .. } => 0.0,
        AnalysisMode::PlaneStrain | AnalysisMode::Solid3D => mu * (bzz - 1.0) + lam_ln_j,
    };
    let txy = mu * bxy;

    let inv_j = 1.0 / j;
    let cauchy = Stress([txx * inv_j, tyy * inv_j, tzz * inv_j, txy * inv_j, 0.0, 0.0]);
    let i1 = bxx + byy + bzz;
    let psi = 0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lambda * ln_j * ln_j;

    Ok((cauchy, j, psi))
}

/// Evaluates compressible Neo-Hookean stresses across all particles (deterministic parallel for large clouds).
pub fn evaluate_neo_hookean_batch(
    nh: &NeoHookean,
    mode: AnalysisMode,
    f_def: &[[f64; 4]],
    stresses: &mut [Stress],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "NeoHookean batch stress/f_def length mismatch",
        ));
    }

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let (s, _, _) = neo_hookean_evaluate_point(nh, f_def[p], mode)?;
            stresses[p] = s;
        }
        return Ok(());
    }

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    let chunk = n.div_ceil(threads);
    let results: Vec<KernelResult<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (f_chunk, s_chunk) in f_def.chunks(chunk).zip(stresses.chunks_mut(chunk)) {
            handles.push(s.spawn(move || {
                for (f, st) in f_chunk.iter().zip(s_chunk.iter_mut()) {
                    let (cauchy, _, _) = neo_hookean_evaluate_point(nh, *f, mode)?;
                    *st = cauchy;
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in results {
        r?;
    }
    Ok(())
}

/// Exact total Neo-Hookean strain energy `sum_p V_p0 * Psi(F_p)`.
pub fn neo_hookean_total_strain_energy(
    nh: &NeoHookean,
    mode: AnalysisMode,
    f_def: &[[f64; 4]],
    vol0: &[f64],
) -> f64 {
    let mut total = 0.0;
    for p in 0..f_def.len() {
        if let Ok((_, _, psi)) = neo_hookean_evaluate_point(nh, f_def[p], mode) {
            total += vol0[p] * psi;
        }
    }
    total
}

// ============================================================================
// 2. Finite-Strain Drucker-Prager Plasticity (Hencky / Logarithmic Strain Space)
// ============================================================================

/// Result of single-point finite-strain Hencky elastoplastic return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinitePlasticPointResult {
    pub f_elastic: [f64; 4],
    pub eps_zz_e: f64,
    pub cauchy_stress: Stress,
    pub kappa: f64,
    pub delta_dissipation: f64,
    pub delta_ln_jp: f64,
    pub strain_energy_density: f64,
    pub yielded: bool,
}

/// Single-point finite-strain Drucker-Prager return mapping in principal Hencky logarithmic strain space
/// (Klár et al. 2016 / Anura3D standard) with friction angle `phi`, cohesion `c`, dilatancy `psi`,
/// isotropic cohesion hardening `H`, and optional tension cutoff.
#[inline]
pub fn finite_drucker_prager_return_point(
    params: &FiniteDruckerPragerParams,
    f_trial: [f64; 4],
    eps_zz_trial: f64,
    kappa_n: f64,
) -> KernelResult<FinitePlasticPointResult> {
    if f_trial.iter().any(|v| !v.is_finite()) || !eps_zz_trial.is_finite() || !kappa_n.is_finite() {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite input to finite Drucker-Prager return mapping",
        ));
    }

    let mu = params.model.shear_modulus();
    let lambda = params.model.lame_lambda();
    let k_bulk = params.model.bulk_modulus();
    let c0 = params.model.cohesion();
    let h = params.model.hardening();
    let eta = params.eta();
    let eta_bar = params.eta_bar();
    let xi = params.xi();

    let svd = svd_2x2(f_trial);
    let lam1 = svd.sigma[0].max(MIN_STRETCH);
    let lam2 = svd.sigma[1].max(MIN_STRETCH);
    let eps_tr = [lam1.ln(), lam2.ln(), eps_zz_trial];

    let eps_v_tr = eps_tr[0] + eps_tr[1] + eps_tr[2];
    let mean_e_tr = eps_v_tr / 3.0;
    let dev_tr = [
        eps_tr[0] - mean_e_tr,
        eps_tr[1] - mean_e_tr,
        eps_tr[2] - mean_e_tr,
    ];

    // Hencky trial Kirchhoff stress invariants:
    // p_tr = K * tr(eps_tr), s_tr = 2 * mu * dev(eps_tr), rho_tr = sqrt(J2) = sqrt(2) * mu * ||dev(eps_tr)||
    let p_tr = k_bulk * eps_v_tr;
    let dev_norm_sq = dev_tr[0] * dev_tr[0] + dev_tr[1] * dev_tr[1] + dev_tr[2] * dev_tr[2];
    let dev_norm = dev_norm_sq.sqrt();
    let rho_tr = std::f64::consts::SQRT_2 * mu * dev_norm;

    let c_n = c0 + h * kappa_n;
    let p_apex = if eta > 1e-14 {
        (xi * c_n) / eta
    } else {
        f64::INFINITY
    };
    let p_limit = params
        .tension_cutoff
        .map_or(p_apex, |pt| pt.min(p_apex));

    let f_tr = rho_tr + eta * p_tr - xi * c_n;

    let (eps_e, kappa_new, yielded) = if f_tr <= 0.0 && p_tr <= p_limit {
        // Branch 1: Purely elastic
        (eps_tr, kappa_n, false)
    } else {
        // Candidate smooth cone return
        let d_cone = mu + k_bulk * eta * eta_bar + xi * xi * h;
        let dgamma_cone = (f_tr / d_cone).max(0.0);
        let rho_cone = rho_tr - mu * dgamma_cone;
        let p_cone = p_tr - k_bulk * eta_bar * dgamma_cone;

        if f_tr > 0.0 && rho_cone > 0.0 && rho_tr > 1e-30 && p_cone <= p_limit {
            // Branch 2: Smooth Drucker-Prager cone return
            let scale = rho_cone / rho_tr;
            let eps_v_new = p_cone / k_bulk;
            let third = eps_v_new / 3.0;
            let eps_new = [
                scale * dev_tr[0] + third,
                scale * dev_tr[1] + third,
                scale * dev_tr[2] + third,
            ];
            (eps_new, kappa_n + xi * dgamma_cone, true)
        } else if rho_cone <= 0.0 || rho_tr <= 1e-30 {
            // Branch 3: Apex / tensile collapse return (deviatoric strain fully relaxed, p <= p_limit)
            let alpha_apex = if eta_bar > 0.0 { eta_bar } else { eta };
            let d_apex = k_bulk * eta * alpha_apex + xi * xi * h;
            let dgamma_apex = if d_apex > 0.0 && eta > 1e-14 {
                ((eta * p_tr - xi * c_n) / d_apex).max(0.0)
            } else {
                0.0
            };
            let p_apex_new = (p_tr - k_bulk * alpha_apex * dgamma_apex).min(p_limit);
            let eps_v_new = p_apex_new / k_bulk;
            let third = eps_v_new / 3.0;
            ([third, third, third], kappa_n + xi * dgamma_apex, true)
        } else {
            // Branch 4: Explicit tension cutoff p_new = p_limit < p_apex with cone-clamped deviatoric stress
            let rho_cap = (xi * c_n - eta * p_limit).max(0.0);
            let scale = if rho_tr > rho_cap && rho_tr > 1e-30 {
                rho_cap / rho_tr
            } else {
                1.0
            };
            let eps_v_new = p_limit / k_bulk;
            let third = eps_v_new / 3.0;
            let eps_new = [
                scale * dev_tr[0] + third,
                scale * dev_tr[1] + third,
                scale * dev_tr[2] + third,
            ];
            let dgamma_approx = if rho_tr > rho_cap {
                (rho_tr - rho_cap) / mu
            } else {
                (p_tr - p_limit) / (3.0 * k_bulk)
            };
            (eps_new, kappa_n + xi * dgamma_approx.max(0.0), true)
        }
    };

    // Reconstruct projected elastic deformation gradient F^e = U * diag(exp(eps_1), exp(eps_2)) * V^T
    let l1_e = eps_e[0].exp();
    let l2_e = eps_e[1].exp();
    let l3_e = eps_e[2].exp();
    let f_elastic = reconstruct_svd_2x2(svd.u, l1_e, l2_e, svd.v);

    // Hencky principal Kirchhoff stresses: tau_i = 2 * mu * eps_i^e + lambda * tr(eps^e)
    let eps_v_e = eps_e[0] + eps_e[1] + eps_e[2];
    let tau1 = 2.0 * mu * eps_e[0] + lambda * eps_v_e;
    let tau2 = 2.0 * mu * eps_e[1] + lambda * eps_v_e;
    let tau3 = 2.0 * mu * eps_e[2] + lambda * eps_v_e;

    let (txx, tyy, txy) = reconstruct_sym_2x2(svd.u, tau1, tau2);
    let je = l1_e * l2_e * l3_e;
    let inv_je = 1.0 / je;
    let cauchy_stress = Stress([
        txx * inv_je,
        tyy * inv_je,
        tau3 * inv_je,
        txy * inv_je,
        0.0,
        0.0,
    ]);

    let deps_p = [
        eps_tr[0] - eps_e[0],
        eps_tr[1] - eps_e[1],
        eps_tr[2] - eps_e[2],
    ];
    let delta_dissipation = (tau1 * deps_p[0] + tau2 * deps_p[1] + tau3 * deps_p[2]).max(0.0);
    let delta_ln_jp = eps_v_tr - eps_v_e;
    let psi = mu * (eps_e[0] * eps_e[0] + eps_e[1] * eps_e[1] + eps_e[2] * eps_e[2])
        + 0.5 * lambda * eps_v_e * eps_v_e;

    Ok(FinitePlasticPointResult {
        f_elastic,
        eps_zz_e: eps_e[2],
        cauchy_stress,
        kappa: kappa_new,
        delta_dissipation,
        delta_ln_jp,
        strain_energy_density: psi,
        yielded,
    })
}

/// Batch finite-strain Drucker-Prager return mapping updating `f_def`, `stresses`, and 4-var `mat_state`.
pub fn evaluate_finite_drucker_prager_batch(
    params: &FiniteDruckerPragerParams,
    f_def: &mut [[f64; 4]],
    stresses: &mut [Stress],
    committed_state: &[f64],
    trial_state: &mut [f64],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n
        || committed_state.len() != FINITE_PLASTIC_NUM_STATE_VARS * n
        || trial_state.len() != FINITE_PLASTIC_NUM_STATE_VARS * n
    {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "FiniteDruckerPrager batch buffer length mismatch",
        ));
    }

    let (old_eps_zz, rest) = committed_state.split_at(n);
    let (old_kappa, rest) = rest.split_at(n);
    let (old_diss, old_ln_jp) = rest.split_at(n);

    let (new_eps_zz, rest) = trial_state.split_at_mut(n);
    let (new_kappa, rest) = rest.split_at_mut(n);
    let (new_diss, new_ln_jp) = rest.split_at_mut(n);

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let res = finite_drucker_prager_return_point(
                params,
                f_def[p],
                old_eps_zz[p],
                old_kappa[p],
            )?;
            f_def[p] = res.f_elastic;
            stresses[p] = res.cauchy_stress;
            new_eps_zz[p] = res.eps_zz_e;
            new_kappa[p] = res.kappa;
            new_diss[p] = old_diss[p] + res.delta_dissipation;
            new_ln_jp[p] = old_ln_jp[p] + res.delta_ln_jp;
        }
        return Ok(());
    }

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    let chunk = n.div_ceil(threads);
    let results: Vec<KernelResult<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        let mut f_it = f_def.chunks_mut(chunk);
        let mut st_it = stresses.chunks_mut(chunk);
        let mut o_ez_it = old_eps_zz.chunks(chunk);
        let mut o_k_it = old_kappa.chunks(chunk);
        let mut o_d_it = old_diss.chunks(chunk);
        let mut o_jp_it = old_ln_jp.chunks(chunk);
        let mut n_ez_it = new_eps_zz.chunks_mut(chunk);
        let mut n_k_it = new_kappa.chunks_mut(chunk);
        let mut n_d_it = new_diss.chunks_mut(chunk);
        let mut n_jp_it = new_ln_jp.chunks_mut(chunk);

        while let (
            Some(fc),
            Some(stc),
            Some(oez),
            Some(ok),
            Some(od),
            Some(ojp),
            Some(nez),
            Some(nk),
            Some(nd),
            Some(njp),
        ) = (
            f_it.next(),
            st_it.next(),
            o_ez_it.next(),
            o_k_it.next(),
            o_d_it.next(),
            o_jp_it.next(),
            n_ez_it.next(),
            n_k_it.next(),
            n_d_it.next(),
            n_jp_it.next(),
        ) {
            handles.push(s.spawn(move || {
                for p in 0..fc.len() {
                    let res =
                        finite_drucker_prager_return_point(params, fc[p], oez[p], ok[p])?;
                    fc[p] = res.f_elastic;
                    stc[p] = res.cauchy_stress;
                    nez[p] = res.eps_zz_e;
                    nk[p] = res.kappa;
                    nd[p] = od[p] + res.delta_dissipation;
                    njp[p] = ojp[p] + res.delta_ln_jp;
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in results {
        r?;
    }
    Ok(())
}

// ============================================================================
// 3. Finite-Strain Multiplicative J2 von Mises Plasticity (Simo 1992)
// ============================================================================

/// Single-point multiplicative finite-strain J2 von Mises return mapping in principal Hencky
/// logarithmic stretch space with linear isotropic hardening `sigma_y(kappa) = sigma_y0 + H * kappa`.
///
/// Guarantees exact plastic incompressibility (`tr(deps^p) == 0`, `det(F^p) == 1`) and strict
/// elastic strain energy decrease during plastic yielding.
#[inline]
pub fn finite_j2_return_point(
    j2: &J2Plastic,
    f_trial: [f64; 4],
    eps_zz_trial: f64,
    kappa_n: f64,
) -> KernelResult<FinitePlasticPointResult> {
    if f_trial.iter().any(|v| !v.is_finite()) || !eps_zz_trial.is_finite() || !kappa_n.is_finite() {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite input to finite J2 return mapping",
        ));
    }

    let mu = j2.shear_modulus();
    let lambda = j2.lame_lambda();
    let sigma_y0 = j2.yield_stress();
    let h = j2.hardening_modulus();

    let svd = svd_2x2(f_trial);
    let lam1 = svd.sigma[0].max(MIN_STRETCH);
    let lam2 = svd.sigma[1].max(MIN_STRETCH);
    let eps_tr = [lam1.ln(), lam2.ln(), eps_zz_trial];

    let eps_v = eps_tr[0] + eps_tr[1] + eps_tr[2];
    let mean_e = eps_v / 3.0;
    let dev_tr = [
        eps_tr[0] - mean_e,
        eps_tr[1] - mean_e,
        eps_tr[2] - mean_e,
    ];

    // Trial von Mises Kirchhoff stress: q_tr = sqrt(3/2) * ||2 mu dev_tr|| = sqrt(6) * mu * ||dev_tr||
    let dev_norm_sq = dev_tr[0] * dev_tr[0] + dev_tr[1] * dev_tr[1] + dev_tr[2] * dev_tr[2];
    let q_tr = (6.0_f64).sqrt() * mu * dev_norm_sq.sqrt();

    let sy_n = sigma_y0 + h * kappa_n;
    let f_tr = q_tr - sy_n;

    let (eps_e, kappa_new, delta_dissipation, yielded) = if f_tr <= 1e-14 * sigma_y0 || q_tr <= 1e-30 {
        (eps_tr, kappa_n, 0.0, false)
    } else {
        // Exact closed-form radial return in principal Hencky space:
        // dgamma = f_tr / (3*mu + H), scale = 1 - 3*mu*dgamma / q_tr
        let dgamma = f_tr / (3.0 * mu + h);
        let scale = (1.0 - (3.0 * mu * dgamma) / q_tr).max(0.0);
        let eps_new = [
            scale * dev_tr[0] + mean_e,
            scale * dev_tr[1] + mean_e,
            scale * dev_tr[2] + mean_e,
        ];
        let kappa_new = kappa_n + dgamma;
        let q_new = sigma_y0 + h * kappa_new;
        // Plastic work per unit reference volume: s_new : deps^p = q_new * dgamma > 0
        let diss = q_new * dgamma;
        (eps_new, kappa_new, diss, true)
    };

    // Reconstruct F^e = U * diag(exp(eps_1), exp(eps_2)) * V^T
    let l1_e = eps_e[0].exp();
    let l2_e = eps_e[1].exp();
    let l3_e = eps_e[2].exp();
    let f_elastic = reconstruct_svd_2x2(svd.u, l1_e, l2_e, svd.v);

    // Hencky principal Kirchhoff stresses
    let tau1 = 2.0 * mu * eps_e[0] + lambda * eps_v;
    let tau2 = 2.0 * mu * eps_e[1] + lambda * eps_v;
    let tau3 = 2.0 * mu * eps_e[2] + lambda * eps_v;
    let (txx, tyy, txy) = reconstruct_sym_2x2(svd.u, tau1, tau2);

    let je = l1_e * l2_e * l3_e;
    let inv_je = 1.0 / je;
    let cauchy_stress = Stress([
        txx * inv_je,
        tyy * inv_je,
        tau3 * inv_je,
        txy * inv_je,
        0.0,
        0.0,
    ]);

    let psi = mu * (eps_e[0] * eps_e[0] + eps_e[1] * eps_e[1] + eps_e[2] * eps_e[2])
        + 0.5 * lambda * eps_v * eps_v;

    Ok(FinitePlasticPointResult {
        f_elastic,
        eps_zz_e: eps_e[2],
        cauchy_stress,
        kappa: kappa_new,
        delta_dissipation,
        delta_ln_jp: 0.0,
        strain_energy_density: psi,
        yielded,
    })
}

/// Batch finite-strain J2 von Mises return mapping updating `f_def`, `stresses`, and 4-var `mat_state`.
pub fn evaluate_finite_j2_batch(
    j2: &J2Plastic,
    f_def: &mut [[f64; 4]],
    stresses: &mut [Stress],
    committed_state: &[f64],
    trial_state: &mut [f64],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n
        || committed_state.len() != FINITE_PLASTIC_NUM_STATE_VARS * n
        || trial_state.len() != FINITE_PLASTIC_NUM_STATE_VARS * n
    {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "FiniteJ2Plastic batch buffer length mismatch",
        ));
    }

    let (old_eps_zz, rest) = committed_state.split_at(n);
    let (old_kappa, rest) = rest.split_at(n);
    let (old_diss, _old_ln_jp) = rest.split_at(n);

    let (new_eps_zz, rest) = trial_state.split_at_mut(n);
    let (new_kappa, rest) = rest.split_at_mut(n);
    let (new_diss, new_ln_jp) = rest.split_at_mut(n);

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let res = finite_j2_return_point(j2, f_def[p], old_eps_zz[p], old_kappa[p])?;
            f_def[p] = res.f_elastic;
            stresses[p] = res.cauchy_stress;
            new_eps_zz[p] = res.eps_zz_e;
            new_kappa[p] = res.kappa;
            new_diss[p] = old_diss[p] + res.delta_dissipation;
            new_ln_jp[p] = 0.0;
        }
        return Ok(());
    }

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    let chunk = n.div_ceil(threads);
    let results: Vec<KernelResult<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        let mut f_it = f_def.chunks_mut(chunk);
        let mut st_it = stresses.chunks_mut(chunk);
        let mut o_ez_it = old_eps_zz.chunks(chunk);
        let mut o_k_it = old_kappa.chunks(chunk);
        let mut o_d_it = old_diss.chunks(chunk);
        let mut n_ez_it = new_eps_zz.chunks_mut(chunk);
        let mut n_k_it = new_kappa.chunks_mut(chunk);
        let mut n_d_it = new_diss.chunks_mut(chunk);
        let mut n_jp_it = new_ln_jp.chunks_mut(chunk);

        while let (
            Some(fc),
            Some(stc),
            Some(oez),
            Some(ok),
            Some(od),
            Some(nez),
            Some(nk),
            Some(nd),
            Some(njp),
        ) = (
            f_it.next(),
            st_it.next(),
            o_ez_it.next(),
            o_k_it.next(),
            o_d_it.next(),
            n_ez_it.next(),
            n_k_it.next(),
            n_d_it.next(),
            n_jp_it.next(),
        ) {
            handles.push(s.spawn(move || {
                for p in 0..fc.len() {
                    let res = finite_j2_return_point(j2, fc[p], oez[p], ok[p])?;
                    fc[p] = res.f_elastic;
                    stc[p] = res.cauchy_stress;
                    nez[p] = res.eps_zz_e;
                    nk[p] = res.kappa;
                    nd[p] = od[p] + res.delta_dissipation;
                    njp[p] = 0.0;
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in results {
        r?;
    }
    Ok(())
}

/// Exact Hencky elastic strain energy `sum_p V_p0 * [mu * ||eps^e||^2 + 0.5 * lambda * (tr eps^e)^2]`.
pub fn hencky_total_strain_energy(
    mu: f64,
    lambda: f64,
    f_def: &[[f64; 4]],
    vol0: &[f64],
    mat_state: &[f64],
) -> f64 {
    let n = f_def.len();
    let has_state = n > 0 && mat_state.len() == FINITE_PLASTIC_NUM_STATE_VARS * n;
    let mut total = 0.0;
    for p in 0..n {
        let svd = svd_2x2(f_def[p]);
        let e1 = svd.sigma[0].max(MIN_STRETCH).ln();
        let e2 = svd.sigma[1].max(MIN_STRETCH).ln();
        let e3 = if has_state { mat_state[p] } else { 0.0 };
        let tr = e1 + e2 + e3;
        let psi = mu * (e1 * e1 + e2 * e2 + e3 * e3) + 0.5 * lambda * tr * tr;
        total += vol0[p] * psi;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svd_2x2_exact_reconstruction_and_orthogonality() {
        let matrices = [
            [1.0, 0.0, 0.0, 1.0],
            [1.3, 0.25, -0.18, 0.82],
            [0.6, -0.8, 0.8, 0.6],
            [1.5, 0.9, 0.9, 1.5],
            [2.0, 0.0, 0.0, 0.4],
            [0.95, 0.4, -0.35, 1.15],
        ];
        for f in matrices {
            let s = svd_2x2(f);
            let rec = reconstruct_svd_2x2(s.u, s.sigma[0], s.sigma[1], s.v);
            for k in 0..4 {
                assert!(
                    (rec[k] - f[k]).abs() < 1e-13,
                    "SVD reconstruction mismatch for {f:?}: got {rec:?}"
                );
            }
            let det_u = s.u[0] * s.u[3] - s.u[1] * s.u[2];
            let det_v = s.v[0] * s.v[3] - s.v[1] * s.v[2];
            assert!((det_u - 1.0).abs() < 1e-14);
            assert!((det_v - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn neo_hookean_kirchhoff_matches_l3_plugin_materials_push_forward() {
        let nh = NeoHookean::from_young_poisson(1.0e5, 0.3).unwrap();
        let f2 = [1.18, 0.14, -0.09, 0.87];
        let f3 = DeformationGradient([f2[0], f2[1], 0.0, f2[2], f2[3], 0.0, 0.0, 0.0, 1.0]);

        for mode in [
            AnalysisMode::PlaneStrain,
            AnalysisMode::PlaneStress { thickness: 1.0 },
        ] {
            let (cauchy_mpm, j_mpm, psi_mpm) = neo_hookean_evaluate_point(&nh, f2, mode).unwrap();
            let (pk2_batch, _) = nh.evaluate_finite_batch(&[f3], mode).unwrap();
            let f33 = match mode {
                AnalysisMode::PlaneStress { .. } => nh.plane_stress_f33(f3).unwrap(),
                _ => 1.0,
            };
            let f3_eff = DeformationGradient([f2[0], f2[1], 0.0, f2[2], f2[3], 0.0, 0.0, 0.0, f33]);
            let cauchy_l3 = f3_eff.push_forward_pk2_to_cauchy(pk2_batch[0]).unwrap();
            let psi_l3 = nh.strain_energy(f3_eff).unwrap();

            assert!((j_mpm - f3_eff.det()).abs() < 1e-13);
            assert!((psi_mpm - psi_l3).abs() < 1e-10 * psi_l3.abs().max(1.0));
            for k in 0..6 {
                assert!(
                    (cauchy_mpm.0[k] - cauchy_l3.0[k]).abs() < 1e-9 * cauchy_l3.0[k].abs().max(1.0),
                    "Mode {mode:?} comp {k}: mpm={} vs l3={}",
                    cauchy_mpm.0[k],
                    cauchy_l3.0[k]
                );
            }
        }
    }

    #[test]
    fn finite_drucker_prager_cone_apex_and_tension_cutoff() {
        let dp = DruckerPrager::try_new(1.0e6, 0.3, 0.0, 20.0, 0.0, 0.0).unwrap();
        let params = FiniteDruckerPragerParams::plane_strain(dp);

        // 1. Tension expansion -> apex return to zero stress & pure rotation F^e = R (F^e^T F^e = I)
        let res_tens = finite_drucker_prager_return_point(&params, [1.05, 0.02, 0.01, 1.04], 0.0, 0.0).unwrap();
        assert!(res_tens.yielded);
        assert!(res_tens.cauchy_stress.0.iter().all(|v| v.abs() < 1e-9));
        let fe = res_tens.f_elastic;
        let c00 = fe[0] * fe[0] + fe[2] * fe[2];
        let c11 = fe[1] * fe[1] + fe[3] * fe[3];
        let c01 = fe[0] * fe[1] + fe[2] * fe[3];
        assert!((c00 - 1.0).abs() < 1e-12 && (c11 - 1.0).abs() < 1e-12 && c01.abs() < 1e-12);
        assert!(res_tens.eps_zz_e.abs() < 1e-12);

        // 2. Compressive shear -> smooth cone return satisfies f(tau, kappa) == 0
        let res_cone = finite_drucker_prager_return_point(&params, [0.92, 0.12, 0.08, 0.98], 0.0, 0.0).unwrap();
        assert!(res_cone.yielded);
        let je = (res_cone.f_elastic[0] * res_cone.f_elastic[3]
            - res_cone.f_elastic[1] * res_cone.f_elastic[2])
            * res_cone.eps_zz_e.exp();
        let tau = Stress(res_cone.cauchy_stress.0.map(|v| v * je));
        let f_yield = tau.j2().sqrt() + params.eta() * tau.p();
        assert!(f_yield.abs() < 1e-7, "Smooth cone yield residual = {f_yield}");
        assert!(res_cone.delta_dissipation > 0.0);

        // 3. Cohesive soil with explicit tension cutoff p_t < p_apex
        let dp_coh = DruckerPrager::try_new(1.0e6, 0.3, 5000.0, 25.0, 5.0, 0.0).unwrap();
        let params_cut = FiniteDruckerPragerParams::plane_strain(dp_coh)
            .with_tension_cutoff(1000.0)
            .unwrap();
        let res_cut = finite_drucker_prager_return_point(&params_cut, [1.01, 0.0, 0.0, 1.01], 0.0, 0.0).unwrap();
        let je_c = (res_cut.f_elastic[0] * res_cut.f_elastic[3]
            - res_cut.f_elastic[1] * res_cut.f_elastic[2])
            * res_cut.eps_zz_e.exp();
        let p_tau = res_cut.cauchy_stress.p() * je_c;
        assert!(p_tau <= 1000.0 + 1e-7, "Tension cutoff violated: p_tau = {p_tau}");
    }

    #[test]
    fn finite_j2_return_incompressibility_yield_surface_and_energy_decrease() {
        let j2 = J2Plastic::try_new(117.0e9, 0.35, 400.0e6, 100.0e6).unwrap();
        let f_trial = [1.06, 0.04, -0.02, 0.88];
        let j_trial = f_trial[0] * f_trial[3] - f_trial[1] * f_trial[2];

        let svd_tr = svd_2x2(f_trial);
        let e1 = svd_tr.sigma[0].ln();
        let e2 = svd_tr.sigma[1].ln();
        let psi_trial = j2.shear_modulus() * (e1 * e1 + e2 * e2)
            + 0.5 * j2.lame_lambda() * (e1 + e2) * (e1 + e2);

        let res = finite_j2_return_point(&j2, f_trial, 0.0, 0.0).unwrap();
        assert!(res.yielded);
        assert!(res.kappa > 0.0);
        assert!(res.delta_dissipation > 0.0);

        // Exact plastic incompressibility: det(F^e) * exp(eps_zz_e) == det(F_trial)
        let je = (res.f_elastic[0] * res.f_elastic[3] - res.f_elastic[1] * res.f_elastic[2])
            * res.eps_zz_e.exp();
        assert!((je - j_trial).abs() < 1e-13 * j_trial);

        // Exact von Mises yield condition on Kirchhoff stress: q(tau) == sigma_y + H * kappa
        let tau = Stress(res.cauchy_stress.0.map(|v| v * je));
        let target_sy = j2.yield_stress() + j2.hardening_modulus() * res.kappa;
        assert!(
            (tau.q() - target_sy).abs() < 1e-6 * target_sy,
            "J2 yield mismatch: q={} vs target={}",
            tau.q(),
            target_sy
        );

        // Strict free-energy decrease during plastic yielding
        assert!(res.strain_energy_density < psi_trial);
    }
}
