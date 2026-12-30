//! 3D Finite-Strain Constitutive Kernels for Native 3D MLS-MPM.
//!
//! Reuses L3 `continuum::symmetric_eigen_3x3` for exact 3×3 polar/SVD principal stretch
//! decompositions (with safe coalescent and near-singular eigenvalue handling) and L3
//! `plugin-materials` parameter models (`NeoHookean`, `DruckerPrager`, `J2Plastic`) with
//! ZERO L4 sibling dependencies.
//!
//! ## Formulations
//! 1. **3D Compressible Neo-Hookean Hyperelasticity**:
//!    - $\boldsymbol{\tau} = \mu(\mathbf{F}\mathbf{F}^T - \mathbf{I}) + \lambda \ln(J)\mathbf{I}$
//!    - $\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln(J) + \frac{\lambda}{2}(\ln J)^2$
//! 2. **3D Finite-Strain Drucker-Prager Granular Plasticity** (Klár et al. 2016 / Anura3D Hencky):
//!    - Principal logarithmic strain return mapping using exact 3×3 SVD of $\mathbf{F}^e_{\text{tr}}$
//!    - Friction angle $\phi$, cohesion $c$, dilatancy $\psi$, isotropic hardening $H$, tension cutoff
//! 3. **3D Finite-Strain Multiplicative J2 von Mises Plasticity** (Simo 1992):
//!    - Radial return in 3D principal Hencky space, exact $\det(\mathbf{F}^p) = 1$,
//!      linear isotropic hardening $H$, and exact plastic dissipation tracking.

use continuum::{symmetric_eigen_3x3, Stress};
use kernel::telemetry::{ErrorCode, KernelResult};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use serde::{Deserialize, Serialize};

use crate::constitutive::{FiniteDruckerPragerParams, PARALLEL_PARTICLE_THRESHOLD};
use crate::mpm_error;

/// Minimum admissible principal stretch safeguard before logarithm evaluation.
const MIN_STRETCH_3D: f64 = 1e-6;

/// 3D finite-strain material enum backed directly by L3 `plugin-materials` models.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MpmMaterial3D {
    /// 3D compressible Neo-Hookean hyperelasticity.
    NeoHookean(NeoHookean),
    /// 3D finite-strain Drucker-Prager granular plasticity in principal Hencky strain space.
    DruckerPrager(FiniteDruckerPragerParams),
    /// 3D finite-strain multiplicative J2 von Mises elastoplasticity (Simo 1992).
    J2Plastic(J2Plastic),
}

impl MpmMaterial3D {
    /// Convenience constructor for 3D Drucker-Prager using 3D triaxial-compression cone matching
    /// (Klár et al. 2016 / `plugin_materials::DruckerPrager`).
    pub fn drucker_prager_3d(dp: DruckerPrager) -> Self {
        Self::DruckerPrager(FiniteDruckerPragerParams::triaxial_compression(dp))
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::NeoHookean(_) => "mpm3d.neo_hookean",
            Self::DruckerPrager(_) => "mpm3d.finite_drucker_prager",
            Self::J2Plastic(_) => "mpm3d.finite_j2_plastic",
        }
    }

    pub fn shear_modulus(&self) -> f64 {
        match self {
            Self::NeoHookean(m) => m.shear_modulus(),
            Self::DruckerPrager(p) => p.model.shear_modulus(),
            Self::J2Plastic(m) => m.shear_modulus(),
        }
    }

    pub fn lame_lambda(&self) -> f64 {
        match self {
            Self::NeoHookean(m) => m.lame_lambda(),
            Self::DruckerPrager(p) => p.model.lame_lambda(),
            Self::J2Plastic(m) => m.lame_lambda(),
        }
    }

    /// 3D longitudinal P-wave speed `c_p = sqrt((lambda + 2*mu) / rho)`.
    pub fn p_wave_speed(&self, rho: f64) -> f64 {
        ((self.lame_lambda() + 2.0 * self.shear_modulus()) / rho).sqrt()
    }
}

/// Determinant of a row-major 3×3 matrix.
#[inline]
pub fn det_3x3(a: [f64; 9]) -> f64 {
    a[0] * (a[4] * a[8] - a[5] * a[7])
        - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6])
}

/// Product `A * B` of two row-major 3×3 matrices.
#[inline]
pub fn mat3_mul(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    [
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    ]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(v: [f64; 3]) -> ([f64; 3], f64) {
    let n = dot3(v, v).sqrt();
    if n > 1e-30 {
        ([v[0] / n, v[1] / n, v[2] / n], n)
    } else {
        ([1.0, 0.0, 0.0], 0.0)
    }
}

#[inline]
fn ortho_unit_vector(u: [f64; 3]) -> [f64; 3] {
    let ax = u[0].abs();
    let ay = u[1].abs();
    let az = u[2].abs();
    let seed = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let d = dot3(seed, u);
    let perp = [seed[0] - d * u[0], seed[1] - d * u[1], seed[2] - d * u[2]];
    normalize3(perp).0
}

#[inline]
fn mat3_mul_vec(f: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        f[0] * v[0] + f[1] * v[1] + f[2] * v[2],
        f[3] * v[0] + f[4] * v[1] + f[5] * v[2],
        f[6] * v[0] + f[7] * v[1] + f[8] * v[2],
    ]
}

/// Signed 3×3 Singular Value Decomposition `F = U * diag(sigma[0], sigma[1], sigma[2]) * V^T`
/// with proper rotations `det(U) = det(V) = +1` (so `det(F) = sigma[0] * sigma[1] * sigma[2]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svd3x3 {
    /// Proper orthogonal left rotation matrix `U` in row-major order (`det(U) = +1`).
    pub u: [f64; 9],
    /// Signed singular values `[sigma_0, sigma_1, sigma_2]` sorted by magnitude descending.
    pub sigma: [f64; 3],
    /// Proper orthogonal right rotation matrix `V` in row-major order (`det(V) = +1`).
    pub v: [f64; 9],
}

/// Computes the exact signed 3×3 SVD `F = U * diag(sigma) * V^T` with `det(U) = det(V) = +1`,
/// using L3 `continuum::symmetric_eigen_3x3` on `C = F^T F` with safe coalescent and
/// near-singular eigenvalue handling.
#[inline]
pub fn svd_3x3(f: [f64; 9]) -> KernelResult<Svd3x3> {
    if f.iter().any(|v| !v.is_finite()) {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite component passed to svd_3x3",
        ));
    }

    // Symmetric right Cauchy-Green tensor C = F^T F in Voigt order [c00, c11, c22, c01, c12, c02]
    let c00 = f[0] * f[0] + f[3] * f[3] + f[6] * f[6];
    let c11 = f[1] * f[1] + f[4] * f[4] + f[7] * f[7];
    let c22 = f[2] * f[2] + f[5] * f[5] + f[8] * f[8];
    let c01 = f[0] * f[1] + f[3] * f[4] + f[6] * f[7];
    let c12 = f[1] * f[2] + f[4] * f[5] + f[7] * f[8];
    let c02 = f[0] * f[2] + f[3] * f[5] + f[6] * f[8];

    // Exact Jacobi eigendecomposition from L3 continuum (sorted descending, det(V) = +1)
    let eig = symmetric_eigen_3x3([c00, c11, c22, c01, c12, c02])?;
    let s0 = eig.values[0].max(0.0).sqrt();
    let s1 = eig.values[1].max(0.0).sqrt();
    let s2 = eig.values[2].max(0.0).sqrt();

    let vm = eig.vectors;
    let v0 = [vm[0][0], vm[1][0], vm[2][0]];
    let v1 = [vm[0][1], vm[1][1], vm[2][1]];
    let v2 = [vm[0][2], vm[1][2], vm[2][2]];
    let v_flat = [
        vm[0][0], vm[0][1], vm[0][2], vm[1][0], vm[1][1], vm[1][2], vm[2][0], vm[2][1], vm[2][2],
    ];

    let tol = 1e-12 * s0.max(1.0);
    let (u0, u1, u2, sigma2) = if s0 <= tol {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.0)
    } else if s1 <= tol {
        let w0 = mat3_mul_vec(f, v0);
        let (u0, _) = normalize3(w0);
        let u1 = ortho_unit_vector(u0);
        let u2 = cross3(u0, u1);
        let sig2 = if det_3x3(f) < 0.0 { -s2 } else { s2 };
        (u0, u1, u2, sig2)
    } else {
        // Both s0 and s1 are well-conditioned (> tol), including coalescent s0 == s1!
        // Because F v0 and F v1 are exact images of orthonormal eigenvectors of F^T F,
        // they are orthogonal up to floating-point roundoff; one Gram-Schmidt pass guarantees
        // machine-precision orthogonality of U.
        let w0 = mat3_mul_vec(f, v0);
        let (u0, _) = normalize3(w0);
        let w1 = mat3_mul_vec(f, v1);
        let proj = dot3(u0, w1);
        let w1_orth = [w1[0] - proj * u0[0], w1[1] - proj * u0[1], w1[2] - proj * u0[2]];
        let (u1_cand, n1) = normalize3(w1_orth);
        let u1 = if n1 > 1e-14 * s1 {
            u1_cand
        } else {
            ortho_unit_vector(u0)
        };
        // Right-handed third left singular vector (guarantees det(U) == +1)
        let u2 = cross3(u0, u1);
        let w2 = mat3_mul_vec(f, v2);
        let sig2 = if dot3(u2, w2) < 0.0 { -s2 } else { s2 };
        (u0, u1, u2, sig2)
    };

    let u_flat = [
        u0[0], u1[0], u2[0], u0[1], u1[1], u2[1], u0[2], u1[2], u2[2],
    ];

    Ok(Svd3x3 {
        u: u_flat,
        sigma: [s0, s1, sigma2],
        v: v_flat,
    })
}

/// Reconstructs a 3×3 matrix `U * diag(d0, d1, d2) * V^T` in row-major order.
#[inline]
pub fn reconstruct_svd_3x3(u: [f64; 9], d: [f64; 3], v: [f64; 9]) -> [f64; 9] {
    let ud = [
        u[0] * d[0],
        u[1] * d[1],
        u[2] * d[2],
        u[3] * d[0],
        u[4] * d[1],
        u[5] * d[2],
        u[6] * d[0],
        u[7] * d[1],
        u[8] * d[2],
    ];
    [
        ud[0] * v[0] + ud[1] * v[1] + ud[2] * v[2],
        ud[0] * v[3] + ud[1] * v[4] + ud[2] * v[5],
        ud[0] * v[6] + ud[1] * v[7] + ud[2] * v[8],
        ud[3] * v[0] + ud[4] * v[1] + ud[5] * v[2],
        ud[3] * v[3] + ud[4] * v[4] + ud[5] * v[5],
        ud[3] * v[6] + ud[4] * v[7] + ud[5] * v[8],
        ud[6] * v[0] + ud[7] * v[1] + ud[8] * v[2],
        ud[6] * v[3] + ud[7] * v[4] + ud[8] * v[5],
        ud[6] * v[6] + ud[7] * v[7] + ud[8] * v[8],
    ]
}

/// Reconstructs a symmetric 3×3 tensor `U * diag(t0, t1, t2) * U^T` in Voigt order
/// `[txx, tyy, tzz, txy, tyz, txz]`.
#[inline]
pub fn reconstruct_sym_3x3(u: [f64; 9], t: [f64; 3]) -> [f64; 6] {
    let txx = u[0] * u[0] * t[0] + u[1] * u[1] * t[1] + u[2] * u[2] * t[2];
    let tyy = u[3] * u[3] * t[0] + u[4] * u[4] * t[1] + u[5] * u[5] * t[2];
    let tzz = u[6] * u[6] * t[0] + u[7] * u[7] * t[1] + u[8] * u[8] * t[2];
    let txy = u[0] * u[3] * t[0] + u[1] * u[4] * t[1] + u[2] * u[5] * t[2];
    let tyz = u[3] * u[6] * t[0] + u[4] * u[7] * t[1] + u[5] * u[8] * t[2];
    let txz = u[0] * u[6] * t[0] + u[1] * u[7] * t[1] + u[2] * u[8] * t[2];
    [txx, tyy, tzz, txy, tyz, txz]
}

// ============================================================================
// 1. 3D Compressible Neo-Hookean Hyperelasticity
// ============================================================================

/// Evaluates exact 3D compressible Neo-Hookean Kirchhoff stress `[txx, tyy, tzz, txy, tyz, txz]`,
/// Cauchy stress, Jacobian `J = det(F)`, and strain energy density `Psi(F)`:
///
/// $$\boldsymbol{\tau} = \mu(\mathbf{F}\mathbf{F}^T - \mathbf{I}) + \lambda \ln(J)\mathbf{I}$$
/// $$\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln(J) + \frac{\lambda}{2}(\ln J)^2$$
#[inline]
pub fn neo_hookean_3d_evaluate_point(
    nh: &NeoHookean,
    f: [f64; 9],
) -> KernelResult<([f64; 6], Stress, f64, f64)> {
    let j = det_3x3(f);
    if !j.is_finite() || j <= 1e-12 {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("3D NeoHookean non-positive Jacobian det(F) = {j:.6e}"),
        ));
    }

    let mu = nh.shear_modulus();
    let lambda = nh.lame_lambda();
    let ln_j = j.ln();

    // Left Cauchy-Green tensor b = F F^T
    let b00 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
    let b11 = f[3] * f[3] + f[4] * f[4] + f[5] * f[5];
    let b22 = f[6] * f[6] + f[7] * f[7] + f[8] * f[8];
    let b01 = f[0] * f[3] + f[1] * f[4] + f[2] * f[5];
    let b12 = f[3] * f[6] + f[4] * f[7] + f[5] * f[8];
    let b02 = f[0] * f[6] + f[1] * f[7] + f[2] * f[8];

    let lam_ln_j = lambda * ln_j;
    let tau = [
        mu * (b00 - 1.0) + lam_ln_j,
        mu * (b11 - 1.0) + lam_ln_j,
        mu * (b22 - 1.0) + lam_ln_j,
        mu * b01,
        mu * b12,
        mu * b02,
    ];
    let inv_j = 1.0 / j;
    let cauchy = Stress([
        tau[0] * inv_j,
        tau[1] * inv_j,
        tau[2] * inv_j,
        tau[3] * inv_j,
        tau[4] * inv_j,
        tau[5] * inv_j,
    ]);
    let i1 = b00 + b11 + b22;
    let psi = 0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lambda * ln_j * ln_j;

    Ok((tau, cauchy, j, psi))
}

/// Evaluates 3D compressible Neo-Hookean Cauchy stresses across all particles.
pub fn evaluate_neo_hookean_3d_batch(
    nh: &NeoHookean,
    f_def: &[[f64; 9]],
    stresses: &mut [Stress],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "3D NeoHookean batch stress/f length mismatch",
        ));
    }

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let (_, cauchy, _, _) = neo_hookean_3d_evaluate_point(nh, f_def[p])?;
            stresses[p] = cauchy;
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
        for (fc, sc) in f_def.chunks(chunk).zip(stresses.chunks_mut(chunk)) {
            handles.push(s.spawn(move || {
                for (f, st) in fc.iter().zip(sc.iter_mut()) {
                    let (_, cauchy, _, _) = neo_hookean_3d_evaluate_point(nh, *f)?;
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

/// Exact total 3D Neo-Hookean elastic strain energy `sum_p V_p0 * Psi(F_p)`.
pub fn neo_hookean_3d_total_strain_energy(nh: &NeoHookean, f_def: &[[f64; 9]], v0: &[f64]) -> f64 {
    let mut total = 0.0;
    for p in 0..f_def.len() {
        if let Ok((_, _, _, psi)) = neo_hookean_3d_evaluate_point(nh, f_def[p]) {
            total += v0[p] * psi;
        }
    }
    total
}

// ============================================================================
// 2. 3D Finite-Strain Drucker-Prager Granular Plasticity (Hencky Return Map)
// ============================================================================

/// Result of single-point 3D finite-strain Hencky elastoplastic return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinitePlasticPointResult3D {
    pub f_elastic: [f64; 9],
    pub kirchhoff_stress: [f64; 6],
    pub cauchy_stress: Stress,
    pub kappa: f64,
    pub delta_dissipation: f64,
    pub delta_ln_jp: f64,
    pub strain_energy_density: f64,
    pub yielded: bool,
}

/// Single-point 3D finite-strain Drucker-Prager return mapping in principal Hencky logarithmic
/// strain space (Klár et al. 2016 / Anura3D) using exact 3×3 SVD via `continuum::symmetric_eigen_3x3`.
#[inline]
pub fn finite_drucker_prager_3d_return_point(
    params: &FiniteDruckerPragerParams,
    f_trial: [f64; 9],
    kappa_n: f64,
) -> KernelResult<FinitePlasticPointResult3D> {
    if !kappa_n.is_finite() {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite kappa passed to 3D Drucker-Prager return mapping",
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

    let svd = svd_3x3(f_trial)?;
    let lam0 = svd.sigma[0].max(MIN_STRETCH_3D);
    let lam1 = svd.sigma[1].max(MIN_STRETCH_3D);
    let lam2 = svd.sigma[2].max(MIN_STRETCH_3D);
    let eps_tr = [lam0.ln(), lam1.ln(), lam2.ln()];

    let eps_v_tr = eps_tr[0] + eps_tr[1] + eps_tr[2];
    let mean_e_tr = eps_v_tr / 3.0;
    let dev_tr = [
        eps_tr[0] - mean_e_tr,
        eps_tr[1] - mean_e_tr,
        eps_tr[2] - mean_e_tr,
    ];

    let p_tr = k_bulk * eps_v_tr;
    let dev_norm = (dev_tr[0] * dev_tr[0] + dev_tr[1] * dev_tr[1] + dev_tr[2] * dev_tr[2]).sqrt();
    let rho_tr = std::f64::consts::SQRT_2 * mu * dev_norm;

    let c_n = c0 + h * kappa_n;
    let p_apex = if eta > 1e-14 {
        (xi * c_n) / eta
    } else {
        f64::INFINITY
    };
    let p_limit = params.tension_cutoff.map_or(p_apex, |pt| pt.min(p_apex));

    let f_tr = rho_tr + eta * p_tr - xi * c_n;

    let (eps_e, kappa_new, yielded) = if f_tr <= 0.0 && p_tr <= p_limit {
        (eps_tr, kappa_n, false)
    } else {
        let d_cone = mu + k_bulk * eta * eta_bar + xi * xi * h;
        let dgamma_cone = (f_tr / d_cone).max(0.0);
        let rho_cone = rho_tr - mu * dgamma_cone;
        let p_cone = p_tr - k_bulk * eta_bar * dgamma_cone;

        if f_tr > 0.0 && rho_cone > 0.0 && rho_tr > 1e-30 && p_cone <= p_limit {
            let scale = rho_cone / rho_tr;
            let third = (p_cone / k_bulk) / 3.0;
            (
                [
                    scale * dev_tr[0] + third,
                    scale * dev_tr[1] + third,
                    scale * dev_tr[2] + third,
                ],
                kappa_n + xi * dgamma_cone,
                true,
            )
        } else if rho_cone <= 0.0 || rho_tr <= 1e-30 {
            let alpha_apex = if eta_bar > 0.0 { eta_bar } else { eta };
            let d_apex = k_bulk * eta * alpha_apex + xi * xi * h;
            let dgamma_apex = if d_apex > 0.0 && eta > 1e-14 {
                ((eta * p_tr - xi * c_n) / d_apex).max(0.0)
            } else {
                0.0
            };
            let p_apex_new = (p_tr - k_bulk * alpha_apex * dgamma_apex).min(p_limit);
            let third = (p_apex_new / k_bulk) / 3.0;
            ([third, third, third], kappa_n + xi * dgamma_apex, true)
        } else {
            let rho_cap = (xi * c_n - eta * p_limit).max(0.0);
            let scale = if rho_tr > rho_cap && rho_tr > 1e-30 {
                rho_cap / rho_tr
            } else {
                1.0
            };
            let third = (p_limit / k_bulk) / 3.0;
            let dgamma_approx = if rho_tr > rho_cap {
                (rho_tr - rho_cap) / mu
            } else {
                (p_tr - p_limit) / (3.0 * k_bulk)
            };
            (
                [
                    scale * dev_tr[0] + third,
                    scale * dev_tr[1] + third,
                    scale * dev_tr[2] + third,
                ],
                kappa_n + xi * dgamma_approx.max(0.0),
                true,
            )
        }
    };

    let l_e = [eps_e[0].exp(), eps_e[1].exp(), eps_e[2].exp()];
    let f_elastic = reconstruct_svd_3x3(svd.u, l_e, svd.v);

    let eps_v_e = eps_e[0] + eps_e[1] + eps_e[2];
    let tau_p = [
        2.0 * mu * eps_e[0] + lambda * eps_v_e,
        2.0 * mu * eps_e[1] + lambda * eps_v_e,
        2.0 * mu * eps_e[2] + lambda * eps_v_e,
    ];
    let kirchhoff_stress = reconstruct_sym_3x3(svd.u, tau_p);
    let je = l_e[0] * l_e[1] * l_e[2];
    let inv_je = 1.0 / je;
    let cauchy_stress = Stress([
        kirchhoff_stress[0] * inv_je,
        kirchhoff_stress[1] * inv_je,
        kirchhoff_stress[2] * inv_je,
        kirchhoff_stress[3] * inv_je,
        kirchhoff_stress[4] * inv_je,
        kirchhoff_stress[5] * inv_je,
    ]);

    let deps_p = [
        eps_tr[0] - eps_e[0],
        eps_tr[1] - eps_e[1],
        eps_tr[2] - eps_e[2],
    ];
    let delta_dissipation =
        (tau_p[0] * deps_p[0] + tau_p[1] * deps_p[1] + tau_p[2] * deps_p[2]).max(0.0);
    let delta_ln_jp = eps_v_tr - eps_v_e;
    let psi = mu * (eps_e[0] * eps_e[0] + eps_e[1] * eps_e[1] + eps_e[2] * eps_e[2])
        + 0.5 * lambda * eps_v_e * eps_v_e;

    Ok(FinitePlasticPointResult3D {
        f_elastic,
        kirchhoff_stress,
        cauchy_stress,
        kappa: kappa_new,
        delta_dissipation,
        delta_ln_jp,
        strain_energy_density: psi,
        yielded,
    })
}

/// Batch 3D finite-strain Drucker-Prager update across all particles.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_finite_drucker_prager_3d_batch(
    params: &FiniteDruckerPragerParams,
    f_def: &mut [[f64; 9]],
    stresses: &mut [Stress],
    old_kappa: &[f64],
    old_diss: &[f64],
    old_ln_jp: &[f64],
    new_kappa: &mut [f64],
    new_diss: &mut [f64],
    new_ln_jp: &mut [f64],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n
        || old_kappa.len() != n
        || old_diss.len() != n
        || old_ln_jp.len() != n
        || new_kappa.len() != n
        || new_diss.len() != n
        || new_ln_jp.len() != n
    {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "3D FiniteDruckerPrager batch buffer length mismatch",
        ));
    }

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let res = finite_drucker_prager_3d_return_point(params, f_def[p], old_kappa[p])?;
            f_def[p] = res.f_elastic;
            stresses[p] = res.cauchy_stress;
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
        let mut ok_it = old_kappa.chunks(chunk);
        let mut od_it = old_diss.chunks(chunk);
        let mut ojp_it = old_ln_jp.chunks(chunk);
        let mut nk_it = new_kappa.chunks_mut(chunk);
        let mut nd_it = new_diss.chunks_mut(chunk);
        let mut njp_it = new_ln_jp.chunks_mut(chunk);

        while let (
            Some(fc),
            Some(stc),
            Some(okc),
            Some(odc),
            Some(ojpc),
            Some(nkc),
            Some(ndc),
            Some(njpc),
        ) = (
            f_it.next(),
            st_it.next(),
            ok_it.next(),
            od_it.next(),
            ojp_it.next(),
            nk_it.next(),
            nd_it.next(),
            njp_it.next(),
        ) {
            handles.push(s.spawn(move || {
                for p in 0..fc.len() {
                    let res = finite_drucker_prager_3d_return_point(params, fc[p], okc[p])?;
                    fc[p] = res.f_elastic;
                    stc[p] = res.cauchy_stress;
                    nkc[p] = res.kappa;
                    ndc[p] = odc[p] + res.delta_dissipation;
                    njpc[p] = ojpc[p] + res.delta_ln_jp;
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
// 3. 3D Finite-Strain Multiplicative J2 von Mises Plasticity (Simo 1992)
// ============================================================================

/// Single-point 3D multiplicative J2 von Mises radial return mapping in principal Hencky stretch
/// space with linear isotropic hardening `sigma_y(kappa) = sigma_y0 + H * kappa`.
///
/// Preserves exact plastic incompressibility (`det(F^p) == 1`) and monotonic elastic energy decrease.
#[inline]
pub fn finite_j2_3d_return_point(
    j2: &J2Plastic,
    f_trial: [f64; 9],
    kappa_n: f64,
) -> KernelResult<FinitePlasticPointResult3D> {
    if !kappa_n.is_finite() {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite kappa passed to 3D J2 return mapping",
        ));
    }

    let mu = j2.shear_modulus();
    let lambda = j2.lame_lambda();
    let sigma_y0 = j2.yield_stress();
    let h = j2.hardening_modulus();

    let svd = svd_3x3(f_trial)?;
    let lam0 = svd.sigma[0].max(MIN_STRETCH_3D);
    let lam1 = svd.sigma[1].max(MIN_STRETCH_3D);
    let lam2 = svd.sigma[2].max(MIN_STRETCH_3D);
    let eps_tr = [lam0.ln(), lam1.ln(), lam2.ln()];

    let eps_v = eps_tr[0] + eps_tr[1] + eps_tr[2];
    let mean_e = eps_v / 3.0;
    let dev_tr = [
        eps_tr[0] - mean_e,
        eps_tr[1] - mean_e,
        eps_tr[2] - mean_e,
    ];

    let dev_norm = (dev_tr[0] * dev_tr[0] + dev_tr[1] * dev_tr[1] + dev_tr[2] * dev_tr[2]).sqrt();
    let q_tr = (6.0_f64).sqrt() * mu * dev_norm;

    let sy_n = sigma_y0 + h * kappa_n;
    let f_tr = q_tr - sy_n;

    let (eps_e, kappa_new, delta_dissipation, yielded) =
        if f_tr <= 1e-14 * sigma_y0 || q_tr <= 1e-30 {
            (eps_tr, kappa_n, 0.0, false)
        } else {
            let dgamma = f_tr / (3.0 * mu + h);
            let scale = (1.0 - (3.0 * mu * dgamma) / q_tr).max(0.0);
            let eps_new = [
                scale * dev_tr[0] + mean_e,
                scale * dev_tr[1] + mean_e,
                scale * dev_tr[2] + mean_e,
            ];
            let kappa_new = kappa_n + dgamma;
            let q_new = sigma_y0 + h * kappa_new;
            let diss = q_new * dgamma;
            (eps_new, kappa_new, diss, true)
        };

    let l_e = [eps_e[0].exp(), eps_e[1].exp(), eps_e[2].exp()];
    let f_elastic = reconstruct_svd_3x3(svd.u, l_e, svd.v);

    let tau_p = [
        2.0 * mu * eps_e[0] + lambda * eps_v,
        2.0 * mu * eps_e[1] + lambda * eps_v,
        2.0 * mu * eps_e[2] + lambda * eps_v,
    ];
    let kirchhoff_stress = reconstruct_sym_3x3(svd.u, tau_p);
    let je = l_e[0] * l_e[1] * l_e[2];
    let inv_je = 1.0 / je;
    let cauchy_stress = Stress([
        kirchhoff_stress[0] * inv_je,
        kirchhoff_stress[1] * inv_je,
        kirchhoff_stress[2] * inv_je,
        kirchhoff_stress[3] * inv_je,
        kirchhoff_stress[4] * inv_je,
        kirchhoff_stress[5] * inv_je,
    ]);

    let psi = mu * (eps_e[0] * eps_e[0] + eps_e[1] * eps_e[1] + eps_e[2] * eps_e[2])
        + 0.5 * lambda * eps_v * eps_v;

    Ok(FinitePlasticPointResult3D {
        f_elastic,
        kirchhoff_stress,
        cauchy_stress,
        kappa: kappa_new,
        delta_dissipation,
        delta_ln_jp: 0.0,
        strain_energy_density: psi,
        yielded,
    })
}

/// Batch 3D finite-strain J2 von Mises update across all particles.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_finite_j2_3d_batch(
    j2: &J2Plastic,
    f_def: &mut [[f64; 9]],
    stresses: &mut [Stress],
    old_kappa: &[f64],
    old_diss: &[f64],
    new_kappa: &mut [f64],
    new_diss: &mut [f64],
    new_ln_jp: &mut [f64],
) -> KernelResult<()> {
    let n = f_def.len();
    if stresses.len() != n
        || old_kappa.len() != n
        || old_diss.len() != n
        || new_kappa.len() != n
        || new_diss.len() != n
        || new_ln_jp.len() != n
    {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "3D FiniteJ2Plastic batch buffer length mismatch",
        ));
    }

    if n < PARALLEL_PARTICLE_THRESHOLD {
        for p in 0..n {
            let res = finite_j2_3d_return_point(j2, f_def[p], old_kappa[p])?;
            f_def[p] = res.f_elastic;
            stresses[p] = res.cauchy_stress;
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
        let mut ok_it = old_kappa.chunks(chunk);
        let mut od_it = old_diss.chunks(chunk);
        let mut nk_it = new_kappa.chunks_mut(chunk);
        let mut nd_it = new_diss.chunks_mut(chunk);
        let mut njp_it = new_ln_jp.chunks_mut(chunk);

        while let (
            Some(fc),
            Some(stc),
            Some(okc),
            Some(odc),
            Some(nkc),
            Some(ndc),
            Some(njpc),
        ) = (
            f_it.next(),
            st_it.next(),
            ok_it.next(),
            od_it.next(),
            nk_it.next(),
            nd_it.next(),
            njp_it.next(),
        ) {
            handles.push(s.spawn(move || {
                for p in 0..fc.len() {
                    let res = finite_j2_3d_return_point(j2, fc[p], okc[p])?;
                    fc[p] = res.f_elastic;
                    stc[p] = res.cauchy_stress;
                    nkc[p] = res.kappa;
                    ndc[p] = odc[p] + res.delta_dissipation;
                    njpc[p] = 0.0;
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

/// Exact total 3D Hencky elastic strain energy `sum_p V_p0 * (mu * ||eps^e||^2 + 0.5*lambda*(tr eps^e)^2)`.
pub fn hencky_3d_total_strain_energy(
    mu: f64,
    lambda: f64,
    f_def: &[[f64; 9]],
    v0: &[f64],
) -> f64 {
    let mut total = 0.0;
    for p in 0..f_def.len() {
        if let Ok(svd) = svd_3x3(f_def[p]) {
            let e0 = svd.sigma[0].max(MIN_STRETCH_3D).ln();
            let e1 = svd.sigma[1].max(MIN_STRETCH_3D).ln();
            let e2 = svd.sigma[2].max(MIN_STRETCH_3D).ln();
            let ev = e0 + e1 + e2;
            let psi = mu * (e0 * e0 + e1 * e1 + e2 * e2) + 0.5 * lambda * ev * ev;
            total += v0[p] * psi;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat3_transpose(a: [f64; 9]) -> [f64; 9] {
        [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
    }

    fn assert_ortho_proper(q: [f64; 9], label: &str) {
        let qtq = mat3_mul(mat3_transpose(q), q);
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for i in 0..9 {
            assert!(
                (qtq[i] - id[i]).abs() < 1e-12,
                "{label} orthogonality failed at [{i}]: got {}",
                qtq[i]
            );
        }
        assert!(
            (det_3x3(q) - 1.0).abs() < 1e-12,
            "{label} det must be +1, got {}",
            det_3x3(q)
        );
    }

    #[test]
    fn svd_3x3_exact_for_distinct_coalescent_rotated_and_inverted_cases() {
        let cases: &[(&str, [f64; 9])] = &[
            ("identity", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            (
                "axisymmetric_coalescent",
                [1.15, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 1.15],
            ),
            (
                "general_3d_shear_stretch",
                [1.25, -0.35, 0.22, 0.41, 0.88, -0.17, -0.19, 0.27, 1.12],
            ),
            (
                "pure_rotation_90_deg",
                [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ),
            (
                "negative_det_reflection",
                [1.2, 0.1, -0.2, 0.05, 0.9, 0.3, -0.1, 0.2, -0.7],
            ),
        ];

        for &(name, f) in cases {
            let svd = svd_3x3(f).unwrap();
            assert_ortho_proper(svd.u, name);
            assert_ortho_proper(svd.v, name);
            let rec = reconstruct_svd_3x3(svd.u, svd.sigma, svd.v);
            for i in 0..9 {
                assert!(
                    (rec[i] - f[i]).abs() < 1e-12,
                    "{name}: reconstruction error at [{i}]: got {} vs {}",
                    rec[i],
                    f[i]
                );
            }
            let det_f = det_3x3(f);
            let det_s = svd.sigma[0] * svd.sigma[1] * svd.sigma[2];
            assert!(
                (det_f - det_s).abs() < 1e-12,
                "{name}: det mismatch {det_f} vs {det_s}"
            );
        }
    }

    #[test]
    fn neo_hookean_3d_matches_l3_push_forward_and_frame_indifference() {
        let nh = NeoHookean::from_young_poisson(2.5e5, 0.32).unwrap();
        let f = [1.18, 0.12, -0.08, -0.05, 0.92, 0.15, 0.09, -0.11, 1.07];
        let (_, cauchy, j, psi) = neo_hookean_3d_evaluate_point(&nh, f).unwrap();
        assert!(j > 0.0 && psi > 0.0);

        // Rotate F by proper 3D rotation Q: F* = Q F -> Psi(Q F) == Psi(F) and J(Q F) == J(F)
        let a = 0.7_f64;
        let (sa, ca) = a.sin_cos();
        let q = [ca, -sa, 0.0, sa, ca, 0.0, 0.0, 0.0, 1.0];
        let qf = mat3_mul(q, f);
        let (_, cauchy_r, j_r, psi_r) = neo_hookean_3d_evaluate_point(&nh, qf).unwrap();
        assert!((j - j_r).abs() < 1e-14);
        assert!((psi - psi_r).abs() < 1e-12 * psi);
        assert!((cauchy.q() - cauchy_r.q()).abs() < 1e-9 * cauchy.q());
    }

    #[test]
    fn finite_drucker_prager_3d_apex_and_cone_return_are_exact() {
        let dp = DruckerPrager::try_new(1.0e6, 0.3, 0.0, 20.0, 0.0, 0.0).unwrap();
        let params = FiniteDruckerPragerParams::triaxial_compression(dp);

        // Pure isotropic tension -> must collapse to apex (zero stress, F^e = I)
        let f_tens = [1.05, 0.0, 0.0, 0.0, 1.05, 0.0, 0.0, 0.0, 1.05];
        let res_t = finite_drucker_prager_3d_return_point(&params, f_tens, 0.0).unwrap();
        assert!(res_t.yielded);
        assert!(res_t.cauchy_stress.0.iter().all(|v| v.abs() < 1e-8));

        // Confined shear -> must project onto smooth yield cone with f(tau) == 0
        let f_shear = [0.98, 0.18, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.98];
        let res_s = finite_drucker_prager_3d_return_point(&params, f_shear, 0.0).unwrap();
        assert!(res_s.yielded && res_s.kappa > 0.0 && res_s.delta_dissipation > 0.0);
        let t = res_s.kirchhoff_stress;
        let p = (t[0] + t[1] + t[2]) / 3.0;
        let s0 = t[0] - p;
        let s1 = t[1] - p;
        let s2 = t[2] - p;
        let j2 = 0.5 * (s0 * s0 + s1 * s1 + s2 * s2) + t[3] * t[3] + t[4] * t[4] + t[5] * t[5];
        let f_val = j2.sqrt() + params.eta() * p;
        assert!(f_val.abs() < 1e-6, "Yield surface violation: f = {f_val:.3e}");

        // Cohesive material with explicit tension cutoff p_t = 5 kPa
        let dp_coh = DruckerPrager::try_new(1.0e6, 0.3, 50.0e3, 20.0, 0.0, 0.0).unwrap();
        let params_tc = FiniteDruckerPragerParams::triaxial_compression(dp_coh)
            .with_tension_cutoff(5.0e3)
            .unwrap();
        let f_tc = [1.03, 0.01, 0.0, 0.0, 1.03, 0.0, 0.0, 0.0, 1.03];
        let res_tc = finite_drucker_prager_3d_return_point(&params_tc, f_tc, 0.0).unwrap();
        let p_tc = (res_tc.kirchhoff_stress[0]
            + res_tc.kirchhoff_stress[1]
            + res_tc.kirchhoff_stress[2])
            / 3.0;
        assert!(res_tc.yielded);
        assert!(
            p_tc <= 5.0e3 + 1e-6,
            "Tension cutoff violated: p = {p_tc:.3e}"
        );
    }

    #[test]
    fn finite_j2_3d_preserves_plastic_incompressibility_and_yield_surface() {
        let j2 = J2Plastic::try_new(117.0e9, 0.35, 400.0e6, 100.0e6).unwrap();
        let f_tr = [1.08, 0.04, -0.02, -0.01, 0.89, 0.03, 0.02, -0.02, 1.05];
        let det_tr = det_3x3(f_tr);

        let res = finite_j2_3d_return_point(&j2, f_tr, 0.0).unwrap();
        assert!(res.yielded);
        assert!(res.kappa > 0.0 && res.delta_dissipation > 0.0);
        assert_eq!(res.delta_ln_jp, 0.0);

        // Exact plastic incompressibility: det(F^e) == det(F_tr) -> det(F^p) == 1
        let det_e = det_3x3(res.f_elastic);
        assert!(
            (det_e - det_tr).abs() < 1e-13 * det_tr,
            "det(F^p) != 1: det_e={det_e} vs det_tr={det_tr}"
        );

        // Yield condition in Kirchhoff stress: q(tau) == sigma_y0 + H * kappa
        let tau_stress = Stress(res.kirchhoff_stress);
        let sy_new = j2.yield_stress() + j2.hardening_modulus() * res.kappa;
        assert!(
            (tau_stress.q() - sy_new).abs() < 1e-4 * sy_new,
            "J2 yield surface mismatch: q={} vs sy={}",
            tau_stress.q(),
            sy_new
        );
    }
}
