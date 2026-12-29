//! High-order hyperbolic building blocks (Clawpack / Shu-Osher standards):
//! - 5th-order WENO5-JS reconstruction (Jiang & Shu 1996)
//! - Rusanov (Local Lax-Friedrichs) and HLL (Harten-Lax-van Leer) Riemann numerical fluxes
//! - 3rd-order Strong-Stability-Preserving TVD Runge-Kutta (SSPRK3, Shu-Osher 1988)

use kernel::telemetry::{ErrorCode, KernelResult};

use crate::fdm_error;

/// Default Jiang-Shu WENO5 sensitivity parameter `epsilon`.
pub const WENO5_EPSILON: f64 = 1e-6;

/// 5th-order WENO5-JS left-biased reconstruction of interface value `q_{i+1/2}^-`
/// from the 5-cell stencil `[q_{i-2}, q_{i-1}, q_i, q_{i+1}, q_{i+2}]`.
#[inline]
pub fn weno5_js_left(v0: f64, v1: f64, v2: f64, v3: f64, v4: f64) -> f64 {
    weno5_js_left_eps(v0, v1, v2, v3, v4, WENO5_EPSILON)
}

/// 5th-order WENO5-JS left-biased reconstruction with explicit `eps`.
#[inline]
pub fn weno5_js_left_eps(v0: f64, v1: f64, v2: f64, v3: f64, v4: f64, eps: f64) -> f64 {
    // Smoothness indicators (Jiang & Shu 1996, eq. 2.61-2.63)
    let d0_2 = v0 - 2.0 * v1 + v2;
    let d0_1 = v0 - 4.0 * v1 + 3.0 * v2;
    let beta0 = (13.0 / 12.0) * d0_2 * d0_2 + 0.25 * d0_1 * d0_1;

    let d1_2 = v1 - 2.0 * v2 + v3;
    let d1_1 = v1 - v3;
    let beta1 = (13.0 / 12.0) * d1_2 * d1_2 + 0.25 * d1_1 * d1_1;

    let d2_2 = v2 - 2.0 * v3 + v4;
    let d2_1 = 3.0 * v2 - 4.0 * v3 + v4;
    let beta2 = (13.0 / 12.0) * d2_2 * d2_2 + 0.25 * d2_1 * d2_1;

    // Nonlinear weights
    let t0 = eps + beta0;
    let t1 = eps + beta1;
    let t2 = eps + beta2;
    let alpha0 = 0.1 / (t0 * t0);
    let alpha1 = 0.6 / (t1 * t1);
    let alpha2 = 0.3 / (t2 * t2);
    let inv_sum = 1.0 / (alpha0 + alpha1 + alpha2);

    let w0 = alpha0 * inv_sum;
    let w1 = alpha1 * inv_sum;
    let w2 = alpha2 * inv_sum;

    // 3rd-order candidate reconstructions at x_{i+1/2}
    let p0 = (2.0 * v0 - 7.0 * v1 + 11.0 * v2) / 6.0;
    let p1 = (-v1 + 5.0 * v2 + 2.0 * v3) / 6.0;
    let p2 = (2.0 * v2 + 5.0 * v3 - v4) / 6.0;

    w0 * p0 + w1 * p1 + w2 * p2
}

/// 5th-order WENO5-JS right-biased reconstruction of interface value `q_{i+1/2}^+`
/// from the 5-cell stencil `[q_{i-1}, q_i, q_{i+1}, q_{i+2}, q_{i+3}]` (mirrored).
#[inline]
pub fn weno5_js_right(v0: f64, v1: f64, v2: f64, v3: f64, v4: f64) -> f64 {
    weno5_js_left(v4, v3, v2, v1, v0)
}

/// Reconstructs all `n + 1` interface states `(q_left[f], q_right[f])` for `f = 0..=n`
/// from a ghost-padded 1D buffer of length `n + 2 * ng` (`ng >= 3`).
///
/// Interface `f` lies between padded cell `f + ng - 1` (left) and `f + ng` (right).
pub fn weno5_reconstruct_interfaces(
    padded: &[f64],
    n: usize,
    ng: usize,
) -> KernelResult<(Vec<f64>, Vec<f64>)> {
    if ng < 3 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("WENO5 reconstruction requires ghost_width >= 3, got {ng}"),
        ));
    }
    if padded.len() != n + 2 * ng {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "Padded buffer length {} does not match n + 2*ng = {}",
                padded.len(),
                n + 2 * ng
            ),
        ));
    }
    let mut ql = vec![0.0; n + 1];
    let mut qr = vec![0.0; n + 1];
    for f in 0..=n {
        let i = f + ng - 1; // left cell index
        ql[f] = weno5_js_left(
            padded[i - 2],
            padded[i - 1],
            padded[i],
            padded[i + 1],
            padded[i + 2],
        );
        qr[f] = weno5_js_right(
            padded[i - 1],
            padded[i],
            padded[i + 1],
            padded[i + 2],
            padded[i + 3],
        );
    }
    Ok((ql, qr))
}

/// Scalar Rusanov (Local Lax-Friedrichs) numerical flux:
/// `F_LLF = 0.5 * (f_l + f_r) - 0.5 * alpha * (u_r - u_l)`.
#[inline]
pub fn rusanov_flux_scalar(u_l: f64, u_r: f64, f_l: f64, f_r: f64, max_wave_speed: f64) -> f64 {
    0.5 * (f_l + f_r) - 0.5 * max_wave_speed * (u_r - u_l)
}

/// Vector Rusanov (Local Lax-Friedrichs) numerical flux for an `N`-component conservation law.
#[inline]
pub fn rusanov_flux_sys<const N: usize>(
    u_l: [f64; N],
    u_r: [f64; N],
    f_l: [f64; N],
    f_r: [f64; N],
    max_wave_speed: f64,
) -> [f64; N] {
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = 0.5 * (f_l[k] + f_r[k]) - 0.5 * max_wave_speed * (u_r[k] - u_l[k]);
    }
    out
}

/// Scalar HLL (Harten-Lax-van Leer) Riemann numerical flux given signal speeds `(s_l, s_r)`.
#[inline]
pub fn hll_flux_scalar(u_l: f64, u_r: f64, f_l: f64, f_r: f64, s_l: f64, s_r: f64) -> f64 {
    if s_l >= 0.0 {
        f_l
    } else if s_r <= 0.0 {
        f_r
    } else {
        (s_r * f_l - s_l * f_r + s_l * s_r * (u_r - u_l)) / (s_r - s_l)
    }
}

/// Vector HLL (Harten-Lax-van Leer) Riemann numerical flux for an `N`-component conservation law.
#[inline]
pub fn hll_flux_sys<const N: usize>(
    u_l: [f64; N],
    u_r: [f64; N],
    f_l: [f64; N],
    f_r: [f64; N],
    s_l: f64,
    s_r: f64,
) -> [f64; N] {
    if s_l >= 0.0 {
        f_l
    } else if s_r <= 0.0 {
        f_r
    } else {
        let inv_ds = 1.0 / (s_r - s_l);
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = (s_r * f_l[k] - s_l * f_r[k] + s_l * s_r * (u_r[k] - u_l[k])) * inv_ds;
        }
        out
    }
}

/// Advances a scalar state slice `u` by one 3rd-order TVD/SSP Runge-Kutta step (Shu-Osher 1988):
/// - `u1 = u + dt * L(u, t)`
/// - `u2 = 0.75 * u + 0.25 * (u1 + dt * L(u1, t + dt))`
/// - `u_next = (1/3) * u + (2/3) * (u2 + dt * L(u2, t + 0.5 * dt))`
pub fn ssprk3_step_scalar<F>(u: &mut [f64], t: f64, dt: f64, mut rhs_fn: F) -> KernelResult<()>
where
    F: FnMut(&[f64], f64, &mut [f64]) -> KernelResult<()>,
{
    let n = u.len();
    let mut rhs = vec![0.0; n];
    let mut u1 = vec![0.0; n];
    let mut u2 = vec![0.0; n];

    // Stage 1
    rhs_fn(u, t, &mut rhs)?;
    for i in 0..n {
        u1[i] = u[i] + dt * rhs[i];
    }

    // Stage 2
    rhs_fn(&u1, t + dt, &mut rhs)?;
    for i in 0..n {
        u2[i] = 0.75 * u[i] + 0.25 * (u1[i] + dt * rhs[i]);
    }

    // Stage 3
    rhs_fn(&u2, t + 0.5 * dt, &mut rhs)?;
    for i in 0..n {
        u[i] = (u[i] + 2.0 * (u2[i] + dt * rhs[i])) / 3.0;
    }

    Ok(())
}

/// Advances a vector state slice `u: &mut [[f64; K]]` by one 3rd-order TVD/SSP Runge-Kutta step.
pub fn ssprk3_step_sys<const K: usize, F>(
    u: &mut [[f64; K]],
    t: f64,
    dt: f64,
    mut rhs_fn: F,
) -> KernelResult<()>
where
    F: FnMut(&[[f64; K]], f64, &mut [[f64; K]]) -> KernelResult<()>,
{
    let n = u.len();
    let mut rhs = vec![[0.0; K]; n];
    let mut u1 = vec![[0.0; K]; n];
    let mut u2 = vec![[0.0; K]; n];

    // Stage 1
    rhs_fn(u, t, &mut rhs)?;
    for i in 0..n {
        for c in 0..K {
            u1[i][c] = u[i][c] + dt * rhs[i][c];
        }
    }

    // Stage 2
    rhs_fn(&u1, t + dt, &mut rhs)?;
    for i in 0..n {
        for c in 0..K {
            u2[i][c] = 0.75 * u[i][c] + 0.25 * (u1[i][c] + dt * rhs[i][c]);
        }
    }

    // Stage 3
    rhs_fn(&u2, t + 0.5 * dt, &mut rhs)?;
    for i in 0..n {
        for c in 0..K {
            u[i][c] = (u[i][c] + 2.0 * (u2[i][c] + dt * rhs[i][c])) / 3.0;
        }
    }

    Ok(())
}

/// Computes a safe CFL time step clamped to `remaining_time`.
pub fn compute_cfl_dt(
    cfl: f64,
    dx: f64,
    max_wave_speed: f64,
    remaining_time: f64,
) -> KernelResult<f64> {
    if !cfl.is_finite() || cfl <= 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("CFL number must be finite and > 0, got {cfl}"),
        ));
    }
    if !max_wave_speed.is_finite() || max_wave_speed < 0.0 {
        return Err(fdm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("Invalid maximum wave speed {max_wave_speed}"),
        ));
    }
    let dt_cfl = if max_wave_speed > 1e-14 {
        cfl * dx / max_wave_speed
    } else {
        remaining_time
    };
    Ok(dt_cfl.min(remaining_time))
}
