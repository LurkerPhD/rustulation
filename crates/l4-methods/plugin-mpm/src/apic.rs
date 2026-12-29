//! Explicit MLS-MPM (Hu et al. 2018) and APIC-MPM kernels with quadratic B-spline weights,
//! fused affine momentum + Kirchhoff stress P2G transfer (`D_p^{-1} = 4/dx^2 I`), symplectic
//! frictional grid update, deterministic G2P affine & deformation-gradient update, and SoA
//! batch constitutive evaluation (both small-strain L3 `ConstitutiveModel` and full finite-strain
//! Neo-Hookean / Drucker-Prager / J2 elastoplasticity).

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::constitutive::{
    evaluate_finite_drucker_prager_batch, evaluate_finite_j2_batch, evaluate_neo_hookean_batch,
    neo_hookean_evaluate_point, FINITE_PLASTIC_NUM_STATE_VARS, PARALLEL_PARTICLE_THRESHOLD,
};
use crate::grid::BackgroundGrid;
use crate::mpm_error;
use crate::particles::ParticleCloud;
use crate::stepper::MpmMaterial;

/// P2G/G2P momentum & force transfer formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferScheme {
    /// Classic APIC with explicit quadratic B-spline spatial gradients (`grad N_i`) for stress divergence.
    Apic,
    /// Hu et al. (2018) Moving Least Squares MPM (MLS-MPM) with quadratic B-splines
    /// (`D_p^{-1} = 4/dx^2 I`), fused affine momentum + Kirchhoff stress P2G transfer,
    /// and MLS velocity gradient `grad v_p = C_p`.
    #[default]
    MlsMpm,
}

/// 1D quadratic B-spline weights and spatial derivatives (`dN/dx`) on 3 contiguous nodes
/// `[base, base + 1, base + 2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BSpline1D {
    pub base: isize,
    pub w: [f64; 3],
    pub dw: [f64; 3],
}

/// Evaluates 1D quadratic B-spline weights `N_i(x)` and spatial derivatives `dN_i/dx`
/// for coordinate `x` on a uniform grid starting at `origin` with spacing `dx`.
///
/// Exact identities:
/// - `sum_k w[k] == 1.0`
/// - `sum_k dw[k] == 0.0`
/// - `sum_k w[k] * (x_k - x) == 0.0`
/// - `sum_k dw[k] * (x_k - x) == 1.0`
/// - `sum_k w[k] * (x_k - x)^2 == dx^2 / 4` (`D_p^{-1} = 4 / dx^2 * I`)
#[inline]
pub fn bspline_quadratic_1d(x: f64, origin: f64, dx: f64) -> BSpline1D {
    let fx = (x - origin) / dx;
    let center = fx.round() as isize;
    let xi = fx - (center as f64); // in [-0.5, 0.5]
    let inv_dx = 1.0 / dx;

    let a = 0.5 - xi;
    let b = 0.5 + xi;

    BSpline1D {
        base: center.saturating_sub(1),
        w: [0.5 * a * a, 0.75 - xi * xi, 0.5 * b * b],
        dw: [-a * inv_dx, -2.0 * xi * inv_dx, b * inv_dx],
    }
}

/// Lightweight 1D quadratic B-spline weights only (no derivatives, used in MLS-MPM hot loops).
#[inline]
fn bspline_quadratic_weights_1d(x: f64, origin: f64, dx: f64) -> (isize, [f64; 3]) {
    let fx = (x - origin) / dx;
    let center = fx.round() as isize;
    let xi = fx - (center as f64);
    let a = 0.5 - xi;
    let b = 0.5 + xi;
    (center.saturating_sub(1), [0.5 * a * a, 0.75 - xi * xi, 0.5 * b * b])
}

/// Reusable scratch buffers for zero-allocation-per-step MLS-MPM / APIC batch constitutive calls.
#[derive(Debug, Clone, Default)]
pub struct ApicStepScratch {
    pub trial_mat_state: Vec<f64>,
}

/// Summary statistics from one explicit MLS-MPM / APIC step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApicStepStats {
    pub max_grid_speed: f64,
    pub max_particle_speed: f64,
    pub active_nodes: usize,
}

/// Executes one complete explicit MLS-MPM step for any small-strain `ConstitutiveModel`.
///
/// Uses Hu et al. (2018) MLS-MPM fused quadratic B-spline transfers by default, matching
/// [`crate::stepper::MpmStepper::advance_one`] bit-for-bit.
pub fn apic_step(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    dt: f64,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    step_constitutive_into(
        grid,
        particles,
        None,
        StepMaterial::SmallStrain(model),
        mode,
        dt,
        TransferScheme::MlsMpm,
        scratch,
    )
}

/// Executes one complete explicit Hu et al. (2018) MLS-MPM step for any [`MpmMaterial`]
/// (small-strain `Elastic`/`DruckerPrager` or finite-strain `NeoHookean`/`FiniteDruckerPrager`/`FiniteJ2Plastic`).
pub fn mls_mpm_step(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    material: &MpmMaterial,
    mode: AnalysisMode,
    dt: f64,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    mpm_step_with_scheme(
        grid,
        particles,
        material,
        mode,
        dt,
        TransferScheme::MlsMpm,
        scratch,
    )
}

/// Executes one explicit MPM step with an explicit [`TransferScheme`] (`MlsMpm` or `Apic`).
pub fn mpm_step_with_scheme(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    material: &MpmMaterial,
    mode: AnalysisMode,
    dt: f64,
    scheme: TransferScheme,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    mpm_step_into(grid, particles, None, material, mode, dt, scheme, scratch)
}

/// Internal transactional step path invoked by [`crate::stepper::MpmStepper::advance_one`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn mpm_step_into(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    committed: Option<&ParticleCloud>,
    material: &MpmMaterial,
    mode: AnalysisMode,
    dt: f64,
    scheme: TransferScheme,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    match material {
        MpmMaterial::Elastic(m) => step_constitutive_into(
            grid,
            particles,
            committed,
            StepMaterial::SmallStrain(m),
            mode,
            dt,
            scheme,
            scratch,
        ),
        MpmMaterial::DruckerPrager(m) => step_constitutive_into(
            grid,
            particles,
            committed,
            StepMaterial::SmallStrain(m),
            mode,
            dt,
            scheme,
            scratch,
        ),
        MpmMaterial::NeoHookean(_)
        | MpmMaterial::FiniteDruckerPrager(_)
        | MpmMaterial::FiniteJ2Plastic(_) => step_constitutive_into(
            grid,
            particles,
            committed,
            StepMaterial::Finite(material),
            mode,
            dt,
            scheme,
            scratch,
        ),
    }
}

enum StepMaterial<'a> {
    SmallStrain(&'a dyn ConstitutiveModel),
    Finite(&'a MpmMaterial),
}

impl StepMaterial<'_> {
    fn num_state_vars(&self) -> usize {
        match self {
            Self::SmallStrain(m) => m.state_layout().num_vars(),
            Self::Finite(mat) => mat.num_state_vars(),
        }
    }
}

/// Computes volume-weighted 2D Kirchhoff stress `V_p0 * tau_p = (txx, tyy, txy)` for particle `p`.
#[inline]
fn particle_volume_kirchhoff_2d(
    input: &ParticleCloud,
    p: usize,
    mat: &StepMaterial<'_>,
    mode: AnalysisMode,
) -> KernelResult<(f64, f64, f64)> {
    let vp0 = input.vol0[p];
    let f = input.f_def[p];
    match mat {
        StepMaterial::SmallStrain(_) => {
            let det_f = (f[0] * f[3] - f[1] * f[2]).clamp(0.2, 5.0);
            let vp = vp0 * det_f;
            let s = input.stress[p].0;
            Ok((vp * s[0], vp * s[1], vp * s[3]))
        }
        StepMaterial::Finite(MpmMaterial::NeoHookean(nh)) => {
            // Exact Kirchhoff stress tau = mu * (F F^T - I) + lambda * ln(J) * I
            let (cauchy, j, _) = neo_hookean_evaluate_point(nh, f, mode)?;
            let scale = vp0 * j;
            Ok((scale * cauchy.0[0], scale * cauchy.0[1], scale * cauchy.0[3]))
        }
        StepMaterial::Finite(MpmMaterial::FiniteDruckerPrager(_))
        | StepMaterial::Finite(MpmMaterial::FiniteJ2Plastic(_)) => {
            // V_p0 * tau(F^e) = V_p0 * J^e * sigma_cauchy where J^e = det(F^e_2x2) * exp(eps_zz_e)
            let n = input.len();
            let eps_zz_e = if input.mat_state.len() == FINITE_PLASTIC_NUM_STATE_VARS * n {
                input.mat_state[p]
            } else {
                0.0
            };
            let je = (f[0] * f[3] - f[1] * f[2]) * eps_zz_e.exp();
            let scale = vp0 * je;
            let s = input.stress[p].0;
            Ok((scale * s[0], scale * s[1], scale * s[3]))
        }
        StepMaterial::Finite(_) => unreachable!(),
    }
}

/// Core explicit MPM step supporting both fused MLS-MPM and classic APIC transfers,
/// transactional double-buffering, deterministic parallel G2P/constitutive loops,
/// and small-strain or finite-strain constitutive updates.
#[allow(clippy::too_many_arguments)]
fn step_constitutive_into(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    committed: Option<&ParticleCloud>,
    mat: StepMaterial<'_>,
    mode: AnalysisMode,
    dt: f64,
    scheme: TransferScheme,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("MPM step dt must be finite and > 0, got {dt}"),
        ));
    }

    if let Some(old) = committed {
        let n = old.len();
        particles.mass.clone_from(&old.mass);
        particles.vol0.clone_from(&old.vol0);
        particles.x.resize(n, 0.0);
        particles.y.resize(n, 0.0);
        particles.vx.resize(n, 0.0);
        particles.vy.resize(n, 0.0);
        particles.c_apic.resize(n, [0.0; 4]);
        particles.f_def.resize(n, [0.0; 4]);
        particles.strain.resize(n, EngineeringStrain::ZERO);
        particles.stress.resize(n, Stress::ZERO);
        particles.mat_state.resize(old.mat_state.len(), 0.0);
    }
    grid.clear();
    let n = particles.len();
    if n == 0 {
        return Ok(ApicStepStats {
            max_grid_speed: 0.0,
            max_particle_speed: 0.0,
            active_nodes: 0,
        });
    }

    let nx = grid.nx;
    let ny = grid.ny;
    let dx = grid.dx;
    let ox = grid.origin[0];
    let oy = grid.origin[1];
    let inv_dp = 4.0 / (dx * dx);

    // =========================================================================
    // 1. P2G (Particle-to-Grid): reads committed state (deterministic sequential scatter)
    // =========================================================================
    let input = committed.unwrap_or(particles);

    match scheme {
        TransferScheme::MlsMpm => {
            let stress_factor = -dt * inv_dp;
            for p in 0..n {
                let px = input.x[p];
                let py = input.y[p];
                let (bx_i, wx_arr) = bspline_quadratic_weights_1d(px, ox, dx);
                let (by_i, wy_arr) = bspline_quadratic_weights_1d(py, oy, dx);

                if bx_i < 0
                    || by_i < 0
                    || (bx_i as usize) + 2 >= nx
                    || (by_i as usize) + 2 >= ny
                {
                    return Err(mpm_error(
                        ErrorCode::NUMERICAL_FAILURE,
                        format!(
                            "Particle {p} at ({px:.6e}, {py:.6e}) exited background grid bounds (base=({bx_i}, {by_i}), grid={nx}x{ny})"
                        ),
                    ));
                }

                let bx = bx_i as usize;
                let by = by_i as usize;
                let mp = input.mass[p];
                let mvx = mp * input.vx[p];
                let mvy = mp * input.vy[p];
                let cp = input.c_apic[p];

                let (txx, tyy, txy) = particle_volume_kirchhoff_2d(input, p, &mat, mode)?;

                // Hu et al. (2018) MLS-MPM fused affine momentum + Kirchhoff stress transfer:
                // Q_p = m_p C_p - dt * (4 / dx^2) * V_p0 * tau_p
                let q00 = mp * cp[0] + stress_factor * txx;
                let q01 = mp * cp[1] + stress_factor * txy;
                let q10 = mp * cp[2] + stress_factor * txy;
                let q11 = mp * cp[3] + stress_factor * tyy;

                for j in 0..3 {
                    let iy = by + j;
                    let wy = wy_arr[j];
                    let dpy = (oy + (iy as f64) * dx) - py;
                    let row_off = iy * nx;

                    for i in 0..3 {
                        let ix = bx + i;
                        let w = wx_arr[i] * wy;
                        let dpx = (ox + (ix as f64) * dx) - px;
                        let idx = row_off + ix;

                        grid.mass[idx] += w * mp;
                        grid.momentum_x[idx] += w * (mvx + q00 * dpx + q01 * dpy);
                        grid.momentum_y[idx] += w * (mvy + q10 * dpx + q11 * dpy);
                    }
                }
            }
        }
        TransferScheme::Apic => {
            for p in 0..n {
                let px = input.x[p];
                let py = input.y[p];
                let bsx = bspline_quadratic_1d(px, ox, dx);
                let bsy = bspline_quadratic_1d(py, oy, dx);

                if bsx.base < 0
                    || bsy.base < 0
                    || (bsx.base as usize) + 2 >= nx
                    || (bsy.base as usize) + 2 >= ny
                {
                    return Err(mpm_error(
                        ErrorCode::NUMERICAL_FAILURE,
                        format!(
                            "Particle {p} at ({px:.6e}, {py:.6e}) exited background grid bounds (base=({}, {}), grid={}x{})",
                            bsx.base, bsy.base, nx, ny
                        ),
                    ));
                }

                let bx = bsx.base as usize;
                let by = bsy.base as usize;
                let mp = input.mass[p];
                let vpx = input.vx[p];
                let vpy = input.vy[p];
                let cp = input.c_apic[p];
                let (txx, tyy, txy) = particle_volume_kirchhoff_2d(input, p, &mat, mode)?;

                for j in 0..3 {
                    let iy = by + j;
                    let wy = bsy.w[j];
                    let dwy = bsy.dw[j];
                    let dpy = (oy + (iy as f64) * dx) - py;
                    let row_off = iy * nx;

                    for i in 0..3 {
                        let ix = bx + i;
                        let wx = bsx.w[i];
                        let dwx = bsx.dw[i];
                        let dpx = (ox + (ix as f64) * dx) - px;

                        let w = wx * wy;
                        let grad_x = dwx * wy;
                        let grad_y = wx * dwy;
                        let idx = row_off + ix;

                        let wm = w * mp;
                        let affine_vx = vpx + cp[0] * dpx + cp[1] * dpy;
                        let affine_vy = vpy + cp[2] * dpx + cp[3] * dpy;

                        grid.mass[idx] += wm;
                        grid.momentum_x[idx] += wm * affine_vx;
                        grid.momentum_y[idx] += wm * affine_vy;

                        grid.fx[idx] -= txx * grad_x + txy * grad_y;
                        grid.fy[idx] -= txy * grad_x + tyy * grad_y;
                    }
                }
            }
        }
    }

    // =========================================================================
    // 2. Grid velocity update + wall/obstacle frictional boundary conditions
    // =========================================================================
    grid.update_velocities(dt);

    let mut active_nodes = 0usize;
    let mut max_grid_speed = 0.0_f64;
    for idx in 0..grid.num_nodes() {
        if grid.mass[idx] > grid.mass_tol {
            active_nodes += 1;
            let sp = (grid.vx[idx] * grid.vx[idx] + grid.vy[idx] * grid.vy[idx]).sqrt();
            if sp > max_grid_speed {
                max_grid_speed = sp;
            }
        }
    }

    // =========================================================================
    // 3. G2P (Grid-to-Particle): interpolate v_p, C_p, grad(v), update x_p & F_p
    // =========================================================================
    let max_particle_speed = g2p_update(grid, particles, committed, dt, scheme, inv_dp)?;

    // =========================================================================
    // 4. Constitutive update (batch small-strain or finite-strain elastoplasticity)
    // =========================================================================
    let num_state_vars = mat.num_state_vars();
    match mat {
        StepMaterial::SmallStrain(model) => {
            if num_state_vars == 0 {
                let input = ConstitutiveBatchInput {
                    mode,
                    strains: &particles.strain,
                    committed_state: None,
                };
                let mut output = ConstitutiveBatchOutput {
                    stresses: &mut particles.stress,
                    tangents: None,
                    trial_state: None,
                };
                model.evaluate_batch(&input, &mut output)?;
            } else {
                let state_len = num_state_vars * n;
                let (old_state, trial_state) = if let Some(old) = committed {
                    (&old.mat_state, &mut particles.mat_state)
                } else {
                    particles.ensure_material_state(num_state_vars);
                    scratch.trial_mat_state.resize(state_len, 0.0);
                    (&particles.mat_state, &mut scratch.trial_mat_state)
                };
                let input = ConstitutiveBatchInput {
                    mode,
                    strains: &particles.strain,
                    committed_state: Some(old_state),
                };
                let mut output = ConstitutiveBatchOutput {
                    stresses: &mut particles.stress,
                    tangents: None,
                    trial_state: Some(trial_state),
                };
                model.evaluate_batch(&input, &mut output)?;
                if committed.is_none() {
                    std::mem::swap(&mut particles.mat_state, &mut scratch.trial_mat_state);
                }
            }
        }
        StepMaterial::Finite(MpmMaterial::NeoHookean(nh)) => {
            evaluate_neo_hookean_batch(nh, mode, &particles.f_def, &mut particles.stress)?;
        }
        StepMaterial::Finite(MpmMaterial::FiniteDruckerPrager(dp_params)) => {
            let state_len = num_state_vars * n;
            if let Some(old) = committed {
                evaluate_finite_drucker_prager_batch(
                    dp_params,
                    &mut particles.f_def,
                    &mut particles.stress,
                    &old.mat_state,
                    &mut particles.mat_state,
                )?;
            } else {
                particles.ensure_material_state(num_state_vars);
                scratch.trial_mat_state.resize(state_len, 0.0);
                evaluate_finite_drucker_prager_batch(
                    dp_params,
                    &mut particles.f_def,
                    &mut particles.stress,
                    &particles.mat_state,
                    &mut scratch.trial_mat_state,
                )?;
                std::mem::swap(&mut particles.mat_state, &mut scratch.trial_mat_state);
            }
        }
        StepMaterial::Finite(MpmMaterial::FiniteJ2Plastic(j2)) => {
            let state_len = num_state_vars * n;
            if let Some(old) = committed {
                evaluate_finite_j2_batch(
                    j2,
                    &mut particles.f_def,
                    &mut particles.stress,
                    &old.mat_state,
                    &mut particles.mat_state,
                )?;
            } else {
                particles.ensure_material_state(num_state_vars);
                scratch.trial_mat_state.resize(state_len, 0.0);
                evaluate_finite_j2_batch(
                    j2,
                    &mut particles.f_def,
                    &mut particles.stress,
                    &particles.mat_state,
                    &mut scratch.trial_mat_state,
                )?;
                std::mem::swap(&mut particles.mat_state, &mut scratch.trial_mat_state);
            }
        }
        StepMaterial::Finite(_) => unreachable!(),
    }

    Ok(ApicStepStats {
        max_grid_speed,
        max_particle_speed,
        active_nodes,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn g2p_particle_kernel(
    p: usize,
    px: f64,
    py: f64,
    f: [f64; 4],
    mut strain: EngineeringStrain,
    grid: &BackgroundGrid,
    dt: f64,
    scheme: TransferScheme,
    inv_dp: f64,
) -> KernelResult<(f64, f64, f64, f64, [f64; 4], [f64; 4], EngineeringStrain, f64)> {
    let nx = grid.nx;
    let ny = grid.ny;
    let dx = grid.dx;
    let ox = grid.origin[0];
    let oy = grid.origin[1];

    let mut new_vx = 0.0;
    let mut new_vy = 0.0;
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c10 = 0.0;
    let mut c11 = 0.0;

    let (dvx_dx, dvx_dy, dvy_dx, dvy_dy) = match scheme {
        TransferScheme::MlsMpm => {
            let (bx_i, wx_arr) = bspline_quadratic_weights_1d(px, ox, dx);
            let (by_i, wy_arr) = bspline_quadratic_weights_1d(py, oy, dx);
            let bx = bx_i as usize;
            let by = by_i as usize;

            for j in 0..3 {
                let iy = by + j;
                let wy = wy_arr[j];
                let dpy = (oy + (iy as f64) * dx) - py;
                let row_off = iy * nx;

                for i in 0..3 {
                    let ix = bx + i;
                    let w = wx_arr[i] * wy;
                    let dpx = (ox + (ix as f64) * dx) - px;
                    let idx = row_off + ix;
                    let gvx = grid.vx[idx];
                    let gvy = grid.vy[idx];

                    new_vx += w * gvx;
                    new_vy += w * gvy;

                    let w_inv_dp = w * inv_dp;
                    c00 += w_inv_dp * gvx * dpx;
                    c01 += w_inv_dp * gvx * dpy;
                    c10 += w_inv_dp * gvy * dpx;
                    c11 += w_inv_dp * gvy * dpy;
                }
            }
            // In MLS-MPM, grad(v_p) == C_p identically!
            (c00, c01, c10, c11)
        }
        TransferScheme::Apic => {
            let bsx = bspline_quadratic_1d(px, ox, dx);
            let bsy = bspline_quadratic_1d(py, oy, dx);
            let bx = bsx.base as usize;
            let by = bsy.base as usize;

            let mut gx_x = 0.0;
            let mut gx_y = 0.0;
            let mut gy_x = 0.0;
            let mut gy_y = 0.0;

            for j in 0..3 {
                let iy = by + j;
                let wy = bsy.w[j];
                let dwy = bsy.dw[j];
                let dpy = (oy + (iy as f64) * dx) - py;
                let row_off = iy * nx;

                for i in 0..3 {
                    let ix = bx + i;
                    let wx = bsx.w[i];
                    let dwx = bsx.dw[i];
                    let dpx = (ox + (ix as f64) * dx) - px;

                    let w = wx * wy;
                    let grad_x = dwx * wy;
                    let grad_y = wx * dwy;

                    let idx = row_off + ix;
                    let gvx = grid.vx[idx];
                    let gvy = grid.vy[idx];

                    new_vx += w * gvx;
                    new_vy += w * gvy;

                    let w_inv_dp = w * inv_dp;
                    c00 += w_inv_dp * gvx * dpx;
                    c01 += w_inv_dp * gvx * dpy;
                    c10 += w_inv_dp * gvy * dpx;
                    c11 += w_inv_dp * gvy * dpy;

                    gx_x += gvx * grad_x;
                    gx_y += gvx * grad_y;
                    gy_x += gvy * grad_x;
                    gy_y += gvy * grad_y;
                }
            }
            (gx_x, gx_y, gy_x, gy_y)
        }
    };

    let new_x = px + dt * new_vx;
    let new_y = py + dt * new_vy;

    // Update 2x2 deformation gradient F^{n+1} = (I + dt * grad(v)) * F^n
    let a00 = 1.0 + dt * dvx_dx;
    let a01 = dt * dvx_dy;
    let a10 = dt * dvy_dx;
    let a11 = 1.0 + dt * dvy_dy;
    let new_f = [
        a00 * f[0] + a01 * f[2],
        a00 * f[1] + a01 * f[3],
        a10 * f[0] + a11 * f[2],
        a10 * f[1] + a11 * f[3],
    ];
    let new_c = [c00, c01, c10, c11];

    // Incremental engineering strain update: d_eps = dt * sym(grad(v)), gamma_xy = 2 * eps_xy
    let eps = &mut strain.0;
    eps[0] += dt * dvx_dx;
    eps[1] += dt * dvy_dy;
    eps[3] += dt * (dvx_dy + dvy_dx);

    let cx = ((new_x - ox) / dx).round();
    let cy = ((new_y - oy) / dx).round();
    if !(cx >= 1.0 && cy >= 1.0 && cx < (nx - 1) as f64 && cy < (ny - 1) as f64) {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("Particle {p} left the background grid during APIC advection"),
        ));
    }
    if !new_f.iter().chain(&new_c).all(|v| v.is_finite()) {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("Non-finite APIC deformation or velocity gradient at particle {p}"),
        ));
    }

    let speed = (new_vx * new_vx + new_vy * new_vy).sqrt();
    Ok((new_x, new_y, new_vx, new_vy, new_c, new_f, strain, speed))
}

fn g2p_update(
    grid: &BackgroundGrid,
    particles: &mut ParticleCloud,
    committed: Option<&ParticleCloud>,
    dt: f64,
    scheme: TransferScheme,
    inv_dp: f64,
) -> KernelResult<f64> {
    let n = particles.len();

    if n < PARALLEL_PARTICLE_THRESHOLD {
        let mut max_speed = 0.0_f64;
        for p in 0..n {
            let input = committed.unwrap_or(particles);
            let (nx_p, ny_p, nvx, nvy, nc, nf, nstr, sp) = g2p_particle_kernel(
                p,
                input.x[p],
                input.y[p],
                input.f_def[p],
                input.strain[p],
                grid,
                dt,
                scheme,
                inv_dp,
            )?;
            particles.x[p] = nx_p;
            particles.y[p] = ny_p;
            particles.vx[p] = nvx;
            particles.vy[p] = nvy;
            particles.c_apic[p] = nc;
            particles.f_def[p] = nf;
            particles.strain[p] = nstr;
            if sp > max_speed {
                max_speed = sp;
            }
        }
        return Ok(max_speed);
    }

    // Deterministic parallel G2P across disjoint particle chunks (works both in-place and double-buffered).
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    let chunk = n.div_ceil(threads);
    let results: Vec<KernelResult<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        if let Some(old) = committed {
            let mut ox_it = old.x.chunks(chunk);
            let mut oy_it = old.y.chunks(chunk);
            let mut of_it = old.f_def.chunks(chunk);
            let mut os_it = old.strain.chunks(chunk);
            let mut px_it = particles.x.chunks_mut(chunk);
            let mut py_it = particles.y.chunks_mut(chunk);
            let mut pvx_it = particles.vx.chunks_mut(chunk);
            let mut pvy_it = particles.vy.chunks_mut(chunk);
            let mut pc_it = particles.c_apic.chunks_mut(chunk);
            let mut pf_it = particles.f_def.chunks_mut(chunk);
            let mut ps_it = particles.strain.chunks_mut(chunk);

            let mut base = 0usize;
            while let (
                Some(oxc),
                Some(oyc),
                Some(ofc),
                Some(osc),
                Some(pxc),
                Some(pyc),
                Some(pvxc),
                Some(pvyc),
                Some(pcc),
                Some(pfc),
                Some(psc),
            ) = (
                ox_it.next(),
                oy_it.next(),
                of_it.next(),
                os_it.next(),
                px_it.next(),
                py_it.next(),
                pvx_it.next(),
                pvy_it.next(),
                pc_it.next(),
                pf_it.next(),
                ps_it.next(),
            ) {
                let start = base;
                base += oxc.len();
                handles.push(s.spawn(move || {
                    let mut local_max = 0.0_f64;
                    for k in 0..oxc.len() {
                        let (nx_p, ny_p, nvx, nvy, nc, nf, nstr, sp) = g2p_particle_kernel(
                            start + k,
                            oxc[k],
                            oyc[k],
                            ofc[k],
                            osc[k],
                            grid,
                            dt,
                            scheme,
                            inv_dp,
                        )?;
                        pxc[k] = nx_p;
                        pyc[k] = ny_p;
                        pvxc[k] = nvx;
                        pvyc[k] = nvy;
                        pcc[k] = nc;
                        pfc[k] = nf;
                        psc[k] = nstr;
                        if sp > local_max {
                            local_max = sp;
                        }
                    }
                    Ok(local_max)
                }));
            }
        } else {
            let mut px_it = particles.x.chunks_mut(chunk);
            let mut py_it = particles.y.chunks_mut(chunk);
            let mut pvx_it = particles.vx.chunks_mut(chunk);
            let mut pvy_it = particles.vy.chunks_mut(chunk);
            let mut pc_it = particles.c_apic.chunks_mut(chunk);
            let mut pf_it = particles.f_def.chunks_mut(chunk);
            let mut ps_it = particles.strain.chunks_mut(chunk);

            let mut base = 0usize;
            while let (
                Some(pxc),
                Some(pyc),
                Some(pvxc),
                Some(pvyc),
                Some(pcc),
                Some(pfc),
                Some(psc),
            ) = (
                px_it.next(),
                py_it.next(),
                pvx_it.next(),
                pvy_it.next(),
                pc_it.next(),
                pf_it.next(),
                ps_it.next(),
            ) {
                let start = base;
                base += pxc.len();
                handles.push(s.spawn(move || {
                    let mut local_max = 0.0_f64;
                    for k in 0..pxc.len() {
                        let (nx_p, ny_p, nvx, nvy, nc, nf, nstr, sp) = g2p_particle_kernel(
                            start + k,
                            pxc[k],
                            pyc[k],
                            pfc[k],
                            psc[k],
                            grid,
                            dt,
                            scheme,
                            inv_dp,
                        )?;
                        pxc[k] = nx_p;
                        pyc[k] = ny_p;
                        pvxc[k] = nvx;
                        pvyc[k] = nvy;
                        pcc[k] = nc;
                        pfc[k] = nf;
                        psc[k] = nstr;
                        if sp > local_max {
                            local_max = sp;
                        }
                    }
                    Ok(local_max)
                }));
            }
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut max_speed = 0.0_f64;
    for r in results {
        let local = r?;
        if local > max_speed {
            max_speed = local;
        }
    }
    Ok(max_speed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_bspline_exact_partition_of_unity_and_inertia() {
        let dx = 0.25;
        let origin = -dx;
        for k in 0..40 {
            let x = 0.01 + (k as f64) * 0.037;
            let bs = bspline_quadratic_1d(x, origin, dx);
            let sum_w: f64 = bs.w.iter().sum();
            let sum_dw: f64 = bs.dw.iter().sum();
            let mut mom1 = 0.0;
            let mut mom2 = 0.0;
            let mut grad_x = 0.0;
            for i in 0..3 {
                let x_node = origin + ((bs.base + i as isize) as f64) * dx;
                let d = x_node - x;
                mom1 += bs.w[i] * d;
                mom2 += bs.w[i] * d * d;
                grad_x += bs.dw[i] * d;
            }
            assert!((sum_w - 1.0).abs() < 1e-14);
            assert!(sum_dw.abs() < 1e-13);
            assert!(mom1.abs() < 1e-14);
            assert!((mom2 - 0.25 * dx * dx).abs() < 1e-14);
            assert!((grad_x - 1.0).abs() < 1e-13);
        }
    }
}
