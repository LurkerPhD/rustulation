//! Explicit APIC (Affine Particle-In-Cell) MPM kernel with quadratic B-spline basis functions,
//! P2G affine momentum & stress-divergence transfer, symplectic grid update, G2P affine
//! velocity & strain-increment update, and SoA batch constitutive evaluation via
//! `kits::continuum::ConstitutiveModel::evaluate_batch`.

use kernel::telemetry::{ErrorCode, KernelResult};
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
};

use crate::grid::BackgroundGrid;
use crate::mpm_error;
use crate::particles::ParticleCloud;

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

/// Reusable scratch buffers for zero-allocation-per-step APIC-MPM batch constitutive calls.
#[derive(Debug, Clone, Default)]
pub struct ApicStepScratch {
    pub trial_mat_state: Vec<f64>,
}

/// Summary statistics from one explicit APIC-MPM step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApicStepStats {
    pub max_grid_speed: f64,
    pub max_particle_speed: f64,
    pub active_nodes: usize,
}

/// Executes one complete explicit APIC-MPM time step (Update Stress Last / symplectic Euler):
///
/// 1. **P2G**: Quadratic B-spline transfer of particle mass `m_p`, APIC affine momentum
///    `m_p (v_p + C_p (x_i - x_p))`, and internal force `-V_p σ_p ∇N_i(x_p)`.
/// 2. **Grid Update**: Symplectic nodal velocity update with gravity + wall boundary conditions.
/// 3. **G2P**: Quadratic B-spline interpolation of `v_p`, APIC affine matrix `C_p = (4/dx²) Σ w_ip v_i (x_i - x_p)^T`,
///    velocity gradient `∇v_p = Σ v_i (∇N_i)^T`, deformation gradient `F_p`, cumulative engineering
///    strain `ε_p += Δt sym(∇v_p)`, and particle advection `x_p += Δt v_p`.
/// 4. **Constitutive Update**: Single SoA batch call to `model.evaluate_batch(...)` across all
///    particles (ZERO per-particle trait dispatch!).
pub fn apic_step(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    dt: f64,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    apic_step_into(grid, particles, None, model, mode, dt, scratch)
}

/// State-aware path for the stepper. The public in-place kernel uses the same
/// algorithm with no separate input. Each G2P update reads only its own particle.
pub(crate) fn apic_step_into(
    grid: &mut BackgroundGrid,
    particles: &mut ParticleCloud,
    committed: Option<&ParticleCloud>,
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    dt: f64,
    scratch: &mut ApicStepScratch,
) -> KernelResult<ApicStepStats> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("APIC step dt must be finite and > 0, got {dt}"),
        ));
    }

    if let Some(old) = committed {
        let n = old.len();
        // All evolving arrays are overwritten below. Only the two public,
        // step-invariant arrays need copying if the caller changed the cloud.
        particles.mass.clone_from(&old.mass);
        particles.vol0.clone_from(&old.vol0);
        particles.x.resize(n, 0.0);
        particles.y.resize(n, 0.0);
        particles.vx.resize(n, 0.0);
        particles.vy.resize(n, 0.0);
        particles.c_apic.resize(n, [0.0; 4]);
        particles.f_def.resize(n, [0.0; 4]);
        particles.strain.resize(n, kits::continuum::EngineeringStrain::ZERO);
        particles.stress.resize(n, kits::continuum::Stress::ZERO);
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

    // 1. P2G always reads the last accepted state.
    let input = committed.unwrap_or(particles);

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
        let f = input.f_def[p];
        let det_f = (f[0] * f[3] - f[1] * f[2]).clamp(0.2, 5.0);
        let vp = input.vol0[p] * det_f;

        // 2D Cauchy stress components from Voigt [xx, yy, zz, xy, yz, zx]
        let s = input.stress[p].0;
        let sxx = s[0];
        let syy = s[1];
        let sxy = s[3];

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

                // Mass & APIC affine momentum
                let wm = w * mp;
                let affine_vx = vpx + cp[0] * dpx + cp[1] * dpy;
                let affine_vy = vpy + cp[2] * dpx + cp[3] * dpy;

                grid.mass[idx] += wm;
                grid.momentum_x[idx] += wm * affine_vx;
                grid.momentum_y[idx] += wm * affine_vy;

                // Internal stress divergence: f_i^int = -sum_p V_p * sigma_p * grad(N_i)
                grid.fx[idx] -= vp * (sxx * grad_x + sxy * grad_y);
                grid.fy[idx] -= vp * (sxy * grad_x + syy * grad_y);
            }
        }
    }

    // 2. Grid velocity update + boundary conditions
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

    // 3. G2P: interpolate velocity, affine matrix C_p, velocity gradient grad(v), update strain/F/position
    let mut max_particle_speed = 0.0_f64;
    for p in 0..n {
        let input = committed.unwrap_or(particles);
        let px = input.x[p];
        let py = input.y[p];
        let f = input.f_def[p];
        let mut strain = input.strain[p];
        let bsx = bspline_quadratic_1d(px, ox, dx);
        let bsy = bspline_quadratic_1d(py, oy, dx);
        let bx = bsx.base as usize;
        let by = bsy.base as usize;

        let mut new_vx = 0.0;
        let mut new_vy = 0.0;
        let mut c00 = 0.0;
        let mut c01 = 0.0;
        let mut c10 = 0.0;
        let mut c11 = 0.0;

        let mut dvx_dx = 0.0;
        let mut dvx_dy = 0.0;
        let mut dvy_dx = 0.0;
        let mut dvy_dy = 0.0;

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

                dvx_dx += gvx * grad_x;
                dvx_dy += gvx * grad_y;
                dvy_dx += gvy * grad_x;
                dvy_dy += gvy * grad_y;
            }
        }

        particles.vx[p] = new_vx;
        particles.vy[p] = new_vy;
        particles.c_apic[p] = [c00, c01, c10, c11];

        // Advect particle position
        particles.x[p] = px + dt * new_vx;
        particles.y[p] = py + dt * new_vy;

        // Update 2x2 deformation gradient F^{n+1} = (I + dt * grad(v)) * F^n
        let a00 = 1.0 + dt * dvx_dx;
        let a01 = dt * dvx_dy;
        let a10 = dt * dvy_dx;
        let a11 = 1.0 + dt * dvy_dy;
        particles.f_def[p] = [
            a00 * f[0] + a01 * f[2],
            a00 * f[1] + a01 * f[3],
            a10 * f[0] + a11 * f[2],
            a10 * f[1] + a11 * f[3],
        ];

        // Incremental engineering strain update: Δε = dt * sym(∇v), γ_xy = 2 ε_xy
        let eps = &mut strain.0;
        eps[0] += dt * dvx_dx;
        eps[1] += dt * dvy_dy;
        eps[3] += dt * (dvx_dy + dvy_dx);
        particles.strain[p] = strain;

        // A particle crossing the stencil boundary invalidates THIS trial.
        // Do not publish it and defer the error until the next step.
        let cx = ((particles.x[p] - ox) / dx).round();
        let cy = ((particles.y[p] - oy) / dx).round();
        if !(cx >= 1.0 && cy >= 1.0 && cx < (nx - 1) as f64 && cy < (ny - 1) as f64) {
            return Err(mpm_error(ErrorCode::NUMERICAL_FAILURE,
                format!("Particle {p} left the background grid during APIC advection")));
        }
        if !particles.f_def[p].iter().chain(&particles.c_apic[p]).all(|v| v.is_finite()) {
            return Err(mpm_error(ErrorCode::NUMERICAL_FAILURE,
                format!("Non-finite APIC deformation or velocity gradient at particle {p}")));
        }

        let sp = (new_vx * new_vx + new_vy * new_vy).sqrt();
        if sp > max_particle_speed {
            max_particle_speed = sp;
        }
    }

    // 4. Constitutive update via SoA batch ConstitutiveModel::evaluate_batch (ZERO per-particle dispatch)
    let num_state_vars = model.state_layout().num_vars();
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

    Ok(ApicStepStats {
        max_grid_speed,
        max_particle_speed,
        active_nodes,
    })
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
