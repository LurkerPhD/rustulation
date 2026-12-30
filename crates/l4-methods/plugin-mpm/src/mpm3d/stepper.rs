//! Native 3D Hu et al. (2018) MLS-MPM fused transfer kernel and `MpmStepper3D`
//! implementing `kits::time::TimeStepper` with transactional double-buffering,
//! CFL wave-speed estimation, and `step_n` / `advance_to` drivers.

use continuum::Stress;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::time::{StepMetrics, StopCondition, TimeStepper};

use crate::constitutive::PARALLEL_PARTICLE_THRESHOLD;
use crate::mpm3d::constitutive::{
    det_3x3, evaluate_finite_drucker_prager_3d_batch, evaluate_finite_j2_3d_batch,
    evaluate_neo_hookean_3d_batch, neo_hookean_3d_evaluate_point, MpmMaterial3D,
};
use crate::mpm3d::grid::{suggest_dt_3d, BackgroundGrid3D};
use crate::mpm3d::particles::{ParticleCloud3D, MAT3_IDENTITY};
use crate::mpm_error;

/// Lightweight 1D quadratic B-spline weights (`N_i(x)` on `[base, base+1, base+2]`).
#[inline]
fn bspline_quadratic_weights_1d(x: f64, origin: f64, inv_dx: f64) -> (isize, [f64; 3]) {
    let fx = (x - origin) * inv_dx;
    let center = fx.round() as isize;
    let xi = fx - (center as f64);
    let a = 0.5 - xi;
    let b = 0.5 + xi;
    (
        center.saturating_sub(1),
        [0.5 * a * a, 0.75 - xi * xi, 0.5 * b * b],
    )
}

/// Summary statistics from one explicit 3D Hu et al. (2018) MLS-MPM step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MpmStepStats3D {
    pub max_grid_speed: f64,
    pub max_particle_speed: f64,
    pub active_nodes: usize,
}

/// Computes volume-weighted 3D Kirchhoff stress `V_p0 * tau_p` in Voigt order
/// `[txx, tyy, tzz, txy, tyz, txz]` for particle `p`.
#[inline]
fn particle_volume_kirchhoff_3d(
    input: &ParticleCloud3D,
    p: usize,
    material: &MpmMaterial3D,
) -> KernelResult<[f64; 6]> {
    let v0 = input.v0[p];
    let f = input.f[p];
    match material {
        MpmMaterial3D::NeoHookean(nh) => {
            let (tau, _, _, _) = neo_hookean_3d_evaluate_point(nh, f)?;
            Ok([
                v0 * tau[0],
                v0 * tau[1],
                v0 * tau[2],
                v0 * tau[3],
                v0 * tau[4],
                v0 * tau[5],
            ])
        }
        MpmMaterial3D::DruckerPrager(_) | MpmMaterial3D::J2Plastic(_) => {
            // V_p0 * tau(F^e) = V_p0 * det(F^e) * sigma_cauchy
            let je = det_3x3(f);
            let scale = v0 * je;
            let s = input.stress[p].0;
            Ok([
                scale * s[0],
                scale * s[1],
                scale * s[2],
                scale * s[3],
                scale * s[4],
                scale * s[5],
            ])
        }
    }
}

/// Executes one complete explicit 3D Hu et al. (2018) MLS-MPM step in-place.
pub fn mls_mpm_step_3d(
    grid: &mut BackgroundGrid3D,
    particles: &mut ParticleCloud3D,
    material: &MpmMaterial3D,
    dt: f64,
) -> KernelResult<MpmStepStats3D> {
    mls_mpm_step_3d_into(grid, particles, None, material, dt)
}

/// Internal transactional 3D Hu-2018 MLS-MPM step writing into `grid` and `particles`
/// while reading committed state from `committed` (or `particles` when in-place).
pub(crate) fn mls_mpm_step_3d_into(
    grid: &mut BackgroundGrid3D,
    particles: &mut ParticleCloud3D,
    committed: Option<&ParticleCloud3D>,
    material: &MpmMaterial3D,
    dt: f64,
) -> KernelResult<MpmStepStats3D> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("3D MPM step dt must be finite and > 0, got {dt}"),
        ));
    }

    if let Some(old) = committed {
        let n = old.len();
        particles.m.clone_from(&old.m);
        particles.v0.clone_from(&old.v0);
        particles.body_id.clone_from(&old.body_id);
        particles.x.resize(n, 0.0);
        particles.y.resize(n, 0.0);
        particles.z.resize(n, 0.0);
        particles.vx.resize(n, 0.0);
        particles.vy.resize(n, 0.0);
        particles.vz.resize(n, 0.0);
        particles.f.resize(n, MAT3_IDENTITY);
        particles.c.resize(n, [0.0; 9]);
        particles.kappa.resize(n, 0.0);
        particles.plastic_dissipation.resize(n, 0.0);
        particles.ln_jp.resize(n, 0.0);
        particles.stress.resize(n, Stress::ZERO);
    }

    grid.clear();
    let n = particles.len();
    if n == 0 {
        return Ok(MpmStepStats3D {
            max_grid_speed: 0.0,
            max_particle_speed: 0.0,
            active_nodes: 0,
        });
    }

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let nxy = nx * ny;
    let dx = grid.dx;
    let inv_dx = 1.0 / dx;
    let inv_dp = 4.0 * inv_dx * inv_dx;
    let stress_factor = -dt * inv_dp;
    let ox = grid.origin[0];
    let oy = grid.origin[1];
    let oz = grid.origin[2];

    // =========================================================================
    // 1. 3D Fused P2G (Hu et al. 2018): 27-node (3×3×3) quadratic B-spline scatter
    //    Q_p = m_p * C_p - dt * (4 / dx^2) * V_p0 * tau_p
    // =========================================================================
    {
        let input = committed.unwrap_or(particles);
        for p in 0..n {
            let px = input.x[p];
            let py = input.y[p];
            let pz = input.z[p];
            let (bx_i, wx) = bspline_quadratic_weights_1d(px, ox, inv_dx);
            let (by_i, wy) = bspline_quadratic_weights_1d(py, oy, inv_dx);
            let (bz_i, wz) = bspline_quadratic_weights_1d(pz, oz, inv_dx);

            if bx_i < 0
                || by_i < 0
                || bz_i < 0
                || (bx_i as usize) + 2 >= nx
                || (by_i as usize) + 2 >= ny
                || (bz_i as usize) + 2 >= nz
            {
                return Err(mpm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!(
                        "3D particle {p} at ({px:.6e}, {py:.6e}, {pz:.6e}) exited grid bounds (base=({bx_i},{by_i},{bz_i}), grid={nx}x{ny}x{nz})"
                    ),
                ));
            }

            let bx = bx_i as usize;
            let by = by_i as usize;
            let bz = bz_i as usize;

            let mp = input.m[p];
            let mvx = mp * input.vx[p];
            let mvy = mp * input.vy[p];
            let mvz = mp * input.vz[p];
            let cp = input.c[p];

            let [txx, tyy, tzz, txy, tyz, txz] = particle_volume_kirchhoff_3d(input, p, material)?;

            let q00 = mp * cp[0] + stress_factor * txx;
            let q01 = mp * cp[1] + stress_factor * txy;
            let q02 = mp * cp[2] + stress_factor * txz;
            let q10 = mp * cp[3] + stress_factor * txy;
            let q11 = mp * cp[4] + stress_factor * tyy;
            let q12 = mp * cp[5] + stress_factor * tyz;
            let q20 = mp * cp[6] + stress_factor * txz;
            let q21 = mp * cp[7] + stress_factor * tyz;
            let q22 = mp * cp[8] + stress_factor * tzz;

            let dpx0 = (ox + (bx as f64) * dx) - px;
            let dpx = [dpx0, dpx0 + dx, dpx0 + 2.0 * dx];
            let dpy0 = (oy + (by as f64) * dx) - py;
            let dpy = [dpy0, dpy0 + dx, dpy0 + 2.0 * dx];
            let dpz0 = (oz + (bz as f64) * dx) - pz;
            let dpz = [dpz0, dpz0 + dx, dpz0 + 2.0 * dx];

            for k in 0..3 {
                let iz = bz + k;
                let wzk = wz[k];
                let dpzk = dpz[k];
                let z_off = iz * nxy;
                let zx = mvx + q02 * dpzk;
                let zy = mvy + q12 * dpzk;
                let zz = mvz + q22 * dpzk;

                for j in 0..3 {
                    let iy = by + j;
                    let wyz = wy[j] * wzk;
                    let dpyj = dpy[j];
                    let row_off = z_off + iy * nx + bx;
                    let bx_base = zx + q01 * dpyj;
                    let by_base = zy + q11 * dpyj;
                    let bz_base = zz + q21 * dpyj;

                    for i in 0..3 {
                        let w = wx[i] * wyz;
                        let dpxi = dpx[i];
                        let idx = row_off + i;

                        grid.mass[idx] += w * mp;
                        grid.momentum_x[idx] += w * (bx_base + q00 * dpxi);
                        grid.momentum_y[idx] += w * (by_base + q10 * dpxi);
                        grid.momentum_z[idx] += w * (bz_base + q20 * dpxi);
                    }
                }
            }
        }
    }

    // =========================================================================
    // 2. Grid velocity update + gravity + 6-face walls & 3D rigid obstacles
    // =========================================================================
    grid.update_velocities(dt);

    let mut active_nodes = 0usize;
    let mut max_grid_speed2 = 0.0_f64;
    let m_tol = grid.mass_tol;
    for idx in 0..grid.num_nodes() {
        if grid.mass[idx] > m_tol {
            active_nodes += 1;
            let s2 = grid.vx[idx] * grid.vx[idx]
                + grid.vy[idx] * grid.vy[idx]
                + grid.vz[idx] * grid.vz[idx];
            if s2 > max_grid_speed2 {
                max_grid_speed2 = s2;
            }
        }
    }
    let max_grid_speed = max_grid_speed2.sqrt();

    // =========================================================================
    // 3. 3D G2P: interpolate v_p and C_p via separable 27-node stencil,
    //    advect x_p, and update F_{n+1} = (I + dt * C_p) * F_n
    // =========================================================================
    let max_particle_speed = g2p_update_3d(grid, particles, committed, dt, inv_dx, inv_dp)?;

    // =========================================================================
    // 4. 3D Finite-Strain Constitutive Update
    // =========================================================================
    match material {
        MpmMaterial3D::NeoHookean(nh) => {
            evaluate_neo_hookean_3d_batch(nh, &particles.f, &mut particles.stress)?;
            if committed.is_some() {
                particles.kappa.fill(0.0);
                particles.plastic_dissipation.fill(0.0);
                particles.ln_jp.fill(0.0);
            }
        }
        MpmMaterial3D::DruckerPrager(dp_params) => {
            if let Some(old) = committed {
                evaluate_finite_drucker_prager_3d_batch(
                    dp_params,
                    &mut particles.f,
                    &mut particles.stress,
                    &old.kappa,
                    &old.plastic_dissipation,
                    &old.ln_jp,
                    &mut particles.kappa,
                    &mut particles.plastic_dissipation,
                    &mut particles.ln_jp,
                )?;
            } else {
                let old_kappa = particles.kappa.clone();
                let old_diss = particles.plastic_dissipation.clone();
                let old_ln_jp = particles.ln_jp.clone();
                evaluate_finite_drucker_prager_3d_batch(
                    dp_params,
                    &mut particles.f,
                    &mut particles.stress,
                    &old_kappa,
                    &old_diss,
                    &old_ln_jp,
                    &mut particles.kappa,
                    &mut particles.plastic_dissipation,
                    &mut particles.ln_jp,
                )?;
            }
        }
        MpmMaterial3D::J2Plastic(j2) => {
            if let Some(old) = committed {
                evaluate_finite_j2_3d_batch(
                    j2,
                    &mut particles.f,
                    &mut particles.stress,
                    &old.kappa,
                    &old.plastic_dissipation,
                    &mut particles.kappa,
                    &mut particles.plastic_dissipation,
                    &mut particles.ln_jp,
                )?;
            } else {
                let old_kappa = particles.kappa.clone();
                let old_diss = particles.plastic_dissipation.clone();
                evaluate_finite_j2_3d_batch(
                    j2,
                    &mut particles.f,
                    &mut particles.stress,
                    &old_kappa,
                    &old_diss,
                    &mut particles.kappa,
                    &mut particles.plastic_dissipation,
                    &mut particles.ln_jp,
                )?;
            }
        }
    }

    Ok(MpmStepStats3D {
        max_grid_speed,
        max_particle_speed,
        active_nodes,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn g2p_particle_kernel_3d(
    p: usize,
    px: f64,
    py: f64,
    pz: f64,
    f: [f64; 9],
    grid: &BackgroundGrid3D,
    dt: f64,
    inv_dx: f64,
    inv_dp: f64,
) -> KernelResult<([f64; 3], [f64; 3], [f64; 9], [f64; 9], f64)> {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let nxy = nx * ny;
    let dx = grid.dx;
    let ox = grid.origin[0];
    let oy = grid.origin[1];
    let oz = grid.origin[2];

    let (bx_i, wx) = bspline_quadratic_weights_1d(px, ox, inv_dx);
    let (by_i, wy) = bspline_quadratic_weights_1d(py, oy, inv_dx);
    let (bz_i, wz) = bspline_quadratic_weights_1d(pz, oz, inv_dx);
    let bx = bx_i as usize;
    let by = by_i as usize;
    let bz = bz_i as usize;

    let dpx0 = (ox + (bx as f64) * dx) - px;
    let dpx = [dpx0, dpx0 + dx, dpx0 + 2.0 * dx];
    let dpy0 = (oy + (by as f64) * dx) - py;
    let dpy = [dpy0, dpy0 + dx, dpy0 + 2.0 * dx];
    let dpz0 = (oz + (bz as f64) * dx) - pz;
    let dpz = [dpz0, dpz0 + dx, dpz0 + 2.0 * dx];

    let mut nvx = 0.0;
    let mut nvy = 0.0;
    let mut nvz = 0.0;
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c02 = 0.0;
    let mut c10 = 0.0;
    let mut c11 = 0.0;
    let mut c12 = 0.0;
    let mut c20 = 0.0;
    let mut c21 = 0.0;
    let mut c22 = 0.0;

    // Separable tensor-product G2P accumulation: mathematically identical to 27-node
    // direct sum while cutting inner-loop multiply-adds in half.
    for k in 0..3 {
        let z_off = (bz + k) * nxy;
        let wzk = wz[k];
        let dpzk = dpz[k];

        for j in 0..3 {
            let row_off = z_off + (by + j) * nx + bx;
            let wyz = wy[j] * wzk;
            let dpyj = dpy[j];

            let mut rvx = 0.0;
            let mut rvy = 0.0;
            let mut rvz = 0.0;
            let mut rvx_dx = 0.0;
            let mut rvy_dx = 0.0;
            let mut rvz_dx = 0.0;

            for i in 0..3 {
                let idx = row_off + i;
                let wxi = wx[i];
                let wxi_dx = wxi * dpx[i];
                let gvx = grid.vx[idx];
                let gvy = grid.vy[idx];
                let gvz = grid.vz[idx];

                rvx += wxi * gvx;
                rvy += wxi * gvy;
                rvz += wxi * gvz;
                rvx_dx += wxi_dx * gvx;
                rvy_dx += wxi_dx * gvy;
                rvz_dx += wxi_dx * gvz;
            }

            let svx = wyz * rvx;
            let svy = wyz * rvy;
            let svz = wyz * rvz;

            nvx += svx;
            nvy += svy;
            nvz += svz;

            c00 += wyz * rvx_dx;
            c10 += wyz * rvy_dx;
            c20 += wyz * rvz_dx;

            c01 += svx * dpyj;
            c11 += svy * dpyj;
            c21 += svz * dpyj;

            c02 += svx * dpzk;
            c12 += svy * dpzk;
            c22 += svz * dpzk;
        }
    }

    let new_c = [
        c00 * inv_dp,
        c01 * inv_dp,
        c02 * inv_dp,
        c10 * inv_dp,
        c11 * inv_dp,
        c12 * inv_dp,
        c20 * inv_dp,
        c21 * inv_dp,
        c22 * inv_dp,
    ];

    let new_pos = [px + dt * nvx, py + dt * nvy, pz + dt * nvz];

    // F_{n+1} = (I + dt * C_p) * F_n
    let a00 = 1.0 + dt * new_c[0];
    let a01 = dt * new_c[1];
    let a02 = dt * new_c[2];
    let a10 = dt * new_c[3];
    let a11 = 1.0 + dt * new_c[4];
    let a12 = dt * new_c[5];
    let a20 = dt * new_c[6];
    let a21 = dt * new_c[7];
    let a22 = 1.0 + dt * new_c[8];

    let new_f = [
        a00 * f[0] + a01 * f[3] + a02 * f[6],
        a00 * f[1] + a01 * f[4] + a02 * f[7],
        a00 * f[2] + a01 * f[5] + a02 * f[8],
        a10 * f[0] + a11 * f[3] + a12 * f[6],
        a10 * f[1] + a11 * f[4] + a12 * f[7],
        a10 * f[2] + a11 * f[5] + a12 * f[8],
        a20 * f[0] + a21 * f[3] + a22 * f[6],
        a20 * f[1] + a21 * f[4] + a22 * f[7],
        a20 * f[2] + a21 * f[5] + a22 * f[8],
    ];

    let cx = ((new_pos[0] - ox) * inv_dx).round();
    let cy = ((new_pos[1] - oy) * inv_dx).round();
    let cz = ((new_pos[2] - oz) * inv_dx).round();
    if !(cx >= 1.0
        && cy >= 1.0
        && cz >= 1.0
        && cx < (nx - 1) as f64
        && cy < (ny - 1) as f64
        && cz < (nz - 1) as f64)
    {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("3D particle {p} left the background grid during MLS-MPM advection"),
        ));
    }
    if !new_f.iter().chain(&new_c).all(|v| v.is_finite()) {
        return Err(mpm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("Non-finite 3D deformation gradient or affine matrix at particle {p}"),
        ));
    }

    let speed = (nvx * nvx + nvy * nvy + nvz * nvz).sqrt();
    Ok((new_pos, [nvx, nvy, nvz], new_c, new_f, speed))
}

fn g2p_update_3d(
    grid: &BackgroundGrid3D,
    particles: &mut ParticleCloud3D,
    committed: Option<&ParticleCloud3D>,
    dt: f64,
    inv_dx: f64,
    inv_dp: f64,
) -> KernelResult<f64> {
    let n = particles.len();
    if n < PARALLEL_PARTICLE_THRESHOLD {
        let mut max_speed = 0.0_f64;
        for p in 0..n {
            let input = committed.unwrap_or(particles);
            let (pos, vel, nc, nf, sp) = g2p_particle_kernel_3d(
                p,
                input.x[p],
                input.y[p],
                input.z[p],
                input.f[p],
                grid,
                dt,
                inv_dx,
                inv_dp,
            )?;
            particles.x[p] = pos[0];
            particles.y[p] = pos[1];
            particles.z[p] = pos[2];
            particles.vx[p] = vel[0];
            particles.vy[p] = vel[1];
            particles.vz[p] = vel[2];
            particles.c[p] = nc;
            particles.f[p] = nf;
            if sp > max_speed {
                max_speed = sp;
            }
        }
        return Ok(max_speed);
    }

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
            let mut oz_it = old.z.chunks(chunk);
            let mut of_it = old.f.chunks(chunk);
            let mut px_it = particles.x.chunks_mut(chunk);
            let mut py_it = particles.y.chunks_mut(chunk);
            let mut pz_it = particles.z.chunks_mut(chunk);
            let mut pvx_it = particles.vx.chunks_mut(chunk);
            let mut pvy_it = particles.vy.chunks_mut(chunk);
            let mut pvz_it = particles.vz.chunks_mut(chunk);
            let mut pc_it = particles.c.chunks_mut(chunk);
            let mut pf_it = particles.f.chunks_mut(chunk);

            let mut base = 0usize;
            while let (
                Some(oxc),
                Some(oyc),
                Some(ozc),
                Some(ofc),
                Some(pxc),
                Some(pyc),
                Some(pzc),
                Some(pvxc),
                Some(pvyc),
                Some(pvzc),
                Some(pcc),
                Some(pfc),
            ) = (
                ox_it.next(),
                oy_it.next(),
                oz_it.next(),
                of_it.next(),
                px_it.next(),
                py_it.next(),
                pz_it.next(),
                pvx_it.next(),
                pvy_it.next(),
                pvz_it.next(),
                pc_it.next(),
                pf_it.next(),
            ) {
                let start = base;
                base += oxc.len();
                handles.push(s.spawn(move || {
                    let mut local_max = 0.0_f64;
                    for k in 0..oxc.len() {
                        let (pos, vel, nc, nf, sp) = g2p_particle_kernel_3d(
                            start + k,
                            oxc[k],
                            oyc[k],
                            ozc[k],
                            ofc[k],
                            grid,
                            dt,
                            inv_dx,
                            inv_dp,
                        )?;
                        pxc[k] = pos[0];
                        pyc[k] = pos[1];
                        pzc[k] = pos[2];
                        pvxc[k] = vel[0];
                        pvyc[k] = vel[1];
                        pvzc[k] = vel[2];
                        pcc[k] = nc;
                        pfc[k] = nf;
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
            let mut pz_it = particles.z.chunks_mut(chunk);
            let mut pvx_it = particles.vx.chunks_mut(chunk);
            let mut pvy_it = particles.vy.chunks_mut(chunk);
            let mut pvz_it = particles.vz.chunks_mut(chunk);
            let mut pc_it = particles.c.chunks_mut(chunk);
            let mut pf_it = particles.f.chunks_mut(chunk);

            let mut base = 0usize;
            while let (
                Some(pxc),
                Some(pyc),
                Some(pzc),
                Some(pvxc),
                Some(pvyc),
                Some(pvzc),
                Some(pcc),
                Some(pfc),
            ) = (
                px_it.next(),
                py_it.next(),
                pz_it.next(),
                pvx_it.next(),
                pvy_it.next(),
                pvz_it.next(),
                pc_it.next(),
                pf_it.next(),
            ) {
                let start = base;
                base += pxc.len();
                handles.push(s.spawn(move || {
                    let mut local_max = 0.0_f64;
                    for k in 0..pxc.len() {
                        let (pos, vel, nc, nf, sp) = g2p_particle_kernel_3d(
                            start + k,
                            pxc[k],
                            pyc[k],
                            pzc[k],
                            pfc[k],
                            grid,
                            dt,
                            inv_dx,
                            inv_dp,
                        )?;
                        pxc[k] = pos[0];
                        pyc[k] = pos[1];
                        pzc[k] = pos[2];
                        pvxc[k] = vel[0];
                        pvyc[k] = vel[1];
                        pvzc[k] = vel[2];
                        pcc[k] = nc;
                        pfc[k] = nf;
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

/// Explicit 3D Hu et al. (2018) MLS-MPM time stepper implementing `kits::time::TimeStepper`
/// with transactional double-buffering, CFL guards, `step_n`, and `advance_to`.
#[derive(Debug, Clone)]
pub struct MpmStepper3D {
    pub grid: BackgroundGrid3D,
    pub particles: ParticleCloud3D,
    pub material: MpmMaterial3D,
    pub rho: f64,
    pub cfl_limit: f64,
    pub enforce_cfl: bool,
    time: f64,
    step: usize,
    initial_energy: f64,
    last_max_speed: f64,
    trial_grid: Option<BackgroundGrid3D>,
    trial_particles: ParticleCloud3D,
}

impl MpmStepper3D {
    pub fn try_new(
        grid: BackgroundGrid3D,
        mut particles: ParticleCloud3D,
        material: MpmMaterial3D,
        rho: f64,
    ) -> KernelResult<Self> {
        if !rho.is_finite() || rho <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("3D MPM material density rho must be finite and > 0, got {rho}"),
            ));
        }
        particles.validate()?;

        if let MpmMaterial3D::NeoHookean(nh) = &material {
            evaluate_neo_hookean_3d_batch(nh, &particles.f, &mut particles.stress)?;
        }

        let initial_energy = particles.kinetic_energy()
            + particles.elastic_strain_energy_for(&material)
            + particles.gravitational_potential_energy(grid.gravity);
        let last_max_speed = particles.max_speed();

        Ok(Self {
            grid,
            particles,
            material,
            rho,
            cfl_limit: 0.9,
            enforce_cfl: true,
            time: 0.0,
            step: 0,
            initial_energy,
            last_max_speed,
            trial_grid: None,
            trial_particles: ParticleCloud3D::new(),
        })
    }

    pub fn with_cfl_limit(mut self, cfl_limit: f64) -> Self {
        self.cfl_limit = cfl_limit;
        self
    }

    pub fn with_cfl_check(mut self, enforce: bool) -> Self {
        self.enforce_cfl = enforce;
        self
    }

    /// Critical acoustic + advective CFL timestep `dx / (c_p + v_max)`.
    pub fn critical_dt(&self) -> f64 {
        let c_p = self.material.p_wave_speed(self.rho);
        let v_max = self.particles.max_speed();
        self.grid.dx / (c_p + v_max).max(1e-30)
    }

    /// Automatic CFL-stable timestep suggestion `cfl_factor * dx / (sqrt((lambda + 2*mu)/rho) + v_max)`.
    pub fn suggest_dt(&self, cfl_factor: f64) -> KernelResult<f64> {
        let v_max = self.particles.max_speed();
        suggest_dt_3d(
            self.grid.dx,
            self.material.lame_lambda(),
            self.material.shear_modulus(),
            self.rho,
            v_max,
            cfl_factor,
        )
    }

    /// Executes `n` consecutive explicit 3D MLS-MPM steps of size `dt`, returning the final `StepMetrics`.
    pub fn step_n(&mut self, n: usize, dt: f64) -> KernelResult<StepMetrics> {
        if n == 0 {
            let ke = self.kinetic_energy();
            let pe = self.potential_energy();
            return Ok(StepMetrics {
                step: self.step,
                time: self.time,
                dt: 0.0,
                kinetic_energy: Some(ke),
                potential_energy: Some(pe),
                total_energy: Some(ke + pe),
                max_value: Some(self.last_max_speed),
                residual_norm: Some(0.0),
            });
        }
        let mut last = None;
        for _ in 0..n {
            last = Some(self.advance_one(dt)?);
        }
        Ok(last.expect("n >= 1"))
    }

    /// Advances the 3D simulation to `target_time` using CFL-safe timesteps with `cfl_factor`,
    /// returning the number of steps executed.
    pub fn advance_to(&mut self, target_time: f64, cfl_factor: f64) -> KernelResult<usize> {
        if !target_time.is_finite() || target_time < self.time {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "advance_to target_time ({target_time}) must be finite and >= current time ({})",
                    self.time
                ),
            ));
        }
        let mut steps = 0usize;
        while self.time < target_time - 1e-15 * target_time.abs().max(1.0) {
            let dt_cfl = self.suggest_dt(cfl_factor)?;
            let rem = target_time - self.time;
            let dt = dt_cfl.min(rem);
            if dt <= 0.0 {
                break;
            }
            self.advance_one(dt)?;
            steps += 1;
        }
        Ok(steps)
    }

    pub fn kinetic_energy(&self) -> f64 {
        self.particles.kinetic_energy()
    }

    pub fn elastic_strain_energy(&self) -> f64 {
        self.particles.elastic_strain_energy_for(&self.material)
    }

    pub fn potential_energy(&self) -> f64 {
        self.elastic_strain_energy()
            + self.particles.gravitational_potential_energy(self.grid.gravity)
    }

    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy()
    }

    pub fn plastic_dissipation(&self) -> f64 {
        self.particles.total_plastic_dissipation()
    }

    pub fn initial_energy(&self) -> f64 {
        self.initial_energy
    }
}

impl TimeStepper for MpmStepper3D {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("3D MPM dt must be finite and > 0, got {dt}"),
            ));
        }
        self.particles.validate()?;
        if !self.rho.is_finite()
            || self.rho <= 0.0
            || (self.enforce_cfl && (!self.cfl_limit.is_finite() || self.cfl_limit <= 0.0))
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid 3D MPM density or CFL limit",
            ));
        }

        let time = self.time + dt;
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| mpm_error(ErrorCode::NUMERICAL_FAILURE, "3D MPM step count overflow"))?;
        if !time.is_finite() || time <= self.time {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                "3D MPM time no longer advances",
            ));
        }

        let dt_crit = self.critical_dt();
        let dt_max = self.cfl_limit * dt_crit;
        if self.enforce_cfl && dt > dt_max {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "Explicit 3D MLS-MPM CFL stability violated: dt={dt:.6e} > cfl_limit*dt_crit={dt_max:.6e} (dt_crit={dt_crit:.6e})"
                ),
            )
            .with_context_f64("dt", dt)
            .with_context_f64("dt_crit", dt_crit)
            .with_context_f64("cfl_limit", self.cfl_limit));
        }

        self.grid.prepare_trial(&mut self.trial_grid)?;
        let grid = self.trial_grid.as_mut().expect("prepared trial 3D grid");
        let particles = &mut self.trial_particles;
        let stats = mls_mpm_step_3d_into(
            grid,
            particles,
            Some(&self.particles),
            &self.material,
            dt,
        )?;

        let ke = particles.kinetic_energy();
        let pe = particles.elastic_strain_energy_for(&self.material)
            + particles.gravitational_potential_energy(grid.gravity);
        let te = ke + pe;
        if ![ke, pe, te, time, stats.max_particle_speed, stats.max_grid_speed]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Non-finite 3D MPM state encountered at step {step}"),
            )
            .with_context_usize("step", step));
        }

        std::mem::swap(&mut self.grid, grid);
        std::mem::swap(&mut self.particles, particles);
        self.time = time;
        self.step = step;
        self.last_max_speed = stats.max_particle_speed;

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(te),
            max_value: Some(stats.max_particle_speed),
            residual_norm: Some(stats.max_grid_speed),
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { field, threshold } => {
                let val = match field.as_str() {
                    "velocity" | "speed" | "v" => self.last_max_speed,
                    "stress" | "von_mises" => self.particles.max_von_mises_stress(),
                    "kappa" | "plastic_strain" => self.particles.max_kappa(),
                    "plastic_dissipation" => self.plastic_dissipation(),
                    "x" => self.particles.x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "y" => self.particles.y.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "z" => self.particles.z.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    _ => self.last_max_speed,
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
            StopCondition::ResidualBelow { threshold } => {
                if self.last_max_speed < *threshold {
                    Some(self.last_max_speed)
                } else {
                    None
                }
            }
            StopCondition::EnergyBlowup { ratio_limit } => {
                let te = self.total_energy().abs();
                let denom = self.initial_energy.abs().max(1e-30);
                let ratio = te / denom;
                if ratio > *ratio_limit {
                    Some(ratio)
                } else {
                    None
                }
            }
            StopCondition::Custom { name, threshold } => {
                let val = match name.as_str() {
                    "time_exceeds" => self.time,
                    "kinetic_energy_exceeds" => self.kinetic_energy(),
                    _ => self.last_max_speed,
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpm3d::grid::WallConditions3D;
    use plugin_materials::NeoHookean;

    #[test]
    fn stepper_3d_rigid_translation_conserves_momentum_energy_and_rolls_back_on_cfl_error() {
        let dx = 0.05;
        let grid = BackgroundGrid3D::for_physical_domain(
            0.5,
            0.5,
            0.5,
            dx,
            WallConditions3D::all_free(),
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        let mut particles = ParticleCloud3D::new();
        let n = particles
            .add_box(
                [0.15, 0.15, 0.15],
                [0.25, 0.25, 0.25],
                dx,
                2,
                1000.0,
                [0.4, -0.2, 0.3],
                1,
            )
            .unwrap();
        assert_eq!(n, 64);

        let nh = NeoHookean::from_young_poisson(5.0e4, 0.3).unwrap();
        let mut stepper =
            MpmStepper3D::try_new(grid, particles, MpmMaterial3D::NeoHookean(nh), 1000.0).unwrap();

        let p0 = stepper.particles.linear_momentum();
        let e0 = stepper.total_energy();
        let dt = stepper.suggest_dt(0.25).unwrap();

        // Advance via step_n and advance_to
        stepper.step_n(10, dt).unwrap();
        let steps_extra = stepper.advance_to(20.0 * dt, 0.25).unwrap();
        assert!(steps_extra >= 10);
        assert!((stepper.current_time() - 20.0 * dt).abs() < 1e-14);

        let p1 = stepper.particles.linear_momentum();
        let e1 = stepper.total_energy();
        for k in 0..3 {
            assert!((p1[k] - p0[k]).abs() < 1e-13);
        }
        assert!((e1 - e0).abs() < 1e-12 * e0);

        // CFL violation leaves committed state untouched
        let step_before = stepper.step_count();
        let t_before = stepper.current_time();
        let bad_dt = 5.0 * stepper.critical_dt();
        assert!(stepper.advance_one(bad_dt).is_err());
        assert_eq!(stepper.step_count(), step_before);
        assert_eq!(stepper.current_time(), t_before);

        // FieldBuffer export sanity
        let buffers = stepper.particles.to_field_buffers().unwrap();
        assert!(buffers.contains_key("position"));
        assert!(buffers.contains_key("velocity"));
        assert!(buffers.contains_key("stress"));
        assert!(buffers.contains_key("kappa"));
        assert!(buffers.contains_key("body_id"));
    }
}
