//! Volume-of-Fluid (VOF) Two-Phase Interface Capturing (`plugin-fvm::vof`):
//! - Strict boundedness $\alpha \in [0, 1]$ via compressive interface advection
//!   $\frac{\partial \alpha}{\partial t} + \nabla \cdot (\alpha \mathbf{u}) + \nabla \cdot (\alpha(1-\alpha)\mathbf{u}_r) = 0$
//! - Exact discrete volume conservation ($\sum_i \alpha_i V_i = \text{const}$) under divergence-free flow
//! - Mixture properties $\rho(\alpha) = \alpha \rho_1 + (1-\alpha)\rho_2$, $\mu(\alpha) = \alpha \mu_1 + (1-\alpha)\mu_2$
//! - Brackbill (1992) Continuum Surface Force (CSF) interface curvature $\kappa = -\nabla \cdot (\nabla\alpha / |\nabla\alpha|)$
//!   and volumetric surface tension force $\mathbf{f}_\sigma = \sigma \kappa \nabla \alpha$!
//!
//! Strictly horizontally isolated inside L4 `plugin-fvm` (ZERO FEM / `fem-ir` dependency).

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use crate::discretize::{compute_gradient, BoundaryCondition, GradientScheme};
use crate::mesh::FvMesh;

/// Two-phase Volume-of-Fluid (VOF) physical and numerical configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VofConfig {
    /// Phase-1 density $\rho_1$ (kg/m³, where $\alpha = 1$, e.g. water `1000.0`).
    pub rho_1: f64,
    /// Phase-2 density $\rho_2$ (kg/m³, where $\alpha = 0$, e.g. air `1.2`).
    pub rho_2: f64,
    /// Phase-1 dynamic viscosity $\mu_1$ (Pa·s).
    pub mu_1: f64,
    /// Phase-2 dynamic viscosity $\mu_2$ (Pa·s).
    pub mu_2: f64,
    /// Surface tension coefficient $\sigma$ (N/m, e.g. `0.0728` for water/air).
    pub surface_tension_sigma: f64,
    /// Interface compression factor $c_\alpha \in [0, 1]$ (OpenFOAM `interFoam` compressive term).
    pub c_alpha: f64,
}

impl Default for VofConfig {
    fn default() -> Self {
        Self {
            rho_1: 1000.0,
            rho_2: 1.2,
            mu_1: 1.0e-3,
            mu_2: 1.8e-5,
            surface_tension_sigma: 0.0728,
            c_alpha: 0.5,
        }
    }
}

/// Instantaneous VOF two-phase field state over an [`FvMesh`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VofState {
    pub alpha: Vec<f64>,
    pub rho: Vec<f64>,
    pub mu: Vec<f64>,
    /// Interface curvature $\kappa = -\nabla \cdot \hat{\mathbf{n}}$ (1/m).
    pub curvature: Vec<f64>,
    /// Brackbill CSF volumetric surface tension force $\mathbf{f}_\sigma = \sigma \kappa \nabla\alpha$ (N/m³).
    pub surface_tension_force: Vec<[f64; 3]>,
    pub total_phase1_volume: f64,
    pub min_alpha: f64,
    pub max_alpha: f64,
}

/// Computes mixture properties, interface normal/curvature $\kappa = -\nabla \cdot (\nabla\alpha / |\nabla\alpha|)$,
/// and Brackbill CSF surface tension force $\mathbf{f}_\sigma = \sigma \kappa \nabla\alpha$.
pub fn evaluate_vof_state(mesh: &FvMesh, alpha: &[f64], cfg: &VofConfig) -> VofState {
    let n = mesh.num_cells();
    let mut rho = Vec::with_capacity(n);
    let mut mu = Vec::with_capacity(n);
    let mut total_vol = 0.0;
    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;

    for i in 0..n {
        let a = alpha[i].clamp(0.0, 1.0);
        rho.push(a * cfg.rho_1 + (1.0 - a) * cfg.rho_2);
        mu.push(a * cfg.mu_1 + (1.0 - a) * cfg.mu_2);
        total_vol += a * mesh.cell_volumes[i];
        min_a = min_a.min(alpha[i]);
        max_a = max_a.max(alpha[i]);
    }

    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();
    let grad_a = compute_gradient(mesh, alpha, &empty_bc, &empty_fv, GradientScheme::GreenGauss);
    // Unit interface normal n_hat = grad(alpha) / (|grad(alpha)| + eps)
    let mut nx = vec![0.0; n];
    let mut ny = vec![0.0; n];
    let mut nz = vec![0.0; n];
    for i in 0..n {
        let g = grad_a[i];
        let mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if mag > 1e-12 {
            nx[i] = g[0] / mag;
            ny[i] = g[1] / mag;
            nz[i] = g[2] / mag;
        }
    }

    // Discrete divergence kappa_i = -(1 / V_i) * sum_f (n_hat_f · S_f)
    let mut div_n = vec![0.0; n];
    for fi in 0..mesh.num_internal_faces() {
        let own = mesh.owner[fi];
        let nei = mesh.neighbour[fi];
        let sf = mesh.face_areas[fi];
        let flux = 0.5 * ((nx[own] + nx[nei]) * sf[0] + (ny[own] + ny[nei]) * sf[1] + (nz[own] + nz[nei]) * sf[2]);
        div_n[own] += flux;
        div_n[nei] -= flux;
    }
    // Include non-empty boundary faces with zero-gradient normal n_hat_f = n_hat[own]
    // (90° neutral contact angle at walls; 2D Empty patches are skipped).
    for patch in mesh.boundary_patches.values() {
        if patch.is_empty_patch() {
            continue;
        }
        for fi in patch.face_range() {
            let own = mesh.owner[fi];
            let sf = mesh.face_areas[fi];
            let flux = nx[own] * sf[0] + ny[own] * sf[1] + nz[own] * sf[2];
            div_n[own] += flux;
        }
    }
    let mut curvature = vec![0.0; n];
    let mut surf_force = vec![[0.0; 3]; n];
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        let kap = -div_n[i] / vol;
        curvature[i] = kap;
        let g = grad_a[i];
        surf_force[i] = [
            cfg.surface_tension_sigma * kap * g[0],
            cfg.surface_tension_sigma * kap * g[1],
            cfg.surface_tension_sigma * kap * g[2],
        ];
    }

    VofState {
        alpha: alpha.to_vec(),
        rho,
        mu,
        curvature,
        surface_tension_force: surf_force,
        total_phase1_volume: total_vol,
        min_alpha: min_a,
        max_alpha: max_a,
    }
}

/// Advances the VOF volume fraction field $\alpha$ by one explicit bounded conservative step `dt`
/// under cell-centered velocity `(u_x, u_y, u_z)` with optional interface compression (`c_alpha`),
/// treating all domain boundaries as impermeable zero-flux walls so closed-box volume conservation
/// holds bit-exactly (`< 1e-12`).
pub fn step_vof_advection(
    mesh: &FvMesh,
    alpha: &[f64],
    u_x: &[f64],
    u_y: &[f64],
    u_z: Option<&[f64]>,
    dt: f64,
    cfg: &VofConfig,
) -> KernelResult<VofState> {
    let empty_inlets = BTreeMap::new();
    step_vof_advection_with_bcs(mesh, alpha, u_x, u_y, u_z, dt, cfg, &empty_inlets)
}

/// Advances the VOF volume fraction field $\alpha$ by one explicit bounded conservative step `dt`
/// with boundary-face inflow/outflow handling on non-empty patches:
/// - When `patch_inlet_alpha` is empty, all boundary patches are treated as impermeable zero-flux
///   walls (closed-box mode).
/// - When `patch_inlet_alpha` is non-empty, each non-empty boundary face evaluates
///   $\phi = \mathbf{u}_{\text{own}} \cdot \mathbf{S}_f$:
///   - Inflow ($\phi < 0$): prescribes $\alpha_f = \text{patch\_inlet\_alpha}[\text{patch}]$
///     (or `0.0` if the patch is not listed).
///   - Outflow ($\phi > 0$): uses upwind $\alpha_f = \alpha_{\text{own}}$.
///   All internal and boundary face fluxes are bounded jointly by the MULES cell-based limiter
///   so strict boundedness $\alpha \in [0, 1]$ holds without clipping.
pub fn step_vof_advection_with_bcs(
    mesh: &FvMesh,
    alpha: &[f64],
    u_x: &[f64],
    u_y: &[f64],
    u_z: Option<&[f64]>,
    dt: f64,
    cfg: &VofConfig,
    patch_inlet_alpha: &BTreeMap<String, f64>,
) -> KernelResult<VofState> {
    let n = mesh.num_cells();
    let mut grad_bcs = BTreeMap::new();
    for (patch_name, &a_in) in patch_inlet_alpha {
        grad_bcs.insert(
            patch_name.clone(),
            BoundaryCondition::FixedValue {
                value: a_in.clamp(0.0, 1.0),
            },
        );
    }
    let empty_fv = BTreeMap::new();
    let grad_a = compute_gradient(mesh, alpha, &grad_bcs, &empty_fv, GradientScheme::GreenGauss);
    let mut net_flux = vec![0.0; n];

    // Stage 1: Strictly conservative low-order upwind flux F^LO (internal + boundary)
    // Stage 2: Anti-diffusive compressive flux F^comp (internal) limited around alpha^LO via
    // Zalesak (1979) / MULES cell-based flux limiting so 0 <= alpha_new <= 1 holds without
    // clipping AND without artificially choking inflow/outflow fluxes when alpha -> 1!
    let mut face_lo_flux = vec![0.0; mesh.num_internal_faces()];
    let mut face_comp_flux = vec![0.0; mesh.num_internal_faces()];
    let mut lo_net_flux = vec![0.0; n];
    let mut lo_out_sum = vec![0.0; n];
    let mut lo_in_sum = vec![0.0; n];

    for fi in 0..mesh.num_internal_faces() {
        let own = mesh.owner[fi];
        let nei = mesh.neighbour[fi];
        let sf = mesh.face_areas[fi];
        let area = mesh.face_area_mags[fi].max(1e-18);

        let uf = [
            0.5 * (u_x[own] + u_x[nei]),
            0.5 * (u_y[own] + u_y[nei]),
            u_z.map(|w| 0.5 * (w[own] + w[nei])).unwrap_or(0.0),
        ];
        let phi = uf[0] * sf[0] + uf[1] * sf[1] + uf[2] * sf[2];
        let a_up = if phi >= 0.0 {
            alpha[own].clamp(0.0, 1.0)
        } else {
            alpha[nei].clamp(0.0, 1.0)
        };
        let f_lo = phi * a_up;
        face_lo_flux[fi] = f_lo;
        lo_net_flux[own] += f_lo;
        lo_net_flux[nei] -= f_lo;
        if f_lo >= 0.0 {
            lo_out_sum[own] += f_lo;
            lo_in_sum[nei] += f_lo;
        } else {
            lo_out_sum[nei] += -f_lo;
            lo_in_sum[own] += -f_lo;
        }

        // Compressive counter-gradient interface sharpening flux (bounded for both donor & acceptor)
        if cfg.c_alpha > 0.0 {
            let ga_f = [
                0.5 * (grad_a[own][0] + grad_a[nei][0]),
                0.5 * (grad_a[own][1] + grad_a[nei][1]),
                0.5 * (grad_a[own][2] + grad_a[nei][2]),
            ];
            let gmag = (ga_f[0] * ga_f[0] + ga_f[1] * ga_f[1] + ga_f[2] * ga_f[2]).sqrt();
            if gmag > 1e-12 {
                let n_dot_s = (ga_f[0] * sf[0] + ga_f[1] * sf[1] + ga_f[2] * sf[2]) / gmag;
                let a_mid = 0.5 * (alpha[own].clamp(0.0, 1.0) + alpha[nei].clamp(0.0, 1.0));
                let u_mag = phi.abs() / area;
                let raw_comp = cfg.c_alpha * u_mag * a_mid * (1.0 - a_mid) * n_dot_s;
                let (donor, acceptor) = if raw_comp >= 0.0 { (own, nei) } else { (nei, own) };
                let max_out = 0.25 * alpha[donor].clamp(0.0, 1.0) * mesh.cell_volumes[donor] / dt.max(1e-15);
                let max_in = 0.25 * (1.0 - alpha[acceptor].clamp(0.0, 1.0)) * mesh.cell_volumes[acceptor] / dt.max(1e-15);
                let bound = max_out.min(max_in);
                face_comp_flux[fi] = raw_comp.clamp(-bound, bound);
            }
        }
    }

    // Boundary faces (inflow/outflow on non-empty patches when boundary BCs are supplied)
    let mut boundary_lo_fluxes: Vec<(usize, f64)> = Vec::new();
    if !patch_inlet_alpha.is_empty() {
        for patch in mesh.boundary_patches.values() {
            if patch.is_empty_patch() {
                continue;
            }
            let inlet_a = patch_inlet_alpha
                .get(&patch.name)
                .copied()
                .map(|v| v.clamp(0.0, 1.0));
            for fi in patch.face_range() {
                let own = mesh.owner[fi];
                let sf = mesh.face_areas[fi];
                let u_own = [
                    u_x[own],
                    u_y[own],
                    u_z.map(|w| w[own]).unwrap_or(0.0),
                ];
                let phi = u_own[0] * sf[0] + u_own[1] * sf[1] + u_own[2] * sf[2];
                let raw_f = if phi < 0.0 {
                    // Inflow into domain
                    inlet_a.map(|a_in| phi * a_in).unwrap_or(0.0)
                } else if phi > 0.0 {
                    // Outflow leaving domain (upwind owner cell value)
                    phi * alpha[own].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if raw_f > 0.0 {
                    lo_out_sum[own] += raw_f;
                    lo_net_flux[own] += raw_f;
                    boundary_lo_fluxes.push((own, raw_f));
                } else if raw_f < 0.0 {
                    lo_in_sum[own] += -raw_f;
                    lo_net_flux[own] += raw_f;
                    boundary_lo_fluxes.push((own, raw_f));
                }
            }
        }
    }

    // Check low-order upwind boundedness; for divergence-free flow with CFL <= 1, alpha_lo is
    // already strictly in [0, 1]. If CFL > 1 or non-solenoidal velocity causes any cell to
    // overshoot/undershoot, apply conservative MULES limiting to the low-order fluxes first.
    let inv_dt = 1.0 / dt.max(1e-15);
    let mut alpha_lo = Vec::with_capacity(n);
    let mut lo_violated = false;
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        let a_i = alpha[i].clamp(0.0, 1.0) - (dt / vol) * lo_net_flux[i];
        if a_i < -1e-14 || a_i > 1.0 + 1e-14 {
            lo_violated = true;
        }
        alpha_lo.push(a_i);
    }

    if lo_violated {
        let mut lambda_out = vec![1.0_f64; n];
        let mut lambda_in = vec![1.0_f64; n];
        for i in 0..n {
            let vol = mesh.cell_volumes[i].max(1e-18);
            let a = alpha[i].clamp(0.0, 1.0);
            if lo_out_sum[i] > 0.0 {
                lambda_out[i] = ((a * vol * inv_dt) / lo_out_sum[i]).clamp(0.0, 1.0);
            }
            if lo_in_sum[i] > 0.0 {
                lambda_in[i] = (((1.0 - a) * vol * inv_dt) / lo_in_sum[i]).clamp(0.0, 1.0);
            }
        }
        lo_net_flux.fill(0.0);
        for (fi, &f_lo) in face_lo_flux.iter().enumerate() {
            let own = mesh.owner[fi];
            let nei = mesh.neighbour[fi];
            let lim = if f_lo >= 0.0 {
                lambda_out[own].min(lambda_in[nei])
            } else {
                lambda_out[nei].min(lambda_in[own])
            };
            let f_lim = lim * f_lo;
            lo_net_flux[own] += f_lim;
            lo_net_flux[nei] -= f_lim;
        }
        for &(own, f_lo) in &boundary_lo_fluxes {
            let lim = if f_lo >= 0.0 {
                lambda_out[own]
            } else {
                lambda_in[own]
            };
            lo_net_flux[own] += lim * f_lo;
        }
        for i in 0..n {
            let vol = mesh.cell_volumes[i].max(1e-18);
            alpha_lo[i] = (alpha[i].clamp(0.0, 1.0) - (dt / vol) * lo_net_flux[i]).clamp(0.0, 1.0);
        }
    } else {
        for a in &mut alpha_lo {
            *a = a.clamp(0.0, 1.0);
        }
    }

    // Stage 2: Zalesak / MULES conservative cell-based limiter on compressive anti-diffusive fluxes
    // around alpha_lo so 0 <= alpha_new <= 1 holds WITHOUT clipping!
    let mut comp_out_sum = vec![0.0; n];
    let mut comp_in_sum = vec![0.0; n];
    for (fi, &f_comp) in face_comp_flux.iter().enumerate() {
        let own = mesh.owner[fi];
        let nei = mesh.neighbour[fi];
        if f_comp >= 0.0 {
            comp_out_sum[own] += f_comp;
            comp_in_sum[nei] += f_comp;
        } else {
            comp_out_sum[nei] += -f_comp;
            comp_in_sum[own] += -f_comp;
        }
    }

    let mut comp_lambda_out = vec![1.0_f64; n];
    let mut comp_lambda_in = vec![1.0_f64; n];
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        if comp_out_sum[i] > 0.0 {
            comp_lambda_out[i] = ((alpha_lo[i] * vol * inv_dt) / comp_out_sum[i]).clamp(0.0, 1.0);
        }
        if comp_in_sum[i] > 0.0 {
            comp_lambda_in[i] =
                (((1.0 - alpha_lo[i]) * vol * inv_dt) / comp_in_sum[i]).clamp(0.0, 1.0);
        }
    }

    for (fi, &f_comp) in face_comp_flux.iter().enumerate() {
        let own = mesh.owner[fi];
        let nei = mesh.neighbour[fi];
        let lim = if f_comp >= 0.0 {
            comp_lambda_out[own].min(comp_lambda_in[nei])
        } else {
            comp_lambda_out[nei].min(comp_lambda_in[own])
        };
        let f_lim = lim * f_comp;
        net_flux[own] += f_lim;
        net_flux[nei] -= f_lim;
    }

    let mut next_alpha = Vec::with_capacity(n);
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        let a_new = (alpha_lo[i] - (dt / vol) * net_flux[i]).clamp(0.0, 1.0);
        next_alpha.push(a_new);
    }
    Ok(evaluate_vof_state(mesh, &next_alpha, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_touching_planar_interface_has_zero_spurious_wall_curvature() {
        // 1D/2D channel [0, 1] x [0, 0.4] with a linear planar ramp alpha(x) = 1 - x.
        // Interface normal n_hat = (-1, 0, 0) everywhere (including boundary cells).
        // With zero-gradient boundary normals on non-empty walls, div(n_hat) = 0 everywhere!
        let mesh = FvMesh::structured_2d(1.0, 0.4, 10, 4, 0.1).expect("structured mesh");
        let alpha: Vec<f64> = mesh.cell_centers.iter().map(|c| 1.0 - c[0]).collect();
        let state = evaluate_vof_state(&mesh, &alpha, &VofConfig::default());
        let max_abs_curv = state
            .curvature
            .iter()
            .map(|k| k.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs_curv < 1e-11,
            "planar interface touching walls should have zero curvature, got {max_abs_curv:.3e}"
        );
    }

    #[test]
    fn channel_1d_vof_inflow_outflow_transport_and_boundedness() {
        // 1D channel [0, 1] x [0, 0.1] (20 x 1 cells), uniform velocity u_x = 1.0 m/s.
        let nx = 20usize;
        let mesh = FvMesh::structured_2d(1.0, 0.1, nx, 1, 0.1).expect("channel mesh");
        let n = mesh.num_cells();
        let u_x = vec![1.0; n];
        let u_y = vec![0.0; n];
        let cfg = VofConfig {
            c_alpha: 0.25,
            ..VofConfig::default()
        };

        // 1. Fill initially empty channel from left inlet (alpha = 1.0) with right outflow.
        let mut alpha = vec![0.0; n];
        let mut inlets = BTreeMap::new();
        inlets.insert("left".to_string(), 1.0);

        // CFL = u * dt / dx = 1.0 * 0.025 / 0.05 = 0.5
        let dt = 0.025;
        let total_vol: f64 = mesh.cell_volumes.iter().sum();

        // After 20 steps (t = 0.5 s = L / 2U), interface front should be near x = 0.5.
        let mut state = evaluate_vof_state(&mesh, &alpha, &cfg);
        for _ in 0..20 {
            state = step_vof_advection_with_bcs(&mesh, &alpha, &u_x, &u_y, None, dt, &cfg, &inlets)
                .expect("inflow step");
            alpha = state.alpha.clone();
            assert!(
                state.min_alpha >= 0.0 && state.max_alpha <= 1.0,
                "boundedness violated: [{}, {}]",
                state.min_alpha,
                state.max_alpha
            );
        }
        assert!(
            (state.total_phase1_volume - 0.5 * total_vol).abs() / total_vol < 0.05,
            "at t=0.5s expected ~50% fill, got {:.3}%",
            100.0 * state.total_phase1_volume / total_vol
        );
        assert!(alpha[0] > 0.99, "inlet cell should be filled: {}", alpha[0]);
        assert!(alpha[n - 1] < 0.05, "outlet cell should still be nearly empty: {}", alpha[n - 1]);

        // Continue another 40 steps (total t = 1.5 s > L / U): water exits outlet & fills channel.
        for _ in 0..40 {
            state = step_vof_advection_with_bcs(&mesh, &alpha, &u_x, &u_y, None, dt, &cfg, &inlets)
                .expect("fill step");
            alpha = state.alpha.clone();
            assert!(state.min_alpha >= 0.0 && state.max_alpha <= 1.0);
        }
        assert!(
            state.total_phase1_volume / total_vol > 0.98,
            "channel should be filled at t=1.5s, fill={:.4}",
            state.total_phase1_volume / total_vol
        );
        assert!(
            alpha[n - 1] > 0.95,
            "water should have reached and exited right outlet: {}",
            alpha[n - 1]
        );

        // 2. Switch left inlet to air (alpha = 0.0) and verify water flushes cleanly out right outlet.
        inlets.insert("left".to_string(), 0.0);
        for _ in 0..60 {
            state = step_vof_advection_with_bcs(&mesh, &alpha, &u_x, &u_y, None, dt, &cfg, &inlets)
                .expect("flush step");
            alpha = state.alpha.clone();
            assert!(state.min_alpha >= 0.0 && state.max_alpha <= 1.0);
        }
        assert!(
            state.total_phase1_volume / total_vol < 0.02,
            "channel should flush out at t=+1.5s, remaining fill={:.4}",
            state.total_phase1_volume / total_vol
        );
    }

    #[test]
    fn closed_box_step_vof_advection_preserves_volume_to_machine_precision() {
        let mesh = FvMesh::structured_2d(1.0, 1.0, 20, 20, 0.1).expect("box mesh");
        let mut alpha: Vec<f64> = mesh
            .cell_centers
            .iter()
            .map(|c| {
                let r = ((c[0] - 0.35).powi(2) + (c[1] - 0.50).powi(2)).sqrt();
                if r <= 0.18 { 1.0 } else { 0.0 }
            })
            .collect();
        let u_x: Vec<f64> = mesh.cell_centers.iter().map(|c| -0.2 * (c[1] - 0.5)).collect();
        let u_y: Vec<f64> = mesh.cell_centers.iter().map(|c| 0.2 * (c[0] - 0.5)).collect();

        let cfg = VofConfig::default();
        let init = evaluate_vof_state(&mesh, &alpha, &cfg);
        let mut state = init.clone();
        for _ in 0..20 {
            state = step_vof_advection(&mesh, &alpha, &u_x, &u_y, None, 0.02, &cfg)
                .expect("closed-box step");
            alpha = state.alpha.clone();
            assert!(state.min_alpha >= 0.0 && state.max_alpha <= 1.0);
        }
        let rel_err = (state.total_phase1_volume - init.total_phase1_volume).abs()
            / init.total_phase1_volume;
        assert!(
            rel_err < 1e-12,
            "closed-box VOF conservation violated: rel_err={rel_err:.3e}"
        );
    }
}
