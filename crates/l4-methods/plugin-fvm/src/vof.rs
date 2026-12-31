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

use crate::discretize::{compute_gradient, GradientScheme};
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
/// guaranteeing strict boundedness $\alpha \in [0, 1]$ and exact internal flux conservation!
pub fn step_vof_advection(
    mesh: &FvMesh,
    alpha: &[f64],
    u_x: &[f64],
    u_y: &[f64],
    u_z: Option<&[f64]>,
    dt: f64,
    cfg: &VofConfig,
) -> KernelResult<VofState> {
    let n = mesh.num_cells();
    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();
    let grad_a = compute_gradient(mesh, alpha, &empty_bc, &empty_fv, GradientScheme::GreenGauss);
    let mut net_flux = vec![0.0; n];

    // Internal faces: strictly conservative equal-and-opposite upwind + MULES-bounded compressive flux
    let mut face_raw_flux = vec![0.0; mesh.num_internal_faces()];
    let mut cell_out_sum = vec![0.0; n];
    let mut cell_in_sum = vec![0.0; n];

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
        let a_up = if phi >= 0.0 { alpha[own] } else { alpha[nei] };

        // Compressive counter-gradient interface sharpening flux (bounded for both donor & acceptor)
        let mut phi_comp = 0.0;
        if cfg.c_alpha > 0.0 {
            let ga_f = [
                0.5 * (grad_a[own][0] + grad_a[nei][0]),
                0.5 * (grad_a[own][1] + grad_a[nei][1]),
                0.5 * (grad_a[own][2] + grad_a[nei][2]),
            ];
            let gmag = (ga_f[0] * ga_f[0] + ga_f[1] * ga_f[1] + ga_f[2] * ga_f[2]).sqrt();
            if gmag > 1e-12 {
                let n_dot_s = (ga_f[0] * sf[0] + ga_f[1] * sf[1] + ga_f[2] * sf[2]) / gmag;
                let a_mid = 0.5 * (alpha[own] + alpha[nei]);
                let u_mag = phi.abs() / area;
                let raw_comp = cfg.c_alpha * u_mag * a_mid * (1.0 - a_mid) * n_dot_s;
                let (donor, acceptor) = if raw_comp >= 0.0 { (own, nei) } else { (nei, own) };
                let max_out = 0.25 * alpha[donor].clamp(0.0, 1.0) * mesh.cell_volumes[donor] / dt.max(1e-15);
                let max_in = 0.25 * (1.0 - alpha[acceptor].clamp(0.0, 1.0)) * mesh.cell_volumes[acceptor] / dt.max(1e-15);
                let bound = max_out.min(max_in);
                phi_comp = raw_comp.clamp(-bound, bound);
            }
        }

        let total_f = phi * a_up + phi_comp;
        face_raw_flux[fi] = total_f;
        if total_f >= 0.0 {
            cell_out_sum[own] += total_f;
            cell_in_sum[nei] += total_f;
        } else {
            cell_out_sum[nei] += -total_f;
            cell_in_sum[own] += -total_f;
        }
    }

    // Zalesak / MULES conservative cell-based flux limiter: scale every face flux by
    // min(lambda_out[donor], lambda_in[acceptor]) <= 1 so 0 <= alpha_new <= 1 holds WITHOUT clipping!
    let mut lambda_out = vec![1.0_f64; n];
    let mut lambda_in = vec![1.0_f64; n];
    let inv_dt = 1.0 / dt.max(1e-15);
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        let a = alpha[i].clamp(0.0, 1.0);
        if cell_out_sum[i] > 0.0 {
            let max_out = a * vol * inv_dt;
            lambda_out[i] = (max_out / cell_out_sum[i]).clamp(0.0, 1.0);
        }
        if cell_in_sum[i] > 0.0 {
            let max_in = (1.0 - a) * vol * inv_dt;
            lambda_in[i] = (max_in / cell_in_sum[i]).clamp(0.0, 1.0);
        }
    }

    for (fi, &raw_f) in face_raw_flux.iter().enumerate() {
        let own = mesh.owner[fi];
        let nei = mesh.neighbour[fi];
        let lim = if raw_f >= 0.0 {
            lambda_out[own].min(lambda_in[nei])
        } else {
            lambda_out[nei].min(lambda_in[own])
        };
        let f_lim = lim * raw_f;
        net_flux[own] += f_lim;
        net_flux[nei] -= f_lim;
    }

    let mut next_alpha = Vec::with_capacity(n);
    for i in 0..n {
        let vol = mesh.cell_volumes[i].max(1e-18);
        let a_new = (alpha[i] - (dt / vol) * net_flux[i]).clamp(0.0, 1.0);
        next_alpha.push(a_new);
    }
    Ok(evaluate_vof_state(mesh, &next_alpha, cfg))
}
