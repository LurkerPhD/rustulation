//! FVM RANS Turbulence Modeling (`plugin-fvm::turbulence`):
//! - **Standard $k$-$\varepsilon$** (Launder & Spalding 1974)
//! - **Menter $k$-$\omega$ SST** (Menter 1994, with exact $F_1, F_2$ blending & Bradshaw limiter)
//! - **Wall Functions** ($y^+$, logarithmic law-of-the-wall $u^+ = \frac{1}{\kappa}\ln(E y^+)$)
//!
//! Strictly horizontally isolated inside L4 `plugin-fvm` (ZERO FEM / `fem-ir` dependency).

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use crate::discretize::{compute_gradient, GradientScheme};
use crate::mesh::FvMesh;

/// Supported RANS two-equation eddy-viscosity turbulence closures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RansModelKind {
    /// Standard Launder–Spalding (1974) $k$-$\varepsilon$ model.
    StandardKEpsilon,
    /// Menter (1994) Shear-Stress Transport $k$-$\omega$ SST model.
    KOmegaSst,
}

/// Configuration for steady FVM RANS turbulence evaluation/transport on a velocity field `(u_x, u_y)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RansTurbulenceSpec {
    pub model: RansModelKind,
    /// Kinematic molecular viscosity $\nu$ (m²/s).
    pub nu_laminar: f64,
    /// Freestream / inlet turbulent kinetic energy $k_\infty > 0$ (m²/s²).
    pub k_inlet: f64,
    /// Inlet dissipation rate $\varepsilon_\infty$ (for $k$-$\varepsilon$) or specific dissipation
    /// rate $\omega_\infty$ (for $k$-$\omega$ SST).
    pub diss_inlet: f64,
    /// Patch names treated as no-slip solid walls (for wall distance & $y^+$ wall functions).
    pub wall_patches: Vec<String>,
    /// Under-relaxation factor $\alpha \in (0, 1]$ for pseudo-time iterations.
    pub under_relaxation: f64,
    /// Maximum pseudo-time transport iterations.
    pub max_iters: usize,
    /// Relative convergence tolerance on $k$ and $\nu_t$.
    pub tol: f64,
}

impl Default for RansTurbulenceSpec {
    fn default() -> Self {
        Self {
            model: RansModelKind::KOmegaSst,
            nu_laminar: 1.5e-5,
            k_inlet: 1e-3,
            diss_inlet: 1.0,
            wall_patches: vec!["bottom".to_string(), "top".to_string()],
            under_relaxation: 0.5,
            max_iters: 80,
            tol: 1e-6,
        }
    }
}

/// Converged RANS turbulence fields over all cells of an [`FvMesh`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansTurbulenceResult {
    pub model: RansModelKind,
    /// Turbulent kinetic energy $k$ per cell (m²/s²).
    pub k: Vec<f64>,
    /// Dissipation rate $\varepsilon$ (for $k$-$\varepsilon$) or $\omega$ (for $k$-$\omega$ SST).
    pub dissipation: Vec<f64>,
    /// Turbulent eddy viscosity $\nu_t$ per cell (m²/s).
    pub nu_t: Vec<f64>,
    /// Cell-center nearest distance to any wall patch $y_w$ (m).
    pub wall_distance: Vec<f64>,
    /// Dimensionless wall distance $y^+ = u_\tau y_w / \nu$ per cell.
    pub y_plus: Vec<f64>,
    /// Strain-rate invariant $S = \sqrt{2 S_{ij} S_{ij}}$ per cell (1/s).
    pub strain_rate_mag: Vec<f64>,
    pub iterations: usize,
    pub final_rel_change: f64,
}

/// Computes exact nearest Euclidean distance from each cell center to the specified wall patches.
pub fn compute_wall_distance(mesh: &FvMesh, wall_patches: &[String]) -> Vec<f64> {
    let n = mesh.num_cells();
    let mut wall_pts = Vec::new();
    for patch in mesh.boundary_patches.values() {
        if spec_matches_wall(&patch.name, wall_patches) {
            for fi in patch.face_range() {
                wall_pts.push(mesh.face_centers[fi]);
            }
        }
    }
    if wall_pts.is_empty() {
        return vec![1.0; n];
    }
    (0..n)
        .map(|ci| {
            let c = mesh.cell_centers[ci];
            let mut d2_min = f64::INFINITY;
            for wp in &wall_pts {
                let dx = c[0] - wp[0];
                let dy = c[1] - wp[1];
                let dz = c[2] - wp[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < d2_min {
                    d2_min = d2;
                }
            }
            d2_min.sqrt().max(1e-9)
        })
        .collect()
}

fn spec_matches_wall(name: &str, wall_patches: &[String]) -> bool {
    wall_patches.iter().any(|w| w == name)
}

/// Computes cell-centered strain-rate magnitude $S = \sqrt{2 S_{ij} S_{ij}}$ from velocity components.
pub fn compute_strain_rate_magnitude(
    mesh: &FvMesh,
    u_x: &[f64],
    u_y: &[f64],
    u_z: Option<&[f64]>,
) -> Vec<f64> {
    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();
    let gux = compute_gradient(mesh, u_x, &empty_bc, &empty_fv, GradientScheme::GreenGauss);
    let guy = compute_gradient(mesh, u_y, &empty_bc, &empty_fv, GradientScheme::GreenGauss);
    let guz = u_z.map(|w| compute_gradient(mesh, w, &empty_bc, &empty_fv, GradientScheme::GreenGauss));
    let n = mesh.num_cells();
    let mut s_mag = Vec::with_capacity(n);
    for i in 0..n {
        let dudx = gux[i][0];
        let dudy = gux[i][1];
        let dudz = gux[i][2];
        let dvdx = guy[i][0];
        let dvdy = guy[i][1];
        let dvdz = guy[i][2];
        let (dwdx, dwdy, dwdz) = guz.as_ref().map(|g| (g[i][0], g[i][1], g[i][2])).unwrap_or((0.0, 0.0, 0.0));
        let sxx = dudx;
        let syy = dvdy;
        let szz = dwdz;
        let sxy = 0.5 * (dudy + dvdx);
        let syz = 0.5 * (dvdz + dwdy);
        let sxz = 0.5 * (dudz + dwdx);
        let two_sij_sij = 2.0 * (sxx * sxx + syy * syy + szz * szz + 2.0 * (sxy * sxy + syz * syz + sxz * sxz));
        s_mag.push(two_sij_sij.max(0.0).sqrt());
    }
    s_mag
}

/// Evaluates standard log-law dimensionless velocity $u^+(y^+)$ (Spalding/von Kármán wall function:
/// viscous sublayer $u^+ = y^+$ for $y^+ < 11.225$, log layer $u^+ = \frac{1}{\kappa}\ln(E y^+)$).
pub fn wall_law_u_plus(y_plus: f64) -> f64 {
    const KAPPA: f64 = 0.41;
    const E_WALL: f64 = 9.8;
    if y_plus < 11.225 {
        y_plus.max(0.0)
    } else {
        (E_WALL * y_plus).ln() / KAPPA
    }
}

/// Solves steady RANS two-equation turbulence transport (`StandardKEpsilon` or `KOmegaSst`) on
/// `mesh` for a given velocity field `(u_x, u_y, u_z)` via conservative finite-volume upwind
/// convection + central diffusion + linearized production/destruction relaxation.
pub fn solve_rans_turbulence(
    mesh: &FvMesh,
    u_x: &[f64],
    u_y: &[f64],
    u_z: Option<&[f64]>,
    spec: &RansTurbulenceSpec,
) -> KernelResult<RansTurbulenceResult> {
    let n = mesh.num_cells();
    let nu = spec.nu_laminar.max(1e-12);
    let y_w = compute_wall_distance(mesh, &spec.wall_patches);
    let s_mag = compute_strain_rate_magnitude(mesh, u_x, u_y, u_z);

    let mut k = vec![spec.k_inlet.max(1e-10); n];
    let mut d = vec![spec.diss_inlet.max(1e-10); n]; // eps for k-eps, omega for k-omega SST
    let mut nu_t = vec![0.0; n];

    // Identify wall-adjacent cells for wall-function treatment
    let mut is_wall_cell = vec![false; n];
    for patch in mesh.boundary_patches.values() {
        if spec_matches_wall(&patch.name, &spec.wall_patches) {
            for fi in patch.face_range() {
                is_wall_cell[mesh.owner[fi]] = true;
            }
        }
    }

    // Standard model constants
    const C_MU: f64 = 0.09;
    const C_EPS1: f64 = 1.44;
    const C_EPS2: f64 = 1.92;
    const SIGMA_K_KE: f64 = 1.0;
    const SIGMA_E_KE: f64 = 1.3;

    // Menter (1994) k-omega SST constants
    const BETA_STAR: f64 = 0.09;
    const A1_SST: f64 = 0.31;
    const SIGMA_K1: f64 = 0.85;
    const SIGMA_K2: f64 = 1.0;
    const SIGMA_W1: f64 = 0.5;
    const SIGMA_W2: f64 = 0.856;
    const BETA1: f64 = 0.075;
    const BETA2: f64 = 0.0828;
    const GAMMA1: f64 = 5.0 / 9.0;
    const GAMMA2: f64 = 0.44;

    let omega_relax = spec.under_relaxation.clamp(0.05, 1.0);
    let mut iters = 0usize;
    let mut final_rel = 1.0;

    // Precompute face volumetric fluxes F_f = u_f · S_f
    let n_faces = mesh.num_faces();
    let n_internal = mesh.num_internal_faces();
    let mut face_flux = vec![0.0; n_faces];
    for fi in 0..n_faces {
        let own = mesh.owner[fi];
        let sf = mesh.face_areas[fi];
        let (ux_f, uy_f, uz_f) = if fi < n_internal {
            let nei = mesh.neighbour[fi];
            (
                0.5 * (u_x[own] + u_x[nei]),
                0.5 * (u_y[own] + u_y[nei]),
                u_z.map(|w| 0.5 * (w[own] + w[nei])).unwrap_or(0.0),
            )
        } else {
            (u_x[own], u_y[own], u_z.map(|w| w[own]).unwrap_or(0.0))
        };
        face_flux[fi] = ux_f * sf[0] + uy_f * sf[1] + uz_f * sf[2];
    }

    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();
    for iter in 0..spec.max_iters.max(1) {
        iters = iter + 1;
        let mut f1_blend = vec![1.0; n];
        let gk = compute_gradient(mesh, &k, &empty_bc, &empty_fv, GradientScheme::GreenGauss);
        let gd = compute_gradient(mesh, &d, &empty_bc, &empty_fv, GradientScheme::GreenGauss);

        // 1. Update eddy viscosity nu_t (and SST F1/F2 blending functions)
        for i in 0..n {
            let ki = k[i].max(1e-12);
            let di = d[i].max(1e-12);
            let y = y_w[i].max(1e-9);
            match spec.model {
                RansModelKind::StandardKEpsilon => {
                    nu_t[i] = (C_MU * ki * ki / di).clamp(0.0, 1e4 * nu);
                }
                RansModelKind::KOmegaSst => {
                    let cd_kw = (2.0 * SIGMA_W2 / di
                        * (gk[i][0] * gd[i][0] + gk[i][1] * gd[i][1] + gk[i][2] * gd[i][2]))
                        .max(1e-10);
                    let arg1_a = (ki.sqrt() / (BETA_STAR * di * y)).max(500.0 * nu / (y * y * di));
                    let arg1 = arg1_a.min(4.0 * SIGMA_W2 * ki / (cd_kw * y * y)).min(10.0);
                    f1_blend[i] = arg1.powi(4).tanh();
                    let arg2 = (2.0 * ki.sqrt() / (BETA_STAR * di * y))
                        .max(500.0 * nu / (y * y * di))
                        .min(10.0);
                    let f2 = (arg2 * arg2).tanh();
                    let denom = (A1_SST * di).max(s_mag[i] * f2).max(1e-12);
                    nu_t[i] = (A1_SST * ki / denom).clamp(0.0, 1e4 * nu);
                }
            }
        }

        // 2. Conservative FVM Gauss-Seidel/Jacobi transport update for k and d
        let mut k_diag = vec![0.0; n];
        let mut k_rhs = vec![0.0; n];
        let mut d_diag = vec![0.0; n];
        let mut d_rhs = vec![0.0; n];

        for fi in 0..n_internal {
            let own = mesh.owner[fi];
            let nei = mesh.neighbour[fi];
            let area = mesh.face_area_mags[fi];
            let dx = mesh.cell_centers[nei][0] - mesh.cell_centers[own][0];
            let dy = mesh.cell_centers[nei][1] - mesh.cell_centers[own][1];
            let dz = mesh.cell_centers[nei][2] - mesh.cell_centers[own][2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let nu_t_f = 0.5 * (nu_t[own] + nu_t[nei]);
            let f1_f = 0.5 * (f1_blend[own] + f1_blend[nei]);

            let (sig_k, sig_d) = match spec.model {
                RansModelKind::StandardKEpsilon => (SIGMA_K_KE, SIGMA_E_KE),
                RansModelKind::KOmegaSst => (
                    f1_f * SIGMA_K1 + (1.0 - f1_f) * SIGMA_K2,
                    f1_f * SIGMA_W1 + (1.0 - f1_f) * SIGMA_W2,
                ),
            };
            let diff_k = (nu + nu_t_f / sig_k) * area / dist;
            let diff_d = (nu + nu_t_f / sig_d) * area / dist;
            let f_pos = face_flux[fi].max(0.0);
            let f_neg = (-face_flux[fi]).max(0.0);

            k_diag[own] += diff_k + f_pos;
            k_rhs[own] += (diff_k + f_neg) * k[nei];
            k_diag[nei] += diff_k + f_neg;
            k_rhs[nei] += (diff_k + f_pos) * k[own];

            d_diag[own] += diff_d + f_pos;
            d_rhs[own] += (diff_d + f_neg) * d[nei];
            d_diag[nei] += diff_d + f_neg;
            d_rhs[nei] += (diff_d + f_pos) * d[own];
        }

        // Source & sink terms per cell (Patankar linearization: positive production on RHS, negative destruction on Diag)
        let mut max_rel = 0.0_f64;
        let mut k_next = k.clone();
        let mut d_next = d.clone();
        for i in 0..n {
            let vol = mesh.cell_volumes[i].max(1e-18);
            let ki = k[i].max(1e-12);
            let di = d[i].max(1e-12);
            let pk = (nu_t[i] * s_mag[i] * s_mag[i]).min(10.0 * BETA_STAR * ki * di.max(1e-6) + 1e3);

            match spec.model {
                RansModelKind::StandardKEpsilon => {
                    k_rhs[i] += pk * vol;
                    k_diag[i] += (di / ki) * vol;

                    d_rhs[i] += (C_EPS1 * (di / ki) * pk) * vol;
                    d_diag[i] += (C_EPS2 * di / ki) * vol;

                    if is_wall_cell[i] {
                        let y = y_w[i].max(1e-9);
                        let eps_wall = C_MU.powf(0.75) * ki.powf(1.5) / (0.41 * y);
                        d_next[i] = (1.0 - omega_relax) * di + omega_relax * eps_wall.max(1e-10);
                    } else if d_diag[i] > 1e-30 {
                        let cand = (d_rhs[i] / d_diag[i]).max(1e-10);
                        d_next[i] = (1.0 - omega_relax) * di + omega_relax * cand;
                    }
                }
                RansModelKind::KOmegaSst => {
                    let f1 = f1_blend[i];
                    let beta = f1 * BETA1 + (1.0 - f1) * BETA2;
                    let gamma = f1 * GAMMA1 + (1.0 - f1) * GAMMA2;
                    let cross_diff = 2.0 * (1.0 - f1) * SIGMA_W2 / di
                        * (gk[i][0] * gd[i][0] + gk[i][1] * gd[i][1] + gk[i][2] * gd[i][2]);

                    k_rhs[i] += pk * vol;
                    k_diag[i] += (BETA_STAR * di) * vol;

                    d_rhs[i] += (gamma * s_mag[i] * s_mag[i] + cross_diff.max(0.0)) * vol;
                    d_diag[i] += (beta * di + (-cross_diff).max(0.0) / di) * vol;

                    if is_wall_cell[i] {
                        let y = y_w[i].max(1e-9);
                        let omega_wall = 60.0 * nu / (BETA1 * y * y);
                        d_next[i] = (1.0 - omega_relax) * di + omega_relax * omega_wall.max(1e-6);
                    } else if d_diag[i] > 1e-30 {
                        let cand = (d_rhs[i] / d_diag[i]).max(1e-10);
                        d_next[i] = (1.0 - omega_relax) * di + omega_relax * cand;
                    }
                }
            }

            if k_diag[i] > 1e-30 {
                let cand_k = (k_rhs[i] / k_diag[i]).max(1e-12);
                k_next[i] = (1.0 - omega_relax) * ki + omega_relax * cand_k;
            }
            max_rel = max_rel.max((k_next[i] - ki).abs() / ki.max(1e-12));
        }

        k = k_next;
        d = d_next;
        final_rel = max_rel;
        if max_rel < spec.tol {
            break;
        }
    }

    // Final y+ computation: u_tau = C_mu^{1/4} * sqrt(k), y+ = u_tau * y_w / nu
    let c_mu_025 = C_MU.powf(0.25);
    let y_plus: Vec<f64> = (0..n)
        .map(|i| c_mu_025 * k[i].max(0.0).sqrt() * y_w[i] / nu)
        .collect();

    Ok(RansTurbulenceResult {
        model: spec.model,
        k,
        dissipation: d,
        nu_t,
        wall_distance: y_w,
        y_plus,
        strain_rate_mag: s_mag,
        iterations: iters,
        final_rel_change: final_rel,
    })
}
