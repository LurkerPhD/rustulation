//! EX33 — OpenFOAM-Grade FVM RANS Turbulence (`simpleFoam`: Standard k-ε & Menter k-ω SST + Wall Law)
//! & VOF Two-Phase Multiphase (`interFoam`: Young–Laplace Capillary Curvature & Solid-Body Vortex Rotation).
//!
//! Benchmarks:
//! 1. **33A · FVM RANS Turbulence (Launder–Spalding 1974 / Menter 1994 / Spalding–von Kármán Wall Law)**:
//!    - Evaluates `plugin_fvm::wall_law_u_plus(y_plus)` across 60 log-spaced `y+ ∈ [0.5, 500]`
//!      against exact viscous sublayer (`u+ = y+`, `y+ < 11.225`) and log-law (`ln(9.8 y+) / 0.41`).
//!    - Runs both `RansModelKind::StandardKEpsilon` and `RansModelKind::KOmegaSst` via
//!      `solve_rans_turbulence` on a 2D turbulent channel `FvMesh::structured_2d(2.0, 1.0, 20, 24, 0.1)`.
//!    - Extracts centerline vertical profiles `(y, k, nu_t, y_plus)` for both models, compares
//!      against equilibrium log-layer scaling (`nu_t_eq / nu = kappa * y+`, `k / u_tau^2 = C_mu^(-1/2)`),
//!      and verifies positive finite fields, channel symmetry, peak `nu_t / nu` ratio, and Menter SST
//!      Bradshaw shear-stress limiter behavior (`max_nu_t_sst < max_nu_t_ke`).
//! 2. **33B · FVM VOF Two-Phase Multiphase (Brackbill 1992 CSF / OpenFOAM `interFoam` MULES)**:
//!    - **Young–Laplace Multi-Radius Curvature**: `48 × 48` mesh on `[0, 1] × [0, 1]` for droplets
//!      `R ∈ [0.16, 0.20, 0.25, 0.30]` with resolved `tanh` interface (`eps = 1.5 dx`), verifying
//!      interface-weighted mean curvature `kappa` vs `1/R` and integrated Laplace pressure jump
//!      `Δp = ∫ f_sigma · (-n_hat) dr` vs `sigma / R`.
//!    - **Solid-Body Vortex Droplet Rotation**: `32 × 32` mesh, droplet at `(0.35, 0.50)` (`R = 0.15`),
//!      `omega = 0.5 rad/s`, 40 steps at `dt = 0.02 s` (`theta = 0.4 rad`), verifying rotated centroid,
//!      strict boundedness `alpha ∈ [0, 1]`, and exact discrete volume conservation `< 1e-12`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex33_fvm_rans_vof_golden`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use plugin_fvm::{
    compute_gradient, evaluate_vof_state, solve_rans_turbulence, step_vof_advection,
    wall_law_u_plus, FvMesh, GradientScheme, RansModelKind, RansTurbulenceSpec, VofConfig,
};
use serde_json::json;

const KAPPA_VK: f64 = 0.41;
const E_WALL: f64 = 9.8;
const Y_PLUS_SWITCH: f64 = 11.225;
const C_MU: f64 = 0.09;

fn exact_wall_law_u_plus(y_plus: f64) -> f64 {
    if y_plus < Y_PLUS_SWITCH {
        y_plus.max(0.0)
    } else {
        (E_WALL * y_plus).ln() / KAPPA_VK
    }
}

/// Computes exact circular droplet cell volume fraction via `sub_n x sub_n` midpoint quadrature.
fn circular_droplet_subcell_alpha(
    mesh: &FvMesh,
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    cx: f64,
    cy: f64,
    radius: f64,
    sub_n: usize,
) -> Vec<f64> {
    let dx = lx / (nx as f64);
    let dy = ly / (ny as f64);
    let mut alpha = vec![0.0_f64; mesh.num_cells()];
    let inv_total = 1.0 / ((sub_n * sub_n) as f64);
    for iy in 0..ny {
        let y0 = (iy as f64) * dy;
        for ix in 0..nx {
            let x0 = (ix as f64) * dx;
            let mut inside = 0usize;
            for sy in 0..sub_n {
                let y = y0 + ((sy as f64) + 0.5) * dy / (sub_n as f64);
                let dy_c = y - cy;
                for sx in 0..sub_n {
                    let x = x0 + ((sx as f64) + 0.5) * dx / (sub_n as f64);
                    let dx_c = x - cx;
                    if dx_c * dx_c + dy_c * dy_c <= radius * radius {
                        inside += 1;
                    }
                }
            }
            alpha[iy * nx + ix] = (inside as f64) * inv_total;
        }
    }
    alpha
}

fn droplet_centroid(mesh: &FvMesh, alpha: &[f64]) -> ([f64; 2], f64) {
    let mut vol_sum = 0.0_f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for i in 0..mesh.num_cells() {
        let w = alpha[i] * mesh.cell_volumes[i];
        vol_sum += w;
        mx += w * mesh.cell_centers[i][0];
        my += w * mesh.cell_centers[i][1];
    }
    ([mx / vol_sum, my / vol_sum], vol_sum)
}

fn main() {
    // =========================================================================
    // 33A. FVM RANS Turbulence: Wall Law + Standard k-ε vs Menter k-ω SST
    // =========================================================================

    // 1. Wall law u+(y+) over 60 log-spaced points in [0.5, 500.0]
    let n_wl = 60usize;
    let y_min = 0.5_f64;
    let y_max = 500.0_f64;
    let mut wl_y_plus = Vec::with_capacity(n_wl);
    let mut wl_u_comp = Vec::with_capacity(n_wl);
    let mut wl_u_exact = Vec::with_capacity(n_wl);
    let mut wl_u_viscous = Vec::with_capacity(n_wl);
    let mut wl_u_log = Vec::with_capacity(n_wl);
    let mut u_plus_max_err = 0.0_f64;

    for i in 0..n_wl {
        let frac = (i as f64) / ((n_wl - 1) as f64);
        let yp = y_min * (y_max / y_min).powf(frac);
        let uc = wall_law_u_plus(yp);
        let ue = exact_wall_law_u_plus(yp);
        u_plus_max_err = u_plus_max_err.max((uc - ue).abs());
        wl_y_plus.push(yp);
        wl_u_comp.push(uc);
        wl_u_exact.push(ue);
        wl_u_viscous.push(yp);
        wl_u_log.push((E_WALL * yp).ln() / KAPPA_VK);
    }
    assert!(
        u_plus_max_err < 1e-12,
        "Wall law u+(y+) max error exceeded 1e-12: {u_plus_max_err:.3e}"
    );

    // 2. 2D Turbulent Channel FvMesh::structured_2d(2.0, 1.0, 20, 24, 0.1)
    let lx_ch = 2.0_f64;
    let ly_ch = 1.0_f64;
    let nx_ch = 20usize;
    let ny_ch = 24usize;
    let dz_ch = 0.1_f64;
    let ch_mesh = FvMesh::structured_2d(lx_ch, ly_ch, nx_ch, ny_ch, dz_ch).unwrap();
    let n_ch = ch_mesh.num_cells();

    // Air kinematic viscosity nu = 1.5e-5 m^2/s, sheared channel profile u_x(y) = 4 U_max y (1 - y)
    // U_max = 1.5 m/s => U_bulk = 1.0 m/s, Re_H = U_bulk * H / nu = 6.67e4 (fully turbulent channel).
    let nu_lam = 1.5e-5_f64;
    let u_max = 1.5_f64;
    let u_bulk = (2.0 / 3.0) * u_max;
    let re_h = u_bulk * ly_ch / nu_lam;

    let u_x_ch: Vec<f64> = ch_mesh
        .cell_centers
        .iter()
        .map(|c| {
            let y = c[1];
            4.0 * u_max * y * (1.0 - y)
        })
        .collect();
    let u_y_ch = vec![0.0_f64; n_ch];

    let spec_ke = RansTurbulenceSpec {
        model: RansModelKind::StandardKEpsilon,
        nu_laminar: nu_lam,
        k_inlet: 1.0e-2,
        diss_inlet: 0.1,
        wall_patches: vec!["bottom".to_string(), "top".to_string()],
        under_relaxation: 0.15,
        max_iters: 400,
        tol: 1e-6,
    };
    let spec_sst = RansTurbulenceSpec {
        model: RansModelKind::KOmegaSst,
        nu_laminar: nu_lam,
        k_inlet: 1.0e-2,
        diss_inlet: 10.0,
        wall_patches: vec!["bottom".to_string(), "top".to_string()],
        under_relaxation: 0.25,
        max_iters: 400,
        tol: 1e-6,
    };

    let res_ke = solve_rans_turbulence(&ch_mesh, &u_x_ch, &u_y_ch, None, &spec_ke).unwrap();
    let res_sst = solve_rans_turbulence(&ch_mesh, &u_x_ch, &u_y_ch, None, &spec_sst).unwrap();

    for (label, res) in [("StandardKEpsilon", &res_ke), ("KOmegaSst", &res_sst)] {
        assert_eq!(res.k.len(), n_ch);
        assert!(
            res.k.iter().all(|&v| v.is_finite() && v > 0.0),
            "{label}: non-positive or non-finite k"
        );
        assert!(
            res.dissipation.iter().all(|&v| v.is_finite() && v > 0.0),
            "{label}: non-positive or non-finite dissipation"
        );
        assert!(
            res.nu_t.iter().all(|&v| v.is_finite() && v >= 0.0),
            "{label}: negative or non-finite nu_t"
        );
        assert!(
            res.y_plus.iter().all(|&v| v.is_finite() && v > 0.0),
            "{label}: non-positive or non-finite y+"
        );
    }

    // Extract centerline vertical profiles at x = 1.0 (average of ix = nx/2 - 1 and ix = nx/2)
    let ix_l = nx_ch / 2 - 1;
    let ix_r = nx_ch / 2;
    let mut prof_y = Vec::with_capacity(ny_ch);
    let mut prof_u_x = Vec::with_capacity(ny_ch);
    let mut prof_k_ke = Vec::with_capacity(ny_ch);
    let mut prof_nut_ke = Vec::with_capacity(ny_ch);
    let mut prof_nut_ratio_ke = Vec::with_capacity(ny_ch);
    let mut prof_yp_ke = Vec::with_capacity(ny_ch);
    let mut prof_nut_eq_ratio_ke = Vec::with_capacity(ny_ch);
    let mut prof_k_sst = Vec::with_capacity(ny_ch);
    let mut prof_nut_sst = Vec::with_capacity(ny_ch);
    let mut prof_nut_ratio_sst = Vec::with_capacity(ny_ch);
    let mut prof_yp_sst = Vec::with_capacity(ny_ch);

    for iy in 0..ny_ch {
        let cl = iy * nx_ch + ix_l;
        let cr = iy * nx_ch + ix_r;
        let y = 0.5 * (ch_mesh.cell_centers[cl][1] + ch_mesh.cell_centers[cr][1]);
        let ux = 0.5 * (u_x_ch[cl] + u_x_ch[cr]);

        let k_ke = 0.5 * (res_ke.k[cl] + res_ke.k[cr]);
        let nut_ke = 0.5 * (res_ke.nu_t[cl] + res_ke.nu_t[cr]);
        let yp_ke = 0.5 * (res_ke.y_plus[cl] + res_ke.y_plus[cr]);

        let k_sst = 0.5 * (res_sst.k[cl] + res_sst.k[cr]);
        let nut_sst = 0.5 * (res_sst.nu_t[cl] + res_sst.nu_t[cr]);
        let yp_sst = 0.5 * (res_sst.y_plus[cl] + res_sst.y_plus[cr]);

        prof_y.push(y);
        prof_u_x.push(ux);
        prof_k_ke.push(k_ke);
        prof_nut_ke.push(nut_ke);
        prof_nut_ratio_ke.push(nut_ke / nu_lam);
        prof_yp_ke.push(yp_ke);
        prof_nut_eq_ratio_ke.push(KAPPA_VK * yp_ke);
        prof_k_sst.push(k_sst);
        prof_nut_sst.push(nut_sst);
        prof_nut_ratio_sst.push(nut_sst / nu_lam);
        prof_yp_sst.push(yp_sst);
    }

    // Verify top/bottom channel mirror symmetry on centerline profiles
    let cl_max_nut_ke = prof_nut_ke.iter().copied().fold(0.0_f64, f64::max);
    let cl_max_nut_sst = prof_nut_sst.iter().copied().fold(0.0_f64, f64::max);
    for iy in 0..(ny_ch / 2) {
        let j = ny_ch - 1 - iy;
        let sym_ke = (prof_nut_ke[iy] - prof_nut_ke[j]).abs() / cl_max_nut_ke.max(1e-30);
        let sym_sst = (prof_nut_sst[iy] - prof_nut_sst[j]).abs() / cl_max_nut_sst.max(1e-30);
        assert!(sym_ke < 1e-10, "k-eps profile asymmetry at iy={iy}: {sym_ke:.3e}");
        assert!(sym_sst < 1e-10, "SST profile asymmetry at iy={iy}: {sym_sst:.3e}");
    }

    // Equilibrium log-layer analytical scaling metrics:
    //   nu_t_eq / nu = kappa * y+
    //   k / u_tau^2 = C_mu^(-1/2) = 3.3333... (with u_tau = C_mu^(1/4) * sqrt(k_wall))
    let k_over_utau2_exact = C_MU.powf(-0.5);
    let u_tau_ke_wall = C_MU.powf(0.25) * prof_k_ke[0].sqrt();
    let k_over_utau2_ke_wall = prof_k_ke[0] / (u_tau_ke_wall * u_tau_ke_wall);
    let prof_k_over_utau2_ke: Vec<f64> = prof_k_ke
        .iter()
        .map(|&k| k / (u_tau_ke_wall * u_tau_ke_wall))
        .collect();
    let prof_k_over_utau2_sst: Vec<f64> = prof_k_sst
        .iter()
        .map(|&k| k / (u_tau_ke_wall * u_tau_ke_wall))
        .collect();

    // Wall-adjacent (iy=0) and log-layer (iy=2) comparison: nu_t_ke / nu vs kappa * y+
    let ke_wall_nut_eq_rel_err =
        (prof_nut_ratio_ke[0] - prof_nut_eq_ratio_ke[0]).abs() / prof_nut_eq_ratio_ke[0];
    let ke_log_nut_eq_rel_err =
        (prof_nut_ratio_ke[2] - prof_nut_eq_ratio_ke[2]).abs() / prof_nut_eq_ratio_ke[2];
    assert!(
        ke_wall_nut_eq_rel_err < 0.15,
        "k-eps wall cell nu_t/nu vs kappa*y+ error too large: {:.2}%",
        ke_wall_nut_eq_rel_err * 100.0
    );
    assert!(
        ke_log_nut_eq_rel_err < 0.15,
        "k-eps log-layer (iy=2) nu_t/nu vs kappa*y+ error too large: {:.2}%",
        ke_log_nut_eq_rel_err * 100.0
    );

    let max_nu_t_ke = res_ke.nu_t.iter().copied().fold(0.0_f64, f64::max);
    let max_nu_t_sst = res_sst.nu_t.iter().copied().fold(0.0_f64, f64::max);
    let peak_nu_t_ratio_ke = max_nu_t_ke / nu_lam;
    let peak_nu_t_ratio_sst = max_nu_t_sst / nu_lam;
    let cl_peak_nu_t_ratio_ke = cl_max_nut_ke / nu_lam;
    let cl_peak_nu_t_ratio_sst = cl_max_nut_sst / nu_lam;
    let sst_to_ke_peak_ratio = max_nu_t_sst / max_nu_t_ke.max(1e-30);
    let sst_to_ke_cl_ratio = cl_max_nut_sst / cl_max_nut_ke.max(1e-30);

    // Menter SST Bradshaw limiter strictly bounds eddy viscosity below Standard k-epsilon
    assert!(
        max_nu_t_sst < max_nu_t_ke && cl_max_nut_sst < cl_max_nut_ke,
        "Expected Menter SST Bradshaw limiter max_nu_t_sst < max_nu_t_ke"
    );
    assert!(
        cl_peak_nu_t_ratio_ke > 100.0 && cl_peak_nu_t_ratio_sst > 10.0,
        "Expected substantial turbulent eddy viscosity ratio in Re_H={re_h:.0} channel"
    );

    // =========================================================================
    // 33B-1. FVM VOF Young–Laplace Multi-Radius Curvature Benchmark (48 x 48)
    // =========================================================================
    let n_yl = 48usize;
    let yl_mesh = FvMesh::structured_2d(1.0, 1.0, n_yl, n_yl, 0.1).unwrap();
    let dx_yl = 1.0 / (n_yl as f64);
    let dz_yl = 0.1_f64;
    let vof_cfg = VofConfig::default(); // water/air: rho1=1000, rho2=1.2, sigma=0.0728 N/m
    let sigma = vof_cfg.surface_tension_sigma;

    let radii = [0.16_f64, 0.20, 0.25, 0.30];
    let eps_tanh = 1.5 * dx_yl;
    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();

    let mut yl_entries = Vec::with_capacity(radii.len());
    let mut yl_max_kappa_err = 0.0_f64;
    let mut yl_max_dp_err = 0.0_f64;
    let mut prev_kappa = f64::INFINITY;
    let mut prev_dp = f64::INFINITY;

    for &r_drop in &radii {
        let alpha: Vec<f64> = yl_mesh
            .cell_centers
            .iter()
            .map(|c| {
                let r = ((c[0] - 0.5).powi(2) + (c[1] - 0.5).powi(2)).sqrt();
                0.5 * (1.0 - ((r - r_drop) / eps_tanh).tanh())
            })
            .collect();

        let state = evaluate_vof_state(&yl_mesh, &alpha, &vof_cfg);
        let grad_a = compute_gradient(
            &yl_mesh,
            &alpha,
            &empty_bc,
            &empty_fv,
            GradientScheme::GreenGauss,
        );

        // Interface-weighted mean curvature: sum(|grad alpha| * kappa * V) / sum(|grad alpha| * V)
        let mut kap_num = 0.0_f64;
        let mut kap_den = 0.0_f64;
        // Integrated Young-Laplace pressure jump across the interface:
        //   Δp_shell = (1 / (2 pi R dz)) sum_i (f_sigma[i] · (-e_r[i])) * V_i
        //   Δp_polar = (1 / (2 pi dz))   sum_i (f_sigma[i] · (-e_r[i]) / r_i) * V_i
        let mut dp_shell_sum = 0.0_f64;
        let mut dp_polar_sum = 0.0_f64;

        for i in 0..yl_mesh.num_cells() {
            let vol = yl_mesh.cell_volumes[i];
            let g = grad_a[i];
            let gmag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            kap_num += gmag * state.curvature[i] * vol;
            kap_den += gmag * vol;

            let rx = yl_mesh.cell_centers[i][0] - 0.5;
            let ry = yl_mesh.cell_centers[i][1] - 0.5;
            let r = (rx * rx + ry * ry).sqrt();
            if r > 1e-6 {
                let f = state.surface_tension_force[i];
                let f_inward = -(f[0] * rx + f[1] * ry) / r;
                dp_shell_sum += f_inward * vol;
                dp_polar_sum += (f_inward / r) * vol;
            }
        }

        let kappa_comp = kap_num / kap_den.max(1e-30);
        let kappa_exact = 1.0 / r_drop;
        let kappa_rel_err = (kappa_comp - kappa_exact).abs() / kappa_exact;

        let dp_exact = sigma / r_drop;
        let dp_shell = dp_shell_sum / (2.0 * PI * r_drop * dz_yl);
        let dp_polar = dp_polar_sum / (2.0 * PI * dz_yl);
        let dp_shell_rel_err = (dp_shell - dp_exact).abs() / dp_exact;
        let dp_polar_rel_err = (dp_polar - dp_exact).abs() / dp_exact;

        assert!(
            kappa_rel_err < 0.01,
            "Young-Laplace R={r_drop}: curvature error {:.2}% >= 1%",
            kappa_rel_err * 100.0
        );
        assert!(
            dp_shell_rel_err < 0.01,
            "Young-Laplace R={r_drop}: pressure jump error {:.2}% >= 1%",
            dp_shell_rel_err * 100.0
        );
        assert!(
            kappa_comp < prev_kappa && dp_shell < prev_dp,
            "Young-Laplace curvature and pressure jump must decrease monotonically with R"
        );
        prev_kappa = kappa_comp;
        prev_dp = dp_shell;

        yl_max_kappa_err = yl_max_kappa_err.max(kappa_rel_err);
        yl_max_dp_err = yl_max_dp_err.max(dp_shell_rel_err);

        println!(
            "  [Young-Laplace R={r_drop:.2}] kappa={kappa_comp:.4} vs {kappa_exact:.4} (err={:.2}%), dp={dp_shell:.5} vs {dp_exact:.5} (err={:.2}%)",
            kappa_rel_err * 100.0,
            dp_shell_rel_err * 100.0,
        );

        yl_entries.push(json!({
            "radius": r_drop,
            "kappa_computed": kappa_comp,
            "kappa_exact": kappa_exact,
            "kappa_rel_err": kappa_rel_err,
            "dp_computed": dp_shell,
            "dp_polar_computed": dp_polar,
            "dp_exact": dp_exact,
            "dp_rel_err": dp_shell_rel_err,
            "dp_polar_rel_err": dp_polar_rel_err,
        }));
    }

    // =========================================================================
    // 33B-2. FVM VOF Solid-Body Vortex Droplet Rotation (32 x 32)
    // =========================================================================
    let n_rot = 32usize;
    let rot_mesh = FvMesh::structured_2d(1.0, 1.0, n_rot, n_rot, 0.1).unwrap();
    let cx0 = 0.35_f64;
    let cy0 = 0.50_f64;
    let r_rot = 0.15_f64;
    let omega = 0.5_f64;
    let dt = 0.02_f64;
    let n_steps = 40usize;
    let theta = omega * dt * (n_steps as f64);

    let alpha_init =
        circular_droplet_subcell_alpha(&rot_mesh, n_rot, n_rot, 1.0, 1.0, cx0, cy0, r_rot, 16);
    let u_x_rot: Vec<f64> = rot_mesh
        .cell_centers
        .iter()
        .map(|c| -omega * (c[1] - 0.5))
        .collect();
    let u_y_rot: Vec<f64> = rot_mesh
        .cell_centers
        .iter()
        .map(|c| omega * (c[0] - 0.5))
        .collect();

    let state_init = evaluate_vof_state(&rot_mesh, &alpha_init, &vof_cfg);
    let (centroid_init, vol_init) = droplet_centroid(&rot_mesh, &alpha_init);

    let mut alpha_cur = alpha_init.clone();
    let mut global_min_alpha = state_init.min_alpha;
    let mut global_max_alpha = state_init.max_alpha;
    let mut trajectory_x = Vec::with_capacity(n_steps + 1);
    let mut trajectory_y = Vec::with_capacity(n_steps + 1);
    let mut trajectory_x_exact = Vec::with_capacity(n_steps + 1);
    let mut trajectory_y_exact = Vec::with_capacity(n_steps + 1);
    let mut volume_rel_err_history = Vec::with_capacity(n_steps + 1);

    trajectory_x.push(centroid_init[0]);
    trajectory_y.push(centroid_init[1]);
    trajectory_x_exact.push(cx0);
    trajectory_y_exact.push(cy0);
    volume_rel_err_history.push(0.0);

    for step in 1..=n_steps {
        let state_cur =
            step_vof_advection(&rot_mesh, &alpha_cur, &u_x_rot, &u_y_rot, None, dt, &vof_cfg)
                .unwrap();
        assert!(
            state_cur.min_alpha >= 0.0 && state_cur.max_alpha <= 1.0,
            "VOF boundedness violated at step {step}: [{}, {}]",
            state_cur.min_alpha,
            state_cur.max_alpha
        );
        global_min_alpha = global_min_alpha.min(state_cur.min_alpha);
        global_max_alpha = global_max_alpha.max(state_cur.max_alpha);
        alpha_cur = state_cur.alpha.clone();

        let (cent, vol) = droplet_centroid(&rot_mesh, &alpha_cur);
        let th_s = omega * dt * (step as f64);
        trajectory_x.push(cent[0]);
        trajectory_y.push(cent[1]);
        trajectory_x_exact.push(0.5 + (cx0 - 0.5) * th_s.cos());
        trajectory_y_exact.push(0.5 + (cx0 - 0.5) * th_s.sin());
        volume_rel_err_history.push((vol - vol_init).abs() / vol_init);
    }

    let (centroid_final, vol_final) = droplet_centroid(&rot_mesh, &alpha_cur);
    let xc_exact = 0.5 + (cx0 - 0.5) * theta.cos();
    let yc_exact = 0.5 + (cx0 - 0.5) * theta.sin();
    let centroid_err =
        ((centroid_final[0] - xc_exact).powi(2) + (centroid_final[1] - yc_exact).powi(2)).sqrt();
    let vol_rel_err = (vol_final - vol_init).abs() / vol_init;

    assert!(
        vol_rel_err < 1e-12,
        "VOF discrete volume conservation violated: {vol_rel_err:.3e}"
    );
    assert!(
        global_min_alpha >= 0.0 && global_max_alpha <= 1.0,
        "VOF global boundedness violated: [{global_min_alpha}, {global_max_alpha}]"
    );
    assert!(
        centroid_err < 0.015,
        "VOF rotated centroid error exceeded 0.015: {centroid_err:.4}"
    );

    // Pack 32x32 2D alpha grids (ny rows x nx cols) for contour plotting
    let mut alpha_init_grid = vec![vec![0.0_f64; n_rot]; n_rot];
    let mut alpha_final_grid = vec![vec![0.0_f64; n_rot]; n_rot];
    for iy in 0..n_rot {
        for ix in 0..n_rot {
            let c = iy * n_rot + ix;
            alpha_init_grid[iy][ix] = alpha_init[c];
            alpha_final_grid[iy][ix] = alpha_cur[c];
        }
    }
    let rot_x_coords: Vec<f64> = (0..n_rot).map(|ix| rot_mesh.cell_centers[ix][0]).collect();
    let rot_y_coords: Vec<f64> = (0..n_rot)
        .map(|iy| rot_mesh.cell_centers[iy * n_rot][1])
        .collect();

    let out = json!({
        "example": "ex33_fvm_rans_vof_golden",
        "rans": {
            "wall_law": {
                "kappa": KAPPA_VK,
                "e_wall": E_WALL,
                "y_plus_switch": Y_PLUS_SWITCH,
                "y_plus": wl_y_plus,
                "u_plus_computed": wl_u_comp,
                "u_plus_exact": wl_u_exact,
                "u_plus_viscous": wl_u_viscous,
                "u_plus_log_law": wl_u_log,
                "u_plus_max_err": u_plus_max_err,
            },
            "channel": {
                "lx": lx_ch,
                "ly": ly_ch,
                "nx": nx_ch,
                "ny": ny_ch,
                "nu_laminar": nu_lam,
                "u_max": u_max,
                "re_h": re_h,
                "u_tau_ke_wall": u_tau_ke_wall,
                "k_over_utau2_exact": k_over_utau2_exact,
                "k_over_utau2_ke_wall": k_over_utau2_ke_wall,
                "y": prof_y,
                "u_x": prof_u_x,
                "k_epsilon": {
                    "iterations": res_ke.iterations,
                    "final_rel_change": res_ke.final_rel_change,
                    "k": prof_k_ke,
                    "k_over_utau2": prof_k_over_utau2_ke,
                    "nu_t": prof_nut_ke,
                    "nu_t_over_nu": prof_nut_ratio_ke,
                    "nu_t_eq_over_nu": prof_nut_eq_ratio_ke,
                    "y_plus": prof_yp_ke,
                    "max_nu_t": max_nu_t_ke,
                    "peak_nu_t_ratio": peak_nu_t_ratio_ke,
                    "centerline_max_nu_t": cl_max_nut_ke,
                    "centerline_peak_nu_t_ratio": cl_peak_nu_t_ratio_ke,
                    "wall_nut_eq_rel_err": ke_wall_nut_eq_rel_err,
                    "log_layer_nut_eq_rel_err": ke_log_nut_eq_rel_err,
                },
                "k_omega_sst": {
                    "iterations": res_sst.iterations,
                    "final_rel_change": res_sst.final_rel_change,
                    "k": prof_k_sst,
                    "k_over_utau2": prof_k_over_utau2_sst,
                    "nu_t": prof_nut_sst,
                    "nu_t_over_nu": prof_nut_ratio_sst,
                    "y_plus": prof_yp_sst,
                    "max_nu_t": max_nu_t_sst,
                    "peak_nu_t_ratio": peak_nu_t_ratio_sst,
                    "centerline_max_nu_t": cl_max_nut_sst,
                    "centerline_peak_nu_t_ratio": cl_peak_nu_t_ratio_sst,
                },
                "sst_to_ke_peak_ratio": sst_to_ke_peak_ratio,
                "sst_to_ke_centerline_ratio": sst_to_ke_cl_ratio,
            }
        },
        "vof": {
            "sigma": sigma,
            "young_laplace": {
                "nx": n_yl,
                "ny": n_yl,
                "eps_tanh": eps_tanh,
                "radii_results": yl_entries,
                "max_kappa_rel_err": yl_max_kappa_err,
                "max_dp_rel_err": yl_max_dp_err,
            },
            "vortex_rotation": {
                "nx": n_rot,
                "ny": n_rot,
                "omega": omega,
                "dt": dt,
                "n_steps": n_steps,
                "theta_rad": theta,
                "radius": r_rot,
                "centroid_init": centroid_init,
                "centroid_final": centroid_final,
                "centroid_exact": [xc_exact, yc_exact],
                "centroid_err": centroid_err,
                "volume_init": vol_init,
                "volume_final": vol_final,
                "volume_rel_err": vol_rel_err,
                "min_alpha": global_min_alpha,
                "max_alpha": global_max_alpha,
                "x_coords": rot_x_coords,
                "y_coords": rot_y_coords,
                "trajectory_x": trajectory_x,
                "trajectory_y": trajectory_y,
                "trajectory_x_exact": trajectory_x_exact,
                "trajectory_y_exact": trajectory_y_exact,
                "volume_rel_err_history": volume_rel_err_history,
                "alpha_init_grid": alpha_init_grid,
                "alpha_final_grid": alpha_final_grid,
            }
        }
    });

    let out_dir = Path::new("demos/out");
    fs::create_dir_all(out_dir).unwrap();
    fs::write(
        out_dir.join("ex33_fvm_rans_vof_golden.json"),
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .unwrap();

    println!(
        "[EX33] RANS WallLaw max_err={u_plus_max_err:.2e} | k-eps cl_peak_nu_t/nu={cl_peak_nu_t_ratio_ke:.1} (global={peak_nu_t_ratio_ke:.1}, wall_eq_err={:.1}%, log_eq_err={:.1}%) vs SST cl_peak_nu_t/nu={cl_peak_nu_t_ratio_sst:.2} (global={peak_nu_t_ratio_sst:.2}, Bradshaw ratio={sst_to_ke_cl_ratio:.3})",
        ke_wall_nut_eq_rel_err * 100.0,
        ke_log_nut_eq_rel_err * 100.0,
    );
    println!(
        "[EX33] VOF Young-Laplace max_kappa_err={:.2}%, max_dp_err={:.2}% | Vortex centroid=({:.4},{:.4}) vs exact=({:.4},{:.4}) err={centroid_err:.4}, vol_err={vol_rel_err:.2e}, alpha in [{global_min_alpha:.4}, {global_max_alpha:.4}]",
        yl_max_kappa_err * 100.0,
        yl_max_dp_err * 100.0,
        centroid_final[0],
        centroid_final[1],
        xc_exact,
        yc_exact,
    );
}
