//! Example 20: 3D FVM Cubic Lid-Driven Cavity (SIMPLE + Rhie-Chow), 3D Poiseuille Channel
//! & Transient 2D PISO Startup (30 Real Time Snapshots).
//!
//! Demonstrates native 3D & transient cell-centered incompressible Navier-Stokes FVM:
//! 1. **Part A (3D Cubic Lid-Driven Cavity, `12x12x12` = 1,728 cells, `Re = 100`)**:
//!    - Solved via collocated `SIMPLE` + Rhie-Chow on `FvMesh::structured_3d` with moving top lid
//!      `u = [1, 0, 0]` at `y = 1` and `NoSlip` on all 5 remaining walls (`continuity < 1e-6`).
//!    - Verifies exact spanwise `z = 0.5` symmetry and compares centerplane `u(0.5, y, 0.5)` and
//!      `v(x, 0.5, 0.5)` profiles against the classic 2D Ghia, Ghia & Shin (1982) `Re = 100`
//!      benchmark (highlighting 3D sidewall viscous damping relative to 2D).
//! 2. **Part B (3D Poiseuille Channel, `FvMesh::structured_3d`)**:
//!    - Pressure-driven 3D channel verifying the exact analytical parabolic profile (`< 1%` L2).
//! 3. **Part C (Transient 2D PISO Channel Startup, 30 Real Snapshots)**:
//!    - Marches transient `PISO` from quiescent rest (`u = 0`) under an impulsive pressure drop,
//!      capturing 30 real transient velocity-profile snapshots compared against both the exact
//!      analytical transient Fourier startup series and the steady Poiseuille parabola
//!      (`rel L2 < 0.5%`, `max_cont < 1e-12`).
//!
//! Run:
//!   `cargo run --release --locked -p benchmarks --example ex20_fvm_3d_cavity_pipe`
//!   `cargo run --release --locked -p benchmarks --example ex20_fvm_3d_cavity_pipe -- --json /tmp/ex20.json`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use kits::algebra::PrecondChoice;
use plugin_fvm::{
    solve_navier_stokes, ConvectionScheme, FvMesh, FvmLinearSolverChoice, GradientScheme,
    NavierStokesSpec, PressureBc, VelocityBc,
};
use plugin_solvers::SOLVER_GMRES_ID;
use serde_json::json;

/// Published 17-point Ghia, Ghia & Shin (1982) Table I:
/// 2D vertical centerline `u(0.5, y)` at `Re = 100` (2D infinite-span reference for 3D cubic cavity).
const GHIA_RE100_U_CENTERLINE: [(f64, f64); 17] = [
    (1.0000, 1.00000),
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
    (0.0000, 0.00000),
];

/// Published 17-point Ghia, Ghia & Shin (1982) Table II:
/// 2D horizontal centerline `v(x, 0.5)` at `Re = 100`.
const GHIA_RE100_V_CENTERLINE: [(f64, f64); 17] = [
    (1.0000, 0.00000),
    (0.9688, -0.05906),
    (0.9609, -0.07391),
    (0.9531, -0.08864),
    (0.9453, -0.10313),
    (0.9063, -0.16914),
    (0.8594, -0.22445),
    (0.8047, -0.24533),
    (0.5000, 0.05454),
    (0.2344, 0.17527),
    (0.2266, 0.17507),
    (0.1563, 0.16077),
    (0.0938, 0.12317),
    (0.0781, 0.10890),
    (0.0703, 0.10091),
    (0.0625, 0.09233),
    (0.0000, 0.00000),
];

fn parse_json_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--json=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn write_json(path: &str, value: &serde_json::Value) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
    }
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).expect("write JSON output");
}

/// Exact analytical transient Poiseuille startup profile from rest `u(y, 0) = 0`
/// under an impulsive pressure gradient `G = delta_p / L`.
fn transient_poiseuille_exact(y: f64, t: f64, height: f64, nu: f64, grad_p_over_rho: f64) -> f64 {
    let u_steady = (grad_p_over_rho / (2.0 * nu)) * y * (height - y);
    if t <= 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for m in 0..40 {
        let odd = (2 * m + 1) as f64;
        let k = odd * PI / height;
        let term = (1.0 / odd.powi(3)) * (k * y).sin() * (-nu * k * k * t).exp();
        sum += term;
    }
    u_steady - (4.0 * grad_p_over_rho * height * height / (nu * PI.powi(3))) * sum
}

fn run_cavity_3d() -> serde_json::Value {
    let n = 12usize;
    let mesh = FvMesh::structured_3d(1.0, 1.0, 1.0, n, n, n).unwrap();
    let cell = |ix: usize, iy: usize, iz: usize| -> usize { (iz * n + iy) * n + ix };

    let mut spec = NavierStokesSpec::steady_simple(0.01); // Re = U*L/nu = 100
    spec.rho = 1.0;
    spec.scheme = ConvectionScheme::Central;
    spec.grad_scheme = GradientScheme::GreenGauss;
    spec.alpha_u = 0.7;
    spec.alpha_p = 0.3;
    spec.p_ref_cell = 0;
    spec.p_ref_value = 0.0;
    spec.tolerance = 1e-6;
    spec.max_iterations = 500;

    spec.velocity_bcs.insert(
        "top".into(),
        VelocityBc::FixedValue {
            value: [1.0, 0.0, 0.0],
        },
    );
    for wall in ["bottom", "left", "right", "back", "front"] {
        spec.velocity_bcs.insert(wall.into(), VelocityBc::NoSlip);
    }
    for patch in ["top", "bottom", "left", "right", "back", "front"] {
        spec.pressure_bcs
            .insert(patch.into(), PressureBc::ZeroGradient);
    }

    let solver = FvmLinearSolverChoice::RegisteredIterative {
        id: SOLVER_GMRES_ID.to_string(),
        tol: 1e-8,
        max_iters: 200,
        restart: 30,
        precond: PrecondChoice::Ilu0,
    };
    let res = solve_navier_stokes(&mesh, &spec, &solver).unwrap();
    assert!(res.converged, "3D Re=100 cavity SIMPLE failed to converge");
    assert!(
        res.continuity_residual < 1e-6,
        "3D cavity continuity residual {:.3e} >= 1e-6",
        res.continuity_residual
    );

    let n_cells = mesh.num_cells();
    let p_slice = res.pressure_slice();
    let mut velocity = Vec::with_capacity(n_cells);
    let mut speed = Vec::with_capacity(n_cells);
    for c in 0..n_cells {
        let v = res.cell_velocity(c);
        velocity.push(v);
        speed.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
    }

    // Centerplane (z = 0.5) average of iz = n/2 - 1 and iz = n/2
    let iz_a = n / 2 - 1;
    let iz_b = n / 2;
    let ix_a = n / 2 - 1;
    let ix_b = n / 2;
    let iy_a = n / 2 - 1;
    let iy_b = n / 2;

    let x_axis: Vec<f64> = (0..n).map(|ix| mesh.cell_centers[cell(ix, 0, 0)][0]).collect();
    let y_axis: Vec<f64> = (0..n).map(|iy| mesh.cell_centers[cell(0, iy, 0)][1]).collect();
    let z_axis: Vec<f64> = (0..n).map(|iz| mesh.cell_centers[cell(0, 0, iz)][2]).collect();

    let mut slice_z_mid_u = vec![vec![0.0_f64; n]; n];
    let mut slice_z_mid_v = vec![vec![0.0_f64; n]; n];
    let mut slice_z_mid_p = vec![vec![0.0_f64; n]; n];
    for iy in 0..n {
        for ix in 0..n {
            let ca = cell(ix, iy, iz_a);
            let cb = cell(ix, iy, iz_b);
            let va = res.cell_velocity(ca);
            let vb = res.cell_velocity(cb);
            slice_z_mid_u[iy][ix] = 0.5 * (va[0] + vb[0]);
            slice_z_mid_v[iy][ix] = 0.5 * (va[1] + vb[1]);
            slice_z_mid_p[iy][ix] = 0.5 * (p_slice[ca] + p_slice[cb]);
        }
    }

    // Vertical centerline u(0.5, y, 0.5)
    let mut y_centerline = Vec::with_capacity(n + 2);
    let mut u_centerline = Vec::with_capacity(n + 2);
    y_centerline.push(0.0);
    u_centerline.push(0.0);
    for iy in 0..n {
        let u_mid = 0.25
            * (res.cell_velocity(cell(ix_a, iy, iz_a))[0]
                + res.cell_velocity(cell(ix_b, iy, iz_a))[0]
                + res.cell_velocity(cell(ix_a, iy, iz_b))[0]
                + res.cell_velocity(cell(ix_b, iy, iz_b))[0]);
        y_centerline.push(y_axis[iy]);
        u_centerline.push(u_mid);
    }
    y_centerline.push(1.0);
    u_centerline.push(1.0);

    // Horizontal centerline v(x, 0.5, 0.5)
    let mut x_centerline = Vec::with_capacity(n + 2);
    let mut v_centerline = Vec::with_capacity(n + 2);
    x_centerline.push(0.0);
    v_centerline.push(0.0);
    for ix in 0..n {
        let v_mid = 0.25
            * (res.cell_velocity(cell(ix, iy_a, iz_a))[1]
                + res.cell_velocity(cell(ix, iy_b, iz_a))[1]
                + res.cell_velocity(cell(ix, iy_a, iz_b))[1]
                + res.cell_velocity(cell(ix, iy_b, iz_b))[1]);
        x_centerline.push(x_axis[ix]);
        v_centerline.push(v_mid);
    }
    x_centerline.push(1.0);
    v_centerline.push(0.0);

    // Exact spanwise z-symmetry check: u(x,y,z) == u(x,y,1-z) and w(x,y,z) == -w(x,y,1-z)
    let mut max_z_sym_err = 0.0_f64;
    let mut max_w_midplane = 0.0_f64;
    for iz in 0..(n / 2) {
        let iz_mir = n - 1 - iz;
        for iy in 0..n {
            for ix in 0..n {
                let va = res.cell_velocity(cell(ix, iy, iz));
                let vb = res.cell_velocity(cell(ix, iy, iz_mir));
                max_z_sym_err = max_z_sym_err
                    .max((va[0] - vb[0]).abs())
                    .max((va[1] - vb[1]).abs())
                    .max((va[2] + vb[2]).abs());
            }
        }
    }
    for iy in 0..n {
        for ix in 0..n {
            let w_mid = 0.5
                * (res.cell_velocity(cell(ix, iy, iz_a))[2]
                    + res.cell_velocity(cell(ix, iy, iz_b))[2]);
            max_w_midplane = max_w_midplane.max(w_mid.abs());
        }
    }
    assert!(
        max_z_sym_err < 1e-5,
        "3D cavity z-symmetry error {max_z_sym_err:.3e} too large"
    );

    let u_min_centerline = u_centerline.iter().copied().fold(f64::INFINITY, f64::min);
    let y_ghia: Vec<f64> = GHIA_RE100_U_CENTERLINE.iter().map(|&(y, _)| y).collect();
    let u_ghia: Vec<f64> = GHIA_RE100_U_CENTERLINE.iter().map(|&(_, u)| u).collect();
    let x_ghia: Vec<f64> = GHIA_RE100_V_CENTERLINE.iter().map(|&(x, _)| x).collect();
    let v_ghia: Vec<f64> = GHIA_RE100_V_CENTERLINE.iter().map(|&(_, v)| v).collect();

    let hist_iters: Vec<usize> = res.history.iter().map(|h| h.step).collect();
    let hist_mom: Vec<f64> = res.history.iter().map(|h| h.momentum_residual).collect();
    let hist_cont: Vec<f64> = res.history.iter().map(|h| h.continuity_residual).collect();

    json!({
        "reynolds": 100.0,
        "nx": n,
        "ny": n,
        "nz": n,
        "num_cells": n_cells,
        "iterations": res.iterations,
        "converged": res.converged,
        "momentum_residual": res.momentum_residual,
        "continuity_residual": res.continuity_residual,
        "post_correction_continuity_residual": res.post_correction_continuity_residual,
        "u_min_centerline": u_min_centerline,
        "max_z_symmetry_err": max_z_sym_err,
        "max_w_midplane": max_w_midplane,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "z_axis": z_axis,
        "cell_centers": mesh.cell_centers,
        "velocity": velocity,
        "pressure": p_slice,
        "speed": speed,
        "slice_z_mid": {
            "u": slice_z_mid_u,
            "v": slice_z_mid_v,
            "p": slice_z_mid_p
        },
        "y_centerline": y_centerline,
        "u_centerline": u_centerline,
        "x_centerline": x_centerline,
        "v_centerline": v_centerline,
        "ghia_2d_ref": {
            "y": y_ghia,
            "u": u_ghia,
            "x": x_ghia,
            "v": v_ghia
        },
        "residual_history": {
            "iters": hist_iters,
            "momentum": hist_mom,
            "continuity": hist_cont
        }
    })
}

fn run_poiseuille_3d() -> serde_json::Value {
    let lx = 2.0_f64;
    let ly = 1.0_f64;
    let lz = 0.5_f64;
    let (nx, ny, nz) = (8usize, 16usize, 4usize);
    let nu = 0.1_f64;
    let rho = 1.0_f64;
    let delta_p = 1.2_f64;
    let mesh = FvMesh::structured_3d(lx, ly, lz, nx, ny, nz).unwrap();
    let cell = |ix: usize, iy: usize, iz: usize| -> usize { (iz * ny + iy) * nx + ix };

    let mut spec = NavierStokesSpec::steady_simple(nu);
    spec.rho = rho;
    spec.scheme = ConvectionScheme::LinearUpwind;
    spec.tolerance = 1e-7;
    spec.max_iterations = 400;
    spec.velocity_bcs
        .insert("left".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs
        .insert("right".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("back".into(), VelocityBc::Slip);
    spec.velocity_bcs.insert("front".into(), VelocityBc::Slip);

    spec.pressure_bcs
        .insert("left".into(), PressureBc::FixedValue { value: delta_p });
    spec.pressure_bcs
        .insert("right".into(), PressureBc::FixedValue { value: 0.0 });
    for wall in ["bottom", "top", "back", "front"] {
        spec.pressure_bcs
            .insert(wall.into(), PressureBc::ZeroGradient);
    }

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(res.converged, "3D Poiseuille channel did not converge");

    let u_exact = |y: f64| -> f64 { (delta_p / (2.0 * rho * nu * lx)) * y * (ly - y) };
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut velocities = Vec::with_capacity(mesh.num_cells());
    for c in 0..mesh.num_cells() {
        let y = mesh.cell_centers[c][1];
        let ue = u_exact(y);
        let u = res.cell_velocity(c);
        velocities.push(u);
        err_sq += (u[0] - ue).powi(2) + u[1].powi(2) + u[2].powi(2);
        ref_sq += ue * ue;
    }
    let u_l2_rel_pct = (err_sq / ref_sq).sqrt() * 100.0;
    assert!(
        u_l2_rel_pct < 1.0,
        "3D Poiseuille L2 error {u_l2_rel_pct:.4}% >= 1.0%"
    );

    let ix_mid = nx / 2;
    let iz_mid = nz / 2;
    let mut y_profile = Vec::with_capacity(ny + 2);
    let mut u_computed = Vec::with_capacity(ny + 2);
    let mut u_exact_prof = Vec::with_capacity(ny + 2);
    y_profile.push(0.0);
    u_computed.push(0.0);
    u_exact_prof.push(0.0);
    for iy in 0..ny {
        let c = cell(ix_mid, iy, iz_mid);
        let y = mesh.cell_centers[c][1];
        y_profile.push(y);
        u_computed.push(res.cell_velocity(c)[0]);
        u_exact_prof.push(u_exact(y));
    }
    y_profile.push(ly);
    u_computed.push(0.0);
    u_exact_prof.push(0.0);

    json!({
        "dims": [lx, ly, lz],
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "num_cells": mesh.num_cells(),
        "delta_p": delta_p,
        "nu": nu,
        "iterations": res.iterations,
        "continuity_residual": res.continuity_residual,
        "u_l2_rel_pct": u_l2_rel_pct,
        "cell_centers": mesh.cell_centers,
        "velocity": velocities,
        "pressure": res.pressure_slice(),
        "y_profile": y_profile,
        "u_computed": u_computed,
        "u_exact": u_exact_prof
    })
}

fn run_transient_piso_startup() -> serde_json::Value {
    let length = 2.0_f64;
    let height = 1.0_f64;
    let (nx, ny) = (12usize, 24usize);
    let nu = 0.1_f64;
    let p_in = 1.2_f64;
    let grad_p_over_rho = p_in / length;

    let mesh = FvMesh::structured_2d(length, height, nx, ny, 0.1).unwrap();
    let ix_mid = nx / 2;

    // 30 real transient snapshots: t_0 = 0.0 + 29 PISO chunks (each 4 steps of dt = 0.05 s -> t_end = 5.8 s)
    let n_chunks = 29usize;
    let steps_per_chunk = 4usize;
    let dt = 0.05_f64;

    let y_profile: Vec<f64> = {
        let mut v = Vec::with_capacity(ny + 2);
        v.push(0.0);
        for iy in 0..ny {
            v.push(mesh.cell_centers[iy * nx + ix_mid][1]);
        }
        v.push(height);
        v
    };
    let u_exact_steady: Vec<f64> = y_profile
        .iter()
        .map(|&y| (grad_p_over_rho / (2.0 * nu)) * y * (height - y))
        .collect();

    let mut cur_u = vec![[0.0_f64; 3]; mesh.num_cells()];
    let mut cur_p = vec![0.0_f64; mesh.num_cells()];

    let mut times = Vec::with_capacity(n_chunks + 1);
    let mut u_profiles = Vec::with_capacity(n_chunks + 1);
    let mut u_profiles_exact = Vec::with_capacity(n_chunks + 1);
    let mut centerline_u_comp = Vec::with_capacity(n_chunks + 1);
    let mut centerline_u_exact = Vec::with_capacity(n_chunks + 1);
    let mut cont_residuals = Vec::with_capacity(n_chunks + 1);
    let mut l2_vs_steady_pct = Vec::with_capacity(n_chunks + 1);

    // Frame 0 (t = 0, quiescent fluid)
    times.push(0.0);
    u_profiles.push(vec![0.0; ny + 2]);
    u_profiles_exact.push(vec![0.0; ny + 2]);
    centerline_u_comp.push(0.0);
    centerline_u_exact.push(0.0);
    cont_residuals.push(0.0);
    l2_vs_steady_pct.push(100.0);

    let mut max_step_cont = 0.0_f64;
    let mut t_cur = 0.0_f64;
    for _chunk in 0..n_chunks {
        let mut spec = NavierStokesSpec::transient_piso(nu, dt, steps_per_chunk);
        spec.scheme = ConvectionScheme::LinearUpwind;
        spec.n_piso_correctors = 2;
        spec.initial_velocity = cur_u.clone();
        spec.initial_pressure = cur_p.clone();

        spec.velocity_bcs
            .insert("left".into(), VelocityBc::ZeroGradient);
        spec.velocity_bcs
            .insert("right".into(), VelocityBc::ZeroGradient);
        spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
        spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
        spec.velocity_bcs
            .insert("frontAndBack".into(), VelocityBc::Empty);

        spec.pressure_bcs
            .insert("left".into(), PressureBc::FixedValue { value: p_in });
        spec.pressure_bcs
            .insert("right".into(), PressureBc::FixedValue { value: 0.0 });
        spec.pressure_bcs
            .insert("bottom".into(), PressureBc::ZeroGradient);
        spec.pressure_bcs
            .insert("top".into(), PressureBc::ZeroGradient);
        spec.pressure_bcs
            .insert("frontAndBack".into(), PressureBc::Empty);

        let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
        t_cur += res.final_time;

        let chunk_max_cont = res
            .history
            .iter()
            .map(|h| h.continuity_residual)
            .fold(0.0_f64, f64::max);
        max_step_cont = max_step_cont.max(chunk_max_cont);

        for c in 0..mesh.num_cells() {
            cur_u[c] = res.cell_velocity(c);
        }
        cur_p = res.pressure_slice().to_vec();

        let mut prof = Vec::with_capacity(ny + 2);
        prof.push(0.0);
        for iy in 0..ny {
            prof.push(cur_u[iy * nx + ix_mid][0]);
        }
        prof.push(0.0);

        let prof_ex: Vec<f64> = y_profile
            .iter()
            .map(|&y| transient_poiseuille_exact(y, t_cur, height, nu, grad_p_over_rho))
            .collect();

        let u_mid_comp = 0.5 * (cur_u[(ny / 2 - 1) * nx + ix_mid][0] + cur_u[(ny / 2) * nx + ix_mid][0]);
        let u_mid_ex = transient_poiseuille_exact(0.5 * height, t_cur, height, nu, grad_p_over_rho);

        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for c in 0..mesh.num_cells() {
            let y = mesh.cell_centers[c][1];
            let ue = (grad_p_over_rho / (2.0 * nu)) * y * (height - y);
            err_sq += (cur_u[c][0] - ue).powi(2) + cur_u[c][1].powi(2);
            ref_sq += ue * ue;
        }
        let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;

        times.push(t_cur);
        u_profiles.push(prof);
        u_profiles_exact.push(prof_ex);
        centerline_u_comp.push(u_mid_comp);
        centerline_u_exact.push(u_mid_ex);
        cont_residuals.push(chunk_max_cont);
        l2_vs_steady_pct.push(rel_l2_pct);
    }

    let final_rel_l2_pct = *l2_vs_steady_pct.last().unwrap();
    assert_eq!(times.len(), 30, "Expected 30 PISO startup snapshots");
    assert!(
        final_rel_l2_pct < 0.5,
        "Transient PISO final L2 vs steady Poiseuille {final_rel_l2_pct:.4}% >= 0.5%"
    );
    assert!(
        max_step_cont < 1e-12,
        "Transient PISO max continuity residual {max_step_cont:.3e} >= 1e-12"
    );

    json!({
        "nx": nx,
        "ny": ny,
        "length": length,
        "height": height,
        "nu": nu,
        "p_in": p_in,
        "dt": dt,
        "total_piso_steps": n_chunks * steps_per_chunk,
        "num_snapshots": times.len(),
        "final_time": t_cur,
        "final_rel_l2_pct": final_rel_l2_pct,
        "max_continuity_residual": max_step_cont,
        "y_profile": y_profile,
        "u_exact_steady": u_exact_steady,
        "times": times,
        "u_profiles": u_profiles,
        "u_profiles_exact": u_profiles_exact,
        "centerline_u_comp": centerline_u_comp,
        "centerline_u_exact": centerline_u_exact,
        "cont_residuals": cont_residuals,
        "l2_vs_steady_pct": l2_vs_steady_pct
    })
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let cavity_3d = run_cavity_3d();
    let poiseuille_3d = run_poiseuille_3d();
    let piso_startup = run_transient_piso_startup();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 20: 3D FVM Cubic Cavity, 3D Poiseuille & Transient PISO Startup ===");
    println!(
        "Model:     3D Cubic Cavity (12x12x12=1728 cells, Re=100) + 3D Poiseuille (8x16x4) + 2D PISO Startup (30 snapshots)"
    );
    println!(
        "Computed:  3D Cavity iters={}, cont={:.2e}, u_min(0.5,y,0.5)={:.4}, z-sym={:.2e} | 3D Poiseuille L2={:.3}% | PISO L2={:.3}% (max_cont={:.2e})",
        cavity_3d["iterations"],
        cavity_3d["continuity_residual"].as_f64().unwrap(),
        cavity_3d["u_min_centerline"].as_f64().unwrap(),
        cavity_3d["max_z_symmetry_err"].as_f64().unwrap(),
        poiseuille_3d["u_l2_rel_pct"].as_f64().unwrap(),
        piso_startup["final_rel_l2_pct"].as_f64().unwrap(),
        piso_startup["max_continuity_residual"].as_f64().unwrap(),
    );
    println!(
        "Reference: 2D Ghia Re=100 u_min=-0.2109 (3D sidewall damping) + Exact 3D/Transient Poiseuille parabola | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = json!({
            "example": "ex20_fvm_3d_cavity_pipe",
            "title": "3D FVM: Cubic Lid-Driven Cavity (Re=100), 3D Poiseuille & Transient PISO Startup",
            "category": "FVM",
            "is_3d": true,
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "3D Cubic Cavity (12x12x12 SIMPLE+Rhie-Chow) + 3D Poiseuille (8x16x4) + 2D PISO Startup (30 frames)",
                "computed": format!(
                    "Cavity cont={:.2e}, 3D Poiseuille L2={:.3}%, PISO L2={:.3}% (max_cont={:.2e})",
                    cavity_3d["continuity_residual"].as_f64().unwrap(),
                    poiseuille_3d["u_l2_rel_pct"].as_f64().unwrap(),
                    piso_startup["final_rel_l2_pct"].as_f64().unwrap(),
                    piso_startup["max_continuity_residual"].as_f64().unwrap(),
                ),
                "reference": "2D Ghia (1982) Re=100 + exact 3D Poiseuille & transient Fourier startup series"
            },
            "metrics": {
                "cavity_3d_cells": cavity_3d["num_cells"],
                "cavity_3d_iters": cavity_3d["iterations"],
                "cavity_3d_cont_res": cavity_3d["continuity_residual"],
                "cavity_3d_u_min": cavity_3d["u_min_centerline"],
                "cavity_3d_z_sym_err": cavity_3d["max_z_symmetry_err"],
                "poiseuille_3d_u_l2_pct": poiseuille_3d["u_l2_rel_pct"],
                "piso_snapshots": piso_startup["num_snapshots"],
                "piso_final_l2_pct": piso_startup["final_rel_l2_pct"],
                "piso_max_cont": piso_startup["max_continuity_residual"]
            },
            "plot_data": {
                "cavity_3d": cavity_3d,
                "poiseuille_3d": poiseuille_3d,
                "piso_startup": piso_startup
            }
        });
        write_json(&path, &payload);
    }
}
