//! Example 21: 3D FDM Transient Heat Diffusion (Crank-Nicolson, Single L2 `faer_llt` Factor
//! Reuse across 24 Steps) & 3D Poisson 2nd-Order Convergence (`n = 9, 13, 17`).
//!
//! Demonstrates 3D structured finite-difference solvers reusing L2 `plugin-solvers`:
//! 1. **Part A (3D Transient Heat Diffusion on `StructuredGrid3D`, `15x15x15` = 3,375 interior nodes)**:
//!    - Solves `du/dt = alpha * Delta u` on `[0, 1]^3` with homogeneous Dirichlet BCs via
//!      Crank-Nicolson (`theta = 0.5`), factorizing `(I + 0.5*dt*alpha*(-Delta_h))` ONCE with
//!      L2 `faer_llt` and reusing the Cholesky factor across all `24` time steps (`25` frames).
//!    - Verified against exact `u(x,y,z,t) = exp(-3*pi^2*alpha*t)*sin(pi*x)*sin(pi*y)*sin(pi*z)`
//!      (`< 0.5%` relative L2 error) and cross-checked against `plugin_fdm::solve_heat_3d` (`< 1e-13`).
//! 2. **Part B (3D Poisson Refinement Convergence, `n = 9, 13, 17`)**:
//!    - Solves `-Delta u = f` on `StructuredGrid3D` via `solve_poisson_3d` with L2 `PCG + SA-AMG`,
//!      verifying exact 2nd-order convergence rate `>= 1.95`!
//!
//! Run:
//!   `cargo run --release --locked -p benchmarks --example ex21_fdm_3d_heat_poisson`
//!   `cargo run --release --locked -p benchmarks --example ex21_fdm_3d_heat_poisson -- --json /tmp/ex21.json`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::{linear_backward_error, LinearOperator};
use plugin_fdm::{
    assemble_helmholtz_3d, assemble_laplacian_3d, solve_heat_3d, solve_poisson_3d, AxisBoundary,
    FdmLinearSolver, GridLayout, StencilOrder, StructuredGrid3D, TimeScheme,
};
use plugin_solvers::{solvers, SolverOptions, SOLVER_FAER_LLT_ID};
use serde_json::json;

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

fn run_heat_3d_crank_nicolson() -> serde_json::Value {
    let n = 15usize;
    let alpha = 0.05_f64;
    let steps = 24usize;
    let t_end = 0.60_f64;
    let dt = t_end / (steps as f64);

    let grid = StructuredGrid3D::try_new(
        n,
        n,
        n,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1,
        GridLayout::NodeInterior,
        AxisBoundary::dirichlet(0.0, 0.0),
        AxisBoundary::dirichlet(0.0, 0.0),
        AxisBoundary::dirichlet(0.0, 0.0),
    )
    .unwrap();
    let total = grid.len();
    let exact_fn = |x: f64, y: f64, z: f64, t: f64| -> f64 {
        (-3.0 * PI * PI * alpha * t).exp() * (PI * x).sin() * (PI * y).sin() * (PI * z).sin()
    };

    let mut u0 = vec![0.0_f64; total];
    for k in 0..n {
        let z = grid.z(k);
        for j in 0..n {
            let y = grid.y(j);
            for i in 0..n {
                let x = grid.x(i);
                u0[grid.idx(i, j, k)] = exact_fn(x, y, z, 0.0);
            }
        }
    }

    // Assemble SPD Crank-Nicolson LHS (I + 0.5*dt*alpha*(-Delta)) and -Delta once
    let beta_lhs = 0.5 * dt * alpha;
    let no_dir: Option<&fn(f64, f64, f64) -> f64> = None;
    let sys_lhs = assemble_helmholtz_3d(
        &grid,
        1.0,
        beta_lhs,
        StencilOrder::Second,
        no_dir,
        MatrixStorage::SymmetricLower,
    )
    .unwrap();
    let sys_lap =
        assemble_laplacian_3d(&grid, StencilOrder::Second, MatrixStorage::SymmetricLower).unwrap();

    // Factorize ONCE via L2 faer_llt and reuse NumericFactor across all 24 steps
    let versions = VersionChain::new();
    let llt = solvers()
        .direct(SOLVER_FAER_LLT_ID, SolverOptions::new(true, 1))
        .unwrap();
    let sym = llt
        .analyze(&sys_lhs.matrix.pattern(), versions.pattern)
        .unwrap();
    let numeric = llt
        .factorize(sym.as_ref(), &sys_lhs.matrix, versions.numeric)
        .unwrap();

    let mid = n / 2; // index 7 -> x=y=z=0.5 exactly on 15-node interior grid (h = 1/16)
    let mid_idx = grid.idx(mid, mid, mid);

    let extract_midplane = |u: &[f64]| -> Vec<Vec<f64>> {
        let mut plane = vec![vec![0.0_f64; n]; n];
        for j in 0..n {
            for i in 0..n {
                plane[j][i] = u[grid.idx(i, j, mid)];
            }
        }
        plane
    };

    let mut times = Vec::with_capacity(steps + 1);
    let mut frames_3d: Vec<Vec<f64>> = Vec::with_capacity(steps + 1);
    let mut midplane_z_frames: Vec<Vec<Vec<f64>>> = Vec::with_capacity(steps + 1);
    let mut center_computed = Vec::with_capacity(steps + 1);
    let mut center_exact = Vec::with_capacity(steps + 1);
    let mut l2_rel_pct_hist = Vec::with_capacity(steps + 1);

    times.push(0.0);
    frames_3d.push(u0.clone());
    midplane_z_frames.push(extract_midplane(&u0));
    center_computed.push(u0[mid_idx]);
    center_exact.push(exact_fn(0.5, 0.5, 0.5, 0.0));
    l2_rel_pct_hist.push(0.0);

    let mut u = u0.clone();
    let mut u_next = vec![0.0_f64; total];
    let mut lu = vec![0.0_f64; total];
    let mut rhs = vec![0.0_f64; total];
    let mut max_berr = 0.0_f64;

    for step in 1..=steps {
        let t = (step as f64) * dt;
        sys_lap.matrix.apply(&u, &mut lu).unwrap();
        for idx in 0..total {
            rhs[idx] = u[idx] - beta_lhs * lu[idx] + beta_lhs * sys_lap.rhs_bc[idx]
                + sys_lhs.rhs_bc[idx];
        }
        numeric.solve(&rhs, &mut u_next).unwrap();
        let berr = linear_backward_error(&sys_lhs.matrix, &u_next, &rhs).unwrap();
        max_berr = max_berr.max(berr);
        std::mem::swap(&mut u, &mut u_next);

        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for k in 0..n {
            let z = grid.z(k);
            for j in 0..n {
                let y = grid.y(j);
                for i in 0..n {
                    let x = grid.x(i);
                    let idx = grid.idx(i, j, k);
                    let ex = exact_fn(x, y, z, t);
                    err_sq += (u[idx] - ex).powi(2);
                    ref_sq += ex * ex;
                }
            }
        }
        let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;

        times.push(t);
        frames_3d.push(u.clone());
        midplane_z_frames.push(extract_midplane(&u));
        center_computed.push(u[mid_idx]);
        center_exact.push(exact_fn(0.5, 0.5, 0.5, t));
        l2_rel_pct_hist.push(rel_l2_pct);
    }

    // Cross-check final frame against plugin_fdm::solve_heat_3d
    let direct_check = solve_heat_3d(
        &grid,
        &u0,
        alpha,
        dt,
        steps,
        TimeScheme::CrankNicolson,
        StencilOrder::Second,
        &FdmLinearSolver::FaerLlt,
    )
    .unwrap();
    let max_api_diff = u
        .iter()
        .zip(direct_check.values().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_api_diff < 1e-13,
        "Manual factor-reuse loop differed from solve_heat_3d by {max_api_diff:.3e}"
    );

    let final_l2_rel_pct = *l2_rel_pct_hist.last().unwrap();
    assert_eq!(frames_3d.len(), 25, "Expected 25 frames");
    assert!(
        final_l2_rel_pct < 0.5,
        "3D FDM Crank-Nicolson final L2 error {final_l2_rel_pct:.4}% >= 0.5%"
    );

    let x_axis: Vec<f64> = (0..n).map(|i| grid.x(i)).collect();
    let y_axis: Vec<f64> = (0..n).map(|j| grid.y(j)).collect();
    let z_axis: Vec<f64> = (0..n).map(|k| grid.z(k)).collect();

    json!({
        "nx": n,
        "ny": n,
        "nz": n,
        "num_unknowns": total,
        "h": grid.dx(),
        "alpha": alpha,
        "dt": dt,
        "steps": steps,
        "num_frames": frames_3d.len(),
        "t_end": t_end,
        "solver_id": SOLVER_FAER_LLT_ID,
        "factorizations": 1,
        "max_backward_error": max_berr,
        "final_l2_rel_pct": final_l2_rel_pct,
        "api_crosscheck_diff": max_api_diff,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "z_axis": z_axis,
        "times": times,
        "center_computed": center_computed,
        "center_exact": center_exact,
        "l2_rel_pct_history": l2_rel_pct_hist,
        "midplane_z_frames": midplane_z_frames,
        "frames_3d": frames_3d
    })
}

fn run_poisson_3d_convergence() -> serde_json::Value {
    let u_exact = |x: f64, y: f64, z: f64| -> f64 {
        (PI * x).sin() * (PI * y).sin() * (PI * z).sin()
            + 0.25 * (2.0 * PI * x).sin() * (PI * y).sin() * (PI * z).sin()
    };
    let rhs_fn = |x: f64, y: f64, z: f64| -> f64 {
        3.0 * PI * PI * (PI * x).sin() * (PI * y).sin() * (PI * z).sin()
            + 0.25 * 6.0 * PI * PI * (2.0 * PI * x).sin() * (PI * y).sin() * (PI * z).sin()
    };

    let sizes = [9usize, 13, 17];
    let mut h_vals = Vec::with_capacity(sizes.len());
    let mut unknowns = Vec::with_capacity(sizes.len());
    let mut l2_errors = Vec::with_capacity(sizes.len());
    let mut linf_errors = Vec::with_capacity(sizes.len());
    let mut pcg_iters = Vec::with_capacity(sizes.len());

    let mut finest_x = Vec::new();
    let mut finest_y = Vec::new();
    let mut finest_z = Vec::new();
    let mut finest_u_midplane = Vec::new();
    let mut finest_exact_midplane = Vec::new();

    for &n in &sizes {
        let grid = StructuredGrid3D::try_new(
            n,
            n,
            n,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1,
            GridLayout::NodeInterior,
            AxisBoundary::dirichlet(0.0, 0.0),
            AxisBoundary::dirichlet(0.0, 0.0),
            AxisBoundary::dirichlet(0.0, 0.0),
        )
        .unwrap();
        let h = grid.dx();
        let mut rhs = vec![0.0_f64; grid.len()];
        let mut ex = vec![0.0_f64; grid.len()];
        for k in 0..n {
            let z = grid.z(k);
            for j in 0..n {
                let y = grid.y(j);
                for i in 0..n {
                    let x = grid.x(i);
                    let idx = grid.idx(i, j, k);
                    rhs[idx] = rhs_fn(x, y, z);
                    ex[idx] = u_exact(x, y, z);
                }
            }
        }

        let no_dir: Option<&fn(f64, f64, f64) -> f64> = None;
        let res = solve_poisson_3d(
            &grid,
            &rhs,
            StencilOrder::Second,
            no_dir,
            &FdmLinearSolver::PcgAmg {
                tol: 1e-12,
                max_iters: 200,
            },
        )
        .unwrap();

        let mut sq = 0.0_f64;
        let mut linf = 0.0_f64;
        let cell_vol = h * h * h;
        for idx in 0..grid.len() {
            let d = (res.values()[idx] - ex[idx]).abs();
            sq += d * d * cell_vol;
            linf = linf.max(d);
        }
        h_vals.push(h);
        unknowns.push(grid.len());
        l2_errors.push(sq.sqrt());
        linf_errors.push(linf);
        pcg_iters.push(res.iterations.unwrap_or(0));

        if n == 17 {
            let mid = n / 2;
            finest_x = (0..n).map(|i| grid.x(i)).collect();
            finest_y = (0..n).map(|j| grid.y(j)).collect();
            finest_z = (0..n).map(|k| grid.z(k)).collect();
            let mut u_plane = vec![vec![0.0_f64; n]; n];
            let mut e_plane = vec![vec![0.0_f64; n]; n];
            for j in 0..n {
                for i in 0..n {
                    let idx = grid.idx(i, j, mid);
                    u_plane[j][i] = res.values()[idx];
                    e_plane[j][i] = ex[idx];
                }
            }
            finest_u_midplane = u_plane;
            finest_exact_midplane = e_plane;
        }
    }

    // Exact log-log slopes using true grid spacing h = 1/(n+1)
    let rate_l2_01 = (l2_errors[0] / l2_errors[1]).ln() / (h_vals[0] / h_vals[1]).ln();
    let rate_l2_12 = (l2_errors[1] / l2_errors[2]).ln() / (h_vals[1] / h_vals[2]).ln();
    let rate_linf_12 = (linf_errors[1] / linf_errors[2]).ln() / (h_vals[1] / h_vals[2]).ln();
    assert!(
        rate_l2_12 >= 1.95,
        "3D Poisson 2nd-order L2 rate {rate_l2_12:.4} < 1.95"
    );

    json!({
        "sizes": sizes,
        "unknowns": unknowns,
        "h": h_vals,
        "l2_errors": l2_errors,
        "linf_errors": linf_errors,
        "pcg_amg_iters": pcg_iters,
        "rate_l2_9_to_13": rate_l2_01,
        "rate_l2_13_to_17": rate_l2_12,
        "rate_linf_13_to_17": rate_linf_12,
        "finest_n": 17,
        "finest_x": finest_x,
        "finest_y": finest_y,
        "finest_z": finest_z,
        "finest_u_midplane": finest_u_midplane,
        "finest_exact_midplane": finest_exact_midplane
    })
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let heat_3d = run_heat_3d_crank_nicolson();
    let poisson_3d = run_poisson_3d_convergence();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let pcg_iters_vec: Vec<u64> = poisson_3d["pcg_amg_iters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    println!("=== Example 21: 3D FDM Transient Heat (Crank-Nicolson) & 3D Poisson Convergence ===");
    println!(
        "Model:     3D Heat Diffusion (15x15x15=3375 nodes, 24 CN steps, 1 faer_llt factor) + 3D Poisson (n=9,13,17, PCG+SA-AMG)"
    );
    println!(
        "Computed:  3D Heat u_center(t_end)={:.5} (exact {:.5}), L2={:.4}% (25 frames) | 3D Poisson L2_17={:.3e}, PCG+AMG iters={pcg_iters_vec:?}",
        heat_3d["center_computed"].as_array().unwrap().last().unwrap().as_f64().unwrap(),
        heat_3d["center_exact"].as_array().unwrap().last().unwrap().as_f64().unwrap(),
        heat_3d["final_l2_rel_pct"].as_f64().unwrap(),
        poisson_3d["l2_errors"][2].as_f64().unwrap(),
    );
    println!(
        "Reference: Exact exp(-3*pi^2*alpha*t) decay (<0.5% L2) | 3D Poisson O(h^2) rate={:.3} (Linf rate={:.3}, >=1.95) | runtime={elapsed_ms:.1} ms",
        poisson_3d["rate_l2_13_to_17"].as_f64().unwrap(),
        poisson_3d["rate_linf_13_to_17"].as_f64().unwrap()
    );

    if let Some(path) = json_out {
        let payload = json!({
            "example": "ex21_fdm_3d_heat_poisson",
            "title": "3D FDM: Transient Heat Diffusion (Crank-Nicolson) & 3D Poisson Convergence",
            "category": "FDM",
            "is_3d": true,
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "3D Crank-Nicolson Heat (15x15x15, 25 frames, single faer_llt factor) + 3D Poisson (n=9,13,17, PCG+SA-AMG)",
                "computed": format!(
                    "3D Heat L2={:.3}% (1 factor / 24 steps), 3D Poisson O(h^{:.2})",
                    heat_3d["final_l2_rel_pct"].as_f64().unwrap(),
                    poisson_3d["rate_l2_13_to_17"].as_f64().unwrap()
                ),
                "reference": "Exact 3D eigenmode decay exp(-3*pi^2*alpha*t)*sin(pi*x)*sin(pi*y)*sin(pi*z) & O(h^2) convergence"
            },
            "metrics": {
                "heat_3d_unknowns": heat_3d["num_unknowns"],
                "heat_3d_frames": heat_3d["num_frames"],
                "heat_3d_factorizations": heat_3d["factorizations"],
                "heat_3d_final_l2_rel_pct": heat_3d["final_l2_rel_pct"],
                "heat_3d_max_berr": heat_3d["max_backward_error"],
                "poisson_3d_rate_l2_9_to_13": poisson_3d["rate_l2_9_to_13"],
                "poisson_3d_rate_l2_13_to_17": poisson_3d["rate_l2_13_to_17"],
                "poisson_3d_rate_linf_13_to_17": poisson_3d["rate_linf_13_to_17"],
                "poisson_3d_l2_17": poisson_3d["l2_errors"][2]
            },
            "plot_data": {
                "heat_3d": heat_3d,
                "poisson_3d": poisson_3d
            }
        });
        write_json(&path, &payload);
    }
}
