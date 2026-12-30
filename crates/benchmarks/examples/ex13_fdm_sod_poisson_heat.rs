//! Example 13: High-Order FDM — 1D Sod Shock Tube (WENO5-JS + HLL + SSPRK3),
//! 2D Poisson 4th-Order vs 2nd-Order Convergence, 2D Heat Crank-Nicolson & 1D Viscous Burgers.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex13_fdm_sod_poisson_heat
//!   cargo run --release --locked -p benchmarks --example ex13_fdm_sod_poisson_heat -- --json /tmp/ex13.json

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use plugin_fdm::{
    burgers_traveling_wave_exact, exact_riemann_1d, sod_shock_tube_ic, solve_burgers_1d,
    solve_euler_1d, solve_heat_2d, solve_poisson_2d, AxisBoundary, Burgers1DConfig, Euler1DConfig,
    Euler1DPrimitive, EulerReconstruction, FdmLinearSolver, FluxScheme, GridLayout, StencilOrder,
    StructuredGrid1D, StructuredGrid2D, TimeScheme,
};
use serde_json::json;

fn parse_json_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn run_sod_shock_tube() -> serde_json::Value {
    let nx = 200usize;
    let gamma = 1.4_f64;
    let t_end = 0.2_f64;
    let x0 = 0.5_f64;
    let left = Euler1DPrimitive::new(1.0, 0.0, 1.0);
    let right = Euler1DPrimitive::new(0.125, 0.0, 0.1);

    let grid = StructuredGrid1D::try_new(
        nx,
        0.0,
        1.0,
        3,
        GridLayout::CellCentered,
        AxisBoundary::zero_gradient(),
    )
    .unwrap();
    let ic = sod_shock_tube_ic(&grid, x0);
    let cfg = Euler1DConfig {
        gamma,
        cfl: 0.45,
        t_end,
        flux: FluxScheme::Hll,
        reconstruction: EulerReconstruction::CharacteristicWeno5,
        max_steps: 50_000,
    };
    let res = solve_euler_1d(&grid, &ic, &cfg).unwrap();
    let dx = grid.dx();

    let rho_c = res.rho_slice().to_vec();
    let u_c = res.velocity_slice().to_vec();
    let p_c = res.pressure_slice().to_vec();

    let mut x = Vec::with_capacity(nx);
    let mut rho_ex = Vec::with_capacity(nx);
    let mut u_ex = Vec::with_capacity(nx);
    let mut p_ex = Vec::with_capacity(nx);
    let mut l1_rho = 0.0_f64;
    let mut l1_rho_norm = 0.0_f64;
    let mut l1_u = 0.0_f64;
    let mut l1_p = 0.0_f64;

    for i in 0..nx {
        let xi = grid.x(i);
        let ex = exact_riemann_1d(left, right, gamma, x0, xi, t_end);
        x.push(xi);
        rho_ex.push(ex.rho);
        u_ex.push(ex.u);
        p_ex.push(ex.p);
        l1_rho += (rho_c[i] - ex.rho).abs() * dx;
        l1_rho_norm += ex.rho.abs() * dx;
        l1_u += (u_c[i] - ex.u).abs() * dx;
        l1_p += (p_c[i] - ex.p).abs() * dx;
    }
    let rel_l1_rho_pct = (l1_rho / l1_rho_norm) * 100.0;
    assert!(rel_l1_rho_pct < 1.5);

    json!({
        "nx": nx,
        "gamma": gamma,
        "t_end": t_end,
        "steps": res.steps,
        "x": x,
        "rho_computed": rho_c,
        "rho_exact": rho_ex,
        "u_computed": u_c,
        "u_exact": u_ex,
        "p_computed": p_c,
        "p_exact": p_ex,
        "l1_rho": l1_rho,
        "rel_l1_rho_pct": rel_l1_rho_pct,
        "l1_u": l1_u,
        "l1_p": l1_p
    })
}

fn run_poisson_convergence() -> serde_json::Value {
    let u_exact = |x: f64, y: f64| -> f64 {
        (PI * x).sin() * (PI * y).sin() + 0.3 * (2.0 * PI * x).sin() * (PI * y).cos()
    };
    let rhs_fn = |x: f64, y: f64| -> f64 {
        2.0 * PI * PI * (PI * x).sin() * (PI * y).sin()
            + 0.3 * 5.0 * PI * PI * (2.0 * PI * x).sin() * (PI * y).cos()
    };

    let sizes = [15usize, 31, 63];
    let mut h_vals = Vec::with_capacity(sizes.len());
    let mut err_2nd_l2 = Vec::with_capacity(sizes.len());
    let mut err_2nd_linf = Vec::with_capacity(sizes.len());
    let mut err_4th_l2 = Vec::with_capacity(sizes.len());
    let mut err_4th_linf = Vec::with_capacity(sizes.len());

    let mut sample_x = Vec::new();
    let mut sample_y = Vec::new();
    let mut sample_u_4th = Vec::new();
    let mut sample_u_exact = Vec::new();

    for &n in &sizes {
        let grid = StructuredGrid2D::try_new(
            n,
            n,
            0.0,
            1.0,
            0.0,
            1.0,
            2,
            GridLayout::NodeInterior,
            AxisBoundary::dirichlet(0.0, 0.0),
            AxisBoundary::dirichlet(0.0, 0.0),
        )
        .unwrap();
        let h = grid.dx();
        let mut rhs = vec![0.0; grid.len()];
        let mut ex = vec![0.0; grid.len()];
        for j in 0..n {
            let y = grid.y(j);
            for i in 0..n {
                let x = grid.x(i);
                let idx = grid.idx(i, j);
                rhs[idx] = rhs_fn(x, y);
                ex[idx] = u_exact(x, y);
            }
        }

        let res2 = solve_poisson_2d(
            &grid,
            &rhs,
            StencilOrder::Second,
            Some(&u_exact),
            &FdmLinearSolver::FaerLlt,
        )
        .unwrap();
        let res4 = solve_poisson_2d(
            &grid,
            &rhs,
            StencilOrder::Fourth,
            Some(&u_exact),
            &FdmLinearSolver::FaerLu,
        )
        .unwrap();

        let (mut sq2, mut inf2) = (0.0_f64, 0.0_f64);
        let (mut sq4, mut inf4) = (0.0_f64, 0.0_f64);
        for k in 0..grid.len() {
            let d2 = (res2.values()[k] - ex[k]).abs();
            let d4 = (res4.values()[k] - ex[k]).abs();
            sq2 += d2 * d2 * h * h;
            inf2 = inf2.max(d2);
            sq4 += d4 * d4 * h * h;
            inf4 = inf4.max(d4);
        }
        h_vals.push(h);
        err_2nd_l2.push(sq2.sqrt());
        err_2nd_linf.push(inf2);
        err_4th_l2.push(sq4.sqrt());
        err_4th_linf.push(inf4);

        if n == 31 {
            sample_x = (0..n).map(|i| grid.x(i)).collect();
            sample_y = (0..n).map(|j| grid.y(j)).collect();
            let mut u4_grid = vec![vec![0.0; n]; n];
            let mut ex_grid = vec![vec![0.0; n]; n];
            for j in 0..n {
                for i in 0..n {
                    let idx = grid.idx(i, j);
                    u4_grid[j][i] = res4.values()[idx];
                    ex_grid[j][i] = ex[idx];
                }
            }
            sample_u_4th = u4_grid;
            sample_u_exact = ex_grid;
        }
    }

    let rate_2nd_l2 = (err_2nd_l2[1] / err_2nd_l2[2]).log2();
    let rate_2nd_linf = (err_2nd_linf[1] / err_2nd_linf[2]).log2();
    let rate_4th_l2 = (err_4th_l2[1] / err_4th_l2[2]).log2();
    let rate_4th_linf = (err_4th_linf[1] / err_4th_linf[2]).log2();
    assert!(rate_2nd_l2 >= 1.95 && rate_4th_l2 >= 3.8);

    json!({
        "sizes": sizes,
        "h": h_vals,
        "err_2nd": err_2nd_l2,
        "err_2nd_linf": err_2nd_linf,
        "err_4th": err_4th_l2,
        "err_4th_linf": err_4th_linf,
        "rate_2nd_l2": rate_2nd_l2,
        "rate_2nd_linf": rate_2nd_linf,
        "rate_4th_l2": rate_4th_l2,
        "rate_4th_linf": rate_4th_linf,
        "sample_n": 31,
        "sample_x": sample_x,
        "sample_y": sample_y,
        "sample_u_4th": sample_u_4th,
        "sample_u_exact": sample_u_exact
    })
}

fn run_heat_crank_nicolson() -> serde_json::Value {
    let alpha = 0.1_f64;
    let t_end = 0.25_f64;
    let exact_fn = |x: f64, y: f64, t: f64| -> f64 {
        (-2.0 * PI * PI * alpha * t).exp() * (PI * x).sin() * (PI * y).sin()
    };

    let configs = [(15usize, 10usize), (31, 20), (63, 40)];
    let mut sizes = Vec::new();
    let mut step_counts = Vec::new();
    let mut h_vals = Vec::new();
    let mut dt_vals = Vec::new();
    let mut l2_errors = Vec::new();
    let mut linf_errors = Vec::new();

    let mut sample_x = Vec::new();
    let mut sample_y = Vec::new();
    let mut sample_u_computed = Vec::new();
    let mut sample_u_exact = Vec::new();

    for &(n, steps) in &configs {
        let grid = StructuredGrid2D::try_new(
            n,
            n,
            0.0,
            1.0,
            0.0,
            1.0,
            2,
            GridLayout::NodeInterior,
            AxisBoundary::dirichlet(0.0, 0.0),
            AxisBoundary::dirichlet(0.0, 0.0),
        )
        .unwrap();
        let dt = t_end / (steps as f64);
        let mut u0 = vec![0.0; grid.len()];
        for j in 0..n {
            let y = grid.y(j);
            for i in 0..n {
                u0[grid.idx(i, j)] = exact_fn(grid.x(i), y, 0.0);
            }
        }
        let res = solve_heat_2d(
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

        let h = grid.dx();
        let mut sq_sum = 0.0_f64;
        let mut max_err = 0.0_f64;
        for j in 0..n {
            let y = grid.y(j);
            for i in 0..n {
                let x = grid.x(i);
                let diff = (res.values()[grid.idx(i, j)] - exact_fn(x, y, t_end)).abs();
                sq_sum += diff * diff * h * h;
                max_err = max_err.max(diff);
            }
        }
        sizes.push(n);
        step_counts.push(steps);
        h_vals.push(h);
        dt_vals.push(dt);
        l2_errors.push(sq_sum.sqrt());
        linf_errors.push(max_err);

        if n == 31 {
            sample_x = (0..n).map(|i| grid.x(i)).collect();
            sample_y = (0..n).map(|j| grid.y(j)).collect();
            let mut ug = vec![vec![0.0; n]; n];
            let mut eg = vec![vec![0.0; n]; n];
            for j in 0..n {
                let y = grid.y(j);
                for i in 0..n {
                    ug[j][i] = res.values()[grid.idx(i, j)];
                    eg[j][i] = exact_fn(grid.x(i), y, t_end);
                }
            }
            sample_u_computed = ug;
            sample_u_exact = eg;
        }
    }

    let rate_l2 = (l2_errors[1] / l2_errors[2]).log2();
    assert!(rate_l2 >= 1.9);

    json!({
        "alpha": alpha,
        "t_end": t_end,
        "sizes": sizes,
        "steps": step_counts,
        "h": h_vals,
        "dt": dt_vals,
        "l2_errors": l2_errors,
        "linf_errors": linf_errors,
        "rate_l2": rate_l2,
        "sample_n": 31,
        "sample_x": sample_x,
        "sample_y": sample_y,
        "sample_u_computed": sample_u_computed,
        "sample_u_exact": sample_u_exact
    })
}

fn run_viscous_burgers() -> serde_json::Value {
    let u_mean = 0.5_f64;
    let u_jump = 0.5_f64;
    let x0 = 0.6_f64;
    let nu = 0.02_f64;
    let t_end = 0.5_f64;
    let nx = 200usize;

    let grid = StructuredGrid1D::try_new(
        nx,
        0.0,
        2.0,
        3,
        GridLayout::CellCentered,
        AxisBoundary::dirichlet(1.0, 0.0),
    )
    .unwrap();
    let x: Vec<f64> = (0..nx).map(|i| grid.x(i)).collect();
    let u_initial: Vec<f64> = x
        .iter()
        .map(|&xi| burgers_traveling_wave_exact(xi, 0.0, u_mean, u_jump, x0, nu))
        .collect();

    let cfg = Burgers1DConfig {
        nu,
        cfl: 0.4,
        t_end,
        viscous_order: StencilOrder::Fourth,
        max_steps: 50_000,
    };
    let res = solve_burgers_1d(&grid, &u_initial, &cfg).unwrap();
    let u_computed = res.values().to_vec();
    let u_exact: Vec<f64> = x
        .iter()
        .map(|&xi| burgers_traveling_wave_exact(xi, t_end, u_mean, u_jump, x0, nu))
        .collect();

    let dx = grid.dx();
    let mut sq_sum = 0.0_f64;
    let mut linf = 0.0_f64;
    for i in 0..nx {
        let d = (u_computed[i] - u_exact[i]).abs();
        sq_sum += d * d * dx;
        linf = linf.max(d);
    }
    let l2_err = sq_sum.sqrt();
    assert!(l2_err < 1e-3);

    json!({
        "nx": nx,
        "nu": nu,
        "t_end": t_end,
        "steps": res.steps,
        "x": x,
        "u_initial": u_initial,
        "u_computed": u_computed,
        "u_exact": u_exact,
        "l2_err": l2_err,
        "linf_err": linf
    })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let sod = run_sod_shock_tube();
    let poisson = run_poisson_convergence();
    let heat = run_heat_crank_nicolson();
    let burgers = run_viscous_burgers();
    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 13: High-Order FDM (Sod WENO5, 4th-Order Poisson, Heat CN, Burgers) ===");
    println!(
        "  [1] 1D Sod Shock Tube (WENO5+HLL, N=200, t=0.2) : steps={}, rel_L1_rho={:.3}%, L1_p={:.4e}, L1_u={:.4e}",
        sod["steps"],
        sod["rel_l1_rho_pct"].as_f64().unwrap(),
        sod["l1_p"].as_f64().unwrap(),
        sod["l1_u"].as_f64().unwrap()
    );
    println!(
        "  [2] 2D Poisson Convergence (n=15,31,63)         : O(h^2) rate={:.3} | O(h^4) rate={:.3} (Linf_63={:.2e})",
        poisson["rate_2nd_l2"].as_f64().unwrap(),
        poisson["rate_4th_l2"].as_f64().unwrap(),
        poisson["err_4th_linf"][2].as_f64().unwrap()
    );
    println!(
        "  [3] 2D Heat Crank-Nicolson (faer_llt)           : O(h^2+dt^2) rate={:.3}, L2_63={:.3e}",
        heat["rate_l2"].as_f64().unwrap(),
        heat["l2_errors"][2].as_f64().unwrap()
    );
    println!(
        "  [4] 1D Viscous Burgers (N=200, 4th-order)       : steps={}, L2={:.3e}, Linf={:.3e}",
        burgers["steps"],
        burgers["l2_err"].as_f64().unwrap(),
        burgers["linf_err"].as_f64().unwrap()
    );
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex13_fdm_sod_poisson_heat",
            "title": "FDM: Sod WENO5-JS Shock Tube, 4th-Order Poisson, Heat CN & Burgers",
            "category": "FDM",
            "runtime_ms": runtime_ms,
            "summary": {
                "sod_rel_l1_rho_pct": sod["rel_l1_rho_pct"],
                "poisson_rate_2nd": poisson["rate_2nd_l2"],
                "poisson_rate_4th": poisson["rate_4th_l2"],
                "heat_cn_rate": heat["rate_l2"],
                "burgers_l2_err": burgers["l2_err"]
            },
            "plot_data": {
                "sod": sod,
                "poisson": poisson,
                "heat": heat,
                "burgers": burgers
            }
        });
        let p = Path::new(&out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).unwrap();
            }
        }
        fs::write(p, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        println!("  JSON written to: {out_path}");
    }
}
