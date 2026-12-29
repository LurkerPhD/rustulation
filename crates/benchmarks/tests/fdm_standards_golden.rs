//! PETSc DMDA / Clawpack De Facto Standard Golden Verification Suite for `plugin-fdm`:
//!
//! 1. 1D Sod Shock Tube (Exact Analytical Toro Riemann Solution, gamma=1.4, t=0.2):
//!    WENO5-JS + HLL + SSPRK3 on N=200 and N=400 cells, verifying L1 density error < 1.5%,
//!    crisp shock & contact capturing, and strict positivity (zero NaN/negative rho or p).
//! 2. 2D Heat Diffusion (Crank-Nicolson via L2 `faer_llt` & `PCG + SA-AMG`):
//!    matches analytical u(x,y,t) = exp(-2 pi^2 alpha t) sin(pi x) sin(pi y) and proves
//!    2nd-order O(h^2 + dt^2) convergence rate >= 1.9 on joint grid/time refinement.
//! 3. 2D Poisson 4th-Order vs 2nd-Order Stencil:
//!    proves 4th-order O(h^4) convergence rate >= 3.8 vs 2nd-order >= 1.95 on a smooth
//!    manufactured solution with spatially-varying Dirichlet BCs.
//! 4. 1D Viscous Burgers Traveling Wave:
//!    matches exact analytical tanh viscous shock profile with L2 error < 1e-3.

use std::f64::consts::PI;

use kernel::operator::{MicroPipeline, OperatorRegistry, PipelineStep};
use kernel::session::CancellationToken;
use kernel::state_bag::StateBag;
use plugin_fdm::{
    burgers_traveling_wave_exact, exact_riemann_1d, register_fdm_operators, sod_shock_tube_ic,
    solve_burgers_1d, solve_euler_1d, solve_heat_2d, solve_poisson_2d, AxisBoundary,
    Burgers1DConfig, Euler1DConfig, Euler1DPrimitive, EulerReconstruction, FdmLinearSolver,
    FluxScheme, GridLayout, StencilOrder, StructuredGrid1D, StructuredGrid2D, TimeScheme,
    OP_FDM_EULER_WENO5, OP_FDM_HEAT_CRANK_NICOLSON, OP_FDM_POISSON,
};
use serde_json::json;

#[test]
fn golden_1_sod_shock_tube_weno5_hll_ssprk3_matches_exact_riemann() {
    let gamma = 1.4;
    let t_end = 0.2;
    let x0 = 0.5;
    let left = Euler1DPrimitive::new(1.0, 0.0, 1.0);
    let right = Euler1DPrimitive::new(0.125, 0.0, 0.1);

    // Run both N=200 and N=400 to confirm < 1.5% L1 density error and monotonic mesh refinement
    let mut l1_rho_errors = Vec::new();
    for nx in [200usize, 400] {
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
        assert!((res.final_time - t_end).abs() < 1e-12);

        let rho = res.rho_slice();
        let vel = res.velocity_slice();
        let prs = res.pressure_slice();

        let dx = grid.dx();
        let mut l1_rho = 0.0;
        let mut l1_rho_norm = 0.0;
        let mut l1_vel = 0.0;
        let mut l1_prs = 0.0;
        for i in 0..nx {
            assert!(rho[i].is_finite() && rho[i] > 0.0, "invalid rho at {i}");
            assert!(vel[i].is_finite(), "invalid u at {i}");
            assert!(prs[i].is_finite() && prs[i] > 0.0, "invalid p at {i}");

            let ex = exact_riemann_1d(left, right, gamma, x0, grid.x(i), t_end);
            l1_rho += (rho[i] - ex.rho).abs() * dx;
            l1_rho_norm += ex.rho.abs() * dx;
            l1_vel += (vel[i] - ex.u).abs() * dx;
            l1_prs += (prs[i] - ex.p).abs() * dx;
        }
        let rel_l1_rho = l1_rho / l1_rho_norm;
        println!(
            "[Sod WENO5+HLL N={nx}] steps={} rel_L1_rho={:.4}% abs_L1_rho={:.5} L1_u={:.5} L1_p={:.5}",
            res.steps,
            rel_l1_rho * 100.0,
            l1_rho,
            l1_vel,
            l1_prs
        );
        assert!(
            rel_l1_rho < 0.015,
            "Sod N={nx} relative L1 density error {:.4}% exceeded 1.5%",
            rel_l1_rho * 100.0
        );
        assert!(l1_prs < 0.01, "Sod N={nx} L1 pressure error {l1_prs:.5} too large");
        assert!(l1_vel < 0.03, "Sod N={nx} L1 velocity error {l1_vel:.5} too large");

        // Verify crisp shock & contact plateaus at known self-similar locations:
        // Post-rarefaction plateau x=0.58 (exact rho*L ~ 0.42632, p* ~ 0.30313)
        let idx_star_l = ((0.58 / dx) as usize).min(nx - 1);
        let ex_star_l = exact_riemann_1d(left, right, gamma, x0, grid.x(idx_star_l), t_end);
        assert!(
            (rho[idx_star_l] - ex_star_l.rho).abs() < 0.015,
            "Sod N={nx} left star plateau rho={} vs exact {}",
            rho[idx_star_l],
            ex_star_l.rho
        );
        // Post-shock plateau x=0.77 (exact rho*R ~ 0.26557, u* ~ 0.92745, p* ~ 0.30313)
        let idx_star_r = ((0.77 / dx) as usize).min(nx - 1);
        let ex_star_r = exact_riemann_1d(left, right, gamma, x0, grid.x(idx_star_r), t_end);
        assert!(
            (rho[idx_star_r] - ex_star_r.rho).abs() < 0.015,
            "Sod N={nx} right star plateau rho={} vs exact {}",
            rho[idx_star_r],
            ex_star_r.rho
        );
        assert!(
            (prs[idx_star_r] - ex_star_r.p).abs() < 0.015,
            "Sod N={nx} right star plateau p={} vs exact {}",
            prs[idx_star_r],
            ex_star_r.p
        );
        // Undisturbed right state ahead of shock (x = 0.92, shock is at ~0.8504)
        let idx_ahead = ((0.92 / dx) as usize).min(nx - 1);
        assert!((rho[idx_ahead] - 0.125).abs() < 1e-6);

        l1_rho_errors.push(rel_l1_rho);
    }

    assert!(
        l1_rho_errors[1] < l1_rho_errors[0],
        "Mesh refinement should reduce Sod L1 error: N=200 {:.4}% vs N=400 {:.4}%",
        l1_rho_errors[0] * 100.0,
        l1_rho_errors[1] * 100.0
    );

    // Also verify Rusanov flux variant on N=200
    let grid200 = StructuredGrid1D::try_new(
        200,
        0.0,
        1.0,
        3,
        GridLayout::CellCentered,
        AxisBoundary::zero_gradient(),
    )
    .unwrap();
    let ic = sod_shock_tube_ic(&grid200, x0);
    let rus_res = solve_euler_1d(
        &grid200,
        &ic,
        &Euler1DConfig {
            gamma,
            cfl: 0.45,
            t_end,
            flux: FluxScheme::Rusanov,
            reconstruction: EulerReconstruction::CharacteristicWeno5,
            max_steps: 50_000,
        },
    )
    .unwrap();
    let dx = grid200.dx();
    let mut l1_num = 0.0;
    let mut l1_den = 0.0;
    for i in 0..200 {
        let ex = exact_riemann_1d(left, right, gamma, x0, grid200.x(i), t_end);
        l1_num += (rus_res.rho_slice()[i] - ex.rho).abs() * dx;
        l1_den += ex.rho * dx;
    }
    let rel_rus = l1_num / l1_den;
    println!("[Sod WENO5+Rusanov N=200] rel_L1_rho={:.4}%", rel_rus * 100.0);
    assert!(rel_rus < 0.015, "Sod Rusanov rel L1 density error {:.4}% >= 1.5%", rel_rus * 100.0);
}

#[test]
fn golden_2_heat_2d_crank_nicolson_faer_llt_second_order_convergence() {
    let alpha = 0.1;
    let t_end = 0.25;
    let exact_fn = |x: f64, y: f64, t: f64| -> f64 {
        (-2.0 * PI * PI * alpha * t).exp() * (PI * x).sin() * (PI * y).sin()
    };

    // Refine h and dt together by factor 2: (n=15, steps=10), (n=31, steps=20), (n=63, steps=40)
    let configs = [(15usize, 10usize), (31, 20), (63, 40)];
    let mut l2_errors = Vec::new();
    let mut linf_errors = Vec::new();

    for (n, steps) in configs {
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
                let x = grid.x(i);
                u0[grid.idx(i, j)] = exact_fn(x, y, 0.0);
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
        assert_eq!(res.solver_id, "solver.faer_llt");
        assert!(res.max_backward_error < 1e-12);

        let vals = res.values();
        let h = grid.dx();
        let mut sq_sum = 0.0;
        let mut max_err = 0.0_f64;
        for j in 0..n {
            let y = grid.y(j);
            for i in 0..n {
                let x = grid.x(i);
                let diff = (vals[grid.idx(i, j)] - exact_fn(x, y, t_end)).abs();
                sq_sum += diff * diff * h * h;
                max_err = max_err.max(diff);
            }
        }
        let l2 = sq_sum.sqrt();
        println!(
            "[Heat2D CN faer_llt n={n} h={h:.5} dt={dt:.5}] L2={l2:.4e} Linf={max_err:.4e} berr={:.2e}",
            res.max_backward_error
        );
        l2_errors.push(l2);
        linf_errors.push(max_err);
    }

    let rate_l2_1 = (l2_errors[0] / l2_errors[1]).log2();
    let rate_l2_2 = (l2_errors[1] / l2_errors[2]).log2();
    let rate_linf_2 = (linf_errors[1] / linf_errors[2]).log2();
    println!(
        "[Heat2D CN convergence] L2 rates = ({rate_l2_1:.3}, {rate_l2_2:.3}), Linf rate = {rate_linf_2:.3}"
    );
    assert!(rate_l2_1 >= 1.9, "CN L2 rate 15->31 = {rate_l2_1:.3} < 1.9");
    assert!(rate_l2_2 >= 1.9, "CN L2 rate 31->63 = {rate_l2_2:.3} < 1.9");
    assert!(rate_linf_2 >= 1.9, "CN Linf rate 31->63 = {rate_linf_2:.3} < 1.9");
    assert!(linf_errors[2] < 5e-4, "Finest CN Linf = {:.3e}", linf_errors[2]);

    // Cross-check L2 PCG + SA-AMG produces identical Crank-Nicolson solution on n=31
    let g31 = StructuredGrid2D::try_new(
        31,
        31,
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
    let mut u0 = vec![0.0; g31.len()];
    for j in 0..31 {
        for i in 0..31 {
            u0[g31.idx(i, j)] = exact_fn(g31.x(i), g31.y(j), 0.0);
        }
    }
    let dt = t_end / 20.0;
    let res_llt = solve_heat_2d(
        &g31,
        &u0,
        alpha,
        dt,
        20,
        TimeScheme::CrankNicolson,
        StencilOrder::Second,
        &FdmLinearSolver::FaerLlt,
    )
    .unwrap();
    let res_amg = solve_heat_2d(
        &g31,
        &u0,
        alpha,
        dt,
        20,
        TimeScheme::CrankNicolson,
        StencilOrder::Second,
        &FdmLinearSolver::PcgAmg {
            tol: 1e-11,
            max_iters: 100,
        },
    )
    .unwrap();
    let max_diff = res_llt
        .values()
        .iter()
        .zip(res_amg.values())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-9,
        "PCG+SA-AMG disagreed with faer_llt on Heat2D CN by {max_diff:.3e}"
    );
}

#[test]
fn golden_3_poisson_2d_fourth_order_vs_second_order_convergence() {
    // Smooth non-homogeneous manufactured solution on [0, 1]^2:
    // u(x, y) = sin(pi x) sin(pi y) + 0.3 * sin(2 pi x) cos(pi y)
    // -Delta u = 2 pi^2 sin(pi x) sin(pi y) + 0.3 * 5 pi^2 sin(2 pi x) cos(pi y)
    let u_exact = |x: f64, y: f64| -> f64 {
        (PI * x).sin() * (PI * y).sin() + 0.3 * (2.0 * PI * x).sin() * (PI * y).cos()
    };
    let rhs_fn = |x: f64, y: f64| -> f64 {
        2.0 * PI * PI * (PI * x).sin() * (PI * y).sin()
            + 0.3 * 5.0 * PI * PI * (2.0 * PI * x).sin() * (PI * y).cos()
    };

    let sizes = [15usize, 31, 63];
    let mut err2_l2 = Vec::new();
    let mut err2_linf = Vec::new();
    let mut err4_l2 = Vec::new();
    let mut err4_linf = Vec::new();

    for n in sizes {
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

        // 2nd-order Poisson via SPD faer_llt
        let res2 = solve_poisson_2d(
            &grid,
            &rhs,
            StencilOrder::Second,
            Some(&u_exact),
            &FdmLinearSolver::FaerLlt,
        )
        .unwrap();
        assert_eq!(res2.solver_id, "solver.faer_llt");

        // 4th-order Poisson via faer_lu (exact O(h^4) interior 5-pt + boundary 6-pt stencil)
        let res4 = solve_poisson_2d(
            &grid,
            &rhs,
            StencilOrder::Fourth,
            Some(&u_exact),
            &FdmLinearSolver::FaerLu,
        )
        .unwrap();
        assert_eq!(res4.solver_id, "solver.faer_lu");

        let (mut sq2, mut inf2) = (0.0, 0.0_f64);
        let (mut sq4, mut inf4) = (0.0, 0.0_f64);
        for k in 0..grid.len() {
            let d2 = (res2.values()[k] - ex[k]).abs();
            let d4 = (res4.values()[k] - ex[k]).abs();
            sq2 += d2 * d2 * h * h;
            inf2 = inf2.max(d2);
            sq4 += d4 * d4 * h * h;
            inf4 = inf4.max(d4);
        }
        let l2_2 = sq2.sqrt();
        let l2_4 = sq4.sqrt();
        println!(
            "[Poisson2D n={n} h={h:.5}] O(h^2): L2={l2_2:.3e} Linf={inf2:.3e} | O(h^4): L2={l2_4:.3e} Linf={inf4:.3e}"
        );
        err2_l2.push(l2_2);
        err2_linf.push(inf2);
        err4_l2.push(l2_4);
        err4_linf.push(inf4);
    }

    let rate2_l2 = (err2_l2[1] / err2_l2[2]).log2();
    let rate2_linf = (err2_linf[1] / err2_linf[2]).log2();
    let rate4_l2 = (err4_l2[1] / err4_l2[2]).log2();
    let rate4_linf = (err4_linf[1] / err4_linf[2]).log2();
    println!(
        "[Poisson2D rates 31->63] 2nd-order: L2={rate2_l2:.3}, Linf={rate2_linf:.3} | 4th-order: L2={rate4_l2:.3}, Linf={rate4_linf:.3}"
    );

    assert!(rate2_l2 >= 1.95, "2nd-order Poisson L2 rate = {rate2_l2:.3} < 1.95");
    assert!(rate2_linf >= 1.95, "2nd-order Poisson Linf rate = {rate2_linf:.3} < 1.95");
    assert!(rate4_l2 >= 3.8, "4th-order Poisson L2 rate = {rate4_l2:.3} < 3.8");
    assert!(rate4_linf >= 3.8, "4th-order Poisson Linf rate = {rate4_linf:.3} < 3.8");
    assert!(
        err4_linf[2] < err2_linf[2] * 1e-3,
        "4th-order error {:.3e} should be >1000x smaller than 2nd-order {:.3e} at n=63",
        err4_linf[2],
        err2_linf[2]
    );
}

#[test]
fn golden_4_viscous_burgers_1d_traveling_wave_exact_tanh() {
    // Traveling viscous shock wave:
    // u(x, t) = u_mean - u_jump * tanh(u_jump * (x - x0 - u_mean * t) / (2 * nu))
    // With u_mean = 0.5, u_jump = 0.5 => u_L = 1.0, u_R = 0.0, shock speed c = 0.5.
    let u_mean = 0.5;
    let u_jump = 0.5;
    let x0 = 0.6;
    let nu = 0.02;
    let t_end = 0.5;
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
    let u0: Vec<f64> = (0..nx)
        .map(|i| burgers_traveling_wave_exact(grid.x(i), 0.0, u_mean, u_jump, x0, nu))
        .collect();

    let cfg = Burgers1DConfig {
        nu,
        cfl: 0.4,
        t_end,
        viscous_order: StencilOrder::Fourth,
        max_steps: 50_000,
    };
    let res = solve_burgers_1d(&grid, &u0, &cfg).unwrap();
    assert!((res.final_time - t_end).abs() < 1e-12);

    let dx = grid.dx();
    let vals = res.values();
    let mut sq_sum = 0.0;
    let mut linf = 0.0_f64;
    for i in 0..nx {
        let ex = burgers_traveling_wave_exact(grid.x(i), t_end, u_mean, u_jump, x0, nu);
        let diff = (vals[i] - ex).abs();
        sq_sum += diff * diff * dx;
        linf = linf.max(diff);
    }
    let l2 = sq_sum.sqrt();
    println!(
        "[Burgers1D Traveling Wave N={nx} nu={nu} t={t_end}] steps={} L2={l2:.4e} Linf={linf:.4e}",
        res.steps
    );
    assert!(l2 < 1e-3, "Burgers 1D L2 error {l2:.4e} >= 1e-3");
    assert!(linf < 2e-3, "Burgers 1D Linf error {linf:.4e} too large");
}

#[test]
fn golden_5_l1_micro_operators_end_to_end() {
    let mut registry = OperatorRegistry::with_core_builtins();
    register_fdm_operators(&mut registry).unwrap();

    let mut pipeline = MicroPipeline::new("fdm_standards_e2e");
    pipeline
        .push(
            PipelineStep::new("poisson4", OP_FDM_POISSON)
                .with_params(json!({ "nx": 15, "ny": 15, "order": "fourth" })),
        )
        .push(
            PipelineStep::new("heat_cn", OP_FDM_HEAT_CRANK_NICOLSON).with_params(json!({
                "nx": 15,
                "ny": 15,
                "diffusivity": 0.1,
                "dt": 0.01,
                "steps": 10
            })),
        )
        .push(
            PipelineStep::new("sod_euler", OP_FDM_EULER_WENO5)
                .with_params(json!({ "nx": 100, "t_end": 0.2 })),
        );

    let mut bag = StateBag::new();
    let cancel = CancellationToken::new();
    let outputs = pipeline.execute(&registry, &mut bag, &cancel).unwrap();

    assert!(outputs["poisson4"]["backward_error"].as_f64().unwrap() < 1e-12);
    assert!(outputs["heat_cn"]["max_backward_error"].as_f64().unwrap() < 1e-12);
    assert!(outputs["sod_euler"]["min_rho"].as_f64().unwrap() > 0.1);
    assert!(outputs["sod_euler"]["min_pressure"].as_f64().unwrap() > 0.05);
}
