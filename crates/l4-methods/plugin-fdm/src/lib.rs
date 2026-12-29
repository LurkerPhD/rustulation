//! Structured Finite Difference Method (FDM) engine plugin (`plugin-fdm`, PETSc DMDA / Clawpack standards).
//!
//! Reuses L1 `kernel` (`FieldBuffer`, `CscMatrix`, `StateArtifact`, `StateBag`, `OperatorRegistry`,
//! `WorkflowOperator`) and L2 `kits` / `plugin-solvers` (`faer_llt`, `faer_lu`, `PCG + SA-AMG`)
//! with ZERO dependency on `plugin-fem`, `plugin-fvm`, `plugin-mpm`, `deck`, `plugin-io`, or `control`.

pub mod euler;
pub mod grid;
pub mod implicit;
pub mod ops;
pub mod stencil;
pub mod weno;

use kernel::telemetry::DiagnosticError;

/// Error domain identifier for `plugin-fdm`.
pub const DOMAIN_FDM: &str = "plugin.fdm";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn fdm_error(code: impl Into<String>, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_FDM, code, message)
}

pub use euler::{
    burgers_traveling_wave_exact, exact_riemann_1d, sod_shock_tube_ic, solve_burgers_1d,
    solve_burgers_2d, solve_euler_1d, Burgers1DConfig, Burgers1DResult, Burgers2DConfig,
    Burgers2DResult, Euler1DConfig, Euler1DPrimitive, Euler1DResult, EulerReconstruction,
    FluxScheme,
};
pub use grid::{
    fill_ghosts_1d_slice, AxisBoundary, BoundaryCondition, GridLayout, StructuredGrid1D,
    StructuredGrid2D, StructuredGrid3D, MAX_GHOST_WIDTH, MIN_GHOST_WIDTH,
};
pub use implicit::{
    solve_heat_1d, solve_heat_2d, solve_heat_3d, solve_poisson_1d, solve_poisson_2d,
    solve_poisson_3d, FdmLinearSolver, HeatSolveResult, PoissonSolveResult, TimeScheme,
};
pub use ops::{
    register_fdm_operators, FdmEulerCaseArtifact, FdmEulerResultArtifact, FdmEulerWeno5Operator,
    FdmHeatCaseArtifact, FdmHeatCrankNicolsonOperator, FdmHeatResultArtifact,
    FdmPoissonCaseArtifact, FdmPoissonOperator, FdmPoissonResultArtifact, OP_FDM_EULER_WENO5,
    OP_FDM_HEAT_CRANK_NICOLSON, OP_FDM_POISSON, SLOT_FDM_EULER_CASE, SLOT_FDM_EULER_RESULT,
    SLOT_FDM_HEAT_CASE, SLOT_FDM_HEAT_RESULT, SLOT_FDM_POISSON_CASE, SLOT_FDM_POISSON_RESULT,
};
pub use stencil::{
    assemble_helmholtz_1d, assemble_helmholtz_2d, assemble_helmholtz_3d, assemble_laplacian_1d,
    assemble_laplacian_2d, assemble_laplacian_3d, divergence_2d, divergence_3d, gradient_1d,
    gradient_2d, gradient_3d, laplacian_1d, laplacian_2d, laplacian_3d, AssembledFdmSystem,
    StencilOrder,
};
pub use weno::{
    compute_cfl_dt, hll_flux_scalar, hll_flux_sys, rusanov_flux_scalar, rusanov_flux_sys,
    ssprk3_step_scalar, ssprk3_step_sys, weno5_js_left, weno5_js_left_eps, weno5_js_right,
    weno5_reconstruct_interfaces, WENO5_EPSILON,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::f64::consts::PI;

    use kernel::operator::{MicroPipeline, OperatorRegistry, PipelineStep};
    use kernel::session::CancellationToken;
    use kernel::state_bag::StateBag;
    use serde_json::json;

    use super::*;

    #[test]
    fn grid_ghosts_and_field_buffer_zero_copy() {
        let g1 = StructuredGrid1D::try_new(
            8,
            0.0,
            1.0,
            3,
            GridLayout::CellCentered,
            AxisBoundary::periodic(),
        )
        .unwrap();
        let data: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let padded = g1.pad_with_ghosts(&data).unwrap();
        assert_eq!(padded.len(), 14);
        assert_eq!(&padded[0..3], &[5.0, 6.0, 7.0]);
        assert_eq!(&padded[11..14], &[0.0, 1.0, 2.0]);

        let fb = g1.to_field_buffer("phi", None, data.clone()).unwrap();
        let view = g1.view_field_buffer(&fb).unwrap();
        assert_eq!(view, data.as_slice());
        assert_eq!(fb.meta().location.as_str(), "GridCell");
    }

    #[test]
    fn explicit_4th_order_stencils_2d_and_3d_accuracy() {
        // Periodic 2D smooth field: u = sin(2 pi x) * cos(2 pi y)
        let g2 = StructuredGrid2D::try_new(
            32,
            32,
            0.0,
            1.0,
            0.0,
            1.0,
            2,
            GridLayout::CellCentered,
            AxisBoundary::periodic(),
            AxisBoundary::periodic(),
        )
        .unwrap();
        let mut u = vec![0.0; g2.len()];
        let mut lap_exact = vec![0.0; g2.len()];
        let mut vx = vec![0.0; g2.len()];
        let mut vy = vec![0.0; g2.len()];
        let k = 2.0 * PI;
        for j in 0..g2.ny {
            let y = g2.y(j);
            for i in 0..g2.nx {
                let x = g2.x(i);
                let idx = g2.idx(i, j);
                u[idx] = (k * x).sin() * (k * y).cos();
                lap_exact[idx] = -2.0 * k * k * u[idx];
                vx[idx] = k * (k * x).cos() * (k * y).cos();
                vy[idx] = -k * (k * x).sin() * (k * y).sin();
            }
        }
        let lap2 = laplacian_2d(&g2, &u, StencilOrder::Second).unwrap();
        let lap4 = laplacian_2d(&g2, &u, StencilOrder::Fourth).unwrap();
        let err2 = lap2
            .iter()
            .zip(&lap_exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err4 = lap4
            .iter()
            .zip(&lap_exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err4 < err2 * 0.01, "4th-order {err4:.3e} should beat 2nd-order {err2:.3e}");

        let (gx, gy) = gradient_2d(&g2, &u, StencilOrder::Fourth).unwrap();
        let div = divergence_2d(&g2, &gx, &gy, StencilOrder::Fourth).unwrap();
        let div_err = div
            .iter()
            .zip(&lap_exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(div_err < 1e-2, "div(grad u) error too large: {div_err:.3e}");

        // 3D periodic Laplacian & divergence check (relative error + 4th-order refinement)
        let eval_3d_lap_err = |n: usize| {
            let g3 = StructuredGrid3D::try_new(
                n,
                n,
                n,
                0.0,
                1.0,
                0.0,
                1.0,
                0.0,
                1.0,
                2,
                GridLayout::CellCentered,
                AxisBoundary::periodic(),
                AxisBoundary::periodic(),
                AxisBoundary::periodic(),
            )
            .unwrap();
            let mut u3 = vec![0.0; g3.len()];
            let mut lap3_ex = vec![0.0; g3.len()];
            for kk in 0..g3.nz {
                let z = g3.z(kk);
                for j in 0..g3.ny {
                    let y = g3.y(j);
                    for i in 0..g3.nx {
                        let x = g3.x(i);
                        let idx = g3.idx(i, j, kk);
                        u3[idx] = (k * x).sin() * (k * y).sin() * (k * z).sin();
                        lap3_ex[idx] = -3.0 * k * k * u3[idx];
                    }
                }
            }
            let lap3 = laplacian_3d(&g3, &u3, StencilOrder::Fourth).unwrap();
            let l2_err3 = (lap3
                .iter()
                .zip(&lap3_ex)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / (g3.len() as f64))
                .sqrt();
            let (gx3, gy3, gz3) = gradient_3d(&g3, &u3, StencilOrder::Fourth).unwrap();
            let div3 = divergence_3d(&g3, &gx3, &gy3, &gz3, StencilOrder::Fourth).unwrap();
            let l2_div = (div3
                .iter()
                .zip(&lap3_ex)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / (g3.len() as f64))
                .sqrt();
            let scale = 3.0 * k * k;
            (l2_err3 / scale, l2_div / scale)
        };
        let (rel12, rel12_div) = eval_3d_lap_err(12);
        let (rel24, rel24_div) = eval_3d_lap_err(24);
        let rate3d = (rel12 / rel24).log2();
        let rate3d_div = (rel12_div / rel24_div).log2();
        assert!(rel12 < 1e-3, "3D 4th-order Laplacian rel L2 error {rel12:.3e}");
        assert!(rate3d > 3.95, "3D 4th-order Laplacian rate {rate3d:.3}");
        assert!(rate3d_div > 3.95, "3D 4th-order div(grad) rate {rate3d_div:.3}");
    }

    #[test]
    fn weno5_reconstructs_smooth_sin_at_fifth_order() {
        let mut errs = Vec::new();
        for n in [16usize, 32, 64] {
            let grid = StructuredGrid1D::try_new(
                n,
                0.0,
                1.0,
                3,
                GridLayout::CellCentered,
                AxisBoundary::periodic(),
            )
            .unwrap();
            let dx = grid.dx();
            let k = 2.0 * PI;
            // Exact cell averages of sin(2 pi x)
            let avg: Vec<f64> = (0..n)
                .map(|i| {
                    let x_l = grid.x(i) - 0.5 * dx;
                    let x_r = grid.x(i) + 0.5 * dx;
                    ((k * x_l).cos() - (k * x_r).cos()) / (k * dx)
                })
                .collect();
            let padded = grid.pad_with_ghosts(&avg).unwrap();
            let (ql, _qr) = weno5_reconstruct_interfaces(&padded, n, 3).unwrap();
            let mut max_err = 0.0_f64;
            for f in 0..=n {
                let xf = f as f64 * dx;
                let exact = (k * xf).sin();
                max_err = max_err.max((ql[f] - exact).abs());
            }
            errs.push(max_err);
        }
        let order = (errs[1] / errs[2]).log2();
        assert!(order > 4.8, "Expected WENO5 ~5th order, got {order:.3} (errs={errs:?})");
    }

    #[test]
    fn poisson_3d_pcg_amg_and_backward_euler_1d() {
        // 3D Poisson solved via PCG + SA-AMG
        let g3 = StructuredGrid3D::try_new(
            7,
            7,
            7,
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
        let mut rhs = vec![0.0; g3.len()];
        let mut exact = vec![0.0; g3.len()];
        for k in 0..g3.nz {
            let z = g3.z(k);
            for j in 0..g3.ny {
                let y = g3.y(j);
                for i in 0..g3.nx {
                    let x = g3.x(i);
                    let idx = g3.idx(i, j, k);
                    let u = (PI * x).sin() * (PI * y).sin() * (PI * z).sin();
                    exact[idx] = u;
                    rhs[idx] = 3.0 * PI * PI * u;
                }
            }
        }
        let no_dir: Option<&fn(f64, f64, f64) -> f64> = None;
        let res = solve_poisson_3d(
            &g3,
            &rhs,
            StencilOrder::Second,
            no_dir,
            &FdmLinearSolver::PcgAmg {
                tol: 1e-10,
                max_iters: 200,
            },
        )
        .unwrap();
        assert!(res.iterations.unwrap() < 30);
        let linf = res
            .values()
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(linf < 0.02, "3D Poisson Linf = {linf:.3e}");

        // 1D Backward Euler heat diffusion
        let g1 = StructuredGrid1D::try_new(
            31,
            0.0,
            1.0,
            1,
            GridLayout::NodeInterior,
            AxisBoundary::dirichlet(0.0, 0.0),
        )
        .unwrap();
        let u0: Vec<f64> = (0..g1.nx).map(|i| (PI * g1.x(i)).sin()).collect();
        let hres = solve_heat_1d(
            &g1,
            &u0,
            0.1,
            0.005,
            20,
            TimeScheme::BackwardEuler,
            StencilOrder::Second,
            &FdmLinearSolver::FaerLlt,
        )
        .unwrap();
        let decay = (-PI * PI * 0.1 * hres.final_time).exp();
        let err1 = hres
            .values()
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - decay * (PI * g1.x(i)).sin()).abs())
            .fold(0.0_f64, f64::max);
        assert!(err1 < 5e-3, "1D Backward Euler error = {err1:.3e}");
    }

    #[test]
    fn burgers_2d_viscous_decay_is_stable_and_accurate() {
        let g2 = StructuredGrid2D::try_new(
            24,
            24,
            0.0,
            1.0,
            0.0,
            1.0,
            3,
            GridLayout::CellCentered,
            AxisBoundary::periodic(),
            AxisBoundary::periodic(),
        )
        .unwrap();
        let k = 2.0 * PI;
        let mut u0 = vec![0.0; g2.len()];
        for j in 0..g2.ny {
            let y = g2.y(j);
            for i in 0..g2.nx {
                let x = g2.x(i);
                u0[g2.idx(i, j)] = 0.5 + 0.2 * (k * x).sin() * (k * y).sin();
            }
        }
        let cfg = Burgers2DConfig {
            nu: 0.05,
            cfl: 0.35,
            t_end: 0.05,
            viscous_order: StencilOrder::Second,
            max_steps: 20_000,
        };
        let res = solve_burgers_2d(&g2, &u0, &cfg).unwrap();
        // Conservation of integral of u on periodic domain
        let sum0: f64 = u0.iter().sum();
        let sum1: f64 = res.values().iter().sum();
        assert!(
            (sum1 - sum0).abs() / sum0.abs() < 1e-12,
            "2D Burgers failed discrete conservation: sum0={sum0}, sum1={sum1}"
        );
    }

    #[test]
    fn l1_operator_registry_executes_all_three_fdm_ops() {
        let mut reg = OperatorRegistry::with_core_builtins();
        register_fdm_operators(&mut reg).unwrap();
        assert!(reg.contains(OP_FDM_POISSON));
        assert!(reg.contains(OP_FDM_HEAT_CRANK_NICOLSON));
        assert!(reg.contains(OP_FDM_EULER_WENO5));

        let mut pipe = MicroPipeline::new("fdm_smoke_pipeline");
        pipe.push(
            PipelineStep::new("p1", OP_FDM_POISSON)
                .with_params(json!({ "nx": 11, "ny": 11, "order": "fourth" })),
        )
        .push(
            PipelineStep::new("h1", OP_FDM_HEAT_CRANK_NICOLSON)
                .with_params(json!({ "nx": 11, "ny": 11, "diffusivity": 0.1, "dt": 0.01, "steps": 5 })),
        )
        .push(
            PipelineStep::new("e1", OP_FDM_EULER_WENO5)
                .with_params(json!({ "nx": 60, "t_end": 0.05 })),
        );

        let mut bag = StateBag::new();
        let cancel = CancellationToken::new();
        let out = pipe.execute(&reg, &mut bag, &cancel).unwrap();
        assert!(out["p1"]["max_u"].as_f64().unwrap() > 0.9);
        assert!(out["h1"]["max_u"].as_f64().unwrap() < 1.0);
        assert!(out["e1"]["min_rho"].as_f64().unwrap() > 0.1);
        assert!(bag.get::<FdmPoissonResultArtifact>(SLOT_FDM_POISSON_RESULT).is_some());
        assert!(bag.get::<FdmHeatResultArtifact>(SLOT_FDM_HEAT_RESULT).is_some());
        assert!(bag.get::<FdmEulerResultArtifact>(SLOT_FDM_EULER_RESULT).is_some());
        let _ = BTreeMap::<String, String>::new();
    }
}
