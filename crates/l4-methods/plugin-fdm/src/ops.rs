//! L1 `kernel::operator::OperatorRegistry` micro-operators for `plugin-fdm`:
//! - `fdm.poisson` (`FdmPoissonOperator`)
//! - `fdm.heat_crank_nicolson` (`FdmHeatCrankNicolsonOperator`)
//! - `fdm.euler_weno5` (`FdmEulerWeno5Operator`)
//!
//! Operates directly over L1 `StateBag` using zero-copy `Arc` `StateArtifact`s with ZERO
//! dependency on `control` or any sibling L4 numerical method plugin.

use std::any::Any;
use std::sync::Arc;

use kernel::operator::{OperatorContext, OperatorRegistry, WorkflowOperator};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{ErrorCode, KernelResult};
use serde_json::{json, Value};

use crate::euler::{
    sod_shock_tube_ic, solve_euler_1d, Euler1DConfig, Euler1DPrimitive, Euler1DResult,
};
use crate::fdm_error;
use crate::grid::{AxisBoundary, GridLayout, StructuredGrid1D, StructuredGrid2D};
use crate::implicit::{
    solve_heat_2d, solve_poisson_2d, FdmLinearSolver, HeatSolveResult, PoissonSolveResult,
    TimeScheme,
};
use crate::stencil::StencilOrder;

/// Canonical `OperatorRegistry` identifier for 2D FDM Poisson solve (`-Delta u = f`).
pub const OP_FDM_POISSON: &str = "fdm.poisson";
/// Canonical `OperatorRegistry` identifier for 2D Crank-Nicolson heat diffusion.
pub const OP_FDM_HEAT_CRANK_NICOLSON: &str = "fdm.heat_crank_nicolson";
/// Canonical `OperatorRegistry` identifier for 1D Compressible Euler WENO5-JS + SSPRK3.
pub const OP_FDM_EULER_WENO5: &str = "fdm.euler_weno5";

/// Canonical `StateBag` slots for FDM case inputs and results.
pub const SLOT_FDM_POISSON_CASE: &str = "fdm.poisson.case";
pub const SLOT_FDM_POISSON_RESULT: &str = "fdm.poisson.result";
pub const SLOT_FDM_HEAT_CASE: &str = "fdm.heat.case";
pub const SLOT_FDM_HEAT_RESULT: &str = "fdm.heat.result";
pub const SLOT_FDM_EULER_CASE: &str = "fdm.euler.case";
pub const SLOT_FDM_EULER_RESULT: &str = "fdm.euler.result";

/// Input artifact stored in `StateBag` for `fdm.poisson`.
#[derive(Debug, Clone)]
pub struct FdmPoissonCaseArtifact {
    pub grid: StructuredGrid2D,
    pub rhs: Vec<f64>,
    pub order: StencilOrder,
    pub solver: FdmLinearSolver,
}

impl StateArtifact for FdmPoissonCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.poisson_case"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.rhs.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Output artifact stored in `StateBag` by `fdm.poisson`.
#[derive(Debug, Clone)]
pub struct FdmPoissonResultArtifact {
    pub result: PoissonSolveResult,
}

impl StateArtifact for FdmPoissonResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.poisson_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.result.field.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Input artifact stored in `StateBag` for `fdm.heat_crank_nicolson`.
#[derive(Debug, Clone)]
pub struct FdmHeatCaseArtifact {
    pub grid: StructuredGrid2D,
    pub u0: Vec<f64>,
    pub diffusivity: f64,
    pub dt: f64,
    pub steps: usize,
    pub order: StencilOrder,
    pub solver: FdmLinearSolver,
}

impl StateArtifact for FdmHeatCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.heat_case"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.u0.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Output artifact stored in `StateBag` by `fdm.heat_crank_nicolson`.
#[derive(Debug, Clone)]
pub struct FdmHeatResultArtifact {
    pub result: HeatSolveResult,
}

impl StateArtifact for FdmHeatResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.heat_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.result.field.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Input artifact stored in `StateBag` for `fdm.euler_weno5`.
#[derive(Debug, Clone)]
pub struct FdmEulerCaseArtifact {
    pub grid: StructuredGrid1D,
    pub initial: Vec<Euler1DPrimitive>,
    pub config: Euler1DConfig,
}

impl StateArtifact for FdmEulerCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.euler_case"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.initial.len() * std::mem::size_of::<Euler1DPrimitive>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Output artifact stored in `StateBag` by `fdm.euler_weno5`.
#[derive(Debug, Clone)]
pub struct FdmEulerResultArtifact {
    pub result: Euler1DResult,
}

impl StateArtifact for FdmEulerResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fdm.euler_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 4 * self.result.rho.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Pure-Rust L1 `WorkflowOperator` for 2D FDM Poisson (`fdm.poisson`).
#[derive(Debug, Default)]
pub struct FdmPoissonOperator;

impl WorkflowOperator for FdmPoissonOperator {
    fn op_id(&self) -> &str {
        OP_FDM_POISSON
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_POISSON_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_POISSON_RESULT);

        let case = if let Some(art) = ctx.state_bag.get::<FdmPoissonCaseArtifact>(case_slot) {
            art.clone()
        } else {
            // Standalone JSON parameter fallback: unit square sin(pi x) sin(pi y)
            let nx = ctx.params.get("nx").and_then(Value::as_u64).unwrap_or(15) as usize;
            let ny = ctx.params.get("ny").and_then(Value::as_u64).unwrap_or(nx as u64) as usize;
            let order: StencilOrder = match ctx.params.get("order") {
                Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| {
                    fdm_error(ErrorCode::INVALID_ARGUMENT, format!("Invalid order: {e}"))
                })?,
                _ => StencilOrder::Second,
            };
            let solver: FdmLinearSolver = match ctx.params.get("solver") {
                Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| {
                    fdm_error(ErrorCode::INVALID_ARGUMENT, format!("Invalid solver: {e}"))
                })?,
                _ => FdmLinearSolver::Auto,
            };
            let grid = StructuredGrid2D::try_new(
                nx,
                ny,
                0.0,
                1.0,
                0.0,
                1.0,
                2,
                GridLayout::NodeInterior,
                AxisBoundary::dirichlet(0.0, 0.0),
                AxisBoundary::dirichlet(0.0, 0.0),
            )?;
            let mut rhs = vec![0.0; grid.len()];
            let pi = std::f64::consts::PI;
            for j in 0..ny {
                let y = grid.y(j);
                for i in 0..nx {
                    let x = grid.x(i);
                    rhs[grid.idx(i, j)] = 2.0 * pi * pi * (pi * x).sin() * (pi * y).sin();
                }
            }
            FdmPoissonCaseArtifact {
                grid,
                rhs,
                order,
                solver,
            }
        };

        let no_dir: Option<&fn(f64, f64) -> f64> = None;
        let res = solve_poisson_2d(&case.grid, &case.rhs, case.order, no_dir, &case.solver)?;
        let vals = res.values();
        let max_u = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_u = vals.iter().copied().fold(f64::INFINITY, f64::min);

        let summary = json!({
            "nx": case.grid.nx,
            "ny": case.grid.ny,
            "order": case.order,
            "solver_id": res.solver_id,
            "iterations": res.iterations,
            "backward_error": res.backward_error,
            "relative_residual": res.relative_residual,
            "min_u": min_u,
            "max_u": max_u,
        });
        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(FdmPoissonResultArtifact { result: res }),
        );
        Ok(summary)
    }
}

/// Pure-Rust L1 `WorkflowOperator` for 2D Crank-Nicolson heat diffusion (`fdm.heat_crank_nicolson`).
#[derive(Debug, Default)]
pub struct FdmHeatCrankNicolsonOperator;

impl WorkflowOperator for FdmHeatCrankNicolsonOperator {
    fn op_id(&self) -> &str {
        OP_FDM_HEAT_CRANK_NICOLSON
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_HEAT_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_HEAT_RESULT);

        let case = if let Some(art) = ctx.state_bag.get::<FdmHeatCaseArtifact>(case_slot) {
            art.clone()
        } else {
            let nx = ctx.params.get("nx").and_then(Value::as_u64).unwrap_or(15) as usize;
            let ny = ctx.params.get("ny").and_then(Value::as_u64).unwrap_or(nx as u64) as usize;
            let diffusivity = ctx
                .params
                .get("diffusivity")
                .and_then(Value::as_f64)
                .unwrap_or(0.1);
            let dt = ctx.params.get("dt").and_then(Value::as_f64).unwrap_or(0.01);
            let steps = ctx.params.get("steps").and_then(Value::as_u64).unwrap_or(10) as usize;
            let solver: FdmLinearSolver = match ctx.params.get("solver") {
                Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| {
                    fdm_error(ErrorCode::INVALID_ARGUMENT, format!("Invalid solver: {e}"))
                })?,
                _ => FdmLinearSolver::FaerLlt,
            };
            let grid = StructuredGrid2D::try_new(
                nx,
                ny,
                0.0,
                1.0,
                0.0,
                1.0,
                2,
                GridLayout::NodeInterior,
                AxisBoundary::dirichlet(0.0, 0.0),
                AxisBoundary::dirichlet(0.0, 0.0),
            )?;
            let pi = std::f64::consts::PI;
            let mut u0 = vec![0.0; grid.len()];
            for j in 0..ny {
                let y = grid.y(j);
                for i in 0..nx {
                    let x = grid.x(i);
                    u0[grid.idx(i, j)] = (pi * x).sin() * (pi * y).sin();
                }
            }
            FdmHeatCaseArtifact {
                grid,
                u0,
                diffusivity,
                dt,
                steps,
                order: StencilOrder::Second,
                solver,
            }
        };

        let res = solve_heat_2d(
            &case.grid,
            &case.u0,
            case.diffusivity,
            case.dt,
            case.steps,
            TimeScheme::CrankNicolson,
            case.order,
            &case.solver,
        )?;
        let vals = res.values();
        let max_u = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let summary = json!({
            "nx": case.grid.nx,
            "ny": case.grid.ny,
            "final_time": res.final_time,
            "steps": res.steps,
            "dt": res.dt,
            "solver_id": res.solver_id,
            "total_linear_iterations": res.total_linear_iterations,
            "max_backward_error": res.max_backward_error,
            "max_u": max_u,
        });
        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(FdmHeatResultArtifact { result: res }),
        );
        Ok(summary)
    }
}

/// Pure-Rust L1 `WorkflowOperator` for 1D Compressible Euler WENO5-JS (`fdm.euler_weno5`).
#[derive(Debug, Default)]
pub struct FdmEulerWeno5Operator;

impl WorkflowOperator for FdmEulerWeno5Operator {
    fn op_id(&self) -> &str {
        OP_FDM_EULER_WENO5
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_EULER_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_FDM_EULER_RESULT);

        let case = if let Some(art) = ctx.state_bag.get::<FdmEulerCaseArtifact>(case_slot) {
            art.clone()
        } else {
            let nx = ctx.params.get("nx").and_then(Value::as_u64).unwrap_or(100) as usize;
            let t_end = ctx
                .params
                .get("t_end")
                .and_then(Value::as_f64)
                .unwrap_or(0.2);
            let gamma = ctx
                .params
                .get("gamma")
                .and_then(Value::as_f64)
                .unwrap_or(1.4);
            let cfl = ctx.params.get("cfl").and_then(Value::as_f64).unwrap_or(0.45);
            let grid = StructuredGrid1D::try_new(
                nx,
                0.0,
                1.0,
                3,
                GridLayout::CellCentered,
                AxisBoundary::zero_gradient(),
            )?;
            let initial = sod_shock_tube_ic(&grid, 0.5);
            let config = Euler1DConfig {
                gamma,
                cfl,
                t_end,
                ..Default::default()
            };
            FdmEulerCaseArtifact {
                grid,
                initial,
                config,
            }
        };

        let res = solve_euler_1d(&case.grid, &case.initial, &case.config)?;
        let min_rho = res
            .rho_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let max_rho = res
            .rho_slice()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min_p = res
            .pressure_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);

        let summary = json!({
            "nx": case.grid.nx,
            "final_time": res.final_time,
            "steps": res.steps,
            "min_rho": min_rho,
            "max_rho": max_rho,
            "min_pressure": min_p,
        });
        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(FdmEulerResultArtifact { result: res }),
        );
        Ok(summary)
    }
}

/// Registers all built-in FDM micro-operators (`fdm.poisson`, `fdm.heat_crank_nicolson`,
/// `fdm.euler_weno5`) into an L1 `OperatorRegistry`.
pub fn register_fdm_operators(registry: &mut OperatorRegistry) -> KernelResult<()> {
    registry.register(Arc::new(FdmPoissonOperator))?;
    registry.register(Arc::new(FdmHeatCrankNicolsonOperator))?;
    registry.register(Arc::new(FdmEulerWeno5Operator))?;
    Ok(())
}
