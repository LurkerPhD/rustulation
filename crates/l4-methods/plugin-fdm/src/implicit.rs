//! Elliptic (1D/2D/3D Poisson) and parabolic (Crank-Nicolson & Backward Euler heat diffusion)
//! implicit finite-difference solvers reusing L2 `plugin-solvers` (`faer_llt`, `faer_lu`,
//! `PCG + SA-AMG`, `PCG + Jacobi`, `GMRES + ILU0`).
//!
//! For constant-step implicit time integration, symbolic analysis + numeric factorization
//! (or SA-AMG hierarchy setup) is performed ONCE and reused across all time steps.

use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::{linear_backward_error, verify_linear_backward_error, LinearOperator, NumericFactor, Preconditioner};
use plugin_solvers::{
    solvers, AmgConfig, AmgPrecondPlugin, Ilu0PrecondPlugin, JacobiPrecondPlugin, SolverOptions,
    SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_PCG_ID,
};
use serde::{Deserialize, Serialize};

use crate::fdm_error;
use crate::grid::{StructuredGrid1D, StructuredGrid2D, StructuredGrid3D};
use crate::stencil::{
    assemble_helmholtz_1d, assemble_helmholtz_2d, assemble_helmholtz_3d, assemble_laplacian_1d,
    assemble_laplacian_2d, assemble_laplacian_3d, AssembledFdmSystem, StencilOrder,
};

/// Selectable L2 `plugin-solvers` linear solver backend for implicit FDM systems.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum FdmLinearSolver {
    /// Automatic selection: `FaerLlt` for SPD systems, `FaerLu` for general/unsymmetric systems.
    Auto,
    /// Sparse direct Cholesky (`solver.faer_llt`) for SPD systems.
    FaerLlt,
    /// Sparse direct partial-pivoting LU (`solver.faer_lu`) for general systems (e.g. 4th-order Dirichlet).
    FaerLu,
    /// Preconditioned Conjugate Gradient (`solver.pcg`) + Smoothed Aggregation AMG (`precond.amg`).
    PcgAmg { tol: f64, max_iters: usize },
    /// Preconditioned Conjugate Gradient (`solver.pcg`) + Jacobi (`precond.jacobi`).
    PcgJacobi { tol: f64, max_iters: usize },
    /// Restarted GMRES (`solver.gmres`) + ILU(0) (`precond.ilu0`) for general systems.
    GmresIlu0 {
        restart: usize,
        tol: f64,
        max_iters: usize,
    },
}

impl Default for FdmLinearSolver {
    fn default() -> Self {
        Self::Auto
    }
}

impl FdmLinearSolver {
    fn required_storage(&self, order: StencilOrder, periodic_all: bool) -> MatrixStorage {
        let sym = order == StencilOrder::Second || periodic_all;
        match self {
            Self::Auto => {
                if sym {
                    MatrixStorage::SymmetricLower
                } else {
                    MatrixStorage::General
                }
            }
            Self::FaerLlt | Self::PcgAmg { .. } | Self::PcgJacobi { .. } => {
                if sym {
                    MatrixStorage::SymmetricLower
                } else {
                    MatrixStorage::General
                }
            }
            Self::FaerLu | Self::GmresIlu0 { .. } => MatrixStorage::General,
        }
    }
}

/// Implicit parabolic time-stepping scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeScheme {
    /// 2nd-order unconditionally stable Crank-Nicolson (`theta = 0.5`).
    #[default]
    CrankNicolson,
    /// 1st-order L-stable Backward Euler (`theta = 1.0`).
    BackwardEuler,
}

impl TimeScheme {
    pub const fn theta(self) -> f64 {
        match self {
            Self::CrankNicolson => 0.5,
            Self::BackwardEuler => 1.0,
        }
    }
}

/// Result returned by a Poisson elliptic solve (`-Delta u = f`).
#[derive(Debug, Clone)]
pub struct PoissonSolveResult {
    pub field: FieldBuffer,
    pub solver_id: String,
    pub iterations: Option<usize>,
    pub backward_error: f64,
    pub relative_residual: f64,
    pub order: StencilOrder,
}

impl PoissonSolveResult {
    pub fn values(&self) -> &[f64] {
        self.field
            .as_f64_slice()
            .expect("PoissonSolveResult FieldBuffer has F64 dtype")
    }
}

/// Result returned by an implicit parabolic heat diffusion solve (`du/dt = alpha Delta u + f`).
#[derive(Debug, Clone)]
pub struct HeatSolveResult {
    pub field: FieldBuffer,
    pub final_time: f64,
    pub steps: usize,
    pub dt: f64,
    pub scheme: TimeScheme,
    pub solver_id: String,
    pub total_linear_iterations: Option<usize>,
    pub max_backward_error: f64,
}

impl HeatSolveResult {
    pub fn values(&self) -> &[f64] {
        self.field
            .as_f64_slice()
            .expect("HeatSolveResult FieldBuffer has F64 dtype")
    }
}

/// Reusable factorized/preconditioned linear solver context for repeated solves with a
/// constant matrix `A` (e.g. Crank-Nicolson / Backward Euler time stepping).
enum PreparedLinearSolver {
    Direct {
        solver_id: String,
        numeric: Box<dyn NumericFactor>,
    },
    Iterative {
        solver_id: String,
        precond: Option<Arc<dyn Preconditioner>>,
        tol: f64,
        max_iters: usize,
        restart: usize,
    },
}

impl PreparedLinearSolver {
    fn prepare(sys: &AssembledFdmSystem, choice: &FdmLinearSolver) -> KernelResult<Self> {
        let versions = VersionChain::new();
        let resolved = match choice {
            FdmLinearSolver::Auto => {
                if sys.is_spd {
                    FdmLinearSolver::FaerLlt
                } else {
                    FdmLinearSolver::FaerLu
                }
            }
            other => other.clone(),
        };

        match resolved {
            FdmLinearSolver::FaerLlt => {
                if !sys.is_spd {
                    return Err(fdm_error(
                        ErrorCode::CAPABILITY_MISMATCH,
                        "FaerLlt requires an SPD finite-difference system (use FaerLu for 4th-order Dirichlet or pure Neumann)",
                    ));
                }
                let solver = solvers().direct(SOLVER_FAER_LLT_ID, SolverOptions::new(true, 1))?;
                let sym = solver.analyze(&sys.matrix.pattern(), versions.pattern)?;
                let numeric = solver.factorize(sym.as_ref(), &sys.matrix, versions.numeric)?;
                Ok(Self::Direct {
                    solver_id: SOLVER_FAER_LLT_ID.to_string(),
                    numeric,
                })
            }
            FdmLinearSolver::FaerLu => {
                let solver = solvers().direct(SOLVER_FAER_LU_ID, SolverOptions::new(true, 1))?;
                let sym = solver.analyze(&sys.matrix.pattern(), versions.pattern)?;
                let numeric = solver.factorize(sym.as_ref(), &sys.matrix, versions.numeric)?;
                Ok(Self::Direct {
                    solver_id: SOLVER_FAER_LU_ID.to_string(),
                    numeric,
                })
            }
            FdmLinearSolver::PcgAmg { tol, max_iters } => {
                if !sys.is_spd {
                    return Err(fdm_error(
                        ErrorCode::CAPABILITY_MISMATCH,
                        "PCG + SA-AMG requires an SPD finite-difference system",
                    ));
                }
                validate_iter_params(tol, max_iters, 1)?;
                let amg = AmgPrecondPlugin::try_from_csc(&sys.matrix, AmgConfig::default())?;
                Ok(Self::Iterative {
                    solver_id: format!("{SOLVER_PCG_ID}+precond.amg"),
                    precond: Some(Arc::new(amg)),
                    tol,
                    max_iters,
                    restart: 50,
                })
            }
            FdmLinearSolver::PcgJacobi { tol, max_iters } => {
                if !sys.is_spd {
                    return Err(fdm_error(
                        ErrorCode::CAPABILITY_MISMATCH,
                        "PCG + Jacobi requires an SPD finite-difference system",
                    ));
                }
                validate_iter_params(tol, max_iters, 1)?;
                let jac = JacobiPrecondPlugin::try_from_csc(&sys.matrix)?;
                Ok(Self::Iterative {
                    solver_id: format!("{SOLVER_PCG_ID}+precond.jacobi"),
                    precond: Some(Arc::new(jac)),
                    tol,
                    max_iters,
                    restart: 50,
                })
            }
            FdmLinearSolver::GmresIlu0 {
                restart,
                tol,
                max_iters,
            } => {
                validate_iter_params(tol, max_iters, restart)?;
                let ilu = Ilu0PrecondPlugin::try_from_csc(&sys.matrix)?;
                Ok(Self::Iterative {
                    solver_id: format!("{SOLVER_GMRES_ID}+precond.ilu0"),
                    precond: Some(Arc::new(ilu)),
                    tol,
                    max_iters,
                    restart,
                })
            }
            FdmLinearSolver::Auto => unreachable!(),
        }
    }

    fn solver_id(&self) -> &str {
        match self {
            Self::Direct { solver_id, .. } | Self::Iterative { solver_id, .. } => solver_id,
        }
    }

    fn solve_rhs(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> KernelResult<(Option<usize>, f64, f64)> {
        let iters = match self {
            Self::Direct { numeric, .. } => {
                numeric.solve(rhs, x)?;
                None
            }
            Self::Iterative {
                solver_id,
                precond,
                tol,
                max_iters,
                restart,
            } => {
                let mut opts = SolverOptions::new(true, 1);
                opts.restart = *restart;
                let base_id = if solver_id.starts_with(SOLVER_PCG_ID) {
                    SOLVER_PCG_ID
                } else {
                    SOLVER_GMRES_ID
                };
                let solver = solvers().iterative(base_id, opts)?;
                let stats =
                    solver.solve_assembled(matrix, precond.clone(), rhs, x, *tol, *max_iters)?;
                stats.require_convergence(*tol)?;
                Some(stats.iterations)
            }
        };

        if !x.iter().all(|v| v.is_finite()) {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                "Non-finite solution produced by FDM linear solver",
            ));
        }

        let berr = linear_backward_error(matrix, x, rhs)?;
        verify_linear_backward_error(berr)?;

        let mut ax = vec![0.0; rhs.len()];
        matrix.apply(x, &mut ax)?;
        let res_sq: f64 = ax
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let rhs_sq: f64 = rhs.iter().map(|b| b * b).sum();
        let rel_res = res_sq.sqrt() / rhs_sq.sqrt().max(1.0);
        Ok((iters, berr, rel_res))
    }
}

fn validate_iter_params(tol: f64, max_iters: usize, restart: usize) -> KernelResult<()> {
    if !tol.is_finite() || tol <= 0.0 || max_iters == 0 || restart == 0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Invalid Krylov solver parameters: tol={tol}, max_iters={max_iters}, restart={restart}"),
        ));
    }
    Ok(())
}

// ============================================================================
// 1D / 2D / 3D Poisson Solvers (`-Delta u = f`)
// ============================================================================

/// Solves 1D Poisson `-d^2 u / dx^2 = rhs` on `grid`.
pub fn solve_poisson_1d(
    grid: &StructuredGrid1D,
    rhs: &[f64],
    order: StencilOrder,
    solver: &FdmLinearSolver,
) -> KernelResult<PoissonSolveResult> {
    if rhs.len() != grid.nx {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("1D Poisson rhs length {} != grid.nx {}", rhs.len(), grid.nx),
        ));
    }
    let storage = solver.required_storage(order, grid.bc_x.is_periodic());
    let sys = assemble_helmholtz_1d(grid, 0.0, 1.0, order, None, None, storage)?;
    let total_rhs: Vec<f64> = rhs
        .iter()
        .zip(sys.rhs_bc.iter())
        .map(|(f, b)| f + b)
        .collect();
    let prepared = PreparedLinearSolver::prepare(&sys, solver)?;
    let mut u = vec![0.0; grid.nx];
    let (iterations, backward_error, relative_residual) =
        prepared.solve_rhs(&sys.matrix, &total_rhs, &mut u)?;
    let field = grid.to_field_buffer("u", None, u)?;
    Ok(PoissonSolveResult {
        field,
        solver_id: prepared.solver_id().to_string(),
        iterations,
        backward_error,
        relative_residual,
        order,
    })
}

/// Solves 2D Poisson `-Delta u = rhs` on `grid`, with optional spatially-varying
/// Dirichlet boundary function `dirichlet_fn(x, y)`.
pub fn solve_poisson_2d<F>(
    grid: &StructuredGrid2D,
    rhs: &[f64],
    order: StencilOrder,
    dirichlet_fn: Option<&F>,
    solver: &FdmLinearSolver,
) -> KernelResult<PoissonSolveResult>
where
    F: Fn(f64, f64) -> f64 + ?Sized,
{
    if rhs.len() != grid.len() {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "2D Poisson rhs length {} != grid.len() {}",
                rhs.len(),
                grid.len()
            ),
        ));
    }
    let periodic_all = grid.bc_x.is_periodic() && grid.bc_y.is_periodic();
    let storage = solver.required_storage(order, periodic_all);
    let sys = assemble_helmholtz_2d(grid, 0.0, 1.0, order, dirichlet_fn, storage)?;
    let total_rhs: Vec<f64> = rhs
        .iter()
        .zip(sys.rhs_bc.iter())
        .map(|(f, b)| f + b)
        .collect();
    let prepared = PreparedLinearSolver::prepare(&sys, solver)?;
    let mut u = vec![0.0; grid.len()];
    let (iterations, backward_error, relative_residual) =
        prepared.solve_rhs(&sys.matrix, &total_rhs, &mut u)?;
    let field = grid.to_field_buffer("u", None, u)?;
    Ok(PoissonSolveResult {
        field,
        solver_id: prepared.solver_id().to_string(),
        iterations,
        backward_error,
        relative_residual,
        order,
    })
}

/// Solves 3D Poisson `-Delta u = rhs` on `grid`, with optional spatially-varying
/// Dirichlet boundary function `dirichlet_fn(x, y, z)`.
pub fn solve_poisson_3d<F>(
    grid: &StructuredGrid3D,
    rhs: &[f64],
    order: StencilOrder,
    dirichlet_fn: Option<&F>,
    solver: &FdmLinearSolver,
) -> KernelResult<PoissonSolveResult>
where
    F: Fn(f64, f64, f64) -> f64 + ?Sized,
{
    if rhs.len() != grid.len() {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "3D Poisson rhs length {} != grid.len() {}",
                rhs.len(),
                grid.len()
            ),
        ));
    }
    let periodic_all =
        grid.bc_x.is_periodic() && grid.bc_y.is_periodic() && grid.bc_z.is_periodic();
    let storage = solver.required_storage(order, periodic_all);
    let sys = assemble_helmholtz_3d(grid, 0.0, 1.0, order, dirichlet_fn, storage)?;
    let total_rhs: Vec<f64> = rhs
        .iter()
        .zip(sys.rhs_bc.iter())
        .map(|(f, b)| f + b)
        .collect();
    let prepared = PreparedLinearSolver::prepare(&sys, solver)?;
    let mut u = vec![0.0; grid.len()];
    let (iterations, backward_error, relative_residual) =
        prepared.solve_rhs(&sys.matrix, &total_rhs, &mut u)?;
    let field = grid.to_field_buffer("u", None, u)?;
    Ok(PoissonSolveResult {
        field,
        solver_id: prepared.solver_id().to_string(),
        iterations,
        backward_error,
        relative_residual,
        order,
    })
}

// ============================================================================
// Implicit Parabolic Heat Solvers (Crank-Nicolson & Backward Euler)
// ============================================================================

fn validate_heat_params(diffusivity: f64, dt: f64, steps: usize) -> KernelResult<()> {
    if !diffusivity.is_finite() || diffusivity <= 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Thermal diffusivity must be finite and > 0, got {diffusivity}"),
        ));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Time step dt must be finite and > 0, got {dt}"),
        ));
    }
    if steps == 0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Heat solver requires steps >= 1",
        ));
    }
    Ok(())
}

/// Shared single-factorization implicit time-marching kernel for 1D/2D/3D heat diffusion.
#[allow(clippy::too_many_arguments)]
fn march_heat_implicit<F>(
    u0: &[f64],
    sys_lhs: &AssembledFdmSystem,
    sys_lap: &AssembledFdmSystem,
    diffusivity: f64,
    dt: f64,
    steps: usize,
    scheme: TimeScheme,
    solver: &FdmLinearSolver,
    mut source_fn: Option<F>,
) -> KernelResult<(Vec<f64>, String, Option<usize>, f64)>
where
    F: FnMut(f64, &mut [f64]),
{
    let n = u0.len();
    let theta = scheme.theta();
    let one_minus_theta = 1.0 - theta;
    let prepared = PreparedLinearSolver::prepare(sys_lhs, solver)?;

    let mut u = u0.to_vec();
    let mut u_next = u.clone();
    let mut lu = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    let mut f_curr = vec![0.0; n];
    let mut f_next = vec![0.0; n];
    if let Some(ref mut sf) = source_fn {
        sf(0.0, &mut f_curr);
    }

    let mut total_iters: Option<usize> = None;
    let mut max_berr = 0.0_f64;

    for step in 0..steps {
        let t_next = ((step + 1) as f64) * dt;
        if let Some(ref mut sf) = source_fn {
            sf(t_next, &mut f_next);
        }

        if one_minus_theta > 0.0 {
            sys_lap.matrix.apply(&u, &mut lu)?;
            let scale_exp = one_minus_theta * dt * diffusivity;
            for k in 0..n {
                rhs[k] = u[k] - scale_exp * lu[k]
                    + scale_exp * sys_lap.rhs_bc[k]
                    + sys_lhs.rhs_bc[k]
                    + dt * (theta * f_next[k] + one_minus_theta * f_curr[k]);
            }
        } else {
            for k in 0..n {
                rhs[k] = u[k] + sys_lhs.rhs_bc[k] + dt * f_next[k];
            }
        }

        // Warm-start Krylov solvers from previous step solution
        u_next.copy_from_slice(&u);
        let (iters, berr, _rel) = prepared.solve_rhs(&sys_lhs.matrix, &rhs, &mut u_next)?;
        max_berr = max_berr.max(berr);
        if let Some(it) = iters {
            *total_iters.get_or_insert(0) += it;
        }
        std::mem::swap(&mut u, &mut u_next);
        if source_fn.is_some() {
            std::mem::swap(&mut f_curr, &mut f_next);
        }
    }

    Ok((u, prepared.solver_id().to_string(), total_iters, max_berr))
}

/// Solves 1D heat diffusion `du/dt = diffusivity * d^2 u / dx^2` using Crank-Nicolson or Backward Euler.
#[allow(clippy::too_many_arguments)]
pub fn solve_heat_1d(
    grid: &StructuredGrid1D,
    u0: &[f64],
    diffusivity: f64,
    dt: f64,
    steps: usize,
    scheme: TimeScheme,
    order: StencilOrder,
    solver: &FdmLinearSolver,
) -> KernelResult<HeatSolveResult> {
    validate_heat_params(diffusivity, dt, steps)?;
    if u0.len() != grid.nx {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial field length {} != grid.nx {}", u0.len(), grid.nx),
        ));
    }
    let storage = solver.required_storage(order, grid.bc_x.is_periodic());
    let beta_lhs = scheme.theta() * dt * diffusivity;
    let sys_lhs = assemble_helmholtz_1d(grid, 1.0, beta_lhs, order, None, None, storage)?;
    let sys_lap = assemble_laplacian_1d(grid, order, storage)?;
    let no_src: Option<fn(f64, &mut [f64])> = None;
    let (u, solver_id, total_linear_iterations, max_backward_error) = march_heat_implicit(
        u0,
        &sys_lhs,
        &sys_lap,
        diffusivity,
        dt,
        steps,
        scheme,
        solver,
        no_src,
    )?;
    let field = grid.to_field_buffer("temperature", None, u)?;
    Ok(HeatSolveResult {
        field,
        final_time: (steps as f64) * dt,
        steps,
        dt,
        scheme,
        solver_id,
        total_linear_iterations,
        max_backward_error,
    })
}

/// Solves 2D heat diffusion `du/dt = diffusivity * Delta u` using Crank-Nicolson or Backward Euler
/// with a single factorized L2 solver reused across all time steps.
#[allow(clippy::too_many_arguments)]
pub fn solve_heat_2d(
    grid: &StructuredGrid2D,
    u0: &[f64],
    diffusivity: f64,
    dt: f64,
    steps: usize,
    scheme: TimeScheme,
    order: StencilOrder,
    solver: &FdmLinearSolver,
) -> KernelResult<HeatSolveResult> {
    validate_heat_params(diffusivity, dt, steps)?;
    if u0.len() != grid.len() {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial field length {} != grid.len() {}", u0.len(), grid.len()),
        ));
    }
    let periodic_all = grid.bc_x.is_periodic() && grid.bc_y.is_periodic();
    let storage = solver.required_storage(order, periodic_all);
    let beta_lhs = scheme.theta() * dt * diffusivity;
    let no_dir: Option<&fn(f64, f64) -> f64> = None;
    let sys_lhs = assemble_helmholtz_2d(grid, 1.0, beta_lhs, order, no_dir, storage)?;
    let sys_lap = assemble_laplacian_2d(grid, order, storage)?;
    let no_src: Option<fn(f64, &mut [f64])> = None;
    let (u, solver_id, total_linear_iterations, max_backward_error) = march_heat_implicit(
        u0,
        &sys_lhs,
        &sys_lap,
        diffusivity,
        dt,
        steps,
        scheme,
        solver,
        no_src,
    )?;
    let field = grid.to_field_buffer("temperature", None, u)?;
    Ok(HeatSolveResult {
        field,
        final_time: (steps as f64) * dt,
        steps,
        dt,
        scheme,
        solver_id,
        total_linear_iterations,
        max_backward_error,
    })
}

/// Solves 3D heat diffusion `du/dt = diffusivity * Delta u` using Crank-Nicolson or Backward Euler.
#[allow(clippy::too_many_arguments)]
pub fn solve_heat_3d(
    grid: &StructuredGrid3D,
    u0: &[f64],
    diffusivity: f64,
    dt: f64,
    steps: usize,
    scheme: TimeScheme,
    order: StencilOrder,
    solver: &FdmLinearSolver,
) -> KernelResult<HeatSolveResult> {
    validate_heat_params(diffusivity, dt, steps)?;
    if u0.len() != grid.len() {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial field length {} != grid.len() {}", u0.len(), grid.len()),
        ));
    }
    let periodic_all =
        grid.bc_x.is_periodic() && grid.bc_y.is_periodic() && grid.bc_z.is_periodic();
    let storage = solver.required_storage(order, periodic_all);
    let beta_lhs = scheme.theta() * dt * diffusivity;
    let no_dir: Option<&fn(f64, f64, f64) -> f64> = None;
    let sys_lhs = assemble_helmholtz_3d(grid, 1.0, beta_lhs, order, no_dir, storage)?;
    let sys_lap = assemble_laplacian_3d(grid, order, storage)?;
    let no_src: Option<fn(f64, &mut [f64])> = None;
    let (u, solver_id, total_linear_iterations, max_backward_error) = march_heat_implicit(
        u0,
        &sys_lhs,
        &sys_lap,
        diffusivity,
        dt,
        steps,
        scheme,
        solver,
        no_src,
    )?;
    let field = grid.to_field_buffer("temperature", None, u)?;
    Ok(HeatSolveResult {
        field,
        final_time: (steps as f64) * dt,
        steps,
        dt,
        scheme,
        solver_id,
        total_linear_iterations,
        max_backward_error,
    })
}
