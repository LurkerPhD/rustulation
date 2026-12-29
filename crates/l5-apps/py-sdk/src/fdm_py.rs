//! PyO3 bindings for Rust `plugin-fdm` (PETSc DMDA / Clawpack standards):
//! - 1D Compressible Euler WENO5-JS + HLL/Rusanov + SSPRK3 (`fdm_solve_sod_shock_tube`, `fdm_solve_euler_1d`, `fdm_exact_riemann_1d`)
//! - 2D Elliptic Poisson 2nd/4th-order (`fdm_solve_poisson_2d`)
//! - 2D Implicit Heat Crank-Nicolson / Backward Euler (`fdm_solve_heat_2d`)
//! - 1D Viscous Burgers WENO5-JS + 2nd/4th-order central viscosity (`fdm_solve_burgers_1d`)

use kernel::data_plane::{FieldBuffer, LocationTag};
use plugin_fdm::{
    exact_riemann_1d, sod_shock_tube_ic, solve_burgers_1d, solve_euler_1d, solve_heat_2d,
    solve_poisson_2d, AxisBoundary, Burgers1DConfig, Euler1DConfig, Euler1DPrimitive,
    EulerReconstruction, FdmLinearSolver, FluxScheme, GridLayout, StencilOrder, StructuredGrid1D,
    StructuredGrid2D, TimeScheme,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;

fn parse_stencil_order(order: usize) -> PyResult<StencilOrder> {
    match order {
        2 => Ok(StencilOrder::Second),
        4 => Ok(StencilOrder::Fourth),
        other => Err(PyValueError::new_err(format!(
            "Unsupported FDM stencil order {other} (expected 2 or 4)"
        ))),
    }
}

fn parse_grid_layout(layout: &str) -> PyResult<GridLayout> {
    match layout.trim().to_ascii_lowercase().as_str() {
        "cell_centered" | "cell" => Ok(GridLayout::CellCentered),
        "node_interior" | "node" => Ok(GridLayout::NodeInterior),
        other => Err(PyValueError::new_err(format!(
            "Unknown FDM grid layout '{other}' (expected 'node_interior' or 'cell_centered')"
        ))),
    }
}

fn parse_axis_boundary(kind: &str, vals: (f64, f64)) -> PyResult<AxisBoundary> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "dirichlet" | "fixed" => Ok(AxisBoundary::dirichlet(vals.0, vals.1)),
        "neumann" => Ok(AxisBoundary::neumann(vals.0, vals.1)),
        "periodic" => Ok(AxisBoundary::periodic()),
        "zero_gradient" | "outflow" => Ok(AxisBoundary::zero_gradient()),
        other => Err(PyValueError::new_err(format!(
            "Unknown FDM axis boundary '{other}' (expected 'dirichlet', 'neumann', 'periodic', or 'zero_gradient')"
        ))),
    }
}

fn parse_fdm_solver(solver: &str, tol: f64, max_iters: usize) -> PyResult<FdmLinearSolver> {
    match solver.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(FdmLinearSolver::Auto),
        "llt" | "faer_llt" | "cholesky" => Ok(FdmLinearSolver::FaerLlt),
        "lu" | "faer_lu" => Ok(FdmLinearSolver::FaerLu),
        "pcg_amg" | "amg" | "pcg+amg" => Ok(FdmLinearSolver::PcgAmg { tol, max_iters }),
        "pcg" | "pcg_jacobi" => Ok(FdmLinearSolver::PcgJacobi { tol, max_iters }),
        "gmres" | "gmres_ilu0" => Ok(FdmLinearSolver::GmresIlu0 {
            restart: 50,
            tol,
            max_iters,
        }),
        other => Err(PyValueError::new_err(format!(
            "Unknown FDM linear solver '{other}' (expected 'auto', 'faer_llt', 'faer_lu', 'pcg_amg', 'pcg_jacobi', or 'gmres_ilu0')"
        ))),
    }
}

fn parse_flux_scheme(flux: &str) -> PyResult<FluxScheme> {
    match flux.trim().to_ascii_lowercase().as_str() {
        "hll" => Ok(FluxScheme::Hll),
        "rusanov" | "llf" => Ok(FluxScheme::Rusanov),
        other => Err(PyValueError::new_err(format!(
            "Unknown Euler flux scheme '{other}' (expected 'hll' or 'rusanov')"
        ))),
    }
}

fn parse_reconstruction(recon: &str) -> PyResult<EulerReconstruction> {
    match recon.trim().to_ascii_lowercase().as_str() {
        "characteristic" | "characteristic_weno5" | "weno5" => {
            Ok(EulerReconstruction::CharacteristicWeno5)
        }
        "primitive" | "primitive_weno5" => Ok(EulerReconstruction::PrimitiveWeno5),
        other => Err(PyValueError::new_err(format!(
            "Unknown Euler reconstruction '{other}' (expected 'characteristic_weno5' or 'primitive_weno5')"
        ))),
    }
}

fn parse_time_scheme(scheme: &str) -> PyResult<TimeScheme> {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "crank_nicolson" | "cn" => Ok(TimeScheme::CrankNicolson),
        "backward_euler" | "be" => Ok(TimeScheme::BackwardEuler),
        other => Err(PyValueError::new_err(format!(
            "Unknown FDM time scheme '{other}' (expected 'crank_nicolson' or 'backward_euler')"
        ))),
    }
}

fn extract_1d_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Ok(v);
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be 1D, got ndim={ndim}"
        )));
    }
    arr.call_method0("tolist")?.extract()
}

fn extract_2d_f64(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<(usize, usize, Vec<f64>)> {
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a 2D array of shape (ny, nx), got shape {shape:?}"
        )));
    }
    let flat: Vec<f64> = arr.call_method0("ravel")?.extract()?;
    Ok((shape[0], shape[1], flat))
}

/// Solves the 1D Sod shock tube problem using Rust `plugin-fdm` WENO5-JS + SSPRK3.
#[pyfunction]
#[pyo3(signature = (
    nx=200,
    t_end=0.2,
    gamma=1.4,
    cfl=0.45,
    diaphragm_x=0.5,
    x_min=0.0,
    x_max=1.0,
    flux="hll",
    reconstruction="characteristic_weno5",
    max_steps=200000
))]
#[allow(clippy::too_many_arguments)]
pub fn fdm_solve_sod_shock_tube(
    py: Python<'_>,
    nx: usize,
    t_end: f64,
    gamma: f64,
    cfl: f64,
    diaphragm_x: f64,
    x_min: f64,
    x_max: f64,
    flux: &str,
    reconstruction: &str,
    max_steps: usize,
) -> PyResult<(
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    Py<PyAny>,
)> {
    let flux_scheme = parse_flux_scheme(flux)?;
    let recon = parse_reconstruction(reconstruction)?;
    let (x_fb, res) = py
        .detach(|| -> kernel::telemetry::KernelResult<(FieldBuffer, plugin_fdm::Euler1DResult)> {
            let grid = StructuredGrid1D::try_new(
                nx,
                x_min,
                x_max,
                3,
                GridLayout::CellCentered,
                AxisBoundary::zero_gradient(),
            )?;
            let ic = sod_shock_tube_ic(&grid, diaphragm_x);
            let cfg = Euler1DConfig {
                gamma,
                cfl,
                t_end,
                flux: flux_scheme,
                reconstruction: recon,
                max_steps,
            };
            let res = solve_euler_1d(&grid, &ic, &cfg)?;
            let xs: Vec<f64> = (0..grid.nx).map(|i| grid.x(i)).collect();
            let x_fb = FieldBuffer::new_f64(
                "x",
                vec![grid.nx],
                LocationTag::new("GridCell"),
                Some("m".to_string()),
                xs,
            )?;
            Ok((x_fb, res))
        })
        .map_err(diag_to_pyerr)?;

    let info = serde_json::json!({
        "nx": nx,
        "gamma": gamma,
        "diaphragm_x": diaphragm_x,
        "final_time": res.final_time,
        "steps": res.steps,
        "flux": flux,
        "reconstruction": reconstruction,
    });
    Ok((
        PyFieldBuffer::from_kernel(x_fb),
        PyFieldBuffer::from_kernel(res.rho),
        PyFieldBuffer::from_kernel(res.velocity),
        PyFieldBuffer::from_kernel(res.pressure),
        PyFieldBuffer::from_kernel(res.energy),
        serialize_to_py(py, &info)?,
    ))
}

/// Solves a general 1D Compressible Euler initial value problem via WENO5-JS + SSPRK3.
#[pyfunction]
#[pyo3(signature = (
    rho0,
    u0,
    p0,
    x_min=0.0,
    x_max=1.0,
    t_end=0.2,
    gamma=1.4,
    cfl=0.45,
    bc="zero_gradient",
    flux="hll",
    reconstruction="characteristic_weno5",
    max_steps=200000
))]
#[allow(clippy::too_many_arguments)]
pub fn fdm_solve_euler_1d(
    py: Python<'_>,
    rho0: &Bound<'_, PyAny>,
    u0: &Bound<'_, PyAny>,
    p0: &Bound<'_, PyAny>,
    x_min: f64,
    x_max: f64,
    t_end: f64,
    gamma: f64,
    cfl: f64,
    bc: &str,
    flux: &str,
    reconstruction: &str,
    max_steps: usize,
) -> PyResult<(
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    PyFieldBuffer,
    Py<PyAny>,
)> {
    let rho_v = extract_1d_f64(py, rho0, "rho0")?;
    let u_v = extract_1d_f64(py, u0, "u0")?;
    let p_v = extract_1d_f64(py, p0, "p0")?;
    if rho_v.len() != u_v.len() || rho_v.len() != p_v.len() || rho_v.is_empty() {
        return Err(PyValueError::new_err(format!(
            "Euler 1D initial arrays must be non-empty and equal length (got {}, {}, {})",
            rho_v.len(),
            u_v.len(),
            p_v.len()
        )));
    }
    let nx = rho_v.len();
    let axis_bc = parse_axis_boundary(bc, (0.0, 0.0))?;
    let flux_scheme = parse_flux_scheme(flux)?;
    let recon = parse_reconstruction(reconstruction)?;

    let (x_fb, res) = py
        .detach(|| -> kernel::telemetry::KernelResult<(FieldBuffer, plugin_fdm::Euler1DResult)> {
            let grid = StructuredGrid1D::try_new(
                nx,
                x_min,
                x_max,
                3,
                GridLayout::CellCentered,
                axis_bc,
            )?;
            let ic: Vec<Euler1DPrimitive> = (0..nx)
                .map(|i| Euler1DPrimitive::new(rho_v[i], u_v[i], p_v[i]))
                .collect();
            let cfg = Euler1DConfig {
                gamma,
                cfl,
                t_end,
                flux: flux_scheme,
                reconstruction: recon,
                max_steps,
            };
            let res = solve_euler_1d(&grid, &ic, &cfg)?;
            let xs: Vec<f64> = (0..grid.nx).map(|i| grid.x(i)).collect();
            let x_fb = FieldBuffer::new_f64(
                "x",
                vec![grid.nx],
                LocationTag::new("GridCell"),
                Some("m".to_string()),
                xs,
            )?;
            Ok((x_fb, res))
        })
        .map_err(diag_to_pyerr)?;

    let info = serde_json::json!({
        "nx": nx,
        "gamma": gamma,
        "final_time": res.final_time,
        "steps": res.steps,
        "flux": flux,
        "reconstruction": reconstruction,
    });
    Ok((
        PyFieldBuffer::from_kernel(x_fb),
        PyFieldBuffer::from_kernel(res.rho),
        PyFieldBuffer::from_kernel(res.velocity),
        PyFieldBuffer::from_kernel(res.pressure),
        PyFieldBuffer::from_kernel(res.energy),
        serialize_to_py(py, &info)?,
    ))
}

/// Evaluates Toro's exact analytical 1D Riemann solution at coordinates `x`.
#[pyfunction]
#[pyo3(signature = (x, left=(1.0, 0.0, 1.0), right=(0.125, 0.0, 0.1), gamma=1.4, x0=0.5, t=0.2))]
pub fn fdm_exact_riemann_1d(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    left: (f64, f64, f64),
    right: (f64, f64, f64),
    gamma: f64,
    x0: f64,
    t: f64,
) -> PyResult<(PyFieldBuffer, PyFieldBuffer, PyFieldBuffer)> {
    let xs = extract_1d_f64(py, x, "x")?;
    let n = xs.len();
    let wl = Euler1DPrimitive::new(left.0, left.1, left.2);
    let wr = Euler1DPrimitive::new(right.0, right.1, right.2);

    let (rho, u, p) = py.detach(|| {
        let mut rho = Vec::with_capacity(n);
        let mut u = Vec::with_capacity(n);
        let mut p = Vec::with_capacity(n);
        for &xi in &xs {
            let st = exact_riemann_1d(wl, wr, gamma, x0, xi, t);
            rho.push(st.rho);
            u.push(st.u);
            p.push(st.p);
        }
        (rho, u, p)
    });

    let loc = LocationTag::new("GridCell");
    let rho_fb = FieldBuffer::new_f64("rho_exact", vec![n], loc.clone(), None, rho)
        .map_err(diag_to_pyerr)?;
    let u_fb = FieldBuffer::new_f64("u_exact", vec![n], loc.clone(), None, u)
        .map_err(diag_to_pyerr)?;
    let p_fb = FieldBuffer::new_f64("p_exact", vec![n], loc, None, p).map_err(diag_to_pyerr)?;
    Ok((
        PyFieldBuffer::from_kernel(rho_fb),
        PyFieldBuffer::from_kernel(u_fb),
        PyFieldBuffer::from_kernel(p_fb),
    ))
}

/// Solves 2D Poisson `-Delta u = rhs` on a `[ny, nx]` grid using Rust `plugin-fdm` (2nd or 4th order).
#[pyfunction]
#[pyo3(signature = (
    rhs,
    x_bounds=(0.0, 1.0),
    y_bounds=(0.0, 1.0),
    order=2,
    layout="node_interior",
    bc_x="dirichlet",
    bc_y="dirichlet",
    bc_x_vals=(0.0, 0.0),
    bc_y_vals=(0.0, 0.0),
    solver="auto",
    tol=1e-10,
    max_iters=1000
))]
#[allow(clippy::too_many_arguments)]
pub fn fdm_solve_poisson_2d(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    order: usize,
    layout: &str,
    bc_x: &str,
    bc_y: &str,
    bc_x_vals: (f64, f64),
    bc_y_vals: (f64, f64),
    solver: &str,
    tol: f64,
    max_iters: usize,
) -> PyResult<(PyFieldBuffer, PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
    let (ny, nx, rhs_flat) = extract_2d_f64(py, rhs, "rhs")?;
    let stencil_order = parse_stencil_order(order)?;
    let grid_layout = parse_grid_layout(layout)?;
    let bx = parse_axis_boundary(bc_x, bc_x_vals)?;
    let by = parse_axis_boundary(bc_y, bc_y_vals)?;
    let linear_solver = parse_fdm_solver(solver, tol, max_iters)?;
    let ghost = if stencil_order == StencilOrder::Fourth { 2 } else { 1 };

    let (x_fb, y_fb, res) = py
        .detach(
            || -> kernel::telemetry::KernelResult<(
                FieldBuffer,
                FieldBuffer,
                plugin_fdm::PoissonSolveResult,
            )> {
                let grid = StructuredGrid2D::try_new(
                    nx,
                    ny,
                    x_bounds.0,
                    x_bounds.1,
                    y_bounds.0,
                    y_bounds.1,
                    ghost,
                    grid_layout,
                    bx,
                    by,
                )?;
                let no_dir: Option<&fn(f64, f64) -> f64> = None;
                let res = solve_poisson_2d(&grid, &rhs_flat, stencil_order, no_dir, &linear_solver)?;
                let xs: Vec<f64> = (0..grid.nx).map(|i| grid.x(i)).collect();
                let ys: Vec<f64> = (0..grid.ny).map(|j| grid.y(j)).collect();
                let x_fb = FieldBuffer::new_f64("x", vec![nx], grid_layout.location_tag(), None, xs)?;
                let y_fb = FieldBuffer::new_f64("y", vec![ny], grid_layout.location_tag(), None, ys)?;
                Ok((x_fb, y_fb, res))
            },
        )
        .map_err(diag_to_pyerr)?;

    let info = serde_json::json!({
        "nx": nx,
        "ny": ny,
        "order": order,
        "solver_id": res.solver_id,
        "iterations": res.iterations,
        "backward_error": res.backward_error,
        "relative_residual": res.relative_residual,
    });
    Ok((
        PyFieldBuffer::from_kernel(res.field),
        PyFieldBuffer::from_kernel(x_fb),
        PyFieldBuffer::from_kernel(y_fb),
        serialize_to_py(py, &info)?,
    ))
}

/// Solves 2D Heat equation `du/dt = diffusivity * Delta u` using Rust `plugin-fdm`
/// Crank-Nicolson or Backward Euler (single factorization reused across all time steps).
#[pyfunction]
#[pyo3(signature = (
    u0,
    diffusivity,
    dt,
    steps,
    x_bounds=(0.0, 1.0),
    y_bounds=(0.0, 1.0),
    scheme="crank_nicolson",
    order=2,
    layout="node_interior",
    bc_x="dirichlet",
    bc_y="dirichlet",
    bc_x_vals=(0.0, 0.0),
    bc_y_vals=(0.0, 0.0),
    solver="auto",
    tol=1e-10,
    max_iters=1000
))]
#[allow(clippy::too_many_arguments)]
pub fn fdm_solve_heat_2d(
    py: Python<'_>,
    u0: &Bound<'_, PyAny>,
    diffusivity: f64,
    dt: f64,
    steps: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    scheme: &str,
    order: usize,
    layout: &str,
    bc_x: &str,
    bc_y: &str,
    bc_x_vals: (f64, f64),
    bc_y_vals: (f64, f64),
    solver: &str,
    tol: f64,
    max_iters: usize,
) -> PyResult<(PyFieldBuffer, PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
    let (ny, nx, u0_flat) = extract_2d_f64(py, u0, "u0")?;
    let time_scheme = parse_time_scheme(scheme)?;
    let stencil_order = parse_stencil_order(order)?;
    let grid_layout = parse_grid_layout(layout)?;
    let bx = parse_axis_boundary(bc_x, bc_x_vals)?;
    let by = parse_axis_boundary(bc_y, bc_y_vals)?;
    let linear_solver = parse_fdm_solver(solver, tol, max_iters)?;
    let ghost = if stencil_order == StencilOrder::Fourth { 2 } else { 1 };

    let (x_fb, y_fb, res) = py
        .detach(
            || -> kernel::telemetry::KernelResult<(
                FieldBuffer,
                FieldBuffer,
                plugin_fdm::HeatSolveResult,
            )> {
                let grid = StructuredGrid2D::try_new(
                    nx,
                    ny,
                    x_bounds.0,
                    x_bounds.1,
                    y_bounds.0,
                    y_bounds.1,
                    ghost,
                    grid_layout,
                    bx,
                    by,
                )?;
                let res = solve_heat_2d(
                    &grid,
                    &u0_flat,
                    diffusivity,
                    dt,
                    steps,
                    time_scheme,
                    stencil_order,
                    &linear_solver,
                )?;
                let xs: Vec<f64> = (0..grid.nx).map(|i| grid.x(i)).collect();
                let ys: Vec<f64> = (0..grid.ny).map(|j| grid.y(j)).collect();
                let x_fb = FieldBuffer::new_f64("x", vec![nx], grid_layout.location_tag(), None, xs)?;
                let y_fb = FieldBuffer::new_f64("y", vec![ny], grid_layout.location_tag(), None, ys)?;
                Ok((x_fb, y_fb, res))
            },
        )
        .map_err(diag_to_pyerr)?;

    let info = serde_json::json!({
        "nx": nx,
        "ny": ny,
        "final_time": res.final_time,
        "steps": res.steps,
        "dt": res.dt,
        "scheme": scheme,
        "order": order,
        "solver_id": res.solver_id,
        "total_linear_iterations": res.total_linear_iterations,
        "max_backward_error": res.max_backward_error,
    });
    Ok((
        PyFieldBuffer::from_kernel(res.field),
        PyFieldBuffer::from_kernel(x_fb),
        PyFieldBuffer::from_kernel(y_fb),
        serialize_to_py(py, &info)?,
    ))
}

/// Solves 1D Viscous Burgers `du/dt + d(0.5 u^2)/dx = nu * d^2 u/dx^2` via WENO5-JS + SSPRK3.
#[pyfunction]
#[pyo3(signature = (
    u0,
    nu=0.02,
    t_end=0.5,
    cfl=0.4,
    x_min=0.0,
    x_max=1.0,
    bc="zero_gradient",
    bc_vals=(0.0, 0.0),
    viscous_order=4,
    max_steps=200000
))]
#[allow(clippy::too_many_arguments)]
pub fn fdm_solve_burgers_1d(
    py: Python<'_>,
    u0: &Bound<'_, PyAny>,
    nu: f64,
    t_end: f64,
    cfl: f64,
    x_min: f64,
    x_max: f64,
    bc: &str,
    bc_vals: (f64, f64),
    viscous_order: usize,
    max_steps: usize,
) -> PyResult<(PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
    let u0_vec = extract_1d_f64(py, u0, "u0")?;
    if u0_vec.is_empty() {
        return Err(PyValueError::new_err("Burgers 1D u0 must be non-empty"));
    }
    let nx = u0_vec.len();
    let axis_bc = parse_axis_boundary(bc, bc_vals)?;
    let order = parse_stencil_order(viscous_order)?;

    let (x_fb, res) = py
        .detach(
            || -> kernel::telemetry::KernelResult<(FieldBuffer, plugin_fdm::Burgers1DResult)> {
                let grid = StructuredGrid1D::try_new(
                    nx,
                    x_min,
                    x_max,
                    3,
                    GridLayout::CellCentered,
                    axis_bc,
                )?;
                let cfg = Burgers1DConfig {
                    nu,
                    cfl,
                    t_end,
                    viscous_order: order,
                    max_steps,
                };
                let res = solve_burgers_1d(&grid, &u0_vec, &cfg)?;
                let xs: Vec<f64> = (0..grid.nx).map(|i| grid.x(i)).collect();
                let x_fb = FieldBuffer::new_f64(
                    "x",
                    vec![nx],
                    LocationTag::new("GridCell"),
                    None,
                    xs,
                )?;
                Ok((x_fb, res))
            },
        )
        .map_err(diag_to_pyerr)?;

    let info = serde_json::json!({
        "nx": nx,
        "nu": nu,
        "final_time": res.final_time,
        "steps": res.steps,
        "viscous_order": viscous_order,
    });
    Ok((
        PyFieldBuffer::from_kernel(x_fb),
        PyFieldBuffer::from_kernel(res.field),
        serialize_to_py(py, &info)?,
    ))
}
