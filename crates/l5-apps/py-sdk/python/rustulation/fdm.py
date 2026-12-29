"""PyTorch-style Finite Difference Method frontend (`rustulation.fdm` / `rl.fdm`).

Provides regular 1D/2D/3D Cartesian grids (`Grid`), vectorized sparse stencil assembly
into Rust `CscMatrix` (`laplacian`, `poisson`, `heat_step_matrix`), and central-difference
`grad` — seamlessly sharing the exact same `rl.F.solve` / `rl.F.factorize` / `rl.F.precond("amg")`
/ `rl.F.map_field` backend as FEM and FVM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from . import functional as F
from ._native import (
    CscMatrix,
    FieldBuffer,
    fdm_exact_riemann_1d as _native_exact_riemann_1d,
    fdm_solve_burgers_1d as _native_solve_burgers_1d,
    fdm_solve_euler_1d as _native_solve_euler_1d,
    fdm_solve_heat_2d as _native_solve_heat_2d,
    fdm_solve_poisson_2d as _native_solve_poisson_2d,
    fdm_solve_sod_shock_tube as _native_solve_sod_shock_tube,
)


@dataclass(frozen=True)
class Grid:
    """Structured Cartesian FDM grid in 1D, 2D, or 3D."""

    shape: tuple[int, ...]
    bounds: tuple[tuple[float, float], ...]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        out = 1
        for n in self.shape:
            out *= n
        return out

    @property
    def spacing(self) -> tuple[float, ...]:
        return tuple((hi - lo) / (n - 1) for (lo, hi), n in zip(self.bounds, self.shape))

    @property
    def axes(self) -> tuple[np.ndarray, ...]:
        return tuple(np.linspace(lo, hi, n, dtype=np.float64) for (lo, hi), n in zip(self.bounds, self.shape))

    @property
    def coords(self) -> np.ndarray:
        """Flattened `(N, 3)` Cartesian coordinates (z=0 for 1D/2D) for `rl.F.map_field`."""
        grids = np.meshgrid(*self.axes, indexing="ij")
        pts = np.zeros((self.size, 3), dtype=np.float64)
        for d, g in enumerate(grids):
            pts[:, d] = g.ravel()
        return pts

    @property
    def boundary_mask(self) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=bool)
        for axis in range(self.ndim):
            sl0 = [slice(None)] * self.ndim
            sl1 = [slice(None)] * self.ndim
            sl0[axis] = 0
            sl1[axis] = -1
            mask[tuple(sl0)] = True
            mask[tuple(sl1)] = True
        return mask

    def zeros(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float64)

    def eval_fn(self, fn: Callable[..., np.ndarray | float] | float) -> np.ndarray:
        if not callable(fn):
            return np.full(self.shape, float(fn), dtype=np.float64)
        grids = np.meshgrid(*self.axes, indexing="ij")
        return np.asarray(fn(*grids), dtype=np.float64).reshape(self.shape)


def grid(
    shape: Sequence[int],
    bounds: Sequence[tuple[float, float]] | None = None,
) -> Grid:
    """Creates a 1D, 2D, or 3D regular Cartesian FDM `Grid`."""
    sh = tuple(int(n) for n in shape)
    if not (1 <= len(sh) <= 3) or any(n < 3 for n in sh):
        raise ValueError(f"FDM grid requires 1..3 dimensions with >=3 points per axis, got {sh}")
    if bounds is None:
        bnds = tuple((0.0, 1.0) for _ in sh)
    else:
        bnds = tuple((float(lo), float(hi)) for lo, hi in bounds)
        if len(bnds) != len(sh):
            raise ValueError(f"bounds length {len(bnds)} must match shape dims {len(sh)}")
    return Grid(shape=sh, bounds=bnds)


def _assemble_spd_interior_system(
    g: Grid,
    *,
    diag_shift: float,
    scale: float,
) -> tuple[CscMatrix, np.ndarray]:
    """Builds the symmetric positive-definite matrix `diag_shift * I + scale * (-Laplacian)`
    on interior DOFs (exact Dirichlet elimination) in vectorized NumPy -> Rust `CscMatrix`."""
    inner_shape = tuple(n - 2 for n in g.shape)
    n_int = 1
    for m in inner_shape:
        n_int *= m

    idx_grid = np.arange(n_int, dtype=np.int64).reshape(inner_shape)
    inv_h2 = [1.0 / (h * h) for h in g.spacing]
    diag_val = diag_shift + scale * 2.0 * sum(inv_h2)

    rows_list = [idx_grid.ravel()]
    cols_list = [idx_grid.ravel()]
    vals_list = [np.full(n_int, diag_val, dtype=np.float64)]

    # Only store lower triangle (row > col) for `symmetric_lower` CSC!
    for axis, ih2 in enumerate(inv_h2):
        if inner_shape[axis] < 2:
            continue
        sl_hi = [slice(None)] * g.ndim
        sl_lo = [slice(None)] * g.ndim
        sl_hi[axis] = slice(1, None)
        sl_lo[axis] = slice(0, -1)
        r = idx_grid[tuple(sl_hi)].ravel()
        c = idx_grid[tuple(sl_lo)].ravel()
        rows_list.append(r)
        cols_list.append(c)
        vals_list.append(np.full(r.size, -scale * ih2, dtype=np.float64))

    rows = np.concatenate(rows_list).tolist()
    cols = np.concatenate(cols_list).tolist()
    vals = np.concatenate(vals_list).tolist()
    mat = CscMatrix.from_triplets(n_int, n_int, rows, cols, vals, storage="symmetric_lower")
    return mat, idx_grid


def _apply_dirichlet_bc_to_rhs(
    g: Grid,
    rhs_inner: np.ndarray,
    bc_full: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    b = rhs_inner.copy()
    inv_h2 = [1.0 / (h * h) for h in g.spacing]
    for axis, ih2 in enumerate(inv_h2):
        # Low face (index 0 in full grid -> feeds index 0 in interior)
        sl_b_lo = [slice(None)] * g.ndim
        sl_f_lo = [slice(1, -1)] * g.ndim
        sl_b_lo[axis] = 0
        sl_f_lo[axis] = 0
        b[tuple(sl_b_lo)] += scale * ih2 * bc_full[tuple(sl_f_lo)]

        # High face (index -1 in full grid -> feeds index -1 in interior)
        sl_b_hi = [slice(None)] * g.ndim
        sl_f_hi = [slice(1, -1)] * g.ndim
        sl_b_hi[axis] = -1
        sl_f_hi[axis] = -1
        b[tuple(sl_b_hi)] += scale * ih2 * bc_full[tuple(sl_f_hi)]
    return b


def poisson(
    g: Grid,
    *,
    rhs: Callable[..., np.ndarray | float] | float = 1.0,
    bc: Callable[..., np.ndarray | float] | float = 0.0,
    diffusivity: float = 1.0,
) -> tuple[CscMatrix, np.ndarray]:
    """Assembles the SPD Dirichlet Poisson system `-diffusivity * Laplacian(u) = rhs`
    on interior grid nodes as `(A: CscMatrix, b: ndarray)` ready for `rl.F.solve` / `rl.F.factorize`."""
    mat, _ = _assemble_spd_interior_system(g, diag_shift=0.0, scale=diffusivity)
    rhs_full = g.eval_fn(rhs)
    bc_full = g.eval_fn(bc)
    inner_sl = tuple(slice(1, -1) for _ in range(g.ndim))
    b = _apply_dirichlet_bc_to_rhs(g, rhs_full[inner_sl], bc_full, scale=diffusivity)
    return mat, b.ravel()


def embed_interior(
    g: Grid,
    u_inner: np.ndarray,
    *,
    bc: Callable[..., np.ndarray | float] | float = 0.0,
) -> np.ndarray:
    """Embeds an interior solution vector back into the full grid array with Dirichlet boundaries."""
    out = g.eval_fn(bc).copy()
    inner_sl = tuple(slice(1, -1) for _ in range(g.ndim))
    out[inner_sl] = np.asarray(u_inner, dtype=np.float64).reshape(tuple(n - 2 for n in g.shape))
    return out


def heat_step_matrix(g: Grid, *, dt: float, alpha: float = 1.0) -> CscMatrix:
    """Builds the SPD Backward-Euler implicit heat-equation matrix `I - dt * alpha * Laplacian`
    on interior nodes — factorize ONCE with `rl.F.factorize(M)` and step 100x with `fac.solve(...)`!"""
    mat, _ = _assemble_spd_interior_system(g, diag_shift=1.0, scale=dt * alpha)
    return mat


def heat_step_rhs(
    g: Grid,
    u_prev: np.ndarray,
    *,
    dt: float,
    alpha: float = 1.0,
    source: Callable[..., np.ndarray | float] | float = 0.0,
    bc: Callable[..., np.ndarray | float] | float = 0.0,
) -> np.ndarray:
    """Builds the Backward-Euler interior RHS `u_prev + dt * source + bc_terms`."""
    inner_sl = tuple(slice(1, -1) for _ in range(g.ndim))
    src_full = g.eval_fn(source)
    bc_full = g.eval_fn(bc)
    rhs_in = np.asarray(u_prev, dtype=np.float64)[inner_sl] + dt * src_full[inner_sl]
    return _apply_dirichlet_bc_to_rhs(g, rhs_in, bc_full, scale=dt * alpha).ravel()


def solve_poisson(
    g: Grid,
    *,
    rhs: Callable[..., np.ndarray | float] | float = 1.0,
    bc: Callable[..., np.ndarray | float] | float = 0.0,
    diffusivity: float = 1.0,
    order: int = 2,
    solver: str = "auto",
    precond: str | F.Precond | None = None,
    tol: float = 1e-8,
    max_iters: int = 1000,
) -> np.ndarray:
    """One-call PyTorch-style Dirichlet Poisson solve returning the full grid field.

    When `order=4` on a 2D `Grid` with constant Dirichlet boundary value `bc`, dispatches
    directly to Rust `plugin-fdm`'s 4th-order compact-width 5-point-per-axis elliptic solver.
    """
    if order == 4:
        if g.ndim != 2:
            raise ValueError(f"4th-order solve_poisson currently supports 2D grids, got ndim={g.ndim}")
        if callable(bc):
            raise ValueError("4th-order solve_poisson on Grid currently requires constant scalar `bc`")
        if diffusivity <= 0.0:
            raise ValueError(f"diffusivity must be > 0, got {diffusivity}")
        bc_val = float(bc)
        rhs_full = g.eval_fn(rhs) / float(diffusivity)
        # Grid uses (nx, ny) ij-indexing; plugin-fdm uses (ny, nx) row-major interior nodes
        rhs_inner_yx = np.ascontiguousarray(rhs_full[1:-1, 1:-1].T, dtype=np.float64)
        rust_solver = "faer_lu" if solver == "auto" else solver
        res = solve_poisson_2d(
            rhs_inner_yx,
            bounds=g.bounds,
            order=4,
            layout="node_interior",
            bc_x="dirichlet",
            bc_y="dirichlet",
            bc_x_vals=(bc_val, bc_val),
            bc_y_vals=(bc_val, bc_val),
            solver=rust_solver,
            tol=tol,
            max_iters=max_iters,
        )
        return embed_interior(g, res.u.T.ravel(), bc=bc_val)
    if order != 2:
        raise ValueError(f"Unsupported Poisson stencil order {order} (expected 2 or 4)")

    A, b = poisson(g, rhs=rhs, bc=bc, diffusivity=diffusivity)
    u_in = F.solve(A, b, solver=solver, precond=precond, tol=tol, max_iters=max_iters)
    return embed_interior(g, u_in, bc=bc)


def grad(g: Grid, field: np.ndarray) -> tuple[np.ndarray, ...]:
    """Second-order central-difference gradient on `Grid`."""
    arr = np.asarray(field, dtype=np.float64).reshape(g.shape)
    out = np.gradient(arr, *g.spacing, edge_order=2)
    return (out,) if g.ndim == 1 else tuple(out)


@dataclass
class Euler1DResult:
    """Result of a Rust `plugin-fdm` 1D Compressible Euler WENO5-JS + SSPRK3 simulation."""

    x_buf: FieldBuffer
    rho_buf: FieldBuffer
    velocity_buf: FieldBuffer
    pressure_buf: FieldBuffer
    energy_buf: FieldBuffer
    info: dict[str, Any]

    @property
    def x(self) -> np.ndarray:
        return self.x_buf.as_numpy()

    @property
    def rho(self) -> np.ndarray:
        return self.rho_buf.as_numpy()

    @property
    def velocity(self) -> np.ndarray:
        return self.velocity_buf.as_numpy()

    @property
    def pressure(self) -> np.ndarray:
        return self.pressure_buf.as_numpy()

    @property
    def energy(self) -> np.ndarray:
        return self.energy_buf.as_numpy()

    @property
    def final_time(self) -> float:
        return float(self.info["final_time"])

    @property
    def steps(self) -> int:
        return int(self.info["steps"])

    def exact_riemann(
        self,
        *,
        left: tuple[float, float, float] = (1.0, 0.0, 1.0),
        right: tuple[float, float, float] = (0.125, 0.0, 0.1),
        gamma: float | None = None,
        x0: float | None = None,
        t: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates Toro's exact 1D Riemann solution `(rho, u, p)` on this result's cell centers."""
        return exact_riemann_1d(
            self.x,
            left=left,
            right=right,
            gamma=float(self.info.get("gamma", 1.4)) if gamma is None else gamma,
            x0=float(self.info.get("diaphragm_x", 0.5)) if x0 is None else x0,
            t=self.final_time if t is None else t,
        )


@dataclass
class Poisson2DResult:
    """Result of a Rust `plugin-fdm` 2D Poisson solve (`u` has shape `(ny, nx)`)."""

    field: FieldBuffer
    x_buf: FieldBuffer
    y_buf: FieldBuffer
    info: dict[str, Any]

    @property
    def u(self) -> np.ndarray:
        return self.field.as_numpy()

    @property
    def x(self) -> np.ndarray:
        return self.x_buf.as_numpy()

    @property
    def y(self) -> np.ndarray:
        return self.y_buf.as_numpy()

    @property
    def solver_id(self) -> str:
        return str(self.info["solver_id"])

    @property
    def iterations(self) -> int | None:
        val = self.info.get("iterations")
        return None if val is None else int(val)

    @property
    def backward_error(self) -> float:
        return float(self.info["backward_error"])

    @property
    def relative_residual(self) -> float:
        return float(self.info["relative_residual"])

    @property
    def order(self) -> int:
        return int(self.info["order"])


@dataclass
class Heat2DResult:
    """Result of a Rust `plugin-fdm` 2D implicit heat diffusion solve (`u` has shape `(ny, nx)`)."""

    field: FieldBuffer
    x_buf: FieldBuffer
    y_buf: FieldBuffer
    info: dict[str, Any]

    @property
    def u(self) -> np.ndarray:
        return self.field.as_numpy()

    @property
    def x(self) -> np.ndarray:
        return self.x_buf.as_numpy()

    @property
    def y(self) -> np.ndarray:
        return self.y_buf.as_numpy()

    @property
    def final_time(self) -> float:
        return float(self.info["final_time"])

    @property
    def steps(self) -> int:
        return int(self.info["steps"])

    @property
    def solver_id(self) -> str:
        return str(self.info["solver_id"])


@dataclass
class Burgers1DResult:
    """Result of a Rust `plugin-fdm` 1D Viscous Burgers WENO5-JS + SSPRK3 solve."""

    x_buf: FieldBuffer
    field: FieldBuffer
    info: dict[str, Any]

    @property
    def x(self) -> np.ndarray:
        return self.x_buf.as_numpy()

    @property
    def u(self) -> np.ndarray:
        return self.field.as_numpy()

    @property
    def final_time(self) -> float:
        return float(self.info["final_time"])

    @property
    def steps(self) -> int:
        return int(self.info["steps"])


def solve_sod_shock_tube(
    nx: int = 200,
    *,
    t_end: float = 0.2,
    gamma: float = 1.4,
    cfl: float = 0.45,
    diaphragm_x: float = 0.5,
    x_min: float = 0.0,
    x_max: float = 1.0,
    flux: str = "hll",
    reconstruction: str = "characteristic_weno5",
    max_steps: int = 200_000,
) -> Euler1DResult:
    """Solves the 1D Sod shock tube using Rust `plugin-fdm` WENO5-JS + HLL/Rusanov + SSPRK3."""
    x_fb, rho_fb, u_fb, p_fb, e_fb, info = _native_solve_sod_shock_tube(
        nx=nx,
        t_end=t_end,
        gamma=gamma,
        cfl=cfl,
        diaphragm_x=diaphragm_x,
        x_min=x_min,
        x_max=x_max,
        flux=flux,
        reconstruction=reconstruction,
        max_steps=max_steps,
    )
    return Euler1DResult(
        x_buf=x_fb,
        rho_buf=rho_fb,
        velocity_buf=u_fb,
        pressure_buf=p_fb,
        energy_buf=e_fb,
        info=dict(info),
    )


def solve_euler_1d(
    rho0: Sequence[float] | np.ndarray,
    u0: Sequence[float] | np.ndarray,
    p0: Sequence[float] | np.ndarray,
    *,
    bounds: tuple[float, float] = (0.0, 1.0),
    t_end: float = 0.2,
    gamma: float = 1.4,
    cfl: float = 0.45,
    bc: str = "zero_gradient",
    flux: str = "hll",
    reconstruction: str = "characteristic_weno5",
    max_steps: int = 200_000,
) -> Euler1DResult:
    """Solves 1D Compressible Euler from custom primitive `(rho0, u0, p0)` via Rust WENO5-JS."""
    x_fb, rho_fb, u_fb, p_fb, e_fb, info = _native_solve_euler_1d(
        rho0,
        u0,
        p0,
        x_min=float(bounds[0]),
        x_max=float(bounds[1]),
        t_end=t_end,
        gamma=gamma,
        cfl=cfl,
        bc=bc,
        flux=flux,
        reconstruction=reconstruction,
        max_steps=max_steps,
    )
    return Euler1DResult(
        x_buf=x_fb,
        rho_buf=rho_fb,
        velocity_buf=u_fb,
        pressure_buf=p_fb,
        energy_buf=e_fb,
        info=dict(info),
    )


def exact_riemann_1d(
    x: Sequence[float] | np.ndarray,
    *,
    left: tuple[float, float, float] = (1.0, 0.0, 1.0),
    right: tuple[float, float, float] = (0.125, 0.0, 0.1),
    gamma: float = 1.4,
    x0: float = 0.5,
    t: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates Toro's exact analytical 1D ideal-gas Riemann solution `(rho, u, p)`."""
    rho_fb, u_fb, p_fb = _native_exact_riemann_1d(
        x, left=left, right=right, gamma=gamma, x0=x0, t=t
    )
    return (
        rho_fb.as_numpy().copy(),
        u_fb.as_numpy().copy(),
        p_fb.as_numpy().copy(),
    )


def _eval_2d_rust_grid_field(
    nx: int,
    ny: int,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    layout: str,
    fn_or_arr: Callable[[np.ndarray, np.ndarray], np.ndarray] | np.ndarray | float,
) -> np.ndarray:
    if not callable(fn_or_arr):
        arr = np.asarray(fn_or_arr, dtype=np.float64)
        if arr.ndim == 0:
            return np.full((ny, nx), float(arr), dtype=np.float64)
        if arr.shape != (ny, nx):
            raise ValueError(f"Expected 2D array shape ({ny}, {nx}), got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float64)
    (x0, x1), (y0, y1) = bounds
    if layout.strip().lower() in ("cell_centered", "cell"):
        dx = (x1 - x0) / nx
        dy = (y1 - y0) / ny
        xs = x0 + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        ys = y0 + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    else:
        dx = (x1 - x0) / (nx + 1)
        dy = (y1 - y0) / (ny + 1)
        xs = x0 + (np.arange(nx, dtype=np.float64) + 1.0) * dx
        ys = y0 + (np.arange(ny, dtype=np.float64) + 1.0) * dy
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.ascontiguousarray(np.asarray(fn_or_arr(xx, yy), dtype=np.float64).reshape((ny, nx)))


def solve_poisson_2d(
    rhs: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | float,
    *,
    nx: int | None = None,
    ny: int | None = None,
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    order: int = 4,
    layout: str = "node_interior",
    bc_x: str = "dirichlet",
    bc_y: str = "dirichlet",
    bc_x_vals: tuple[float, float] = (0.0, 0.0),
    bc_y_vals: tuple[float, float] = (0.0, 0.0),
    solver: str = "auto",
    tol: float = 1e-10,
    max_iters: int = 1000,
) -> Poisson2DResult:
    """Solves 2D Poisson `-Delta u = rhs` using Rust `plugin-fdm` (2nd or 4th-order stencils).

    `rhs` may be a 2D array of shape `(ny, nx)` or a callable `rhs(X, Y)` together with `(nx, ny)`.
    """
    if isinstance(rhs, np.ndarray) and rhs.ndim == 2:
        ny_val, nx_val = rhs.shape
        rhs_arr = np.ascontiguousarray(rhs, dtype=np.float64)
    else:
        if nx is None or ny is None:
            raise ValueError("solve_poisson_2d requires `nx` and `ny` when `rhs` is a callable or scalar")
        nx_val, ny_val = int(nx), int(ny)
        rhs_arr = _eval_2d_rust_grid_field(nx_val, ny_val, bounds, layout, rhs)

    field_fb, x_fb, y_fb, info = _native_solve_poisson_2d(
        rhs_arr,
        x_bounds=(float(bounds[0][0]), float(bounds[0][1])),
        y_bounds=(float(bounds[1][0]), float(bounds[1][1])),
        order=order,
        layout=layout,
        bc_x=bc_x,
        bc_y=bc_y,
        bc_x_vals=bc_x_vals,
        bc_y_vals=bc_y_vals,
        solver=solver,
        tol=tol,
        max_iters=max_iters,
    )
    return Poisson2DResult(field=field_fb, x_buf=x_fb, y_buf=y_fb, info=dict(info))


def solve_heat_2d(
    u0: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | float,
    *,
    diffusivity: float,
    dt: float,
    steps: int,
    nx: int | None = None,
    ny: int | None = None,
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
    scheme: str = "crank_nicolson",
    order: int = 2,
    layout: str = "node_interior",
    bc_x: str = "dirichlet",
    bc_y: str = "dirichlet",
    bc_x_vals: tuple[float, float] = (0.0, 0.0),
    bc_y_vals: tuple[float, float] = (0.0, 0.0),
    solver: str = "auto",
    tol: float = 1e-10,
    max_iters: int = 1000,
) -> Heat2DResult:
    """Solves 2D Heat equation `du/dt = diffusivity * Delta u` via Rust `plugin-fdm` Crank-Nicolson / BE."""
    if isinstance(u0, np.ndarray) and u0.ndim == 2:
        u0_arr = np.ascontiguousarray(u0, dtype=np.float64)
    else:
        if nx is None or ny is None:
            raise ValueError("solve_heat_2d requires `nx` and `ny` when `u0` is a callable or scalar")
        u0_arr = _eval_2d_rust_grid_field(int(nx), int(ny), bounds, layout, u0)

    field_fb, x_fb, y_fb, info = _native_solve_heat_2d(
        u0_arr,
        diffusivity=diffusivity,
        dt=dt,
        steps=steps,
        x_bounds=(float(bounds[0][0]), float(bounds[0][1])),
        y_bounds=(float(bounds[1][0]), float(bounds[1][1])),
        scheme=scheme,
        order=order,
        layout=layout,
        bc_x=bc_x,
        bc_y=bc_y,
        bc_x_vals=bc_x_vals,
        bc_y_vals=bc_y_vals,
        solver=solver,
        tol=tol,
        max_iters=max_iters,
    )
    return Heat2DResult(field=field_fb, x_buf=x_fb, y_buf=y_fb, info=dict(info))


def solve_burgers_1d(
    u0: Sequence[float] | np.ndarray,
    *,
    nu: float = 0.02,
    t_end: float = 0.5,
    cfl: float = 0.4,
    bounds: tuple[float, float] = (0.0, 1.0),
    bc: str = "zero_gradient",
    bc_vals: tuple[float, float] = (0.0, 0.0),
    viscous_order: int = 4,
    max_steps: int = 200_000,
) -> Burgers1DResult:
    """Solves 1D Viscous Burgers `du/dt + d(0.5*u^2)/dx = nu * d^2 u/dx^2` via Rust `plugin-fdm`."""
    x_fb, field_fb, info = _native_solve_burgers_1d(
        u0,
        nu=nu,
        t_end=t_end,
        cfl=cfl,
        x_min=float(bounds[0]),
        x_max=float(bounds[1]),
        bc=bc,
        bc_vals=bc_vals,
        viscous_order=viscous_order,
        max_steps=max_steps,
    )
    return Burgers1DResult(x_buf=x_fb, field=field_fb, info=dict(info))


__all__ = [
    "Grid",
    "grid",
    "poisson",
    "embed_interior",
    "heat_step_matrix",
    "heat_step_rhs",
    "solve_poisson",
    "grad",
    "Euler1DResult",
    "Poisson2DResult",
    "Heat2DResult",
    "Burgers1DResult",
    "solve_sod_shock_tube",
    "solve_euler_1d",
    "exact_riemann_1d",
    "solve_poisson_2d",
    "solve_heat_2d",
    "solve_burgers_1d",
]
