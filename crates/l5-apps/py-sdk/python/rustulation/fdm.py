"""PyTorch-style Finite Difference Method frontend (`rustulation.fdm` / `rl.fdm`).

Provides regular 1D/2D/3D Cartesian grids (`Grid`), vectorized sparse stencil assembly
into Rust `CscMatrix` (`laplacian`, `poisson`, `heat_step_matrix`), and central-difference
`grad` — seamlessly sharing the exact same `rl.F.solve` / `rl.F.factorize` / `rl.F.precond("amg")`
/ `rl.F.map_field` backend as FEM and FVM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import functional as F
from ._native import CscMatrix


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
    solver: str = "auto",
    precond: str | F.Precond | None = None,
    tol: float = 1e-8,
    max_iters: int = 1000,
) -> np.ndarray:
    """One-call PyTorch-style Dirichlet Poisson solve returning the full grid field."""
    A, b = poisson(g, rhs=rhs, bc=bc, diffusivity=diffusivity)
    u_in = F.solve(A, b, solver=solver, precond=precond, tol=tol, max_iters=max_iters)
    return embed_interior(g, u_in, bc=bc)


def grad(g: Grid, field: np.ndarray) -> tuple[np.ndarray, ...]:
    """Second-order central-difference gradient on `Grid`."""
    arr = np.asarray(field, dtype=np.float64).reshape(g.shape)
    out = np.gradient(arr, *g.spacing, edge_order=2)
    return (out,) if g.ndim == 1 else tuple(out)


__all__ = [
    "Grid",
    "grid",
    "poisson",
    "embed_interior",
    "heat_step_matrix",
    "heat_step_rhs",
    "solve_poisson",
    "grad",
]
