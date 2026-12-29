"""PyTorch-style functional API (`rustulation.functional` / `rl.F`).

Provides unified, value-oriented algebra, spatial field transfer, and profiling
primitives shared identically across FEM, FVM, FDM, and MPM — hiding `StateBag`,
string slot names, and manual `node_id` / `depends_on` plumbing completely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ._native import (
    CscMatrix,
    FieldBuffer,
    StateBag,
    auto_solve as _auto_solve,
    map_field as _native_map_field,
    profile,
    profiler_enabled,
    select_solver,
)


def _as_f64_1d(vec: np.ndarray | FieldBuffer | Sequence[float]) -> np.ndarray:
    if isinstance(vec, FieldBuffer):
        return np.ascontiguousarray(vec.as_numpy(), dtype=np.float64).ravel()
    return np.ascontiguousarray(vec, dtype=np.float64).ravel()


class Factor:
    """Reusable zero-copy `Arc` sparse direct factorization (`analyze` + `factorize`).

    Call `factor.solve(b)` across as many right-hand sides as needed without
    re-factorizing the matrix.
    """

    def __init__(self, matrix: CscMatrix, *, solver: str = "faer_llt") -> None:
        self._matrix = matrix
        self._solver = solver
        self._bag = StateBag()
        dummy_rhs = np.zeros(matrix.nrows, dtype=np.float64)
        self._bag.put_reduced_system("f.sys", matrix, dummy_rhs)
        self._analyze_info = self._bag.invoke_op(
            "solver.analyze",
            {"algebraic": "f.sys"},
            {"symbolic": "f.sym"},
            {"solver": solver},
        )
        self._factor_info = self._bag.invoke_op(
            "solver.factorize",
            {"algebraic": "f.sys", "symbolic": "f.sym"},
            {"numeric": "f.num"},
        )
        self.solve_count = 0

    @property
    def solver(self) -> str:
        return self._solver

    @property
    def matrix(self) -> CscMatrix:
        return self._matrix

    def solve(
        self,
        rhs: np.ndarray | FieldBuffer | Sequence[float],
        *,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        b = _as_f64_1d(rhs)
        self._bag.put_reduced_system("f.sys", self._matrix, b, bump_rhs_only=True)
        info = self._bag.invoke_op(
            "solver.solve",
            {"algebraic": "f.sys", "numeric": "f.num"},
            {"solution": "f.sol"},
        )
        self.solve_count += 1
        u = self._bag.get_linear_solution("f.sol").as_numpy().copy()
        return (u, info) if return_info else u

    def solve_many(
        self, rhs_list: Sequence[np.ndarray | FieldBuffer | Sequence[float]]
    ) -> list[np.ndarray]:
        return [self.solve(b) for b in rhs_list]


class Precond:
    """Reusable zero-copy `Arc` iterative preconditioner (`amg` / `jacobi` / `ilu0` / `identity`)."""

    def __init__(self, matrix: CscMatrix, *, kind: str = "amg") -> None:
        self._matrix = matrix
        self._kind = kind
        self._bag = StateBag()
        dummy_rhs = np.zeros(matrix.nrows, dtype=np.float64)
        self._bag.put_reduced_system("p.sys", matrix, dummy_rhs)
        self._setup_info = self._bag.invoke_op(
            "precond.setup",
            {"algebraic": "p.sys"},
            {"precond": "p.pc"},
            {"precond": kind},
        )
        self.solve_count = 0

    @property
    def kind(self) -> str:
        return self._kind

    def solve(
        self,
        rhs: np.ndarray | FieldBuffer | Sequence[float],
        *,
        solver: str = "pcg",
        tol: float = 1e-10,
        max_iters: int = 1000,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        b = _as_f64_1d(rhs)
        self._bag.put_reduced_system("p.sys", self._matrix, b, bump_rhs_only=True)
        info = self._bag.invoke_op(
            "solver.iterative",
            {"algebraic": "p.sys", "precond": "p.pc"},
            {"solution": "p.sol"},
            {"solver": solver, "tol": tol, "max_iters": max_iters},
        )
        self.solve_count += 1
        u = self._bag.get_linear_solution("p.sol").as_numpy().copy()
        return (u, info) if return_info else u


def factorize(matrix: CscMatrix, *, solver: str = "faer_llt") -> Factor:
    """Computes a reusable `Factor` (`analyze` + `factorize`) over `matrix`."""
    return Factor(matrix, solver=solver)


def precond(matrix: CscMatrix, *, kind: str = "amg") -> Precond:
    """Builds a reusable iterative `Precond` (`amg`, `jacobi`, `ilu0`, `identity`)."""
    return Precond(matrix, kind=kind)


def solve(
    matrix: CscMatrix,
    rhs: np.ndarray | FieldBuffer | Sequence[float],
    *,
    solver: str = "auto",
    precond: str | Precond | None = None,
    tol: float = 1e-10,
    max_iters: int = 1000,
    memory_budget_bytes: int | None = None,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Unified linear solver shared by FEM, FVM, FDM, and MPM.

    - `solver="auto"` (default): runs O(nnz) adaptive matrix profiling with automatic fallback.
    - `solver="pcg" | "gmres" | "minres"`: runs Krylov solver with `precond` (default `"amg"`).
    - `solver="faer_llt" | "faer_lu" | ...`: runs direct sparse backend.
    """
    b = _as_f64_1d(rhs)
    norm = solver.strip().lower()

    if isinstance(precond, Precond):
        return precond.solve(
            b,
            solver="pcg" if norm == "auto" else norm,
            tol=tol,
            max_iters=max_iters,
            return_info=return_info,
        )

    if norm == "auto":
        u_buf, info = _auto_solve(
            matrix,
            b,
            tol=tol,
            max_iters=max_iters,
            memory_budget_bytes=memory_budget_bytes,
        )
        u = u_buf.as_numpy().copy()
        return (u, info) if return_info else u

    if norm in ("pcg", "gmres", "minres", "solver.pcg", "solver.gmres", "solver.minres"):
        pc_kind = precond or "amg"
        pc = Precond(matrix, kind=pc_kind)
        return pc.solve(b, solver=norm, tol=tol, max_iters=max_iters, return_info=return_info)

    fac = Factor(matrix, solver=norm)
    return fac.solve(b, return_info=return_info)


@dataclass
class MappedField:
    """Result of cross-mesh / cross-method spatial field transfer (`kits::transfer`)."""

    buffer: FieldBuffer
    report: dict[str, Any]

    @property
    def values(self) -> np.ndarray:
        return self.buffer.as_numpy()


def map_field(
    src_points: np.ndarray | FieldBuffer,
    src_values: np.ndarray | FieldBuffer,
    dst_points: np.ndarray | FieldBuffer,
    *,
    method: str = "idw",
    k: int = 4,
    power: float = 2.0,
    radius: float | None = None,
    return_report: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Maps scalar `[N]` or vector `[N, C]` fields across arbitrary non-matching meshes in-process."""
    src_p = src_points.as_numpy() if isinstance(src_points, FieldBuffer) else src_points
    dst_p = dst_points.as_numpy() if isinstance(dst_points, FieldBuffer) else dst_points
    fb, rep = _native_map_field(
        src_p,
        src_values,
        dst_p,
        method=method,
        k=k,
        power=power,
        radius=radius,
    )
    vals = fb.as_numpy().copy()
    return (vals, rep) if return_report else vals


__all__ = [
    "Factor",
    "Precond",
    "MappedField",
    "factorize",
    "precond",
    "solve",
    "select_solver",
    "map_field",
    "profile",
    "profiler_enabled",
]
