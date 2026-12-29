"""PyTorch-style Pure Mathematical Optimization API (`rustulation.optim` / `rl.optim`).

Wraps L2 `plugin-solvers::optim` Rust optimizers directly via PyO3:
- `lbfgsb`: Bound-constrained limited-memory BFGS-B (`LbfgsbOptimizer`)
- `MmaOptimizer` / `mma_step`: Svanberg (1987) Method of Moving Asymptotes (`MmaOptimizer`)
- `nelder_mead`: Box-constrained Gao-Han adaptive Nelder-Mead simplex (`NelderMeadOptimizer`)
- `powell`: Box-constrained Powell conjugate direction (`PowellOptimizer`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ._native import (
    MmaOptimizer as _NativeMmaOptimizer,
    optim_lbfgsb as _native_lbfgsb,
    optim_nelder_mead as _native_nelder_mead,
    optim_powell as _native_powell,
)


@dataclass
class OptimResult:
    """Result returned by gradient-based `rl.optim.lbfgsb`."""

    x: np.ndarray
    f_val: float
    grad_norm: float
    iterations: int
    converged: bool
    func_evals: int
    history: list[dict[str, Any]]


@dataclass
class DerivativeFreeResult:
    """Result returned by `rl.optim.nelder_mead` and `rl.optim.powell`."""

    x: np.ndarray
    f_val: float
    iterations: int
    func_evals: int
    converged: bool
    x_spread: float
    f_spread: float
    history: list[dict[str, Any]]


@dataclass
class MmaStepResult:
    """Result of one outer Svanberg MMA iteration."""

    x_next: np.ndarray
    lam: np.ndarray
    y_slack: np.ndarray
    lower_asymptotes: np.ndarray
    upper_asymptotes: np.ndarray
    outer_iter: int
    step_norm: float
    dual_grad_norm: float
    dual_iters: int
    dual_converged: bool
    max_constraint_violation: float
    kkt_norm: float

    @property
    def lambda_(self) -> np.ndarray:
        return self.lam


@dataclass
class MmaRunResult:
    """Result of an outer `MmaOptimizer.optimize(...)` run."""

    x: np.ndarray
    f0: float
    g: np.ndarray
    lam: np.ndarray
    iterations: int
    kkt_norm: float
    step_norm: float
    converged: bool

    @property
    def lambda_(self) -> np.ndarray:
        return self.lam


def _resolve_box_bounds(
    n: int,
    bounds: Any | None,
    lower: Sequence[float] | np.ndarray | float | None,
    upper: Sequence[float] | np.ndarray | float | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if lower is not None or upper is not None:
        lo = None if lower is None else (
            np.full(n, float(lower), dtype=np.float64)
            if np.isscalar(lower)
            else np.asarray(lower, dtype=np.float64).ravel()
        )
        hi = None if upper is None else (
            np.full(n, float(upper), dtype=np.float64)
            if np.isscalar(upper)
            else np.asarray(upper, dtype=np.float64).ravel()
        )
        return lo, hi

    if bounds is None:
        return None, None

    # Tuple of two 1D numpy arrays: (lower_arr, upper_arr)
    if (
        isinstance(bounds, tuple)
        and len(bounds) == 2
        and isinstance(bounds[0], np.ndarray)
        and isinstance(bounds[1], np.ndarray)
    ):
        return (
            np.asarray(bounds[0], dtype=np.float64).ravel(),
            np.asarray(bounds[1], dtype=np.float64).ravel(),
        )

    b_seq = list(bounds)
    # SciPy-style per-variable sequence of (lo_i, hi_i) pairs (length n)
    if len(b_seq) == n and all(
        isinstance(item, (tuple, list))
        and len(item) == 2
        and (item[0] is None or np.isscalar(item[0]))
        and (item[1] is None or np.isscalar(item[1]))
        for item in b_seq
    ):
        lo = np.array(
            [-np.inf if pair[0] is None else float(pair[0]) for pair in b_seq],
            dtype=np.float64,
        )
        hi = np.array(
            [np.inf if pair[1] is None else float(pair[1]) for pair in b_seq],
            dtype=np.float64,
        )
        return lo, hi

    # Pair of (lower_seq, upper_seq)
    if len(b_seq) == 2:
        lo = (
            np.full(n, float(b_seq[0]), dtype=np.float64)
            if np.isscalar(b_seq[0])
            else np.asarray(b_seq[0], dtype=np.float64).ravel()
        )
        hi = (
            np.full(n, float(b_seq[1]), dtype=np.float64)
            if np.isscalar(b_seq[1])
            else np.asarray(b_seq[1], dtype=np.float64).ravel()
        )
        return lo, hi

    raise ValueError(
        f"Unsupported bounds format for n={n}; expected [(lo_i, hi_i), ...] or (lower, upper)"
    )


def lbfgsb(
    fn_and_grad: Callable[[np.ndarray], tuple[float, Sequence[float] | np.ndarray]],
    x0: Sequence[float] | np.ndarray,
    *,
    bounds: Any | None = None,
    lower: Sequence[float] | np.ndarray | float | None = None,
    upper: Sequence[float] | np.ndarray | float | None = None,
    memory: int = 10,
    max_iters: int = 1000,
    tol: float = 1e-8,
    f_tol: float = 0.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_ls_evals: int = 40,
    record_history: bool = True,
) -> OptimResult:
    """Minimizes `fn_and_grad(x) -> (f, grad)` subject to optional box bounds via L-BFGS-B."""
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    lo, hi = _resolve_box_bounds(x0_arr.size, bounds, lower, upper)
    raw = _native_lbfgsb(
        fn_and_grad,
        x0_arr,
        lower=lo,
        upper=hi,
        memory=memory,
        max_iters=max_iters,
        grad_tol=tol,
        f_tol=f_tol,
        c1=c1,
        c2=c2,
        max_ls_evals=max_ls_evals,
        record_history=record_history,
    )
    return OptimResult(
        x=np.asarray(raw["x"], dtype=np.float64),
        f_val=float(raw["f_val"]),
        grad_norm=float(raw["grad_norm"]),
        iterations=int(raw["iterations"]),
        converged=bool(raw["converged"]),
        func_evals=int(raw["func_evals"]),
        history=list(raw.get("history", [])),
    )


def nelder_mead(
    fn: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    *,
    bounds: Any | None = None,
    lower: Sequence[float] | np.ndarray | float | None = None,
    upper: Sequence[float] | np.ndarray | float | None = None,
    max_iters: int = 2000,
    max_evals: int = 10000,
    tol: float = 1e-8,
    f_tol: float | None = None,
    initial_step: float = 0.05,
    adaptive: bool = True,
    record_history: bool = True,
) -> DerivativeFreeResult:
    """Minimizes a derivative-free scalar objective `fn(x) -> f` via box-constrained Nelder-Mead."""
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    lo, hi = _resolve_box_bounds(x0_arr.size, bounds, lower, upper)
    resolved_f_tol = tol if f_tol is None else f_tol
    raw = _native_nelder_mead(
        fn,
        x0_arr,
        lower=lo,
        upper=hi,
        max_iters=max_iters,
        max_evals=max_evals,
        x_tol=tol,
        f_tol=resolved_f_tol,
        initial_step=initial_step,
        adaptive=adaptive,
        record_history=record_history,
    )
    return DerivativeFreeResult(
        x=np.asarray(raw["x"], dtype=np.float64),
        f_val=float(raw["f_val"]),
        iterations=int(raw["iterations"]),
        func_evals=int(raw["func_evals"]),
        converged=bool(raw["converged"]),
        x_spread=float(raw["x_spread"]),
        f_spread=float(raw["f_spread"]),
        history=list(raw.get("history", [])),
    )


def powell(
    fn: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    *,
    bounds: Any | None = None,
    lower: Sequence[float] | np.ndarray | float | None = None,
    upper: Sequence[float] | np.ndarray | float | None = None,
    max_iters: int = 500,
    max_evals: int = 20000,
    tol: float = 1e-8,
    f_tol: float | None = None,
    line_tol: float = 1e-9,
    max_line_iters: int = 80,
    record_history: bool = True,
) -> DerivativeFreeResult:
    """Minimizes a derivative-free scalar objective `fn(x) -> f` via box-constrained Powell."""
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    lo, hi = _resolve_box_bounds(x0_arr.size, bounds, lower, upper)
    resolved_f_tol = tol if f_tol is None else f_tol
    raw = _native_powell(
        fn,
        x0_arr,
        lower=lo,
        upper=hi,
        max_iters=max_iters,
        max_evals=max_evals,
        x_tol=tol,
        f_tol=resolved_f_tol,
        line_tol=line_tol,
        max_line_iters=max_line_iters,
        record_history=record_history,
    )
    return DerivativeFreeResult(
        x=np.asarray(raw["x"], dtype=np.float64),
        f_val=float(raw["f_val"]),
        iterations=int(raw["iterations"]),
        func_evals=int(raw["func_evals"]),
        converged=bool(raw["converged"]),
        x_spread=float(raw["x_spread"]),
        f_spread=float(raw["f_spread"]),
        history=list(raw.get("history", [])),
    )


def _to_mma_step_result(raw: dict[str, Any]) -> MmaStepResult:
    return MmaStepResult(
        x_next=np.asarray(raw["x_next"], dtype=np.float64),
        lam=np.asarray(raw["lambda"], dtype=np.float64),
        y_slack=np.asarray(raw["y_slack"], dtype=np.float64),
        lower_asymptotes=np.asarray(raw["lower_asymptotes"], dtype=np.float64),
        upper_asymptotes=np.asarray(raw["upper_asymptotes"], dtype=np.float64),
        outer_iter=int(raw["outer_iter"]),
        step_norm=float(raw["step_norm"]),
        dual_grad_norm=float(raw["dual_grad_norm"]),
        dual_iters=int(raw["dual_iters"]),
        dual_converged=bool(raw["dual_converged"]),
        max_constraint_violation=float(raw["max_constraint_violation"]),
        kkt_norm=float(raw["kkt_norm"]),
    )


class MmaOptimizer:
    """Stateful Svanberg (1987) Method of Moving Asymptotes optimizer (`plugin_solvers::optim`)."""

    def __init__(
        self,
        n: int,
        m: int,
        lower: Sequence[float] | np.ndarray | float | None = None,
        upper: Sequence[float] | np.ndarray | float | None = None,
        *,
        asy_init: float = 0.5,
        asy_incr: float = 1.2,
        asy_decr: float = 0.7,
        asy_min_factor: float = 0.01,
        asy_max_factor: float = 10.0,
        move_limit: float = 0.2,
        albefa: float = 0.1,
        raa0: float = 1e-5,
        c_penalty: float = 1000.0,
        d_penalty: float = 1.0,
        auto_scale_penalty: bool = True,
        dual_tol: float = 1e-10,
        dual_max_iters: int = 200,
    ) -> None:
        self._inner = _NativeMmaOptimizer(
            n,
            m,
            lower=lower,
            upper=upper,
            asy_init=asy_init,
            asy_incr=asy_incr,
            asy_decr=asy_decr,
            asy_min_factor=asy_min_factor,
            asy_max_factor=asy_max_factor,
            move_limit=move_limit,
            albefa=albefa,
            raa0=raa0,
            c_penalty=c_penalty,
            d_penalty=d_penalty,
            auto_scale_penalty=auto_scale_penalty,
            dual_tol=dual_tol,
            dual_max_iters=dual_max_iters,
        )

    @property
    def n(self) -> int:
        return int(self._inner.n)

    @property
    def m(self) -> int:
        return int(self._inner.m)

    @property
    def outer_iter(self) -> int:
        return int(self._inner.outer_iter)

    def reset(self) -> None:
        self._inner.reset()

    def step(
        self,
        x: Sequence[float] | np.ndarray,
        f0: float,
        df0_dx: Sequence[float] | np.ndarray,
        g: Sequence[float] | np.ndarray,
        dg_dx: Sequence[Sequence[float]] | np.ndarray,
        *,
        lower: Sequence[float] | np.ndarray | float | None = None,
        upper: Sequence[float] | np.ndarray | float | None = None,
    ) -> MmaStepResult:
        """Executes one outer MMA subproblem update, returning `MmaStepResult`."""
        raw = self._inner.step(
            x,
            float(f0),
            df0_dx,
            g,
            dg_dx,
            lower=lower,
            upper=upper,
        )
        return _to_mma_step_result(raw)

    def optimize(
        self,
        eval_fn: Callable[
            [np.ndarray],
            tuple[
                float,
                Sequence[float] | np.ndarray,
                Sequence[float] | np.ndarray,
                Sequence[Sequence[float]] | np.ndarray,
            ],
        ],
        x0: Sequence[float] | np.ndarray,
        *,
        lower: Sequence[float] | np.ndarray | float | None = None,
        upper: Sequence[float] | np.ndarray | float | None = None,
        max_outer_iters: int = 200,
        step_tol: float = 1e-6,
        kkt_tol: float = 1e-5,
    ) -> MmaRunResult:
        """Drives an outer MMA optimization loop calling `eval_fn(x) -> (f0, df0_dx, g, dg_dx)`."""
        raw = self._inner.optimize(
            eval_fn,
            x0,
            lower=lower,
            upper=upper,
            max_outer_iters=max_outer_iters,
            step_tol=step_tol,
            kkt_tol=kkt_tol,
        )
        return MmaRunResult(
            x=np.asarray(raw["x"], dtype=np.float64),
            f0=float(raw["f0"]),
            g=np.asarray(raw["g"], dtype=np.float64),
            lam=np.asarray(raw["lambda"], dtype=np.float64),
            iterations=int(raw["iterations"]),
            kkt_norm=float(raw["kkt_norm"]),
            step_norm=float(raw["step_norm"]),
            converged=bool(raw["converged"]),
        )

    def __repr__(self) -> str:
        return repr(self._inner)


def mma_step(
    x: Sequence[float] | np.ndarray,
    f0: float,
    df0_dx: Sequence[float] | np.ndarray,
    g: Sequence[float] | np.ndarray,
    dg_dx: Sequence[Sequence[float]] | np.ndarray,
    *,
    lower: Sequence[float] | np.ndarray | float | None = None,
    upper: Sequence[float] | np.ndarray | float | None = None,
    optimizer: MmaOptimizer | None = None,
    **kwargs: Any,
) -> MmaStepResult:
    """Performs one MMA iteration using `optimizer` (or a fresh single-step `MmaOptimizer`)."""
    if optimizer is None:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        g_arr = np.asarray(g, dtype=np.float64).ravel()
        optimizer = MmaOptimizer(x_arr.size, g_arr.size, lower=lower, upper=upper, **kwargs)
    return optimizer.step(x, f0, df0_dx, g, dg_dx, lower=lower, upper=upper)


__all__ = [
    "OptimResult",
    "DerivativeFreeResult",
    "MmaStepResult",
    "MmaRunResult",
    "MmaOptimizer",
    "lbfgsb",
    "mma_step",
    "nelder_mead",
    "powell",
]
