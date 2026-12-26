"""White-box human-readable SOL 106 (Material Nonlinear Static) solution sequence (§6.1, M5).

Supports two complementary orchestration modes:
1. `mode="composite"`: invokes the traceable Rust composite `IncrementalNonlinearDriver`
   (`session.solve_sol106(...)`) encapsulating Full/Modified Newton, Backtracking LineSearch,
   and Adaptive Cutback with M5 atomic state transactions.
2. `mode="step"`: white-box single-increment Python loop driving `Sol106Stepper` explicitly,
   allowing CAE engineers to inspect residuals/plastic strain at each step, customize cutback
   heuristics, branch/retry from committed snapshots, or hook Python callbacks in Eager mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import FieldBuffer, RustulationError, Session, Sol106Result, Sol106Stepper

StepCallback = Callable[[dict[str, Any], Sol106Stepper], None]


@dataclass
class Sol106StepOutput:
    """Output returned by white-box single-step `run_sol_106(..., mode='step')`."""

    stepper: Sol106Stepper
    final_load_factor: float
    increments: list[dict[str, Any]] = field(default_factory=list)
    total_iterations: int = 0
    total_cutbacks: int = 0

    def displacement(self) -> FieldBuffer:
        return self.stepper.displacement()

    def reaction(self) -> FieldBuffer:
        return self.stepper.reaction()

    def stress_gp(self) -> FieldBuffer:
        return self.stepper.stress_gp()

    def strain_gp(self) -> FieldBuffer:
        return self.stepper.strain_gp()

    def kappa_gp(self) -> FieldBuffer:
        return self.stepper.kappa_gp()


def run_sol_106(
    session: Session,
    load_targets: Sequence[float] = (1.0,),
    *,
    mode: str = "composite",
    method: str = "full_newton",
    solver: str = "faer_lu",
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-12,
    max_iters: int = 25,
    line_search: bool = True,
    initial_step_size: float = 0.25,
    min_step_size: float = 1e-4,
    max_step_size: float = 1.0,
    cutback_factor: float = 0.5,
    growth_factor: float = 1.5,
    growth_iter_threshold: int = 5,
    max_cutbacks: int = 12,
    subcase_id: int | None = None,
    deterministic: bool = False,
    use_bbar: bool = False,
    on_step_converged: StepCallback | None = None,
) -> Sol106Result | Sol106StepOutput:
    """White-box SOL 106 elastoplastic incremental static analysis (e.g., Drucker-Prager)."""
    targets = [float(x) for x in load_targets]

    # ----------------------------------------------------------------------
    # Mode 1: Composite Rust driver (Newton + LineSearch + Cutback)
    # ----------------------------------------------------------------------
    if mode == "composite":
        return session.solve_sol106(
            targets,
            method=method,
            solver=solver,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            max_iters=max_iters,
            line_search=line_search,
            initial_step_size=initial_step_size,
            min_step_size=min_step_size,
            max_step_size=max_step_size,
            cutback_factor=cutback_factor,
            max_cutbacks=max_cutbacks,
            subcase_id=subcase_id,
            deterministic=deterministic,
            use_bbar=use_bbar,
        )

    if mode != "step":
        raise ValueError(f"Unknown SOL 106 mode {mode!r} (expected 'composite' or 'step')")

    # ----------------------------------------------------------------------
    # Mode 2: White-box Python single-step adaptive loop over Sol106Stepper
    # ----------------------------------------------------------------------
    stepper = session.create_sol106_stepper(
        method=method,
        solver=solver,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        max_iters=max_iters,
        line_search=line_search,
        subcase_id=subcase_id,
        deterministic=deterministic,
        use_bbar=use_bbar,
    )

    increments: list[dict[str, Any]] = []
    total_iterations = 0
    total_cutbacks = 0
    current_lambda = stepper.current_load_factor

    for target in targets:
        dt = initial_step_size
        while abs(target - current_lambda) > 1e-12:
            remaining = target - current_lambda
            direction = 1.0 if remaining >= 0.0 else -1.0
            step_mag = min(dt, abs(remaining))
            next_lambda = (
                target
                if abs(abs(remaining) - step_mag) <= 1e-12
                else current_lambda + direction * step_mag
            )

            # Single transactional increment: committed state is mutated ONLY on convergence!
            step_info = stepper.step_increment(next_lambda, commit=True)
            total_iterations += int(step_info["iterations"])

            if step_info["converged"]:
                current_lambda = next_lambda
                step_info["step_size"] = step_mag
                increments.append(step_info)

                if on_step_converged is not None:
                    on_step_converged(step_info, stepper)

                if int(step_info["iterations"]) <= growth_iter_threshold:
                    dt = min(step_mag * growth_factor, max_step_size)
            else:
                # Trial rejected automatically inside Rust; committed state is untouched.
                total_cutbacks += 1
                next_dt = step_mag * cutback_factor
                if total_cutbacks > max_cutbacks or next_dt < min_step_size:
                    raise RustulationError(
                        f"White-box SOL 106 failed after {total_cutbacks} cutback(s) "
                        f"targeting load_factor={next_lambda:.6f}: {step_info.get('reason')}"
                    )
                dt = next_dt

    return Sol106StepOutput(
        stepper=stepper,
        final_load_factor=current_lambda,
        increments=increments,
        total_iterations=total_iterations,
        total_cutbacks=total_cutbacks,
    )


sol_106 = run_sol_106
