"""Canonical single-source-of-truth white-box SOL 106 (Material Nonlinear Static) sequence (§8.5).

ONE unified nonlinear pipeline governs ALL execution modes (sharing the exact same
`control::FemNonlinearEvaluator` core):
- **Trace / Portable mode** (`trace_workflow`): emits the pure-Rust `solver.nonlinear_loop`
  (`IncrementalNonlinearDriver` with Newton + Backtracking LineSearch + Adaptive Cutback +
  bounded path-aware anchors) + `control.commit_attempt` graph frozen at
  `crates/control/workflows/sol_106.workflow.json` (and cleanly rejects Python `on_step_converged`
  callbacks with exact caller `file:line` diagnostics).
- **Eager mode**: runs the exact registered `solver.nonlinear_loop` + `control.commit_attempt`
  operators via `OperatorRegistry` & `StateBag` (releasing Python GIL); when an Eager Python
  `on_step_converged` callback is attached, drives the white-box `Sol106Stepper` adaptive loop
  invoking `on_step_converged(step_info, stepper)` at every converged increment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import (
    FieldBuffer,
    RustulationError,
    Session,
    Sol106Result,
    Sol106Stepper,
    StateBag,
)
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

StepCallback = Callable[[dict[str, Any], Sol106Stepper], None]


@dataclass
class Sol106StepOutput:
    """Output returned by Eager ``run_sol_106(..., on_step_converged=...)``."""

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
    session: Session | TracedValue,
    load_targets: Sequence[float] = (1.0,),
    *,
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
    max_anchors: int = 3,
    nlgeom: bool = False,
    on_step_converged: StepCallback | None = None,
) -> Sol106Result | Sol106StepOutput | TracedValue:
    """Unified white-box SOL 106 elastoplastic incremental static analysis (Eager + Trace)."""
    targets = [float(x) for x in load_targets]
    tracer = get_active_tracer()
    is_tracing = tracer is not None

    if is_tracing or on_step_converged is None:
        state_bag: StateBag | None = None if is_tracing else StateBag()
        loop_handle = ops.invoke_op(
            session,
            "solver.nonlinear_loop",
            state_bag=state_bag,
            inputs={},
            params={
                "abs_tol": abs_tol,
                "cutback_factor": cutback_factor,
                "deterministic": deterministic,
                "growth_factor": growth_factor,
                "growth_iter_threshold": growth_iter_threshold,
                "initial_step_size": initial_step_size,
                "line_search": line_search,
                "load_targets": targets,
                "max_anchors": max_anchors,
                "max_cutbacks": max_cutbacks,
                "max_iters": max_iters,
                "max_step_size": max_step_size,
                "method": method,
                "min_step_size": min_step_size,
                "nlgeom": nlgeom,
                "rel_tol": rel_tol,
                "solver": solver,
                "subcase_id": subcase_id,
                "use_bbar": use_bbar,
            },
            outputs={"result": "sol106.result"},
            node_id="nonlinear_loop",
            value_kind="sol106_loop",
        )

        committed = ops.invoke_op(
            session,
            "control.commit_attempt",
            state_bag=state_bag,
            inputs={"result": "sol106.result"},
            params={"sol_type": "sol_106"},
            outputs={"result": "sol106.result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind="sol106_result",
        )

        if is_tracing:
            assert tracer is not None
            assert isinstance(committed, TracedValue)
            current = committed
            if on_step_converged is not None:
                loc = capture_source_location()
                cb_name = getattr(on_step_converged, "__name__", "on_step_converged")
                current = tracer.record_python_callback(
                    callable_name=cb_name,
                    reason="SOL 106 Python on_step_converged callback is Eager-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
            return current

        assert state_bag is not None
        return state_bag.get_sol106_result("sol106.result")

    # Eager white-box single-increment adaptive loop when Python `on_step_converged` hook is attached
    assert isinstance(session, Session)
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
        nlgeom=nlgeom,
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


def trace_canonical_sol_106() -> str:
    """Live-traces canonical ``sol_106.py`` and freezes it to Portable workflow JSON (§8.5)."""
    with trace_workflow(
        "sol_106",
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": "sol_106"},
        canonical=True,
    ) as wf:
        sess = wf.external_session()
        run_sol_106(sess)
    return wf.freeze()


sol_106 = run_sol_106
