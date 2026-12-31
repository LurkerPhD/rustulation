"""Canonical white-box SOL 103 (Real Normal Modes: `K φ = λ M φ`) sequence (§8.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol103Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

ModalPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol103Output:
    """Structured output returned by white-box ``run_sol_103`` in Eager mode."""

    result: Sol103Result
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)
    eigenvalues: dict[int, list[float]] = field(default_factory=dict)
    max_residuals: dict[int, float] = field(default_factory=dict)
    mass_matrix: CscMatrix | None = None
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_103(
    session: Session | TracedValue,
    *,
    subcases: list[int] | None = None,
    num_modes: int | None = None,
    v1_hz: float | None = None,
    v2_hz: float | None = None,
    shift: float | None = None,
    coupled_mass: bool | None = None,
    tol: float = 1e-6,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-15,
    deterministic: bool = True,
    include_mass_matrix: bool = False,
    post_ops: Sequence[ModalPostOp] | None = None,
) -> Sol103Output | TracedValue:
    """Unified white-box SOL 103 (Real Normal Modes) for Eager & Portable Trace."""
    is_tracing = get_active_tracer() is not None
    state_bag = None if is_tracing else StateBag()
    pipe = SolPipeline(session, state_bag, "sol103")
    captured_mass: list[CscMatrix] = []

    def _body(_sc_id: int | None, _preload_id: int | None) -> Any:
        pipe.assemble_km(
            deterministic=deterministic,
            coupled_mass=coupled_mass,
            capture_mass=captured_mass if include_mass_matrix else None,
        )
        pipe.apply_homogeneous_passes(
            companion="mass",
            after_node="assemble_mass",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        pipe.invoke(
            "solver.eigen",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={
                "deterministic": deterministic,
                "mode": "modes",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1_hz": v1_hz,
                "v2_hz": v2_hz,
            },
            outputs={"eigen_solution": "eigen_solution"},
            node_id="solve_eigen",
            depends_on=["pass_auto_spc"],
        )
        return pipe.invoke(
            "pass.recover",
            inputs={"algebraic": "algebraic", "eigen_solution": "eigen_solution", "physical": "physical"},
            params={"mode": "eigenmodes"},
            outputs={"subcase_result": "subcase_result"},
            node_id="recover_modes",
            depends_on=["solve_eigen"],
        )

    committed = pipe.commit_subcases(_body, sol_type="sol_103", value_kind="sol103_result", subcases=subcases)
    if is_tracing:
        return finalize_traced_post_ops(
            committed, post_ops, reason="SOL 103 custom Python modal post-processing operator is Eager-only"
        )

    assert state_bag is not None
    result = state_bag.get_sol103_result("sol103.result")
    subs = result.subcases()
    return Sol103Output(
        result=result,
        frequencies_hz={k: sc.frequencies_hz() for k, sc in subs.items()},
        eigenvalues={k: sc.eigenvalues() for k, sc in subs.items()},
        max_residuals={k: sc.max_eigen_residual for k, sc in subs.items()},
        mass_matrix=captured_mass[0] if captured_mass else None,
        custom_fields={k: f for k, sc in subs.items() if (f := run_post_ops(sc, post_ops))},
    )


def trace_canonical_sol_103() -> str:
    return trace_canonical_sequence("sol_103", run_sol_103)


sol_103 = run_sol_103
