"""Canonical white-box SOL 112 (Modal Transient Dynamics via SOL 103 modes) sequence (§8.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol112Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

ModalTransientPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol112Output:
    """Structured output returned by white-box ``run_sol_112`` in Eager mode."""

    result: Sol112Result
    times: dict[int, list[float]] = field(default_factory=dict)
    peak_displacement: dict[int, float] = field(default_factory=dict)
    peak_time: dict[int, float] = field(default_factory=dict)
    modal_frequencies_hz: dict[int, list[float]] = field(default_factory=dict)
    mass_matrix: CscMatrix | None = None
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_112(
    session: Session | TracedValue,
    *,
    subcases: list[int] | None = None,
    num_modes: int | None = None,
    v1_hz: float | None = None,
    v2_hz: float | None = None,
    shift: float | None = None,
    eigen_tol: float = 1e-6,
    coupled_mass: bool | None = None,
    structural_damping_g: float | None = None,
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    newmark_beta: float = 0.25,
    newmark_gamma: float = 0.5,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-15,
    deterministic: bool = True,
    include_mass_matrix: bool = False,
    post_ops: Sequence[ModalTransientPostOp] | None = None,
) -> Sol112Output | TracedValue:
    """Unified white-box SOL 112 (Modal Transient Dynamics) for Eager & Portable Trace."""
    is_tracing = get_active_tracer() is not None
    state_bag = None if is_tracing else StateBag()
    pipe = SolPipeline(session, state_bag, "sol112")
    captured_mass: list[CscMatrix] = []

    def _body(_sc_id: int | None, _preload_id: int | None) -> Any:
        pipe.assemble_km(
            deterministic=deterministic,
            coupled_mass=coupled_mass,
            capture_mass=captured_mass if include_mass_matrix else None,
        )
        pipe.invoke(
            "fem.assemble_transient_load",
            inputs={"physical": "physical"},
            params={},
            outputs={"transient_load": "transient_load"},
            node_id="assemble_transient_load",
            depends_on=["assemble_mass"],
        )
        pipe.apply_homogeneous_passes(
            companion="mass",
            after_node="assemble_transient_load",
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
                "tol": eigen_tol,
                "v1_hz": v1_hz,
                "v2_hz": v2_hz,
            },
            outputs={"eigen_solution": "eigen_solution"},
            node_id="solve_eigen",
            depends_on=["pass_auto_spc"],
        )
        return pipe.invoke(
            "solver.transient_modal",
            inputs={
                "algebraic": "algebraic",
                "eigen_solution": "eigen_solution",
                "physical": "physical",
                "transient_load": "transient_load",
            },
            params={
                "newmark_beta": newmark_beta,
                "newmark_gamma": newmark_gamma,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_transient_modal",
            depends_on=["solve_eigen"],
        )

    committed = pipe.commit_subcases(_body, sol_type="sol_112", value_kind="sol112_result", subcases=subcases)
    if is_tracing:
        return finalize_traced_post_ops(
            committed, post_ops, reason="SOL 112 custom Python modal transient post-processing operator is Eager-only"
        )

    assert state_bag is not None
    result = state_bag.get_sol112_result("sol112.result")
    subs = result.subcases()
    return Sol112Output(
        result=result,
        times={k: sc.times() for k, sc in subs.items()},
        peak_displacement={k: sc.peak_displacement for k, sc in subs.items()},
        peak_time={k: sc.peak_time for k, sc in subs.items()},
        modal_frequencies_hz={k: sc.modal_frequencies_hz() for k, sc in subs.items()},
        mass_matrix=captured_mass[0] if captured_mass else None,
        custom_fields={k: f for k, sc in subs.items() if (f := run_post_ops(sc, post_ops))},
    )


def trace_canonical_sol_112() -> str:
    return trace_canonical_sequence("sol_112", run_sol_112)


sol_112 = run_sol_112
