"""Canonical white-box SOL 108 (Direct Frequency Response: `Z(ω) u(ω) = F(ω)`) sequence (§8.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol108Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

FreqPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol108Output:
    """Structured output returned by white-box ``run_sol_108`` in Eager mode."""

    result: Sol108Result
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)
    peak_displacement_mag: dict[int, float] = field(default_factory=dict)
    peak_frequency_hz: dict[int, float] = field(default_factory=dict)
    max_backward_error: dict[int, float] = field(default_factory=dict)
    mass_matrix: CscMatrix | None = None
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_108(
    session: Session | TracedValue,
    *,
    subcases: list[int] | None = None,
    coupled_mass: bool | None = None,
    structural_damping_g: float | None = None,
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-15,
    deterministic: bool = True,
    include_mass_matrix: bool = False,
    post_ops: Sequence[FreqPostOp] | None = None,
) -> Sol108Output | TracedValue:
    """Unified white-box SOL 108 (Direct Frequency Response) for Eager & Portable Trace."""
    is_tracing = get_active_tracer() is not None
    state_bag = None if is_tracing else StateBag()
    pipe = SolPipeline(session, state_bag, "sol108")
    captured_mass: list[CscMatrix] = []

    def _body(_sc_id: int | None, _preload_id: int | None) -> Any:
        pipe.assemble_km(
            deterministic=deterministic,
            coupled_mass=coupled_mass,
            capture_mass=captured_mass if include_mass_matrix else None,
        )
        pipe.invoke(
            "fem.assemble_dynamic_load",
            inputs={"physical": "physical"},
            params={},
            outputs={"dynamic_load": "dynamic_load"},
            node_id="assemble_dynamic_load",
            depends_on=["assemble_mass"],
        )
        pipe.apply_homogeneous_passes(
            companion="mass",
            after_node="assemble_dynamic_load",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        return pipe.invoke(
            "solver.freq_direct",
            inputs={"algebraic": "algebraic", "dynamic_load": "dynamic_load", "physical": "physical"},
            params={
                "deterministic": deterministic,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_freq_direct",
            depends_on=["pass_auto_spc"],
        )

    committed = pipe.commit_subcases(_body, sol_type="sol_108", value_kind="sol108_result", subcases=subcases)
    if is_tracing:
        return finalize_traced_post_ops(
            committed, post_ops, reason="SOL 108 custom Python frequency post-processing operator is Eager-only"
        )

    assert state_bag is not None
    result = state_bag.get_sol108_result("sol108.result")
    subs = result.subcases()
    return Sol108Output(
        result=result,
        frequencies_hz={k: sc.frequencies_hz() for k, sc in subs.items()},
        peak_displacement_mag={k: sc.peak_displacement_mag for k, sc in subs.items()},
        peak_frequency_hz={k: sc.peak_frequency_hz for k, sc in subs.items()},
        max_backward_error={k: sc.max_backward_error for k, sc in subs.items()},
        mass_matrix=captured_mass[0] if captured_mass else None,
        custom_fields={k: f for k, sc in subs.items() if (f := run_post_ops(sc, post_ops))},
    )


def trace_canonical_sol_108() -> str:
    return trace_canonical_sequence("sol_108", run_sol_108)


sol_108 = run_sol_108
