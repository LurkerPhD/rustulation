"""Canonical single-source-of-truth white-box SOL 108 (Direct Frequency Response) sequence (§8.5).

ONE unified fine-grained pipeline governs ALL execution modes:
- **Eager mode**: runs `fem.assemble_linear` + `fem.assemble_mass` + `fem.assemble_dynamic_load` ->
  `pass.apply` (`local_rotation`, `elimination`, `auto_spc`) -> `solver.freq_direct` ->
  `control.commit_attempt` step-by-step via `OperatorRegistry` & `StateBag` (releasing GIL and
  allowing `post_ops`).
- **Trace / Portable mode** (`trace_workflow`): the EXACT SAME code emits the fine-grained
  `WorkflowSpec` frozen at `crates/control/workflows/sol_108.workflow.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol108Result, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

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
    """Unified white-box SOL 108 (Direct Frequency Response: ``Z(ω) u(ω) = F(ω)``) for Eager & Trace."""
    tracer = get_active_tracer()
    is_tracing = tracer is not None
    state_bag: StateBag | None = None if is_tracing else StateBag()
    captured_mass: list[CscMatrix] = []

    def _subcase_body(_sc_id: int | None, _preload_id: int | None) -> Any:
        # Step 1: Assemble physical stiffness K & constraints (no static loads needed)
        ops.invoke_op(
            session,
            "fem.assemble_linear",
            state_bag=state_bag,
            inputs={},
            params={
                "deterministic": deterministic,
                "include_loads": False,
                "storage": "SymmetricLower",
            },
            outputs={"physical": "sol108.physical"},
            node_id="assemble_linear",
            depends_on=[],
        )

        # Step 2: Assemble physical mass matrix M
        ops.invoke_op(
            session,
            "fem.assemble_mass",
            state_bag=state_bag,
            inputs={"physical": "sol108.physical"},
            params={
                "coupled_mass": coupled_mass,
                "storage": "SymmetricLower",
            },
            outputs={"mass": "sol108.mass"},
            node_id="assemble_mass",
            depends_on=["assemble_linear"],
        )
        if not is_tracing and include_mass_matrix and not captured_mass:
            assert state_bag is not None
            captured_mass.append(state_bag.get_matrix("sol108.mass"))

        # Step 3: Assemble frequency-dependent complex dynamic load vectors F(ω_k)
        ops.invoke_op(
            session,
            "fem.assemble_dynamic_load",
            state_bag=state_bag,
            inputs={"physical": "sol108.physical"},
            params={},
            outputs={"dynamic_load": "sol108.dynamic_load"},
            node_id="assemble_dynamic_load",
            depends_on=["assemble_mass"],
        )

        # Step 4: Consistent local CD rotation of (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"companion": "sol108.mass", "physical": "sol108.physical"},
            params={
                "enabled": enable_local_rotation,
                "homogeneous_constraints": True,
                "pass": "local_rotation",
            },
            outputs={"algebraic": "sol108.algebraic"},
            node_id="pass_local_rotation",
            depends_on=["assemble_dynamic_load"],
        )

        # Step 5: Homogeneous constraint elimination on (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"algebraic": "sol108.algebraic", "physical": "sol108.physical"},
            params={
                "homogeneous_constraints": True,
                "pass": "elimination",
            },
            outputs={"algebraic": "sol108.algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )

        # Step 6: Optional AutoSPC singularity elimination on (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"algebraic": "sol108.algebraic", "physical": "sol108.physical"},
            params={
                "enabled": enable_auto_spc,
                "homogeneous_constraints": True,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "sol108.algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )

        # Step 7: Direct complex sparse solve across excitation frequencies + full-space recovery
        return ops.invoke_op(
            session,
            "solver.freq_direct",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol108.algebraic",
                "dynamic_load": "sol108.dynamic_load",
                "physical": "sol108.physical",
            },
            params={
                "deterministic": deterministic,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "sol108.subcase_result"},
            node_id="solve_freq_direct",
            depends_on=["pass_auto_spc"],
        )

    loop_handle = ops.for_each_subcase(
        session,
        _subcase_body,
        state_bag=state_bag,
        subcases=subcases,
        selection="all",
        node_id="for_each_subcase",
    )

    committed = ops.invoke_op(
        session,
        "control.commit_attempt",
        state_bag=state_bag,
        inputs={"accumulator": "sol108.accumulator"},
        params={"sol_type": "sol_108"},
        outputs={"result": "sol108.result"},
        node_id="commit_attempt",
        depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
        value_kind="sol108_result",
    )

    if is_tracing:
        assert tracer is not None
        assert isinstance(committed, TracedValue)
        current = committed
        if post_ops:
            loc = capture_source_location()
            for idx, fn in enumerate(post_ops):
                cb_name = getattr(fn, "__name__", f"post_op_{idx}")
                current = tracer.record_python_callback(
                    callable_name=cb_name,
                    reason="SOL 108 custom Python frequency post-processing operator is Eager-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
        return current

    assert state_bag is not None
    result = state_bag.get_sol108_result("sol108.result")
    frequencies_hz: dict[int, list[float]] = {}
    peak_displacement_mag: dict[int, float] = {}
    peak_frequency_hz: dict[int, float] = {}
    max_backward_error: dict[int, float] = {}
    custom_fields: dict[int, list[FieldBuffer]] = {}

    for sc_id, sc in result.subcases().items():
        frequencies_hz[sc_id] = sc.frequencies_hz()
        peak_displacement_mag[sc_id] = sc.peak_displacement_mag
        peak_frequency_hz[sc_id] = sc.peak_frequency_hz
        max_backward_error[sc_id] = sc.max_backward_error
        if post_ops:
            produced: list[FieldBuffer] = []
            for op_fn in post_ops:
                out = op_fn(sc)
                if out is None:
                    continue
                if isinstance(out, FieldBuffer):
                    produced.append(out)
                else:
                    produced.extend(out)
            if produced:
                custom_fields[sc_id] = produced

    return Sol108Output(
        result=result,
        frequencies_hz=frequencies_hz,
        peak_displacement_mag=peak_displacement_mag,
        peak_frequency_hz=peak_frequency_hz,
        max_backward_error=max_backward_error,
        mass_matrix=captured_mass[0] if captured_mass else None,
        custom_fields=custom_fields,
    )


def trace_canonical_sol_108() -> str:
    """Live-traces canonical ``sol_108.py`` and freezes it to Portable workflow JSON (§8.5)."""
    with trace_workflow(
        "sol_108",
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": "sol_108"},
        canonical=True,
    ) as wf:
        sess = wf.external_session()
        run_sol_108(sess)
    return wf.freeze()


sol_108 = run_sol_108
