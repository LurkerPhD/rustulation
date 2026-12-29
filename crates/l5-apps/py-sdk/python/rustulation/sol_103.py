"""Canonical single-source-of-truth white-box SOL 103 (Real Normal Modes) sequence (§8.5).

ONE unified fine-grained pipeline governs ALL execution modes:
- **Eager mode**: runs `fem.assemble_linear` + `fem.assemble_mass` -> `pass.apply`
  (`local_rotation`, `elimination`, `auto_spc`) -> `solver.eigen(mode="modes")` ->
  `pass.recover(mode="eigenmodes")` -> `control.commit_attempt` step-by-step via
  `OperatorRegistry` & `StateBag` (releasing Python GIL and allowing `post_ops`).
- **Trace / Portable mode** (`trace_workflow`): the EXACT SAME code emits the fine-grained
  `WorkflowSpec` frozen at `crates/control/workflows/sol_103.workflow.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol103Result, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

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
    """Unified white-box SOL 103 (Real Normal Modes: ``K φ = λ M φ``) for Eager & Trace."""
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
            outputs={"physical": "sol103.physical"},
            node_id="assemble_linear",
            depends_on=[],
        )

        # Step 2: Assemble physical mass matrix M (lumped HRZ or consistent/coupled)
        ops.invoke_op(
            session,
            "fem.assemble_mass",
            state_bag=state_bag,
            inputs={"physical": "sol103.physical"},
            params={
                "coupled_mass": coupled_mass,
                "storage": "SymmetricLower",
            },
            outputs={"mass": "sol103.mass"},
            node_id="assemble_mass",
            depends_on=["assemble_linear"],
        )
        if not is_tracing and include_mass_matrix and not captured_mass:
            assert state_bag is not None
            captured_mass.append(state_bag.get_matrix("sol103.mass"))

        # Step 3: Consistent local CD rotation of (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"companion": "sol103.mass", "physical": "sol103.physical"},
            params={
                "enabled": enable_local_rotation,
                "homogeneous_constraints": True,
                "pass": "local_rotation",
            },
            outputs={"algebraic": "sol103.algebraic"},
            node_id="pass_local_rotation",
            depends_on=["assemble_mass"],
        )

        # Step 4: Homogeneous constraint elimination on (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"algebraic": "sol103.algebraic", "physical": "sol103.physical"},
            params={
                "homogeneous_constraints": True,
                "pass": "elimination",
            },
            outputs={"algebraic": "sol103.algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )

        # Step 5: Optional AutoSPC singularity elimination on (K, M)
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"algebraic": "sol103.algebraic", "physical": "sol103.physical"},
            params={
                "enabled": enable_auto_spc,
                "homogeneous_constraints": True,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "sol103.algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )

        # Step 6: Generalized symmetric eigensolve K_red φ = λ M_red φ
        ops.invoke_op(
            session,
            "solver.eigen",
            state_bag=state_bag,
            inputs={"algebraic": "sol103.algebraic", "physical": "sol103.physical"},
            params={
                "deterministic": deterministic,
                "mode": "modes",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1_hz": v1_hz,
                "v2_hz": v2_hz,
            },
            outputs={"eigen_solution": "sol103.eigen_solution"},
            node_id="solve_eigen",
            depends_on=["pass_auto_spc"],
        )

        # Step 7: Recover all extracted eigenmodes back to full physical space
        return ops.invoke_op(
            session,
            "pass.recover",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol103.algebraic",
                "eigen_solution": "sol103.eigen_solution",
                "physical": "sol103.physical",
            },
            params={"mode": "eigenmodes"},
            outputs={"subcase_result": "sol103.subcase_result"},
            node_id="recover_modes",
            depends_on=["solve_eigen"],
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
        inputs={"accumulator": "sol103.accumulator"},
        params={"sol_type": "sol_103"},
        outputs={"result": "sol103.result"},
        node_id="commit_attempt",
        depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
        value_kind="sol103_result",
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
                    reason="SOL 103 custom Python modal post-processing operator is Eager-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
        return current

    assert state_bag is not None
    result = state_bag.get_sol103_result("sol103.result")
    frequencies_hz: dict[int, list[float]] = {}
    eigenvalues: dict[int, list[float]] = {}
    max_residuals: dict[int, float] = {}
    custom_fields: dict[int, list[FieldBuffer]] = {}

    for sc_id, sc in result.subcases().items():
        frequencies_hz[sc_id] = sc.frequencies_hz()
        eigenvalues[sc_id] = sc.eigenvalues()
        max_residuals[sc_id] = sc.max_eigen_residual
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

    return Sol103Output(
        result=result,
        frequencies_hz=frequencies_hz,
        eigenvalues=eigenvalues,
        max_residuals=max_residuals,
        mass_matrix=captured_mass[0] if captured_mass else None,
        custom_fields=custom_fields,
    )


def trace_canonical_sol_103() -> str:
    """Live-traces canonical ``sol_103.py`` and freezes it to Portable workflow JSON (§8.5)."""
    with trace_workflow(
        "sol_103",
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": "sol_103"},
        canonical=True,
    ) as wf:
        sess = wf.external_session()
        run_sol_103(sess)
    return wf.freeze()


sol_103 = run_sol_103
