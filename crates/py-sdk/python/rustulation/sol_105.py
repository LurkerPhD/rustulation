"""Canonical single-source-of-truth white-box SOL 105 (Linear Buckling) sequence (§8.5).

ONE unified fine-grained pipeline governs ALL execution modes:
- **Eager mode**: runs fine-grained static preload (`fem.assemble_linear` -> `pass.apply` ->
  `solver.linear` -> `pass.recover` -> `fem.recover_fields`) -> `fem.assemble_geometric_stiffness`
  -> consistent `pass.apply` on `(K, K_g)` -> `solver.eigen(mode="buckling")` ->
  `pass.recover(mode="buckling_modes")` -> `control.commit_attempt` via `OperatorRegistry` &
  `StateBag` (releasing Python GIL and allowing `post_ops`).
- **Trace / Portable mode** (`trace_workflow`): the EXACT SAME code emits the fine-grained
  `WorkflowSpec` frozen at `crates/control/workflows/sol_105.workflow.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol105Result, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

BucklingPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol105Output:
    """Structured output returned by white-box ``run_sol_105`` in Eager mode."""

    result: Sol105Result
    buckling_factors: dict[int, list[float]] = field(default_factory=dict)
    preload_subcase_ids: dict[int, int] = field(default_factory=dict)
    max_residuals: dict[int, float] = field(default_factory=dict)
    geom_stiffness_matrices: dict[int, CscMatrix] = field(default_factory=dict)
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_105(
    session: Session | TracedValue,
    *,
    subcases: list[int] | None = None,
    num_modes: int | None = None,
    v1: float | None = None,
    v2: float | None = None,
    shift: float | None = None,
    tol: float = 1e-6,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-15,
    deterministic: bool = True,
    include_geom_stiffness: bool = False,
    post_ops: Sequence[BucklingPostOp] | None = None,
) -> Sol105Output | TracedValue:
    """Unified white-box SOL 105 (Linear Buckling: ``(K + λ K_g) φ = 0``) for Eager & Trace."""
    tracer = get_active_tracer()
    is_tracing = tracer is not None
    state_bag: StateBag | None = None if is_tracing else StateBag()
    geom_stiffness_matrices: dict[int, CscMatrix] = {}

    def _subcase_body(sc_id: int | None, _preload_id: int | None) -> Any:
        # ---- Stage A: Static Preload Solve (STATSUB or implicit static subcase) ----
        ops.invoke_op(
            session,
            "fem.assemble_linear",
            state_bag=state_bag,
            inputs={},
            params={
                "auto_spc_tol": auto_spc_tol,
                "deterministic": deterministic,
                "enable_auto_spc": enable_auto_spc,
                "enable_local_rotation": enable_local_rotation,
                "include_loads": True,
                "storage": "SymmetricLower",
                "use_preload_subcase": True,
            },
            outputs={"physical": "sol105.preload_physical"},
            node_id="preload_assemble_linear",
            depends_on=[],
        )
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol105.preload_physical"},
            params={
                "enabled": enable_local_rotation,
                "pass": "local_rotation",
            },
            outputs={"algebraic": "sol105.preload_algebraic"},
            node_id="preload_pass_local_rotation",
            depends_on=["preload_assemble_linear"],
        )
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.preload_algebraic",
                "physical": "sol105.preload_physical",
            },
            params={"pass": "elimination"},
            outputs={"algebraic": "sol105.preload_algebraic"},
            node_id="preload_pass_constraint",
            depends_on=["preload_pass_local_rotation"],
        )
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.preload_algebraic",
                "physical": "sol105.preload_physical",
            },
            params={
                "enabled": enable_auto_spc,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "sol105.preload_algebraic"},
            node_id="preload_pass_auto_spc",
            depends_on=["preload_pass_constraint"],
        )
        ops.invoke_op(
            session,
            "solver.linear",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.preload_algebraic",
                "physical": "sol105.preload_physical",
            },
            params={
                "deterministic": deterministic,
                "precond": "identity",
                "solver": "faer_llt",
            },
            outputs={"solution": "sol105.preload_solution"},
            node_id="preload_solve_linear",
            depends_on=["preload_pass_auto_spc"],
        )
        ops.invoke_op(
            session,
            "pass.recover",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.preload_algebraic",
                "solution": "sol105.preload_solution",
            },
            params={"mode": "displacement"},
            outputs={"u_phys": "sol105.preload_u_phys"},
            node_id="preload_recover_passes",
            depends_on=["preload_solve_linear"],
        )
        ops.invoke_op(
            session,
            "fem.recover_fields",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.preload_algebraic",
                "physical": "sol105.preload_physical",
                "u_phys": "sol105.preload_u_phys",
            },
            params={
                "smooth_stress": False,
                "store_as_preload": True,
            },
            outputs={"subcase_result": "sol105.preload_result"},
            node_id="preload_recover_fields",
            depends_on=["preload_recover_passes"],
        )

        # ---- Stage B: Geometric Stiffness K_g(u_static) & Buckling Eigenproblem ----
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
            outputs={"physical": "sol105.physical"},
            node_id="assemble_linear",
            depends_on=["preload_recover_fields"],
        )
        ops.invoke_op(
            session,
            "fem.assemble_geometric_stiffness",
            state_bag=state_bag,
            inputs={
                "physical": "sol105.physical",
                "preload_result": "sol105.preload_result",
            },
            params={"storage": "SymmetricLower"},
            outputs={"geom_stiffness": "sol105.geom_stiffness"},
            node_id="assemble_geom_stiffness",
            depends_on=["assemble_linear"],
        )
        if not is_tracing and include_geom_stiffness and sc_id is not None:
            assert state_bag is not None
            geom_stiffness_matrices[sc_id] = state_bag.get_matrix("sol105.geom_stiffness")

        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={
                "companion": "sol105.geom_stiffness",
                "physical": "sol105.physical",
            },
            params={
                "enabled": enable_local_rotation,
                "homogeneous_constraints": True,
                "pass": "local_rotation",
            },
            outputs={"algebraic": "sol105.algebraic"},
            node_id="pass_local_rotation",
            depends_on=["assemble_geom_stiffness"],
        )
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.algebraic",
                "physical": "sol105.physical",
            },
            params={
                "homogeneous_constraints": True,
                "pass": "elimination",
            },
            outputs={"algebraic": "sol105.algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )
        ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.algebraic",
                "physical": "sol105.physical",
            },
            params={
                "enabled": enable_auto_spc,
                "homogeneous_constraints": True,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "sol105.algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )
        ops.invoke_op(
            session,
            "solver.eigen",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.algebraic",
                "physical": "sol105.physical",
            },
            params={
                "deterministic": deterministic,
                "mode": "buckling",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1": v1,
                "v2": v2,
            },
            outputs={"eigen_solution": "sol105.eigen_solution"},
            node_id="solve_eigen",
            depends_on=["pass_auto_spc"],
        )
        return ops.invoke_op(
            session,
            "pass.recover",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol105.algebraic",
                "eigen_solution": "sol105.eigen_solution",
                "physical": "sol105.physical",
                "preload_result": "sol105.preload_result",
            },
            params={"mode": "buckling_modes"},
            outputs={"subcase_result": "sol105.subcase_result"},
            node_id="recover_modes",
            depends_on=["solve_eigen"],
        )

    loop_handle = ops.for_each_subcase(
        session,
        _subcase_body,
        state_bag=state_bag,
        subcases=subcases,
        selection="buckling",
        node_id="for_each_subcase",
    )

    committed = ops.invoke_op(
        session,
        "control.commit_attempt",
        state_bag=state_bag,
        inputs={"accumulator": "sol105.accumulator"},
        params={"sol_type": "sol_105"},
        outputs={"result": "sol105.result"},
        node_id="commit_attempt",
        depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
        value_kind="sol105_result",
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
                    reason="SOL 105 custom Python buckling post-processing operator is Eager-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
        return current

    assert state_bag is not None
    result = state_bag.get_sol105_result("sol105.result")
    buckling_factors: dict[int, list[float]] = {}
    preload_subcase_ids: dict[int, int] = {}
    max_residuals: dict[int, float] = {}
    custom_fields: dict[int, list[FieldBuffer]] = {}

    for sc_id, sc in result.subcases().items():
        buckling_factors[sc_id] = sc.buckling_factors()
        preload_subcase_ids[sc_id] = sc.preload_subcase_id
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

    return Sol105Output(
        result=result,
        buckling_factors=buckling_factors,
        preload_subcase_ids=preload_subcase_ids,
        max_residuals=max_residuals,
        geom_stiffness_matrices=geom_stiffness_matrices,
        custom_fields=custom_fields,
    )


def trace_canonical_sol_105() -> str:
    """Live-traces canonical ``sol_105.py`` and freezes it to Portable workflow JSON (§8.5)."""
    with trace_workflow(
        "sol_105",
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": "sol_105"},
        canonical=True,
    ) as wf:
        sess = wf.external_session()
        run_sol_105(sess)
    return wf.freeze()


sol_105 = run_sol_105
