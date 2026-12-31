"""Internal shared pipeline builder for canonical white-box SOL 101–112 workflows.

Eliminates repeated `StateBag` string-slot & `invoke_op` boilerplate across `sol_*.py`
while preserving bit-exact `WorkflowSpec` JSON graphs for `PortableExecutor` replay.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


class SolPipeline:
    """Thin fluent helper over `ops.invoke_op` for one `sol_XXX` slot prefix."""

    def __init__(self, session: Session | TracedValue, state_bag: StateBag | None, prefix: str) -> None:
        self.session = session
        self.state_bag = state_bag
        self.prefix = prefix

    def slot(self, name: str) -> str:
        return f"{self.prefix}.{name}"

    def invoke(
        self,
        op_id: str,
        *,
        inputs: dict[str, str],
        params: dict[str, Any],
        outputs: dict[str, str],
        node_id: str,
        depends_on: list[str] | None,
        value_kind: str = "op_output",
    ) -> Any:
        return ops.invoke_op(
            self.session,
            op_id,
            state_bag=self.state_bag,
            inputs={k: self.slot(v) for k, v in inputs.items()},
            params=params,
            outputs={k: self.slot(v) for k, v in outputs.items()},
            node_id=node_id,
            depends_on=depends_on,
            value_kind=value_kind,
        )

    def assemble_km(
        self,
        *,
        deterministic: bool,
        coupled_mass: bool | None,
        capture_mass: list[CscMatrix] | None = None,
    ) -> None:
        self.invoke(
            "fem.assemble_linear",
            inputs={},
            params={"deterministic": deterministic, "include_loads": False, "storage": "SymmetricLower"},
            outputs={"physical": "physical"},
            node_id="assemble_linear",
            depends_on=[],
        )
        self.invoke(
            "fem.assemble_mass",
            inputs={"physical": "physical"},
            params={"coupled_mass": coupled_mass, "storage": "SymmetricLower"},
            outputs={"mass": "mass"},
            node_id="assemble_mass",
            depends_on=["assemble_linear"],
        )
        if capture_mass is not None and self.state_bag is not None and not capture_mass:
            capture_mass.append(self.state_bag.get_matrix(self.slot("mass")))

    def apply_homogeneous_passes(
        self,
        *,
        companion: str,
        after_node: str,
        enable_local_rotation: bool,
        enable_auto_spc: bool | None,
        auto_spc_tol: float,
    ) -> None:
        self.invoke(
            "pass.apply",
            inputs={"companion": companion, "physical": "physical"},
            params={"enabled": enable_local_rotation, "homogeneous_constraints": True, "pass": "local_rotation"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_local_rotation",
            depends_on=[after_node],
        )
        self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={"homogeneous_constraints": True, "pass": "elimination"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )
        self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={
                "enabled": enable_auto_spc,
                "homogeneous_constraints": True,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )

    def commit_subcases(
        self,
        body_fn: Callable[[int | None, int | None], Any],
        *,
        sol_type: str,
        value_kind: str,
        subcases: list[int] | None,
        selection: str = "all",
    ) -> Any:
        loop_handle = ops.for_each_subcase(
            self.session,
            body_fn,
            state_bag=self.state_bag,
            subcases=subcases,
            selection=selection,
            node_id="for_each_subcase",
        )
        return self.invoke(
            "control.commit_attempt",
            inputs={"accumulator": "accumulator"},
            params={"sol_type": sol_type},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind=value_kind,
        )


def finalize_traced_post_ops(
    committed: Any,
    post_ops: Sequence[PostOp] | None,
    *,
    reason: str,
) -> TracedValue:
    tracer = get_active_tracer()
    assert tracer is not None and isinstance(committed, TracedValue)
    current = committed
    if post_ops:
        loc = capture_source_location()
        for idx, fn in enumerate(post_ops):
            current = tracer.record_python_callback(
                callable_name=getattr(fn, "__name__", f"post_op_{idx}"),
                reason=reason,
                depends_on=[current.node_id],
                source_location=loc,
            )
    return current


def run_post_ops(sc: Any, post_ops: Sequence[PostOp] | None) -> list[FieldBuffer]:
    if not post_ops:
        return []
    produced: list[FieldBuffer] = []
    for fn in post_ops:
        out = fn(sc)
        if out is None:
            continue
        if isinstance(out, FieldBuffer):
            produced.append(out)
        else:
            produced.extend(out)
    return produced


def trace_canonical_sequence(sol_type: str, runner: Callable[[TracedValue], Any]) -> str:
    with trace_workflow(
        sol_type,
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": sol_type},
        canonical=True,
    ) as wf:
        runner(wf.external_session())
    return wf.freeze()
