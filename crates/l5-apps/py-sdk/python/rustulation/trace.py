"""M6 ExecutionTier (`Eager` / `Traceable` / `Portable`) workflow tracer (§6.1, §8.5).

Records static acyclic DAGs of registered pure-Rust fine-grained operators (`OpInvocation`
and `ForEachSubcase`), and immediately rejects data-dependent Python control flow
(`if traced_val:`) or non-portable Python callbacks on Portable freeze with exact `node_id`
and `file:line` source locations.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from ._native import (
    NonPortableWorkflowError,
    freeze_portable_workflow,
    replay_portable_workflow,
    validate_workflow,
    version,
)


class ExecutionTier(str, Enum):
    """Explicit execution tier separating Eager Python scripting from Traceable & Portable DAGs."""

    EAGER = "eager"
    TRACEABLE = "traceable"
    PORTABLE = "portable"


@dataclass(frozen=True)
class SourceLocation:
    """Exact Python source site captured when a workflow node is recorded."""

    file: str
    line: int
    column: int | None = None
    symbol: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "symbol": self.symbol,
        }


_INTERNAL_TRACE_FILES = {
    "trace.py",
    "ops.py",
    "_sol_common.py",
    "model.py",
    "sol_101.py",
    "sol_103.py",
    "sol_105.py",
    "sol_106.py",
    "sol_108.py",
    "sol_109.py",
    "sol_111.py",
    "sol_112.py",
}


def capture_source_location(extra_skip_basenames: set[str] | None = None) -> SourceLocation:
    """Walks the Python call stack to locate the exact caller file, line, and symbol."""
    skip = set(_INTERNAL_TRACE_FILES)
    if extra_skip_basenames:
        skip.update(extra_skip_basenames)

    stack = inspect.stack()
    try:
        for frame_info in stack[1:]:
            fname = frame_info.filename
            if Path(fname).name in skip and "rustulation" in Path(fname).parts:
                continue
            return SourceLocation(
                file=fname,
                line=frame_info.lineno,
                column=None,
                symbol=frame_info.function,
            )
        fallback = stack[min(1, len(stack) - 1)]
        return SourceLocation(
            file=fallback.filename,
            line=fallback.lineno,
            column=None,
            symbol=fallback.function,
        )
    finally:
        del stack


_ACTIVE_TRACERS: list[WorkflowTracer] = []


def get_active_tracer() -> WorkflowTracer | None:
    """Returns the currently active `WorkflowTracer`, or `None` in Eager mode."""
    return _ACTIVE_TRACERS[-1] if _ACTIVE_TRACERS else None


class TracedCondition:
    """Deferred boolean predicate created by comparing a `TracedValue` in Python.

    Evaluating `bool(...)` (e.g., `if u_max > 0.1:` or `while err > tol:`) inside
    `Traceable` or `Portable` mode is forbidden by §6.1 because it depends on runtime
    values; this records a `dynamic_control_flow` node and raises `NonPortableWorkflowError`
    with exact `node_id` and `file:line` source location.
    """

    def __init__(self, tracer: WorkflowTracer, source_node_id: str, expr: str) -> None:
        self._tracer = tracer
        self._source_node_id = source_node_id
        self._expr = expr

    def __bool__(self) -> bool:
        loc = capture_source_location()
        deps = [self._source_node_id] if self._source_node_id else []
        node_id = self._tracer.record_dynamic_control_flow(
            construct=f"if/while ({self._expr})",
            depends_on=deps,
            source_location=loc,
        )
        raise NonPortableWorkflowError(
            f"[control:NON_TRACEABLE_WORKFLOW] Data-dependent Python control flow "
            f"`{self._expr}` is forbidden in {self._tracer.tier.value} tier at node "
            f"'{node_id}' ({loc.file}:{loc.line} in {loc.symbol}); use Eager mode or a "
            f"registered pure-Rust operator."
        )


class TracedValue:
    """Symbolic handle representing the output of a traced `WorkflowNode` (or external session)."""

    def __init__(
        self,
        tracer: WorkflowTracer,
        node_id: str,
        value_kind: str,
        source: SourceLocation | None,
    ) -> None:
        self.tracer = tracer
        self.node_id = node_id
        self.value_kind = value_kind
        self.source = source

    def __bool__(self) -> bool:
        loc = capture_source_location()
        deps = [self.node_id] if self.node_id else []
        node_id = self.tracer.record_dynamic_control_flow(
            construct=f"bool({self.node_id})",
            depends_on=deps,
            source_location=loc,
        )
        raise NonPortableWorkflowError(
            f"[control:NON_TRACEABLE_WORKFLOW] Data-dependent Python truth test on "
            f"'{self.node_id}' is forbidden in {self.tracer.tier.value} tier at node "
            f"'{node_id}' ({loc.file}:{loc.line} in {loc.symbol})."
        )

    def __lt__(self, other: Any) -> TracedCondition:
        return TracedCondition(self.tracer, self.node_id, f"{self.node_id} < {other!r}")

    def __le__(self, other: Any) -> TracedCondition:
        return TracedCondition(self.tracer, self.node_id, f"{self.node_id} <= {other!r}")

    def __gt__(self, other: Any) -> TracedCondition:
        return TracedCondition(self.tracer, self.node_id, f"{self.node_id} > {other!r}")

    def __ge__(self, other: Any) -> TracedCondition:
        return TracedCondition(self.tracer, self.node_id, f"{self.node_id} >= {other!r}")

    def __repr__(self) -> str:
        return f"TracedValue(node_id={self.node_id!r}, kind={self.value_kind!r})"


class WorkflowTracer:
    """Records a static acyclic `WorkflowSpec` DAG compatible with Rust `PortableExecutor`."""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        name: str,
        tier: ExecutionTier = ExecutionTier.TRACEABLE,
        *,
        max_threads: int = 1,
        metadata: dict[str, str] | None = None,
        canonical: bool = False,
    ) -> None:
        self.name = name
        self.tier = ExecutionTier(tier)
        self.max_threads = max(1, int(max_threads))
        self.metadata: dict[str, str] = dict(metadata or {})
        self.canonical = bool(canonical)
        self.nodes: list[dict[str, Any]] = []
        self._counter = 0
        self._last_node_id: str | None = None

    def __enter__(self) -> WorkflowTracer:
        _ACTIVE_TRACERS.append(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if _ACTIVE_TRACERS and _ACTIVE_TRACERS[-1] is self:
            _ACTIVE_TRACERS.pop()

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def external_session(self) -> TracedValue:
        """Marks this workflow as accepting an external pre-loaded `ControlSession` and returns
        a symbolic session handle (`node_id=""`) suitable for tracing canonical SOL templates."""
        self.metadata["expects_external_session"] = "true"
        return TracedValue(self, "", "session", None)

    def add_node(
        self,
        *,
        op_id: str,
        kind: dict[str, Any],
        node_id: str | None = None,
        depends_on: list[str] | None = None,
        source_location: SourceLocation | None = None,
        device: str = "Cpu",
        plugin_version: str | None = None,
        value_kind: str = "state",
        force_source_location: bool = False,
    ) -> TracedValue:
        nid = node_id or self._next_id(op_id.replace(".", "_"))
        if self.canonical and not force_source_location:
            loc: SourceLocation | None = None
        else:
            loc = source_location or capture_source_location()

        deps: list[str]
        if depends_on is not None:
            deps = [d for d in dict.fromkeys(depends_on) if d]
        elif self._last_node_id is not None:
            deps = [self._last_node_id]
        else:
            deps = []

        node = {
            "id": nid,
            "op_id": op_id,
            "plugin_version": plugin_version or version(),
            "device": device,
            "kind": kind,
            "depends_on": deps,
            "source_location": loc.to_dict() if loc is not None else None,
        }
        self.nodes.append(node)
        self._last_node_id = nid
        return TracedValue(self, nid, value_kind, loc)

    def record_op(
        self,
        op_id: str,
        *,
        inputs: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        outputs: dict[str, str] | None = None,
        node_id: str | None = None,
        depends_on: list[str] | None = None,
        source_location: SourceLocation | None = None,
        value_kind: str = "op_result",
    ) -> TracedValue:
        """Records a dynamic `WorkflowNodeKind::OpInvocation` node."""
        return self.add_node(
            op_id=op_id,
            kind={
                "kind": "op_invocation",
                "op_id": op_id,
                "inputs": dict(sorted((inputs or {}).items())),
                "params": dict(sorted((params or {}).items())),
                "outputs": dict(sorted((outputs or {}).items())),
            },
            node_id=node_id,
            depends_on=depends_on,
            source_location=source_location,
            value_kind=value_kind,
        )

    def record_for_each_subcase(
        self,
        body_fn: Callable[[WorkflowTracer], Any],
        *,
        subcases: list[int] | None = None,
        selection: str = "all",
        node_id: str | None = None,
        depends_on: list[str] | None = None,
        source_location: SourceLocation | None = None,
    ) -> TracedValue:
        """Traces `body_fn` inside an isolated sub-tracer and emits a `ForEachSubcase` node."""
        sub_tracer = WorkflowTracer(
            name=f"{self.name}::subcase_body",
            tier=self.tier,
            max_threads=self.max_threads,
            canonical=self.canonical,
        )
        with sub_tracer:
            body_fn(sub_tracer)

        return self.add_node(
            op_id="control.for_each_subcase",
            kind={
                "kind": "for_each_subcase",
                "subcases": [int(x) for x in subcases] if subcases is not None else None,
                "selection": selection,
                "body": list(sub_tracer.nodes),
            },
            node_id=node_id,
            depends_on=depends_on,
            source_location=source_location,
            value_kind="subcase_loop",
        )

    def record_python_callback(
        self,
        callable_name: str,
        *,
        reason: str | None = None,
        node_id: str | None = None,
        depends_on: list[str] | None = None,
        source_location: SourceLocation | None = None,
    ) -> TracedValue:
        loc = source_location or capture_source_location()
        return self.add_node(
            op_id="python.callback",
            kind={
                "kind": "python_callback",
                "callable_name": callable_name,
                "reason": reason,
            },
            node_id=node_id,
            depends_on=depends_on,
            source_location=loc,
            value_kind="python_callback",
            force_source_location=True,
        )

    def record_dynamic_control_flow(
        self,
        construct: str,
        *,
        depends_on: list[str] | None = None,
        source_location: SourceLocation | None = None,
    ) -> str:
        loc = source_location or capture_source_location()
        val = self.add_node(
            op_id="python.dynamic_control_flow",
            kind={
                "kind": "dynamic_control_flow",
                "construct": construct,
            },
            depends_on=depends_on,
            source_location=loc,
            value_kind="dynamic_control_flow",
            force_source_location=True,
        )
        return val.node_id

    def to_spec_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "name": self.name,
            "tier": self.tier.value,
            "budget": {
                "max_wall_ms": None,
                "max_memory_mb": None,
                "max_iters": None,
                "max_cutbacks": None,
                "divergence_streak_limit": None,
                "max_threads": self.max_threads,
            },
            "nodes": list(self.nodes),
            "metadata": dict(sorted(self.metadata.items())),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_spec_dict(), indent=2)

    def validate(self, target_tier: ExecutionTier | str | None = None) -> dict[str, Any]:
        tier_str = (
            target_tier.value
            if isinstance(target_tier, ExecutionTier)
            else target_tier
        )
        return validate_workflow(self.to_json(), tier_str)

    def freeze(self, output_path: str | Path | None = None) -> str:
        """Freezes the traced workflow into a pure-Rust `Portable` `workflow.json` string.

        Raises `NonPortableWorkflowError` with exact `node_id` and `source_location`
        if any Python callback or data-dependent control flow was recorded.
        """
        out_str = str(output_path) if output_path is not None else None
        return freeze_portable_workflow(self.to_json(), out_str)

    def replay(self, base_dir: str | Path | None = None) -> dict[str, Any]:
        """Freezes to `Portable` and executes purely in Rust via `PortableExecutor`."""
        frozen_json = self.freeze()
        base_str = str(base_dir) if base_dir is not None else None
        return replay_portable_workflow(frozen_json, base_str)


def trace_workflow(
    name: str,
    tier: ExecutionTier = ExecutionTier.TRACEABLE,
    *,
    max_threads: int = 1,
    metadata: dict[str, str] | None = None,
    canonical: bool = False,
) -> WorkflowTracer:
    """Creates a `WorkflowTracer` context manager for recording static acyclic DAGs."""
    return WorkflowTracer(
        name,
        tier=tier,
        max_threads=max_threads,
        metadata=metadata,
        canonical=canonical,
    )
