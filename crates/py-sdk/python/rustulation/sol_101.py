"""White-box human-readable SOL 101 (Linear Static) solution sequence (§6.1).

A CAE engineer can read this file top-to-bottom and directly edit it to:
- swap constraint enforcement (`constraint="elimination" | "penalty" | "lagrange"`),
- swap linear solver & preconditioner (`solver="faer_llt" | "faer_lu" | "pcg" | "gmres" | "minres"`),
- enable/disable algebraic passes (`enable_local_rotation`, `enable_auto_spc`, `enable_scaling`),
- remove or customize per-property nodal stress smoothing (`smooth_stress=False` or `smoothing_method="average"`),
- insert custom Python/NumPy post-processing operators (`post_ops=[...]`) in Eager mode before VTU export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import FieldBuffer, Session, Sol101Result
from . import ops
from .trace import TracedValue, capture_source_location, get_active_tracer

PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol101Output:
    """Structured output returned by white-box `run_sol_101` in Eager mode."""

    result: Sol101Result
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = field(default_factory=dict)
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)
    equilibrium: dict[int, dict[str, Any]] = field(default_factory=dict)
    vtu_export: dict[str, Any] | None = None


def run_sol_101(
    session: Session | TracedValue,
    *,
    subcases: list[int] | None = None,
    constraint: str = "elimination",
    penalty_alpha: float = 1e8,
    penalty_cond_warn: float = 1e10,
    solver: str = "faer_llt",
    precond: str = "identity",
    tol: float = 1e-10,
    max_iters: int = 1000,
    restart: int = 50,
    deterministic: bool = False,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool = False,
    auto_spc_tol: float = 1e-12,
    enable_scaling: bool = False,
    enable_reordering: bool = False,
    smooth_stress: bool = True,
    smoothing_method: str = "spr",
    per_property_group: bool = True,
    post_ops: Sequence[PostOp] | None = None,
    export_vtu_dir: str | Path | None = None,
    branch_id: str = "main",
) -> Sol101Output | TracedValue:
    """White-box SOL 101 linear static sequence.

    Works in BOTH:
    - **Eager mode**: runs each step explicitly, supports optional nodal smoothing toggle,
      Python custom NumPy post-processing operators (`post_ops`), and VTU/PVD export.
    - **Traceable / Portable mode**: records a pure-Rust static DAG (`control.solve_sol101`
      + optional `control.export_results`). If any Python `post_ops` are passed while tracing,
      explicitly records `python.callback` nodes with exact source locations so `freeze()`
      rejects them cleanly with diagnostics!
    """
    tracer = get_active_tracer()
    if tracer is not None:
        # ------------------------------------------------------------------
        # Traceable / Portable path: record pure-Rust nodes into WorkflowSpec
        # ------------------------------------------------------------------
        solved = ops.solve_sol101(
            session,
            subcases=subcases,
            constraint=constraint,
            penalty_alpha=penalty_alpha,
            penalty_cond_warn=penalty_cond_warn,
            solver=solver,
            precond=precond,
            tol=tol,
            max_iters=max_iters,
            restart=restart,
            deterministic=deterministic,
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
            enable_scaling=enable_scaling,
            enable_reordering=enable_reordering,
            smooth_stress=smooth_stress,
        )
        current: TracedValue = solved
        if post_ops:
            loc = capture_source_location()
            for idx, fn in enumerate(post_ops):
                cb_name = getattr(fn, "__name__", f"post_op_{idx}")
                current = tracer.record_python_callback(
                    callable_name=cb_name,
                    reason="SOL 101 custom Python post-processing operator is Eager-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
        if export_vtu_dir is not None:
            current = ops.export_results(
                current,
                output_dir=export_vtu_dir,
                fmt="vtu_pvd",
            )
        return current

    # ----------------------------------------------------------------------
    # Eager white-box execution sequence (directly readable & editable)
    # ----------------------------------------------------------------------
    assert isinstance(session, Session)

    # Step 1 & 2: Configure pass pipeline + capability negotiation, assemble & solve
    result = session.solve_sol101(
        subcases=subcases,
        constraint=constraint,
        penalty_alpha=penalty_alpha,
        penalty_cond_warn=penalty_cond_warn,
        solver=solver,
        precond=precond,
        tol=tol,
        max_iters=max_iters,
        restart=restart,
        deterministic=deterministic,
        enable_local_rotation=enable_local_rotation,
        enable_auto_spc=enable_auto_spc,
        auto_spc_tol=auto_spc_tol,
        enable_scaling=enable_scaling,
        enable_reordering=enable_reordering,
        smooth_stress=smooth_stress,
    )

    # Step 3: Collect static force/moment equilibrium self-check per subcase
    equilibrium: dict[int, dict[str, Any]] = {}
    for sc_id, sc in result.subcases().items():
        equilibrium[sc_id] = sc.equilibrium()

    # Step 4: Optional per-property nodal stress smoothing (comment out or set smooth_stress=False to skip!)
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = {}
    if smooth_stress:
        for sc_id in result.subcase_ids:
            smoothed_stresses[sc_id] = session.smooth_stresses(
                subcase_id=sc_id,
                method=smoothing_method,
                per_property_group=per_property_group,
            )

    # Step 5: Optional user Python/NumPy post-processing operators (zero-copy read-only views -> CoW FieldBuffers)
    custom_fields: dict[int, list[FieldBuffer]] = {}
    if post_ops:
        for sc_id, sc in result.subcases().items():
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

    # Step 6: Optional Binary Base64 VTU/PVD export (including custom Python-computed fields)
    vtu_export: dict[str, Any] | None = None
    if export_vtu_dir is not None:
        all_exports: list[dict[str, Any]] = []
        for sc_id in result.subcase_ids:
            exp = session.export_vtu(
                str(export_vtu_dir),
                subcase_id=sc_id,
                branch_id=branch_id,
                step_id=0,
                include_smoothed=smooth_stress,
                extra_fields=custom_fields.get(sc_id),
            )
            all_exports.append(exp)
        vtu_export = all_exports[-1] if len(all_exports) == 1 else {"subcases": all_exports}

    return Sol101Output(
        result=result,
        smoothed_stresses=smoothed_stresses,
        custom_fields=custom_fields,
        equilibrium=equilibrium,
        vtu_export=vtu_export,
    )


sol_101 = run_sol_101
