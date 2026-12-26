"""White-box human-readable SOL 101 (Linear Static) solution sequence (§6.1).

A CAE engineer can read this file top-to-bottom and directly edit it to:
- run in ``mode="composite"`` (default, backward-compatible pure-Rust pipeline + Traceable/Portable)
  or ``mode="whitebox"`` (fine-grained Python orchestration over ``PhysicalSystem``,
  ``AlgebraicSystem``, ``RecoveryStack``, and 3-stage ``LinearSolver`` handles),
- swap constraint enforcement (``constraint="elimination" | "penalty" | "lagrange"``),
- swap linear solver & preconditioner (``solver="faer_llt" | "faer_lu" | "pcg" | "gmres" | "minres"``),
- enable/disable algebraic passes (``enable_local_rotation``, ``enable_auto_spc``, ``enable_scaling``,
  ``enable_reordering``, ``expand_symmetry``),
- insert custom Python/NumPy algebraic passes (``custom_passes=[(forward_fn, recover_fn), ...]``)
  directly into the solve pipeline in ``mode="whitebox"``,
- remove or customize per-property nodal stress smoothing (``smooth_stress=False`` or
  ``smoothing_method="average"``),
- insert custom Python/NumPy post-processing operators (``post_ops=[...]``) in Eager mode before VTU export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import (
    FieldBuffer,
    LinearSolver,
    Session,
    Sol101Result,
    WhiteboxSubcaseResult,
)
from . import ops
from .trace import TracedValue, capture_source_location, get_active_tracer

PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
CustomPassHook = tuple[Callable[..., Any], Callable[..., Any]]


class WhiteboxSol101Result:
    """Multi-subcase container returned by ``run_sol_101(..., mode="whitebox")``.

    Mirrors ``Sol101Result``'s read interface (``subcase_ids``, ``subcase(id)``,
    ``first_subcase()``, ``subcases()``) so downstream post-processing code works
    identically across ``mode="composite"`` and ``mode="whitebox"``.
    """

    def __init__(self, subcases: dict[int, WhiteboxSubcaseResult]) -> None:
        self._subcases: dict[int, WhiteboxSubcaseResult] = dict(subcases)

    @property
    def subcase_ids(self) -> list[int]:
        return list(self._subcases.keys())

    def subcase(self, subcase_id: int) -> WhiteboxSubcaseResult:
        if subcase_id not in self._subcases:
            raise ValueError(f"Subcase {subcase_id} not found in WhiteboxSol101Result")
        return self._subcases[subcase_id]

    def first_subcase(self) -> WhiteboxSubcaseResult:
        if not self._subcases:
            raise ValueError("WhiteboxSol101Result contains no subcases")
        first_id = next(iter(self._subcases))
        return self._subcases[first_id]

    def subcases(self) -> dict[int, WhiteboxSubcaseResult]:
        return dict(self._subcases)

    def __repr__(self) -> str:
        return f"WhiteboxSol101Result(subcases={self.subcase_ids!r})"


@dataclass
class Sol101Output:
    """Structured output returned by white-box ``run_sol_101`` in Eager mode."""

    result: Sol101Result | WhiteboxSol101Result
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = field(default_factory=dict)
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)
    equilibrium: dict[int, dict[str, Any]] = field(default_factory=dict)
    vtu_export: dict[str, Any] | None = None


def _resolve_whitebox_subcases(session: Session, subcases: list[int] | None) -> list[int]:
    if subcases is not None:
        return [int(sc_id) for sc_id in subcases]
    cat = session.catalog()
    cat_subcases = cat.get("subcases") or []
    ids = [int(entry["id"]) for entry in cat_subcases if "id" in entry]
    return ids if ids else [1]


def run_sol_101(
    session: Session | TracedValue,
    *,
    mode: str = "composite",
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
    expand_symmetry: bool | None = None,
    custom_passes: Sequence[CustomPassHook] | None = None,
    smooth_stress: bool = True,
    smoothing_method: str = "spr",
    per_property_group: bool = True,
    post_ops: Sequence[PostOp] | None = None,
    export_vtu_dir: str | Path | None = None,
    branch_id: str = "main",
) -> Sol101Output | TracedValue:
    """White-box SOL 101 linear static sequence.

    Works in ALL three modes:
    - **Traceable / Portable mode** (active ``trace_workflow``): records a pure-Rust static DAG
      (``control.solve_sol101`` + optional ``control.export_results``). If any Python ``post_ops``
      or ``custom_passes`` are supplied while tracing, explicitly records ``python.callback`` nodes
      with exact source locations so ``freeze()`` rejects them cleanly with diagnostics.
    - **Eager ``mode="composite"``** (default): delegates assembly/solve to ``session.solve_sol101``
      (preserving full backward compatibility, transactional config commits, and ``SolverCache``),
      followed by explicit Python equilibrium, smoothing, ``post_ops``, and VTU export steps.
    - **Eager ``mode="whitebox"``**: explicitly orchestrates every algebraic stage in readable
      Python: ``assemble_linear_system`` -> ``to_algebraic`` -> ``apply_pass("local_rotation")`` ->
      ``apply_pass(constraint)`` -> optional ``auto_spc`` / ``scaling`` / ``reordering`` /
      ``expand_symmetry`` -> optional Python ``custom_passes`` -> ``LinearSolver``
      (``analyze`` -> ``factorize`` -> ``solve`` or ``solve_system``) -> ``stack.recover`` ->
      ``phys.recover_fields`` -> optional ``smooth_stresses`` / ``post_ops`` / ``export_vtu``.
    """
    mode_norm = mode.strip().lower()
    if mode_norm not in ("composite", "whitebox"):
        raise ValueError(
            f"Unknown SOL 101 mode {mode!r} (expected 'composite' or 'whitebox')"
        )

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
        if custom_passes:
            loc = capture_source_location()
            for idx, hook in enumerate(custom_passes):
                fwd = hook[0]
                cb_name = getattr(fwd, "__name__", f"custom_pass_{idx}")
                current = tracer.record_python_callback(
                    callable_name=cb_name,
                    reason="SOL 101 custom Python algebraic pass is Eager whitebox-only",
                    depends_on=[current.node_id],
                    source_location=loc,
                )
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

    assert isinstance(session, Session)

    if mode_norm == "whitebox":
        return _run_sol_101_whitebox(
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
            expand_symmetry=expand_symmetry,
            custom_passes=custom_passes,
            smooth_stress=smooth_stress,
            smoothing_method=smoothing_method,
            per_property_group=per_property_group,
            post_ops=post_ops,
            export_vtu_dir=export_vtu_dir,
            branch_id=branch_id,
        )

    if custom_passes:
        raise ValueError(
            "custom_passes requires mode='whitebox' in run_sol_101(...)"
        )

    # ----------------------------------------------------------------------
    # Eager composite execution sequence (backward-compatible default)
    # ----------------------------------------------------------------------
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

    equilibrium: dict[int, dict[str, Any]] = {}
    for sc_id, sc in result.subcases().items():
        equilibrium[sc_id] = sc.equilibrium()

    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = {}
    if smooth_stress:
        for sc_id in result.subcase_ids:
            smoothed_stresses[sc_id] = session.smooth_stresses(
                subcase_id=sc_id,
                method=smoothing_method,
                per_property_group=per_property_group,
            )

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


def _run_sol_101_whitebox(
    session: Session,
    *,
    subcases: list[int] | None,
    constraint: str,
    penalty_alpha: float,
    penalty_cond_warn: float,
    solver: str,
    precond: str,
    tol: float,
    max_iters: int,
    restart: int,
    deterministic: bool,
    enable_local_rotation: bool,
    enable_auto_spc: bool,
    auto_spc_tol: float,
    enable_scaling: bool,
    enable_reordering: bool,
    expand_symmetry: bool | None,
    custom_passes: Sequence[CustomPassHook] | None,
    smooth_stress: bool,
    smoothing_method: str,
    per_property_group: bool,
    post_ops: Sequence[PostOp] | None,
    export_vtu_dir: str | Path | None,
    branch_id: str,
) -> Sol101Output:
    """Fine-grained white-box SOL 101 sequence orchestrated step-by-step in Python."""
    target_subcases = _resolve_whitebox_subcases(session, subcases)
    constraint_norm = constraint.strip().lower()
    solver_norm = solver.strip().lower()

    lin_solver = LinearSolver(
        name=solver,
        precond=precond,
        tol=tol,
        max_iters=max_iters,
        restart=restart,
        deterministic=deterministic,
    )

    subcase_results: dict[int, WhiteboxSubcaseResult] = {}
    equilibrium: dict[int, dict[str, Any]] = {}
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = {}
    custom_fields: dict[int, list[FieldBuffer]] = {}
    all_exports: list[dict[str, Any]] = []

    for sc_id in target_subcases:
        # Step 1: Assemble untransformed physical-space system (K, f_ext, C_s, C_m, local CD frames)
        phys = session.assemble_linear_system(subcase_id=sc_id, deterministic=deterministic)

        # Step 2: Enter solve-space algebraic pipeline with a LIFO RecoveryStack
        sys, stack = phys.to_algebraic()

        # Step 3: Optional nodal local CD coordinate frame rotation (K_loc = T^T K T, f_loc = T^T f)
        if enable_local_rotation and phys.has_local_frames:
            sys = stack.apply_pass(sys, "local_rotation")

        # Step 4: Constraint pass (elimination | penalty | lagrange)
        if constraint_norm == "elimination":
            sys = stack.apply_pass(sys, "elimination")
        elif constraint_norm == "penalty":
            sys = stack.apply_pass(
                sys,
                "penalty",
                alpha=penalty_alpha,
                cond_warn_threshold=penalty_cond_warn,
            )
        elif constraint_norm == "lagrange":
            sys = stack.apply_pass(sys, "lagrange")
        else:
            raise ValueError(
                f"Unknown constraint method {constraint!r} "
                "(expected 'elimination', 'penalty', or 'lagrange')"
            )

        # Step 5: Optional algebraic passes (AutoSPC refuses Lagrange/Indefinite saddle-point systems!)
        if enable_auto_spc:
            sys = stack.apply_pass(sys, "auto_spc", tol=auto_spc_tol)
        if enable_scaling:
            sys = stack.apply_pass(sys, "scaling")
        if enable_reordering:
            sys = stack.apply_pass(sys, "reordering")

        needs_general = (
            expand_symmetry
            if expand_symmetry is not None
            else (solver_norm in ("faer_lu", "lu", "gmres") and sys.storage != "General")
        )
        if needs_general and sys.storage != "General":
            sys = stack.apply_pass(sys, "expand_symmetry")

        # Step 6: Optional user Python custom algebraic passes `(forward_fn, recover_fn)`
        if custom_passes:
            for idx, (forward_fn, recover_fn) in enumerate(custom_passes):
                hook_name = getattr(forward_fn, "__name__", f"custom_pass_{idx}")
                sys = stack.apply_custom_pass(sys, forward_fn, recover_fn, name=hook_name)

        # Step 7: Linear solve (explicit 3-stage analyze -> factorize -> solve for direct solvers,
        #         or solve_system for iterative Krylov solvers / 0-DOF systems)
        if lin_solver.is_direct and sys.num_dofs > 0:
            sym = lin_solver.analyze(sys)
            fac = lin_solver.factorize(sys, sym)
            u_red, berr = lin_solver.solve(fac, sys)
        else:
            u_red, berr = lin_solver.solve_system(sys)

        # Step 8: LIFO recovery back to physical-space displacements
        u_phys = stack.recover(u_red)

        # Step 9: Physical-space field, reaction (with exact rotated CD & MPC handling),
        #         raw constraint residual, and static equilibrium recovery
        sc_res = phys.recover_fields(u_phys, backward_error=berr)
        subcase_results[sc_id] = sc_res
        equilibrium[sc_id] = sc_res.equilibrium()

        # Step 10: Optional per-property nodal stress smoothing
        if smooth_stress:
            smoothed_stresses[sc_id] = sc_res.smooth_stresses(
                method=smoothing_method,
                per_property_group=per_property_group,
            )

        # Step 11: Optional user Python/NumPy post-processing operators
        if post_ops:
            produced: list[FieldBuffer] = []
            for op_fn in post_ops:
                out = op_fn(sc_res)
                if out is None:
                    continue
                if isinstance(out, FieldBuffer):
                    produced.append(out)
                else:
                    produced.extend(out)
            if produced:
                custom_fields[sc_id] = produced

        # Step 12: Optional Binary Base64 VTU/PVD export
        if export_vtu_dir is not None:
            exp = sc_res.export_vtu(
                str(export_vtu_dir),
                branch_id=branch_id,
                step_id=0,
                include_smoothed=smooth_stress,
                extra_fields=custom_fields.get(sc_id),
            )
            all_exports.append(exp)

    vtu_export: dict[str, Any] | None = None
    if all_exports:
        vtu_export = all_exports[-1] if len(all_exports) == 1 else {"subcases": all_exports}

    return Sol101Output(
        result=WhiteboxSol101Result(subcase_results),
        smoothed_stresses=smoothed_stresses,
        custom_fields=custom_fields,
        equilibrium=equilibrium,
        vtu_export=vtu_export,
    )


sol_101 = run_sol_101
