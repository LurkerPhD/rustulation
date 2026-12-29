"""Canonical single-source-of-truth white-box SOL 101 (Linear Static) solution sequence (§8.5).

ONE unified fine-grained pipeline governs ALL execution modes:
- **Eager mode**: executes the exact registered Rust `OperatorRegistry` operators step-by-step
  over `StateBag` + `SolverCache`, committing verified results transactionally into `Session`
  with monotonic `attempt_id` (while allowing Python `custom_passes` & `post_ops`).
- **Trace / Portable mode** (`trace_workflow`): the EXACT SAME code emits a fine-grained
  `WorkflowSpec` (`ForEachSubcase` + `OpInvocation`s) that freezes into
  `crates/control/workflows/sol_101.workflow.json` for Python-free `PortableExecutor` & CLI replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ._native import (
    FieldBuffer,
    RustulationError,
    Session,
    Sol101Result,
    StateBag,
)
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
CustomPassHook = tuple[Callable[..., Any], Callable[..., Any]]


@dataclass
class Sol101Output:
    """Structured output returned by white-box ``run_sol_101`` in Eager mode."""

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
    expand_symmetry: bool | None = None,
    custom_passes: Sequence[CustomPassHook] | None = None,
    smooth_stress: bool = True,
    smoothing_method: str = "element_property",
    per_property_group: bool = True,
    post_ops: Sequence[PostOp] | None = None,
    export_vtu_dir: str | Path | None = None,
    branch_id: str = "main",
) -> Sol101Output | TracedValue:
    """Unified white-box SOL 101 linear static sequence (Eager + Traceable + Portable)."""
    constraint_norm = constraint.strip().lower()
    if constraint_norm not in ("elimination", "penalty", "lagrange"):
        raise ValueError(
            f"Unknown constraint method {constraint!r} "
            "(expected 'elimination', 'penalty', or 'lagrange')"
        )

    tracer = get_active_tracer()
    is_tracing = tracer is not None
    state_bag: StateBag | None = None
    attempt_id = 0
    resolved_sc_ids: list[int] = []

    if not is_tracing:
        assert isinstance(session, Session)
        state_bag = StateBag()
        resolved_sc_ids = [
            sc_id for sc_id, _ in session.resolve_subcase_iterations(subcases=subcases, selection="all")
        ]
        # Allocate transactional attempt_id and enforce P0-1 config validation up front!
        attempt_id = session.begin_sol101_attempt(
            state_bag,
            subcases=subcases,
            constraint=constraint_norm,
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
        )

    def _subcase_body(_sc_id: int | None, _preload_id: int | None) -> Any:
        # Step 1: Assemble untransformed physical-space system (K, f_ext, C_s, C_m, local CD frames)
        phys = ops.invoke_op(
            session,
            "fem.assemble_linear",
            state_bag=state_bag,
            inputs={},
            params={
                "auto_spc_tol": auto_spc_tol,
                "constraint": constraint_norm,
                "deterministic": deterministic,
                "enable_auto_spc": enable_auto_spc,
                "enable_local_rotation": enable_local_rotation,
                "enable_reordering": enable_reordering,
                "enable_scaling": enable_scaling,
                "include_loads": True,
                "inherit_case_autospc": True,
                "max_iters": max_iters,
                "penalty_alpha": penalty_alpha,
                "penalty_cond_warn": penalty_cond_warn,
                "precond": precond,
                "respect_session_configs": False,
                "restart": restart,
                "solver": solver,
                "storage": "SymmetricLower",
                "tol": tol,
            },
            outputs={"physical": "sol101.physical"},
            node_id="assemble_linear",
            depends_on=[],
        )

        # Step 2: Optional nodal local CD coordinate frame rotation (K_loc = T^T K T, f_loc = T^T f)
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical"},
            params={
                "enabled": enable_local_rotation,
                "pass": "local_rotation",
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_local_rotation",
            depends_on=["assemble_linear"],
        )

        # Step 3: Constraint pass (elimination | penalty | lagrange)
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "alpha": penalty_alpha,
                "cond_warn_threshold": penalty_cond_warn,
                "pass": constraint_norm,
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )

        # Step 4: Optional AutoSPC pass (P0-1 refuses Lagrange/Indefinite saddle-point systems!)
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "enabled": enable_auto_spc,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )

        # Step 5: Optional equilibration scaling pass
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "enabled": enable_scaling,
                "pass": "scaling",
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_scaling",
            depends_on=["pass_auto_spc"],
        )

        # Step 6: Optional fill-reducing reordering pass
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "enabled": enable_reordering,
                "pass": "reordering",
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_reordering",
            depends_on=["pass_scaling"],
        )

        # Step 7: Explicit symmetry expansion when backend requires General storage
        alg = ops.invoke_op(
            session,
            "pass.apply",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "enabled": expand_symmetry,
                "pass": "expand_symmetry",
                "solver": solver,
            },
            outputs={"algebraic": "sol101.algebraic"},
            node_id="pass_expand_symmetry",
            depends_on=["pass_reordering"],
        )

        # Step 8: Optional user Python custom algebraic passes (Eager-only; flagged on trace freeze!)
        custom_stack: list[tuple[Callable[..., Any], bool, Any]] = []
        last_alg_dep = "pass_expand_symmetry"
        if custom_passes:
            active_tr = get_active_tracer()
            if active_tr is not None:
                loc = capture_source_location()
                for idx, hook in enumerate(custom_passes):
                    fwd = hook[0]
                    cb_name = getattr(fwd, "__name__", f"custom_pass_{idx}")
                    cb_val = active_tr.record_python_callback(
                        callable_name=cb_name,
                        reason="SOL 101 custom Python algebraic pass is Eager-only",
                        depends_on=[last_alg_dep],
                        source_location=loc,
                    )
                    last_alg_dep = cb_val.node_id
            else:
                assert state_bag is not None
                cur_alg = state_bag.get_algebraic_system("sol101.algebraic")
                for idx, (forward_fn, recover_fn) in enumerate(custom_passes):
                    ret = forward_fn(cur_alg)
                    if isinstance(ret, tuple):
                        if len(ret) != 2:
                            raise ValueError(
                                f"Custom pass #{idx} forward_fn returned a {len(ret)}-tuple; "
                                "expected AlgebraicSystem or (AlgebraicSystem, token)"
                            )
                        cur_alg, user_tok = ret
                        custom_stack.append((recover_fn, True, user_tok))
                    else:
                        cur_alg = ret
                        custom_stack.append((recover_fn, False, None))
                state_bag.set_algebraic_system("sol101.algebraic", cur_alg)

        # Step 9: Linear solve (direct 3-stage analyze->factorize->solve with SolverCache reuse,
        #         or iterative Krylov solver)
        sol = ops.invoke_op(
            session,
            "solver.linear",
            state_bag=state_bag,
            inputs={"physical": "sol101.physical", "algebraic": "sol101.algebraic"},
            params={
                "deterministic": deterministic,
                "max_iters": max_iters,
                "precond": precond,
                "restart": restart,
                "solver": solver,
                "tol": tol,
            },
            outputs={"solution": "sol101.solution"},
            node_id="solve_linear",
            depends_on=[last_alg_dep],
        )

        # Unwind Eager Python custom passes in strict reverse LIFO order before Rust pass recovery
        if custom_stack:
            assert state_bag is not None
            u_buf = state_bag.get_linear_solution("sol101.solution")
            u_np = u_buf.as_numpy()
            for recover_fn, has_tok, user_tok in reversed(custom_stack):
                u_next = recover_fn(u_np, user_tok) if has_tok else recover_fn(u_np)
                u_buf = FieldBuffer("u_red", u_next, location="Dof")
                u_np = u_buf.as_numpy()
            state_bag.set_linear_solution("sol101.solution", u_buf)

        # Step 10: LIFO Rust RecoveryStack unwind to physical-space displacements
        u_phys = ops.invoke_op(
            session,
            "pass.recover",
            state_bag=state_bag,
            inputs={"algebraic": "sol101.algebraic", "solution": "sol101.solution"},
            params={"mode": "displacement"},
            outputs={"u_phys": "sol101.u_phys"},
            node_id="recover_passes",
            depends_on=["solve_linear"],
        )

        # Step 11: Physical-space reactions (rotated CD & MPC), stresses, raw ||Cu-g||, equilibrium
        sc_res = ops.invoke_op(
            session,
            "fem.recover_fields",
            state_bag=state_bag,
            inputs={
                "algebraic": "sol101.algebraic",
                "physical": "sol101.physical",
                "u_phys": "sol101.u_phys",
            },
            params={
                "smooth_stress": smooth_stress,
                "store_as_preload": False,
            },
            outputs={"subcase_result": "sol101.subcase_result"},
            node_id="recover_fields",
            depends_on=["recover_passes"],
        )
        return sc_res

    try:
        # Execute or trace per-subcase DAG loop (reusing SolverCache across all subcases!)
        loop_handle = ops.for_each_subcase(
            session,
            _subcase_body,
            state_bag=state_bag,
            subcases=subcases,
            selection="all",
            attempt_id=attempt_id,
            node_id="for_each_subcase",
        )

        # Step 12: Atomically commit verified SOL 101 subcases + attempt_id onto Session snapshot
        committed = ops.invoke_op(
            session,
            "control.commit_attempt",
            state_bag=state_bag,
            inputs={"accumulator": "sol101.accumulator"},
            params={"sol_type": "sol_101"},
            outputs={"result": "sol101.result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind="sol101_result",
        )
    except RustulationError as exc:
        if not is_tracing:
            assert isinstance(session, Session)
            session.record_sol101_attempt_failure(
                attempt_id,
                resolved_sc_ids,
                getattr(exc, "code", "NUMERICAL_FAILURE"),
                getattr(exc, "message", str(exc)),
                constraint=constraint_norm,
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
            )
        raise

    current: Any = committed

    # Step 13: Optional per-property nodal stress smoothing
    if smooth_stress:
        current = ops.invoke_op(
            session,
            "io.smooth_stresses",
            state_bag=state_bag,
            inputs={"result": "sol101.result"},
            params={
                "method": smoothing_method,
                "per_property_group": per_property_group,
            },
            outputs={"smoothed": "sol101.smoothed"},
            node_id="smooth_stresses",
            depends_on=[current.node_id] if isinstance(current, TracedValue) else None,
            value_kind="smoothed_stresses",
        )

    # Traceable / Portable return path
    if is_tracing:
        assert tracer is not None
        assert isinstance(current, TracedValue)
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
            current = ops.invoke_op(
                session,
                "io.export_vtu",
                inputs={"result": "sol101.result"},
                params={
                    "branch_id": branch_id,
                    "include_smoothed": smooth_stress,
                    "output_dir": str(export_vtu_dir),
                    "step_id": 0,
                },
                outputs={},
                node_id="export_vtu",
                depends_on=[current.node_id],
                value_kind="export_report",
            )
        return current

    # Eager return assembly
    assert isinstance(session, Session)
    assert state_bag is not None

    result = state_bag.get_sol101_result("sol101.result", include_smoothed=smooth_stress)
    equilibrium: dict[int, dict[str, Any]] = {
        sc_id: sc.equilibrium() for sc_id, sc in result.subcases().items()
    }
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = (
        state_bag.get_smoothed_stresses("sol101.smoothed", "sol101.result")
        if smooth_stress
        else {}
    )

    # Step 14: Optional user Python/NumPy post-processing operators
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

    # Step 15: Optional Binary Base64 VTU/PVD export
    vtu_export: dict[str, Any] | None = None
    if export_vtu_dir is not None:
        if custom_fields:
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
            vtu_export = (
                all_exports[-1] if len(all_exports) == 1 else {"subcases": all_exports}
            )
        else:
            vtu_export = ops.invoke_op(
                session,
                "io.export_vtu",
                state_bag=state_bag,
                inputs={"result": "sol101.result"},
                params={
                    "branch_id": branch_id,
                    "include_smoothed": smooth_stress,
                    "output_dir": str(export_vtu_dir),
                    "step_id": 0,
                },
                outputs={},
                node_id="export_vtu",
            )

    return Sol101Output(
        result=result,
        smoothed_stresses=smoothed_stresses,
        custom_fields=custom_fields,
        equilibrium=equilibrium,
        vtu_export=vtu_export,
    )


def trace_canonical_sol_101() -> str:
    """Live-traces canonical ``sol_101.py`` and freezes it to Portable workflow JSON (§8.5)."""
    with trace_workflow(
        "sol_101",
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": "sol_101"},
        canonical=True,
    ) as wf:
        sess = wf.external_session()
        run_sol_101(sess)
    return wf.freeze()


sol_101 = run_sol_101
