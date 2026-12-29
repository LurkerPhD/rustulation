"""Registered operators working identically in Eager mode and Traceable/Portable mode (§8.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ._native import Session, StateBag
from .trace import TracedValue, WorkflowTracer, capture_source_location, get_active_tracer


def _extract_deps(*args: Any) -> list[str] | None:
    deps = [a.node_id for a in args if isinstance(a, TracedValue) and a.node_id]
    return deps if deps else None


def _build_solve_config_dict(
    *,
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
) -> dict[str, Any]:
    c_low = constraint.strip().lower()
    if c_low == "elimination":
        cm: dict[str, Any] = {"method": "elimination"}
    elif c_low == "penalty":
        cm = {
            "method": "penalty",
            "alpha": penalty_alpha,
            "cond_warn_threshold": penalty_cond_warn,
        }
    elif c_low == "lagrange":
        cm = {"method": "lagrange"}
    else:
        raise ValueError(f"Unknown constraint method: {constraint!r}")

    s_low = solver.strip().lower()
    pc_low = precond.strip().lower()
    if s_low in ("faer_llt", "llt"):
        sol: dict[str, Any] = {"solver": "faer_llt"}
    elif s_low in ("faer_lu", "lu"):
        sol = {"solver": "faer_lu"}
    elif s_low == "pcg":
        sol = {"solver": "pcg", "tol": tol, "max_iters": max_iters, "precond": pc_low}
    elif s_low == "gmres":
        sol = {
            "solver": "gmres",
            "tol": tol,
            "max_iters": max_iters,
            "restart": restart,
            "precond": pc_low,
        }
    elif s_low == "minres":
        sol = {"solver": "minres", "tol": tol, "max_iters": max_iters, "precond": pc_low}
    else:
        raise ValueError(f"Unknown linear solver: {solver!r}")

    return {
        "constraint_method": cm,
        "solver": sol,
        "storage": "SymmetricLower",
        "deterministic": deterministic,
        "enable_local_rotation": enable_local_rotation,
        "enable_auto_spc": enable_auto_spc,
        "auto_spc_tol": auto_spc_tol,
        "enable_scaling": enable_scaling,
        "enable_reordering": enable_reordering,
    }


def invoke_op(
    session: Session | TracedValue,
    op_id: str,
    *,
    state_bag: StateBag | None = None,
    inputs: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    outputs: dict[str, str] | None = None,
    node_id: str | None = None,
    depends_on: list[str] | None = None,
    value_kind: str = "op_result",
) -> Any:
    """Executes a registered `OperatorRegistry` operator in Eager mode (releasing GIL),
    or records an `OpInvocation` node in Traceable/Portable mode."""
    tracer = get_active_tracer()
    if tracer is not None:
        deps = depends_on if depends_on is not None else _extract_deps(session)
        return tracer.record_op(
            op_id,
            inputs=inputs,
            params=params,
            outputs=outputs,
            node_id=node_id,
            depends_on=deps,
            value_kind=value_kind,
        )
    assert isinstance(session, Session)
    bag = state_bag if state_bag is not None else StateBag()
    return session.run_op(
        op_id,
        bag,
        inputs=inputs or {},
        params=params or {},
        outputs=outputs or {},
    )


def for_each_subcase(
    session: Session | TracedValue,
    body_fn: Callable[[int | None, int | None], Any],
    *,
    state_bag: StateBag | None = None,
    subcases: list[int] | None = None,
    selection: str = "all",
    attempt_id: int = 0,
    node_id: str | None = None,
    depends_on: list[str] | None = None,
) -> Any:
    """Iterates `body_fn(subcase_id, preload_subcase_id)` across resolved subcases in Eager mode
    (sharing `SolverCache` & `StateBag`), or traces ONE `ForEachSubcase` subgraph in Trace mode."""
    tracer = get_active_tracer()
    if tracer is not None:
        deps = depends_on if depends_on is not None else _extract_deps(session)

        def _trace_body(_sub_tracer: WorkflowTracer) -> Any:
            return body_fn(None, None)

        return tracer.record_for_each_subcase(
            _trace_body,
            subcases=subcases,
            selection=selection,
            node_id=node_id,
            depends_on=deps,
        )

    assert isinstance(session, Session)
    assert state_bag is not None
    iterations = session.resolve_subcase_iterations(subcases=subcases, selection=selection)
    results = []
    for sc_id, preload_id in iterations:
        session.set_active_subcase(
            state_bag,
            subcase_id=sc_id,
            preload_subcase_id=preload_id,
            attempt_id=attempt_id,
        )
        results.append(body_fn(sc_id, preload_id))
    return results


def load_deck(
    path: str | Path,
    *,
    deck_format: str | None = None,
    units_tag: str | None = None,
    max_threads: int = 2,
    node_id: str | None = None,
) -> Session | TracedValue:
    """Loads a `.bdf` or `.inp` deck into a `Session` (Eager) or records `control.load_deck`."""
    path_str = str(path)
    tracer = get_active_tracer()
    if tracer is not None:
        fmt_map = {
            "bdf": "nastran_bdf",
            "nastran": "nastran_bdf",
            "nastran_bdf": "nastran_bdf",
            "inp": "abaqus_inp",
            "abaqus": "abaqus_inp",
            "abaqus_inp": "abaqus_inp",
            "json": "case_ir_json",
            "case_ir_json": "case_ir_json",
        }
        fmt_val = fmt_map.get(deck_format.lower(), deck_format) if deck_format else None
        return tracer.add_node(
            op_id="control.load_deck",
            kind={"kind": "load_deck", "path": path_str, "format": fmt_val},
            node_id=node_id,
            depends_on=[],
            source_location=capture_source_location(),
            value_kind="session",
        )

    ext = Path(path_str).suffix.lower()
    if (deck_format and "inp" in deck_format.lower()) or ext == ".inp":
        return Session.from_inp(path_str, units_tag=units_tag, max_threads=max_threads)
    return Session.from_bdf(path_str, units_tag=units_tag, max_threads=max_threads)


def build_builtin_model(
    *,
    length: float = 1.0,
    nx: int = 2,
    ny: int = 2,
    e: float = 1000.0,
    nu: float = 0.3,
    traction: float = 10.0,
    thickness: float = 1.0,
    units_tag: str | None = "SI",
    max_threads: int = 2,
    node_id: str | None = None,
) -> Session | TracedValue:
    """Builds a self-contained uniaxial `Quad4` model (Eager) or records `control.build_builtin_model`."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.build_builtin_model",
            kind={
                "kind": "build_builtin_model",
                "spec": {
                    "preset": "uniaxial_quad4",
                    "length": length,
                    "nx": nx,
                    "ny": ny,
                    "e": e,
                    "nu": nu,
                    "traction": traction,
                    "thickness": thickness,
                    "units_tag": units_tag,
                },
            },
            node_id=node_id,
            depends_on=[],
            source_location=capture_source_location(),
            value_kind="session",
        )
    return Session.from_builtin_uniaxial(
        length=length,
        nx=nx,
        ny=ny,
        e=e,
        nu=nu,
        traction=traction,
        thickness=thickness,
        units_tag=units_tag,
        max_threads=max_threads,
    )


def build_builtin_drucker_prager(
    *,
    length: float = 1.0,
    nx: int = 2,
    ny: int = 2,
    e: float = 10000.0,
    nu: float = 0.3,
    cohesion: float = 20.0,
    phi_deg: float = 30.0,
    psi_deg: float = 30.0,
    hardening: float = 500.0,
    traction: float = -150.0,
    plane_strain: bool = True,
    thickness: float = 1.0,
    units_tag: str | None = "SI",
    max_threads: int = 2,
    node_id: str | None = None,
) -> Session | TracedValue:
    """Builds a self-contained `DruckerPrager` elastoplastic `Quad4` specimen (Eager or Trace)."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.build_builtin_model",
            kind={
                "kind": "build_builtin_model",
                "spec": {
                    "preset": "drucker_prager_quad4",
                    "length": length,
                    "nx": nx,
                    "ny": ny,
                    "e": e,
                    "nu": nu,
                    "cohesion": cohesion,
                    "phi_deg": phi_deg,
                    "psi_deg": psi_deg,
                    "hardening": hardening,
                    "traction": traction,
                    "plane_strain": plane_strain,
                    "thickness": thickness,
                    "units_tag": units_tag,
                },
            },
            node_id=node_id,
            depends_on=[],
            source_location=capture_source_location(),
            value_kind="session",
        )
    return Session.from_builtin_drucker_prager(
        length=length,
        nx=nx,
        ny=ny,
        e=e,
        nu=nu,
        cohesion=cohesion,
        phi_deg=phi_deg,
        psi_deg=psi_deg,
        hardening=hardening,
        traction=traction,
        plane_strain=plane_strain,
        thickness=thickness,
        units_tag=units_tag,
        max_threads=max_threads,
    )


def register_alias(
    session: Session | TracedValue,
    entity_kind: str,
    target: dict[str, Any] | str | int,
    alias: str,
    *,
    node_id: str | None = None,
) -> Any:
    """Registers a dynamic business alias on a model entity."""
    tracer = get_active_tracer()
    if tracer is not None:
        if isinstance(target, str):
            sel: dict[str, Any] = {"by": "name", "value": target}
        elif isinstance(target, int):
            sel = {"by": "external_id", "value": target}
        else:
            sel = target
        return tracer.add_node(
            op_id="control.register_alias",
            kind={
                "kind": "register_alias",
                "entity_kind": entity_kind,
                "target": sel,
                "alias": alias,
            },
            node_id=node_id,
            depends_on=_extract_deps(session),
            source_location=capture_source_location(),
            value_kind="session",
        )
    assert isinstance(session, Session)
    return session.register_alias(entity_kind, target, alias)


def apply_mutation(
    session: Session | TracedValue,
    mutation: dict[str, Any],
    *,
    message: str = "apply mutation",
    node_id: str | None = None,
) -> Any:
    """Applies a declarative `ModelMutation` transactionally."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.apply_mutation",
            kind={
                "kind": "apply_mutation",
                "mutation": mutation,
                "message": message,
            },
            node_id=node_id,
            depends_on=_extract_deps(session),
            source_location=capture_source_location(),
            value_kind="session",
        )
    assert isinstance(session, Session)
    return session.apply_mutation(mutation, message=message)


def solve_sol101(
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
    node_id: str | None = None,
) -> Any:
    """Executes or traces `control.solve_sol101` (legacy single-node convenience)."""
    tracer = get_active_tracer()
    if tracer is not None:
        cfg = _build_solve_config_dict(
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
        )
        return tracer.add_node(
            op_id="control.solve_sol101",
            kind={
                "kind": "solve_sol101",
                "subcases": subcases,
                "default_config": cfg,
            },
            node_id=node_id,
            depends_on=_extract_deps(session),
            source_location=capture_source_location(),
            value_kind="sol101_result",
        )
    assert isinstance(session, Session)
    return session.solve_sol101(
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


def evaluate_target(
    session_or_result: Session | TracedValue,
    target: dict[str, Any],
    *,
    subcase_id: int = 1,
    step_id: int = 0,
    node_id: str | None = None,
) -> Any:
    """Evaluates solved results against a full-context `GoldenTarget`."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.evaluate_target",
            kind={
                "kind": "evaluate_target",
                "subcase_id": subcase_id,
                "target": target,
            },
            node_id=node_id,
            depends_on=_extract_deps(session_or_result),
            source_location=capture_source_location(),
            value_kind="target_eval",
        )
    assert isinstance(session_or_result, Session)
    return session_or_result.evaluate_target(target, subcase_id=subcase_id, step_id=step_id)


def export_results(
    session_or_result: Session | TracedValue,
    *,
    output_dir: str | Path | None = None,
    fmt: str = "vtu_pvd",
    subcase_id: int | None = None,
    branch_id: str = "main",
    step_id: int = 0,
    include_smoothed: bool = True,
    extra_fields: list[Any] | None = None,
    node_id: str | None = None,
) -> Any:
    """Exports results to VTU/PVD, CSV, or MemoryProbe."""
    out_str = str(output_dir) if output_dir is not None else None
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.export_results",
            kind={
                "kind": "export_results",
                "output_dir": out_str,
                "format": fmt,
            },
            node_id=node_id,
            depends_on=_extract_deps(session_or_result),
            source_location=capture_source_location(),
            value_kind="export_report",
        )
    assert isinstance(session_or_result, Session)
    if out_str is None:
        raise ValueError("export_results requires output_dir in Eager mode")
    return session_or_result.export_vtu(
        out_str,
        subcase_id=subcase_id,
        branch_id=branch_id,
        step_id=step_id,
        include_smoothed=include_smoothed,
        extra_fields=extra_fields,
    )


def generate_catalog(
    session: Session | TracedValue,
    *,
    node_id: str | None = None,
) -> Any:
    """Generates a compact low-token `ModelCatalog` summary."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.generate_catalog",
            kind={"kind": "generate_catalog"},
            node_id=node_id,
            depends_on=_extract_deps(session),
            source_location=capture_source_location(),
            value_kind="catalog",
        )
    assert isinstance(session, Session)
    return session.catalog()


def preflight(
    session: Session | TracedValue,
    *,
    node_id: str | None = None,
) -> Any:
    """Runs Auto-Solve preflight analysis (`summary`, `memory_estimate`, validated `compatible_recipes`)."""
    tracer = get_active_tracer()
    if tracer is not None:
        return tracer.add_node(
            op_id="control.preflight",
            kind={
                "kind": "op_invocation",
                "op_id": "control.preflight",
                "inputs": {},
                "params": {},
                "outputs": {},
            },
            node_id=node_id,
            depends_on=_extract_deps(session),
            source_location=capture_source_location(),
            value_kind="preflight_report",
        )
    assert isinstance(session, Session)
    return session.preflight()


def python_op(
    fn: Callable[..., Any],
    *args: Any,
    name: str | None = None,
    reason: str | None = None,
    node_id: str | None = None,
    **kwargs: Any,
) -> Any:
    """Invokes a custom Python/NumPy operator in Eager mode, or records a non-portable
    `python.callback` node with exact caller `file:line` when tracing (rejected on `freeze()`).
    """
    tracer = get_active_tracer()
    if tracer is not None:
        cb_name = name or getattr(fn, "__name__", repr(fn))
        return tracer.record_python_callback(
            callable_name=cb_name,
            reason=reason or "Custom Python callback cannot run without a Python interpreter",
            node_id=node_id,
            depends_on=_extract_deps(*args, *kwargs.values()),
            source_location=capture_source_location(),
        )
    return fn(*args, **kwargs)
