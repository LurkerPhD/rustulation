"""Canonical white-box SOL 105 (Linear Buckling: `(K + λ K_g) φ = 0`) sequence (§8.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol105Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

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
    """Unified white-box SOL 105 (Linear Buckling) for Eager & Portable Trace."""
    is_tracing = get_active_tracer() is not None
    state_bag = None if is_tracing else StateBag()
    pipe = SolPipeline(session, state_bag, "sol105")
    geom_stiffness_matrices: dict[int, CscMatrix] = {}

    def _body(sc_id: int | None, _preload_id: int | None) -> Any:
        # Stage A: Static Preload Solve
        pipe.invoke(
            "fem.assemble_linear",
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
            outputs={"physical": "preload_physical"},
            node_id="preload_assemble_linear",
            depends_on=[],
        )
        pipe.invoke(
            "pass.apply",
            inputs={"physical": "preload_physical"},
            params={"enabled": enable_local_rotation, "pass": "local_rotation"},
            outputs={"algebraic": "preload_algebraic"},
            node_id="preload_pass_local_rotation",
            depends_on=["preload_assemble_linear"],
        )
        pipe.invoke(
            "pass.apply",
            inputs={"algebraic": "preload_algebraic", "physical": "preload_physical"},
            params={"pass": "elimination"},
            outputs={"algebraic": "preload_algebraic"},
            node_id="preload_pass_constraint",
            depends_on=["preload_pass_local_rotation"],
        )
        pipe.invoke(
            "pass.apply",
            inputs={"algebraic": "preload_algebraic", "physical": "preload_physical"},
            params={"enabled": enable_auto_spc, "pass": "auto_spc", "tol": auto_spc_tol},
            outputs={"algebraic": "preload_algebraic"},
            node_id="preload_pass_auto_spc",
            depends_on=["preload_pass_constraint"],
        )
        pipe.invoke(
            "solver.linear",
            inputs={"algebraic": "preload_algebraic", "physical": "preload_physical"},
            params={"deterministic": deterministic, "precond": "identity", "solver": "faer_llt"},
            outputs={"solution": "preload_solution"},
            node_id="preload_solve_linear",
            depends_on=["preload_pass_auto_spc"],
        )
        pipe.invoke(
            "pass.recover",
            inputs={"algebraic": "preload_algebraic", "solution": "preload_solution"},
            params={"mode": "displacement"},
            outputs={"u_phys": "preload_u_phys"},
            node_id="preload_recover_passes",
            depends_on=["preload_solve_linear"],
        )
        pipe.invoke(
            "fem.recover_fields",
            inputs={
                "algebraic": "preload_algebraic",
                "physical": "preload_physical",
                "u_phys": "preload_u_phys",
            },
            params={"smooth_stress": False, "store_as_preload": True},
            outputs={"subcase_result": "preload_result"},
            node_id="preload_recover_fields",
            depends_on=["preload_recover_passes"],
        )

        # Stage B: Geometric Stiffness K_g(u_static) & Buckling Eigenproblem
        pipe.invoke(
            "fem.assemble_linear",
            inputs={},
            params={"deterministic": deterministic, "include_loads": False, "storage": "SymmetricLower"},
            outputs={"physical": "physical"},
            node_id="assemble_linear",
            depends_on=["preload_recover_fields"],
        )
        pipe.invoke(
            "fem.assemble_geometric_stiffness",
            inputs={"physical": "physical", "preload_result": "preload_result"},
            params={"storage": "SymmetricLower"},
            outputs={"geom_stiffness": "geom_stiffness"},
            node_id="assemble_geom_stiffness",
            depends_on=["assemble_linear"],
        )
        if not is_tracing and include_geom_stiffness and sc_id is not None:
            assert state_bag is not None
            geom_stiffness_matrices[sc_id] = state_bag.get_matrix("sol105.geom_stiffness")

        pipe.apply_homogeneous_passes(
            companion="geom_stiffness",
            after_node="assemble_geom_stiffness",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        pipe.invoke(
            "solver.eigen",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={
                "deterministic": deterministic,
                "mode": "buckling",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1": v1,
                "v2": v2,
            },
            outputs={"eigen_solution": "eigen_solution"},
            node_id="solve_eigen",
            depends_on=["pass_auto_spc"],
        )
        return pipe.invoke(
            "pass.recover",
            inputs={
                "algebraic": "algebraic",
                "eigen_solution": "eigen_solution",
                "physical": "physical",
                "preload_result": "preload_result",
            },
            params={"mode": "buckling_modes"},
            outputs={"subcase_result": "subcase_result"},
            node_id="recover_modes",
            depends_on=["solve_eigen"],
        )

    committed = pipe.commit_subcases(
        _body, sol_type="sol_105", value_kind="sol105_result", subcases=subcases, selection="buckling"
    )
    if is_tracing:
        return finalize_traced_post_ops(
            committed, post_ops, reason="SOL 105 custom Python buckling post-processing operator is Eager-only"
        )

    assert state_bag is not None
    result = state_bag.get_sol105_result("sol105.result")
    subs = result.subcases()
    return Sol105Output(
        result=result,
        buckling_factors={k: sc.buckling_factors() for k, sc in subs.items()},
        preload_subcase_ids={k: sc.preload_subcase_id for k, sc in subs.items()},
        max_residuals={k: sc.max_eigen_residual for k, sc in subs.items()},
        geom_stiffness_matrices=geom_stiffness_matrices,
        custom_fields={k: f for k, sc in subs.items() if (f := run_post_ops(sc, post_ops))},
    )


def trace_canonical_sol_105() -> str:
    return trace_canonical_sequence("sol_105", run_sol_105)


sol_105 = run_sol_105
