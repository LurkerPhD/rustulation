"""White-box human-readable SOL 105 (Linear Buckling) solution sequence.

A CAE engineer can read and customize this sequence directly:
- solve the static preload (`STATSUB` or first static subcase) and extract buckling
  load factors ``(K + λ K_g) φ = 0`` via Shift-Invert Block Lanczos,
- specify mode count (`num_modes`), eigenvalue window (`v1`, `v2`), or shift (`shift`),
- optionally inspect the assembled geometric stiffness matrix `K_g(u_static)` via
  `include_geom_stiffness=True`,
- attach custom Python/NumPy buckling post-processing operators (`post_ops=[...]`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import CscMatrix, FieldBuffer, Session, Sol105Result

BucklingPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol105Output:
    """Structured output returned by white-box ``run_sol_105``."""

    result: Sol105Result
    buckling_factors: dict[int, list[float]] = field(default_factory=dict)
    preload_subcase_ids: dict[int, int] = field(default_factory=dict)
    max_residuals: dict[int, float] = field(default_factory=dict)
    geom_stiffness_matrices: dict[int, CscMatrix] = field(default_factory=dict)
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_105(
    session: Session,
    *,
    subcases: list[int] | None = None,
    num_modes: int | None = None,
    v1: float | None = None,
    v2: float | None = None,
    shift: float | None = None,
    tol: float = 1e-9,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-12,
    deterministic: bool = True,
    include_geom_stiffness: bool = False,
    post_ops: Sequence[BucklingPostOp] | None = None,
) -> Sol105Output:
    """Executes white-box SOL 105 (Linear Buckling: ``(K + λ K_g) φ = 0``)."""
    # Step 1: Solve static preload(s) and Shift-Invert Block Lanczos buckling eigenproblem
    result = session.solve_sol105(
        subcases=subcases,
        num_modes=num_modes,
        v1=v1,
        v2=v2,
        shift=shift,
        tol=tol,
        enable_local_rotation=enable_local_rotation,
        enable_auto_spc=enable_auto_spc,
        auto_spc_tol=auto_spc_tol,
        deterministic=deterministic,
    )

    # Step 2: Collect buckling summaries, optional K_g inspection, and custom post_ops
    buckling_factors: dict[int, list[float]] = {}
    preload_subcase_ids: dict[int, int] = {}
    max_residuals: dict[int, float] = {}
    geom_stiffness_matrices: dict[int, CscMatrix] = {}
    custom_fields: dict[int, list[FieldBuffer]] = {}

    for sc_id, sc in result.subcases().items():
        buckling_factors[sc_id] = sc.buckling_factors()
        preload_subcase_ids[sc_id] = sc.preload_subcase_id
        max_residuals[sc_id] = sc.max_eigen_residual

        if include_geom_stiffness:
            u_static = sc.preload_result().u_full()
            geom_stiffness_matrices[sc_id] = session.assemble_geometric_stiffness(
                u_static,
                subcase_id=sc.preload_subcase_id,
            )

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


sol_105 = run_sol_105
