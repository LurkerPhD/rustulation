"""White-box human-readable SOL 103 (Real Normal Modes) solution sequence.

A CAE engineer can read and customize this sequence directly:
- inspect or toggle lumped vs coupled/consistent mass (`coupled_mass=False | True`),
- specify mode count (`num_modes`), frequency band (`v1_hz`, `v2_hz`), or explicit shift (`shift`),
- inspect the assembled physical-space mass matrix via `include_mass_matrix=True`,
- attach custom Python/NumPy modal post-processing operators (`post_ops=[...]`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import CscMatrix, FieldBuffer, Session, Sol103Result

ModalPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol103Output:
    """Structured output returned by white-box ``run_sol_103``."""

    result: Sol103Result
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)
    eigenvalues: dict[int, list[float]] = field(default_factory=dict)
    max_residuals: dict[int, float] = field(default_factory=dict)
    mass_matrix: CscMatrix | None = None
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)


def run_sol_103(
    session: Session,
    *,
    subcases: list[int] | None = None,
    num_modes: int | None = None,
    v1_hz: float | None = None,
    v2_hz: float | None = None,
    shift: float | None = None,
    coupled_mass: bool | None = None,
    tol: float = 1e-9,
    enable_local_rotation: bool = True,
    enable_auto_spc: bool | None = None,
    auto_spc_tol: float = 1e-12,
    deterministic: bool = True,
    include_mass_matrix: bool = False,
    post_ops: Sequence[ModalPostOp] | None = None,
) -> Sol103Output:
    """Executes white-box SOL 103 (Real Normal Modes: ``K φ = λ M φ``)."""
    # Step 1: Optional physical-space mass matrix assembly for white-box inspection
    mass_mat: CscMatrix | None = None
    if include_mass_matrix:
        sc0 = subcases[0] if subcases else None
        mass_mat = session.assemble_mass(subcase_id=sc0, coupled=coupled_mass)

    # Step 2: Run full Shift-Invert Block Lanczos modal extraction (releasing Python GIL)
    result = session.solve_sol103(
        subcases=subcases,
        num_modes=num_modes,
        v1_hz=v1_hz,
        v2_hz=v2_hz,
        shift=shift,
        coupled_mass=coupled_mass,
        tol=tol,
        enable_local_rotation=enable_local_rotation,
        enable_auto_spc=enable_auto_spc,
        auto_spc_tol=auto_spc_tol,
        deterministic=deterministic,
    )

    # Step 3: Collect modal summaries & run optional user Python post-processing ops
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
        mass_matrix=mass_mat,
        custom_fields=custom_fields,
    )


sol_103 = run_sol_103
