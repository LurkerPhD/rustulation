"""PyTorch-style Finite Volume Method frontend (`rustulation.fvm` / `rl.fvm`).

Wraps Rust's zero-FEM-dependency `plugin-fvm` crate cleanly so FVM meshes, assembled
systems `(A, b)`, scalar fields, and cross-method coupling (`field.map_to(...)`) use the
exact same value-oriented workflow as FEM and FDM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from . import functional as F
from ._native import CscMatrix, FieldBuffer, FvMesh


@dataclass
class FvmField:
    """First-class FVM cell-centered scalar field with built-in cross-mesh transfer."""

    mesh: FvMesh
    phi: FieldBuffer
    gradient: FieldBuffer | None
    info: dict[str, Any]

    @property
    def values(self) -> np.ndarray:
        return self.phi.as_numpy()

    @property
    def centers(self) -> np.ndarray:
        return self.mesh.cell_centers().as_numpy()

    def map_to(
        self,
        dst_points: np.ndarray | FieldBuffer,
        *,
        method: str = "idw",
        k: int = 4,
        power: float = 2.0,
    ) -> np.ndarray:
        """Maps this FVM cell field zero-IPC onto target FEM/FDM points via `rl.F.map_field`."""
        return F.map_field(self.centers, self.phi, dst_points, method=method, k=k, power=power)


def box_mesh(
    length: float,
    height: float,
    nx: int,
    ny: int,
    *,
    thickness: float = 1.0,
) -> FvMesh:
    """Creates a 2D structured hexahedral FVM mesh on `[0, length] x [0, height]`."""
    return FvMesh.box_2d(length, height, nx, ny, thickness=thickness)


def assemble_transport(
    mesh: FvMesh,
    *,
    gamma: float,
    bc: Mapping[str, Any],
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    source: Sequence[float] | np.ndarray | None = None,
    scheme: str = "upwind",
) -> tuple[CscMatrix, np.ndarray]:
    """Assembles FVM scalar convection-diffusion into `(A: CscMatrix, b: ndarray)` for `rl.F.solve`."""
    src_list = None if source is None else np.asarray(source, dtype=np.float64).ravel().tolist()
    mat, rhs_fb = mesh.assemble_transport(
        gamma, dict(bc), velocity=velocity, source=src_list, scheme=scheme
    )
    return mat, rhs_fb.as_numpy().copy()


def solve_diffusion(
    mesh: FvMesh,
    *,
    gamma: float,
    bc: Mapping[str, Any],
    source: Sequence[float] | np.ndarray | None = None,
    solver: str = "lu",
    tol: float = 1e-12,
    max_iters: int = 1000,
) -> FvmField:
    """Solves steady-state FVM diffusion `-div(gamma * grad(phi)) = source`."""
    return solve_transport(
        mesh,
        gamma=gamma,
        bc=bc,
        velocity=(0.0, 0.0, 0.0),
        source=source,
        solver=solver,
        tol=tol,
        max_iters=max_iters,
    )


def solve_transport(
    mesh: FvMesh,
    *,
    gamma: float,
    bc: Mapping[str, Any],
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    source: Sequence[float] | np.ndarray | None = None,
    scheme: str = "upwind",
    solver: str = "lu",
    tol: float = 1e-12,
    max_iters: int = 1000,
    non_orth_correctors: int = 0,
) -> FvmField:
    """Solves steady FVM convection-diffusion and returns a first-class `FvmField`."""
    src_list = None if source is None else np.asarray(source, dtype=np.float64).ravel().tolist()
    phi_fb, grad_fb, info = mesh.solve_transport(
        gamma,
        dict(bc),
        velocity=velocity,
        source=src_list,
        scheme=scheme,
        solver=solver,
        tol=tol,
        max_iters=max_iters,
        non_orth_correctors=non_orth_correctors,
    )
    return FvmField(mesh=mesh, phi=phi_fb, gradient=grad_fb, info=info)


__all__ = [
    "FvMesh",
    "FvmField",
    "box_mesh",
    "assemble_transport",
    "solve_diffusion",
    "solve_transport",
]
