"""PyTorch-style Finite Volume Method frontend (`rustulation.fvm` / `rl.fvm`).

Wraps Rust's zero-FEM-dependency `plugin-fvm` crate cleanly so FVM meshes, assembled
systems `(A, b)`, scalar fields, and cross-method coupling (`field.map_to(...)`) use the
exact same value-oriented workflow as FEM and FDM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import functional as F
from ._native import (
    CscMatrix,
    FieldBuffer,
    FvMesh,
    OpenFoamCase as _NativeOpenFoamCase,
    load_openfoam_case as _native_load_openfoam_case,
)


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


@dataclass
class NavierStokesField:
    """First-class FVM incompressible Navier-Stokes result (`velocity [N, 3]` + `pressure [N]`)."""

    mesh: FvMesh
    velocity_buf: FieldBuffer
    pressure_buf: FieldBuffer
    info: dict[str, Any]

    @property
    def velocity(self) -> np.ndarray:
        """Cell-centered velocity array of shape `(num_cells, 3)`."""
        return self.velocity_buf.as_numpy()

    @property
    def pressure(self) -> np.ndarray:
        """Cell-centered pressure array of shape `(num_cells,)`."""
        return self.pressure_buf.as_numpy()

    @property
    def speed(self) -> np.ndarray:
        """Cell-centered velocity magnitude `||u||_2`."""
        return np.linalg.norm(self.velocity, axis=1)

    @property
    def centers(self) -> np.ndarray:
        return self.mesh.cell_centers().as_numpy()

    @property
    def converged(self) -> bool:
        return bool(self.info["converged"])

    @property
    def iterations(self) -> int:
        return int(self.info["iterations"])

    @property
    def momentum_residual(self) -> float:
        return float(self.info["momentum_residual"])

    @property
    def continuity_residual(self) -> float:
        return float(self.info["continuity_residual"])

    def map_velocity_to(
        self,
        dst_points: np.ndarray | FieldBuffer,
        *,
        method: str = "idw",
        k: int = 4,
        power: float = 2.0,
    ) -> np.ndarray:
        """Maps velocity field zero-IPC onto target FEM/FDM points via `rl.F.map_field`."""
        return F.map_field(self.centers, self.velocity_buf, dst_points, method=method, k=k, power=power)

    def map_pressure_to(
        self,
        dst_points: np.ndarray | FieldBuffer,
        *,
        method: str = "idw",
        k: int = 4,
        power: float = 2.0,
    ) -> np.ndarray:
        """Maps pressure field zero-IPC onto target FEM/FDM points via `rl.F.map_field`."""
        return F.map_field(self.centers, self.pressure_buf, dst_points, method=method, k=k, power=power)


def openfoam_mesh(polymesh_dir: str | Path) -> FvMesh:
    """Loads an OpenFOAM `constant/polyMesh` directory into an `FvMesh`."""
    return FvMesh.from_openfoam_polymesh(str(polymesh_dir))


def solve_navier_stokes(
    mesh: FvMesh,
    *,
    nu: float,
    velocity_bc: Mapping[str, Any],
    pressure_bc: Mapping[str, Any],
    algorithm: str = "simple",
    rho: float = 1.0,
    scheme: str = "linear_upwind",
    grad_scheme: str = "green_gauss",
    alpha_u: float | None = None,
    alpha_p: float | None = None,
    p_ref_cell: int = 0,
    p_ref_value: float = 0.0,
    tol: float = 1e-7,
    max_iters: int = 1000,
    dt: float = 0.01,
    num_steps: int = 100,
    n_piso_correctors: int = 2,
    n_non_orth_correctors: int = 0,
    solver: str = "lu",
    solver_tol: float = 1e-10,
    solver_max_iters: int = 1000,
    body_force: np.ndarray | Sequence[Sequence[float]] | None = None,
    initial_velocity: np.ndarray | Sequence[Sequence[float]] | None = None,
    initial_pressure: np.ndarray | Sequence[float] | None = None,
) -> NavierStokesField:
    """Solves incompressible Navier-Stokes via collocated SIMPLE or PISO with Rhie-Chow interpolation."""
    vel_fb, p_fb, info = mesh.solve_navier_stokes(
        nu,
        dict(velocity_bc),
        dict(pressure_bc),
        algorithm=algorithm,
        rho=rho,
        scheme=scheme,
        grad_scheme=grad_scheme,
        alpha_u=alpha_u,
        alpha_p=alpha_p,
        p_ref_cell=p_ref_cell,
        p_ref_value=p_ref_value,
        tol=tol,
        max_iters=max_iters,
        dt=dt,
        num_steps=num_steps,
        n_piso_correctors=n_piso_correctors,
        n_non_orth_correctors=n_non_orth_correctors,
        solver=solver,
        solver_tol=solver_tol,
        solver_max_iters=solver_max_iters,
        body_force=body_force,
        initial_velocity=initial_velocity,
        initial_pressure=initial_pressure,
    )
    return NavierStokesField(mesh=mesh, velocity_buf=vel_fb, pressure_buf=p_fb, info=dict(info))


class OpenFoamCase:
    """Parsed OpenFOAM case directory ready to inspect or solve with `plugin-fvm`."""

    def __init__(self, inner: _NativeOpenFoamCase) -> None:
        self._inner = inner

    @property
    def mesh(self) -> FvMesh:
        return self._inner.mesh

    @property
    def num_cells(self) -> int:
        return int(self._inner.num_cells)

    @property
    def patch_names(self) -> list[str]:
        return list(self._inner.patch_names)

    @property
    def application(self) -> str:
        return str(self._inner.application)

    @property
    def nu(self) -> float:
        return float(self._inner.nu)

    @property
    def rho(self) -> float:
        return float(self._inner.rho)

    @property
    def algorithm(self) -> str:
        return str(self._inner.algorithm)

    def summary(self) -> dict[str, Any]:
        return dict(self._inner.summary())

    def solve(
        self,
        *,
        solver: str = "lu",
        tol: float = 1e-10,
        max_iters: int = 1000,
    ) -> NavierStokesField:
        """Executes the OpenFOAM case via `plugin-fvm` SIMPLE/PISO and returns `NavierStokesField`."""
        vel_fb, p_fb, info = self._inner.solve(solver=solver, tol=tol, max_iters=max_iters)
        return NavierStokesField(
            mesh=self.mesh, velocity_buf=vel_fb, pressure_buf=p_fb, info=dict(info)
        )

    def __repr__(self) -> str:
        return repr(self._inner)


def load_openfoam_case(case_dir: str | Path) -> OpenFoamCase:
    """Loads a standard OpenFOAM case directory (`0/`, `constant/`, `system/`) into an `OpenFoamCase`."""
    return OpenFoamCase(_native_load_openfoam_case(str(case_dir)))


__all__ = [
    "FvMesh",
    "FvmField",
    "NavierStokesField",
    "OpenFoamCase",
    "box_mesh",
    "openfoam_mesh",
    "load_openfoam_case",
    "assemble_transport",
    "solve_diffusion",
    "solve_transport",
    "solve_navier_stokes",
]
