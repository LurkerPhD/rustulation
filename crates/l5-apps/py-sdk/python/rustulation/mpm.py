"""PyTorch-style Material Point Method frontend (`rustulation.mpm` / `rl.mpm`).

First-class Python API over Rust's `plugin-mpm` explicit Hu et al. (2018) MLS-MPM / APIC-MPM
engine with finite-strain Neo-Hookean, Hencky Drucker-Prager granular plasticity, multiplicative
J2 plasticity, Coulomb frictional walls, and analytical rigid obstacles.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from . import functional as F
from ._native import (
    FieldBuffer,
    MpmMaterial,
    MpmStepper as _NativeMpmStepper,
    ParticleCloud,
    RigidObstacle,
)


def elastic(e: float, nu: float) -> MpmMaterial:
    """Creates a small-strain isotropic linear elastic `MpmMaterial`."""
    return MpmMaterial.elastic(e, nu)


def neo_hookean(
    *,
    e: float | None = None,
    nu: float | None = None,
    mu: float | None = None,
    lam: float | None = None,
) -> MpmMaterial:
    """Creates a compressible finite-strain Neo-Hookean `MpmMaterial` from `(e, nu)` or `(mu, lam)`."""
    return MpmMaterial.neo_hookean(e=e, nu=nu, mu=mu, lam=lam)


def finite_drucker_prager(
    e: float,
    nu: float,
    cohesion: float,
    phi_deg: float,
    psi_deg: float = 0.0,
    hardening: float = 0.0,
    *,
    cone: str = "plane_strain",
    tension_cutoff: float | None = None,
) -> MpmMaterial:
    """Creates a finite-strain Hencky Drucker-Prager granular plasticity `MpmMaterial`."""
    return MpmMaterial.finite_drucker_prager(
        e,
        nu,
        cohesion,
        phi_deg,
        psi_deg=psi_deg,
        hardening=hardening,
        cone=cone,
        tension_cutoff=tension_cutoff,
    )


def drucker_prager(
    e: float,
    nu: float,
    cohesion: float,
    phi_deg: float,
    psi_deg: float = 0.0,
    hardening: float = 0.0,
    *,
    finite_strain: bool = True,
    cone: str = "plane_strain",
    tension_cutoff: float | None = None,
) -> MpmMaterial:
    """Creates a Drucker-Prager `MpmMaterial` (finite-strain Hencky by default)."""
    if finite_strain:
        return finite_drucker_prager(
            e,
            nu,
            cohesion,
            phi_deg,
            psi_deg=psi_deg,
            hardening=hardening,
            cone=cone,
            tension_cutoff=tension_cutoff,
        )
    return MpmMaterial.drucker_prager(
        e, nu, cohesion, phi_deg, psi_deg=psi_deg, hardening=hardening
    )


def finite_j2_plastic(
    e: float,
    nu: float,
    sigma_y: float,
    hardening: float = 0.0,
) -> MpmMaterial:
    """Creates a finite-strain multiplicative J2 von Mises elastoplastic `MpmMaterial`."""
    return MpmMaterial.finite_j2_plastic(e, nu, sigma_y, hardening=hardening)


def friction_wall(mu: float) -> tuple[str, float]:
    """Declarative Coulomb friction wall boundary specification `('friction', mu)`."""
    return ("friction", float(mu))


def cloud() -> ParticleCloud:
    """Creates an empty 2D SoA `ParticleCloud`."""
    return ParticleCloud()


class MpmStepper:
    """Ergonomic NumPy-native MLS-MPM / APIC-MPM 2D time stepper wrapping `plugin-mpm`."""

    def __init__(
        self,
        lx: float,
        ly: float,
        dx: float,
        particles: ParticleCloud,
        material: MpmMaterial,
        rho: float,
        *,
        gravity: tuple[float, float] = (0.0, -9.81),
        walls: str | Mapping[str, Any] | None = None,
        obstacles: Sequence[RigidObstacle] | None = None,
        scheme: str = "mls_mpm",
        mode: str = "plane_strain",
        cfl_limit: float = 0.9,
        enforce_cfl: bool = True,
    ) -> None:
        walls_arg = dict(walls) if isinstance(walls, Mapping) else walls
        obs_arg = list(obstacles) if obstacles is not None else None
        self._inner = _NativeMpmStepper(
            lx,
            ly,
            dx,
            particles,
            material,
            rho,
            gravity=gravity,
            walls=walls_arg,
            obstacles=obs_arg,
            scheme=scheme,
            mode=mode,
            cfl_limit=cfl_limit,
            enforce_cfl=enforce_cfl,
        )

    def add_obstacle(self, obstacle: RigidObstacle) -> None:
        self._inner.add_obstacle(obstacle)

    def suggest_dt(self, cfl_factor: float = 0.25) -> float:
        return float(self._inner.suggest_dt(cfl_factor=cfl_factor))

    def critical_dt(self) -> float:
        return float(self._inner.critical_dt())

    def step(self, dt: float | None = None, *, cfl_factor: float = 0.25) -> dict[str, Any]:
        """Advances one explicit MLS-MPM / APIC step in Rust (GIL released)."""
        return dict(self._inner.step(dt=dt, cfl_factor=cfl_factor))

    def step_n(
        self, steps: int, dt: float | None = None, *, cfl_factor: float = 0.25
    ) -> dict[str, Any]:
        """Advances `steps` explicit steps inside Rust with zero per-step FFI overhead."""
        return dict(self._inner.step_n(steps, dt=dt, cfl_factor=cfl_factor))

    def advance_to(
        self,
        t_end: float,
        *,
        dt: float | None = None,
        cfl_factor: float = 0.25,
        max_steps: int = 100_000,
    ) -> dict[str, Any]:
        """Advances inside Rust until simulation time reaches `t_end`."""
        return dict(
            self._inner.advance_to(
                t_end, dt=dt, cfl_factor=cfl_factor, max_steps=max_steps
            )
        )

    @property
    def positions(self) -> np.ndarray:
        """Particle positions `(N, 2)` as a zero-copy NumPy array."""
        return self._inner.positions().as_numpy()

    @property
    def velocities(self) -> np.ndarray:
        """Particle velocities `(N, 2)` as a zero-copy NumPy array."""
        return self._inner.velocities().as_numpy()

    @property
    def stresses(self) -> np.ndarray:
        """Particle Voigt stresses `(N, 6)` as a zero-copy NumPy array."""
        return self._inner.stresses().as_numpy()

    def fields(self) -> dict[str, FieldBuffer]:
        """Exports all particle fields as self-describing L1 `FieldBuffer`s."""
        return dict(self._inner.fields())

    def map_to(
        self,
        dst_points: np.ndarray | FieldBuffer,
        *,
        field: str = "velocity",
        method: str = "idw",
        k: int = 4,
        power: float = 2.0,
    ) -> np.ndarray:
        """Maps a particle field zero-IPC onto target FEM/FVM/FDM points via `rl.F.map_field`."""
        fmap = self.fields()
        if field not in fmap:
            raise KeyError(f"Unknown MPM particle field '{field}' (available: {sorted(fmap)})")
        return F.map_field(self.positions, fmap[field], dst_points, method=method, k=k, power=power)

    @property
    def time(self) -> float:
        return float(self._inner.time)

    @property
    def step_count(self) -> int:
        return int(self._inner.step_count)

    @property
    def num_particles(self) -> int:
        return int(self._inner.num_particles)

    @property
    def total_mass(self) -> float:
        return float(self._inner.total_mass)

    @property
    def kinetic_energy(self) -> float:
        return float(self._inner.kinetic_energy)

    @property
    def elastic_strain_energy(self) -> float:
        return float(self._inner.elastic_strain_energy)

    @property
    def potential_energy(self) -> float:
        return float(self._inner.potential_energy)

    @property
    def total_energy(self) -> float:
        return float(self._inner.total_energy)

    @property
    def initial_energy(self) -> float:
        return float(self._inner.initial_energy)

    @property
    def plastic_dissipation(self) -> float:
        return float(self._inner.plastic_dissipation)

    @property
    def max_speed(self) -> float:
        return float(self._inner.max_speed)

    @property
    def max_von_mises_stress(self) -> float:
        return float(self._inner.max_von_mises_stress)

    @property
    def linear_momentum(self) -> np.ndarray:
        return np.asarray(self._inner.linear_momentum, dtype=np.float64)

    @property
    def center_of_mass(self) -> np.ndarray:
        return np.asarray(self._inner.center_of_mass, dtype=np.float64)

    @property
    def bounding_box(self) -> tuple[float, float, float, float] | None:
        return self._inner.bounding_box

    @property
    def runout(self) -> float:
        """Horizontal runout `x_max(t) - x_max(0)` relative to initial column front."""
        return float(self._inner.runout)

    @property
    def runout_extent(self) -> float:
        """Total horizontal spread `x_max(t) - x_min(0)`."""
        return float(self._inner.runout_extent)

    def __repr__(self) -> str:
        return repr(self._inner)


__all__ = [
    "MpmMaterial",
    "RigidObstacle",
    "ParticleCloud",
    "MpmStepper",
    "elastic",
    "neo_hookean",
    "drucker_prager",
    "finite_drucker_prager",
    "finite_j2_plastic",
    "friction_wall",
    "cloud",
]
