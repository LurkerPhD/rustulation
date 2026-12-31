"""PyTorch-style Extended Finite Element Method (XFEM) frontend (`rustulation.xfem` / `rl.xfem`).

Wraps Rust's strictly horizontally isolated `plugin-xfem` crate (2D/3D Level-Set fracture,
M-integral SIFs `K_I`/`K_II`, and zero-remeshing crack propagation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._native import (
    xfem_propagate_2d as _xfem_propagate_2d,
    xfem_propagate_3d as _xfem_propagate_3d,
    xfem_solve_2d as _xfem_solve_2d,
    xfem_solve_3d_block as _xfem_solve_3d_block,
    xfem_solve_3d_contact as _xfem_solve_3d_contact,
)


@dataclass
class XfemResult2D:
    ki: float
    kii: float
    theta_c_deg: float
    ki_tada_ref: float | None
    total_dofs: int
    backward_error: float
    crack_points: np.ndarray
    u: np.ndarray
    raw: dict[str, Any]

    @property
    def rel_err_pct(self) -> float | None:
        if self.ki_tada_ref is None or abs(self.ki_tada_ref) < 1e-12:
            return None
        return 100.0 * abs(self.ki - self.ki_tada_ref) / abs(self.ki_tada_ref)


@dataclass
class XfemPropagationResult2D:
    steps: list[dict[str, Any]]
    final_crack_points: np.ndarray
    final_length: float
    raw: dict[str, Any]


@dataclass
class XfemResult3D:
    ki_avg: float
    ki_per_z_layer: np.ndarray
    ki_tada_ref: float
    rel_err_pct: float
    total_dofs: int
    raw: dict[str, Any]


def solve_2d(
    *,
    width: float = 1.0,
    height: float = 2.0,
    nx: int = 24,
    ny: int = 48,
    crack_kind: str = "edge",
    crack_length: float = 0.35,
    crack_y: float | None = None,
    angle_deg: float = 0.0,
    e: float = 200.0e9,
    nu: float = 0.3,
    thickness: float = 1.0,
    sigma: float = 1.0e6,
    mode: str = "plane_strain",
    q_radius_factor: float = 2.5,
) -> XfemResult2D:
    """Solves a 2D XFEM cracked plate and returns M-integral SIFs `(K_I, K_II, theta_c_deg)`."""
    raw = _xfem_solve_2d(
        width=width,
        height=height,
        nx=nx,
        ny=ny,
        crack_kind=crack_kind,
        crack_length=crack_length,
        crack_y=crack_y,
        angle_deg=angle_deg,
        e=e,
        nu=nu,
        thickness=thickness,
        sigma=sigma,
        mode=mode,
        q_radius_factor=q_radius_factor,
    )
    return XfemResult2D(
        ki=float(raw["ki"]),
        kii=float(raw["kii"]),
        theta_c_deg=float(raw["theta_c_deg"]),
        ki_tada_ref=None if raw.get("ki_tada_ref") is None else float(raw["ki_tada_ref"]),
        total_dofs=int(raw["total_dofs"]),
        backward_error=float(raw["backward_error"]),
        crack_points=np.asarray(raw["crack_points"], dtype=np.float64),
        u=np.asarray(raw["u"], dtype=np.float64),
        raw=raw,
    )


def propagate_2d(
    *,
    width: float = 1.0,
    height: float = 2.0,
    nx: int = 20,
    ny: int = 40,
    mouth: tuple[float, float] = (0.0, 1.0),
    tip: tuple[float, float] = (0.30, 1.05),
    num_steps: int = 4,
    step_length: float = 0.08,
    e: float = 200.0e9,
    nu: float = 0.3,
    thickness: float = 1.0,
    sigma: float = 1.0e6,
    mode: str = "plane_strain",
) -> XfemPropagationResult2D:
    """Runs zero-remeshing 2D XFEM crack propagation using maximum hoop stress criterion."""
    raw = _xfem_propagate_2d(
        width=width,
        height=height,
        nx=nx,
        ny=ny,
        mouth=mouth,
        tip=tip,
        num_steps=num_steps,
        step_length=step_length,
        e=e,
        nu=nu,
        thickness=thickness,
        sigma=sigma,
        mode=mode,
    )
    return XfemPropagationResult2D(
        steps=list(raw["steps"]),
        final_crack_points=np.asarray(raw["final_crack_points"], dtype=np.float64),
        final_length=float(raw["final_length"]),
        raw=raw,
    )


def solve_3d(
    *,
    lx: float = 1.0,
    ly: float = 2.0,
    lz: float = 0.4,
    nx: int = 10,
    ny: int = 16,
    nz: int = 4,
    crack_length: float = 0.35,
    y_crack: float | None = None,
    e: float = 200.0e9,
    nu: float = 0.3,
    sigma: float = 1.0e6,
    z_plane_strain_rollers: bool = True,
) -> XfemResult3D:
    """Solves a 3D Hex8 block with a non-conforming through-crack and returns `K_I(z)`."""
    raw = _xfem_solve_3d_block(
        lx=lx,
        ly=ly,
        lz=lz,
        nx=nx,
        ny=ny,
        nz=nz,
        crack_length=crack_length,
        y_crack=y_crack,
        e=e,
        nu=nu,
        sigma=sigma,
        z_plane_strain_rollers=z_plane_strain_rollers,
    )
    return XfemResult3D(
        ki_avg=float(raw["ki_avg"]),
        ki_per_z_layer=np.asarray(raw["ki_per_z_layer"], dtype=np.float64),
        ki_tada_ref=float(raw["ki_tada_ref"]),
        rel_err_pct=float(raw["rel_err_pct"]),
        total_dofs=int(raw["total_dofs"]),
        raw=raw,
    )


@dataclass
class XfemContactResult3D:
    friction_mu: float
    max_penetration: float
    max_opening: float
    num_open_pts: int
    num_stick_pts: int
    num_slip_pts: int
    avg_ki: float
    avg_kii: float
    avg_kiii: float
    total_dofs: int
    raw: dict[str, Any]


@dataclass
class XfemPropagationResult3D:
    steps: list[dict[str, Any]]
    final_area: float
    raw: dict[str, Any]


def solve_3d_contact(
    *,
    lx: float = 1.0,
    ly: float = 1.6,
    lz: float = 0.4,
    nx: int = 8,
    ny: int = 12,
    nz: int = 3,
    crack_length: float = 0.35,
    angle_deg: float = 35.0,
    friction_mu: float = 0.3,
    sigma_c: float = 1.0e6,
    e: float = 200.0e9,
    nu: float = 0.3,
) -> XfemContactResult3D:
    """Solves 3D inclined crack under uniaxial compression with Signorini + Coulomb contact."""
    raw = _xfem_solve_3d_contact(
        lx=lx,
        ly=ly,
        lz=lz,
        nx=nx,
        ny=ny,
        nz=nz,
        crack_length=crack_length,
        angle_deg=angle_deg,
        friction_mu=friction_mu,
        sigma_c=sigma_c,
        e=e,
        nu=nu,
    )
    return XfemContactResult3D(
        friction_mu=float(raw["friction_mu"]),
        max_penetration=float(raw["max_penetration"]),
        max_opening=float(raw["max_opening"]),
        num_open_pts=int(raw["num_open_pts"]),
        num_stick_pts=int(raw["num_stick_pts"]),
        num_slip_pts=int(raw["num_slip_pts"]),
        avg_ki=float(raw["avg_ki"]),
        avg_kii=float(raw["avg_kii"]),
        avg_kiii=float(raw["avg_kiii"]),
        total_dofs=int(raw["total_dofs"]),
        raw=raw,
    )


def propagate_3d(
    *,
    lx: float = 1.0,
    ly: float = 1.6,
    lz: float = 0.4,
    nx: int = 8,
    ny: int = 12,
    nz: int = 3,
    crack_length: float = 0.30,
    angle_deg: float = 0.0,
    num_steps: int = 3,
    step_length: float = 0.08,
    protocol: str = "constant_load",
    k_ic: float = 1.0e6,
    sigma: float = 1.0e6,
    e: float = 200.0e9,
    nu: float = 0.3,
) -> XfemPropagationResult3D:
    """Runs multi-step 3D explicit-surface XFEM crack propagation on a fixed Hex8 mesh."""
    raw = _xfem_propagate_3d(
        lx=lx,
        ly=ly,
        lz=lz,
        nx=nx,
        ny=ny,
        nz=nz,
        crack_length=crack_length,
        angle_deg=angle_deg,
        num_steps=num_steps,
        step_length=step_length,
        protocol=protocol,
        k_ic=k_ic,
        sigma=sigma,
        e=e,
        nu=nu,
    )
    return XfemPropagationResult3D(
        steps=list(raw["steps"]),
        final_area=float(raw["final_area"]),
        raw=raw,
    )


__all__ = [
    "XfemResult2D",
    "XfemPropagationResult2D",
    "XfemResult3D",
    "XfemContactResult3D",
    "XfemPropagationResult3D",
    "solve_2d",
    "propagate_2d",
    "solve_3d",
    "solve_3d_contact",
    "propagate_3d",
]
