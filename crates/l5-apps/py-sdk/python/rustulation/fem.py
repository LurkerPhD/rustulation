"""PyTorch-style Finite Element Method frontend (`rustulation.fem` / `rl.fem`).

Replaces verbose 500-line `StateBag` string-slot plumbing with concise value-oriented
primitives: `assemble`, `apply_bc`, `recover`, `solve_static`, and `nonlinear`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from . import functional as F
from ._native import (
    AlgebraicSystem,
    CscMatrix,
    FieldBuffer,
    NonlinearTrial,
    PhysicalSystem,
    PythonBatchConstitutive,
    RecoveryStack,
    Session,
    Sol106Stepper,
    WhiteboxSubcaseResult,
)


@dataclass
class ReducedLinearSystem:
    """Value object holding reduced `(K, f)` together with its algebraic/recovery metadata."""

    K: CscMatrix
    f: np.ndarray
    algebraic: AlgebraicSystem
    recovery: RecoveryStack
    physical: PhysicalSystem

    def __iter__(self):
        # Enables ergonomic unpacking: `K, f, rec = rl.fem.apply_bc(sys)`
        yield self.K
        yield self.f
        yield self.recovery


def assemble(
    session: Session,
    *,
    subcase_id: int | None = None,
    deterministic: bool = False,
) -> PhysicalSystem:
    """Assembles the untransformed FEM physical system `(K, f_ext, constraints)`."""
    return session.assemble_linear_system(subcase_id=subcase_id, deterministic=deterministic)


def apply_bc(
    physical: PhysicalSystem,
    *,
    method: str = "elimination",
    enable_local_rotation: bool = True,
    enable_auto_spc: bool = False,
    auto_spc_tol: float = 1e-12,
    penalty_alpha: float = 1e8,
) -> ReducedLinearSystem:
    """Applies coordinate rotation, boundary conditions, and optional AutoSPC.

    Supports direct tuple unpacking: `K, f, rec = rl.fem.apply_bc(phys)`.
    """
    alg, rec = physical.to_algebraic()
    if enable_local_rotation:
        alg = rec.apply_pass(alg, "local_rotation")
    norm = method.strip().lower()
    if norm == "penalty":
        alg = rec.apply_pass(alg, "penalty", alpha=penalty_alpha)
    else:
        alg = rec.apply_pass(alg, norm)
    if enable_auto_spc:
        alg = rec.apply_pass(alg, "auto_spc", tol=auto_spc_tol)
    return ReducedLinearSystem(
        K=alg.stiffness(),
        f=alg.rhs().as_numpy().copy(),
        algebraic=alg,
        recovery=rec,
        physical=physical,
    )


def recover(
    physical: PhysicalSystem,
    recovery: RecoveryStack,
    u_red: np.ndarray | FieldBuffer,
    *,
    backward_error: float = 0.0,
) -> WhiteboxSubcaseResult:
    """Recovers full nodal displacements, reactions, and element stresses from reduced `u_red`."""
    u_phys = recovery.recover(u_red)
    return physical.recover_fields(u_phys, backward_error=backward_error)


def solve_static(
    session: Session,
    *,
    solver: str = "auto",
    precond: str | F.Precond | None = None,
    method: str = "elimination",
    subcase_id: int | None = None,
    enable_auto_spc: bool = False,
    tol: float = 1e-10,
    max_iters: int = 1000,
) -> WhiteboxSubcaseResult:
    """Concise 4-line PyTorch-style linear static FEM solve."""
    phys = assemble(session, subcase_id=subcase_id)
    K, f, rec = apply_bc(phys, method=method, enable_auto_spc=enable_auto_spc)
    u_red = F.solve(K, f, solver=solver, precond=precond, tol=tol, max_iters=max_iters)
    return recover(phys, rec, u_red)


class NonlinearProblem:
    """Value-oriented wrapper over `Sol106Stepper` for custom Python nonlinear solvers.

    Exposes `.u`, `.q_ref`, `.eval(u, lam)` (strictly read-only), `.commit(trial)`, plus
    concise reference implementations `.solve_newton(...)` and `.solve_riks(...)`.
    """

    def __init__(self, stepper: Sol106Stepper) -> None:
        self._stepper = stepper

    @property
    def stepper(self) -> Sol106Stepper:
        return self._stepper

    @property
    def u(self) -> np.ndarray:
        return self._stepper.committed_u().as_numpy().copy()

    @property
    def q_ref(self) -> np.ndarray:
        return self._stepper.reference_external_force().as_numpy().copy()

    @property
    def load_factor(self) -> float:
        return self._stepper.current_load_factor

    @property
    def max_displacement(self) -> float:
        return self._stepper.max_displacement

    @property
    def max_kappa(self) -> float:
        return self._stepper.max_kappa

    def eval(
        self,
        u: np.ndarray | FieldBuffer,
        load_factor: float,
        *,
        need_tangent: bool = True,
    ) -> NonlinearTrial:
        u_arr = u.as_numpy() if isinstance(u, FieldBuffer) else np.asarray(u, dtype=np.float64)
        return self._stepper.evaluate_trial(u_arr.tolist(), float(load_factor), need_tangent=need_tangent)

    def commit(self, trial: NonlinearTrial) -> dict[str, Any]:
        return self._stepper.commit_trial(trial)

    def solve_newton(
        self,
        load_targets: Sequence[float] = (1.0,),
        *,
        solver: str = "auto",
        rel_tol: float = 1e-9,
        abs_tol: float = 1e-12,
        max_iters: int = 25,
    ) -> list[dict[str, Any]]:
        """Reference Full Newton-Raphson loop written directly over `.eval` + `rl.F.solve`."""
        summaries: list[dict[str, Any]] = []
        for lam in load_targets:
            u = self.u
            converged: NonlinearTrial | None = None
            for _ in range(max_iters):
                trial = self.eval(u, lam, need_tangent=True)
                if trial.rel_residual < rel_tol or trial.residual_norm < abs_tol:
                    converged = trial
                    break
                du = F.solve(trial.tangent(), trial.residual(), solver=solver)
                u = u + du
            if converged is None:
                raise RuntimeError(f"NonlinearProblem.solve_newton did not converge at load_factor={lam}")
            summaries.append(self.commit(converged))
        return summaries

    def solve_riks(
        self,
        *,
        target_load_factor: float = 1.0,
        arc_step_fraction: float = 0.45,
        max_steps: int = 12,
        solver: str = "auto",
        rel_tol: float = 1e-9,
        max_iters: int = 25,
    ) -> list[dict[str, Any]]:
        """Reference linearized Riks arc-length continuation over `.eval` + `.q_ref` + `rl.F.solve`."""
        q_ref = self.q_ref
        t0 = self.eval(self.u, self.load_factor, need_tangent=True)
        du_q0 = F.solve(t0.tangent(), q_ref, solver=solver)
        psi = float(np.linalg.norm(du_q0))
        ds = arc_step_fraction * np.sqrt(2.0) * psi

        summaries: list[dict[str, Any]] = []
        for _ in range(max_steps):
            if self.load_factor >= target_load_factor - 1e-9:
                break
            u_base = self.u
            lam_base = self.load_factor
            t_pred = self.eval(u_base, lam_base, need_tangent=True)
            du_q = F.solve(t_pred.tangent(), q_ref, solver=solver)
            dlam_pred = ds / np.sqrt(float(np.dot(du_q, du_q)) + psi * psi)
            if lam_base + dlam_pred > target_load_factor:
                dlam_pred = target_load_factor - lam_base
            du_pred = dlam_pred * du_q

            u = u_base + du_pred
            lam = lam_base + dlam_pred
            converged: NonlinearTrial | None = None
            for _ in range(max_iters):
                trial = self.eval(u, lam, need_tangent=True)
                if trial.rel_residual < rel_tol or trial.residual_norm < 1e-11:
                    converged = trial
                    break
                kt = trial.tangent()
                du_r = F.solve(kt, trial.residual(), solver=solver)
                du_q = F.solve(kt, q_ref, solver=solver)
                denom = float(np.dot(du_pred, du_q)) + psi * psi * dlam_pred
                delta_lam = -float(np.dot(du_pred, du_r)) / denom
                u = u + du_r + delta_lam * du_q
                lam = lam + delta_lam
            if converged is None:
                raise RuntimeError("NonlinearProblem.solve_riks step failed to converge")
            summaries.append(self.commit(converged))
        return summaries


def nonlinear(
    session: Session,
    *,
    materials: Mapping[int, PythonBatchConstitutive] | None = None,
    use_bbar: bool = False,
    nlgeom: bool = False,
    subcase_id: int | None = None,
) -> NonlinearProblem:
    """Creates a PyTorch-style `NonlinearProblem` with optional custom Python batch materials."""
    stepper = session.create_sol106_stepper(
        use_bbar=use_bbar,
        nlgeom=nlgeom,
        subcase_id=subcase_id,
        custom_materials=dict(materials) if materials is not None else None,
    )
    return NonlinearProblem(stepper)


__all__ = [
    "ReducedLinearSystem",
    "NonlinearProblem",
    "assemble",
    "apply_bc",
    "recover",
    "solve_static",
    "nonlinear",
]
