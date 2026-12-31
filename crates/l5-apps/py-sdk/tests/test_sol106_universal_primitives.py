"""Proves SOL 106 split down one sweet-spot tier (`evaluate_trial` / `commit_trial`)
plus kernel-hook `PythonBatchConstitutive` injection:

1. Pure-Python Full Newton-Raphson (using `evaluate_trial` + `rl.auto_solve` + `commit_trial`)
   matches built-in Rust `solve_sol106` to machine precision and keeps trials strictly read-only.
2. Pure-Python Modified Newton reusing ONE `StateBag` `Arc` numeric factor across iterations
   with `need_tangent=False` (skipping tangent re-assembly).
3. Pure-Python Riks Arc-Length Method (弧长法) using `reference_external_force()` (`q_ref`)
   + `evaluate_trial(u, lam)` + `commit_trial(trial)`.
4. Kernel-hook custom nonlinear constitutive law (`PythonBatchConstitutive`) injected directly
   into `create_sol106_stepper(custom_materials={1: ...})` without recompiling Rust.
"""

from __future__ import annotations

import numpy as np
import rustulation as rl
from rustulation import _native


def _drucker_prager_session() -> rl.Session:
    return rl.Session.from_builtin_drucker_prager(
        nx=4,
        ny=2,
        e=30_000.0,
        nu=0.25,
        cohesion=15.0,
        phi_deg=20.0,
        psi_deg=10.0,
        hardening=2000.0,
        traction=45.0,
        plane_strain=True,
    )


def test_python_full_newton_matches_rust_sol106_and_trials_are_readonly():
    # Reference: built-in Rust SOL 106
    sess_ref = _drucker_prager_session()
    res_ref = sess_ref.solve_sol106(
        load_targets=[0.5, 1.0],
        method="full_newton",
        initial_step_size=0.5,
        rel_tol=1e-10,
        abs_tol=1e-12,
    )

    # Custom pure-Python Full Newton over `evaluate_trial` + `rl.auto_solve` + `commit_trial`
    sess_py = _drucker_prager_session()
    stepper = sess_py.create_sol106_stepper()

    # Read-only guarantee: perturbing a trial never mutates committed state
    u0 = stepper.committed_u().as_numpy().copy()
    bad_trial = stepper.evaluate_trial((u0 + 0.5).tolist(), 1.0, need_tangent=False)
    assert bad_trial.residual_norm > 0.0
    assert stepper.current_load_factor == 0.0
    assert stepper.max_kappa == 0.0
    np.testing.assert_allclose(stepper.committed_u().as_numpy(), u0, atol=0.0)

    for lam in (0.5, 1.0):
        u = stepper.committed_u().as_numpy().copy()
        converged_trial = None
        for _ in range(25):
            trial = stepper.evaluate_trial(u.tolist(), lam, need_tangent=True)
            if trial.rel_residual < 1e-10 or trial.residual_norm < 1e-12:
                converged_trial = trial
                break
            kt = trial.tangent()
            assert kt is not None
            du_buf, _ = _native.auto_solve(kt, trial.residual().as_numpy())
            u = u + du_buf.as_numpy()
        assert converged_trial is not None, f"Python Full Newton did not converge at lam={lam}"
        stepper.commit_trial(converged_trial)

    assert stepper.current_load_factor == 1.0
    assert stepper.max_kappa > 0.0  # genuinely entered elastoplastic regime
    np.testing.assert_allclose(stepper.max_displacement, res_ref.max_displacement, rtol=1e-8)
    np.testing.assert_allclose(stepper.max_kappa, res_ref.max_kappa, rtol=1e-8)
    np.testing.assert_allclose(stepper.mean_stress(), res_ref.mean_stress(), rtol=1e-8, atol=1e-11)


def test_python_modified_newton_reuses_single_statebag_factor_with_need_tangent_false():
    sess = _drucker_prager_session()
    stepper = sess.create_sol106_stepper()

    # Factorize tangent ONCE per increment in StateBag, then run subsequent iterations with need_tangent=False!
    total_reuse_solves = 0
    for lam in (0.5, 1.0):
        u = stepper.committed_u().as_numpy().copy()
        first = stepper.evaluate_trial(u.tolist(), lam, need_tangent=True)
        kt = first.tangent()
        assert kt is not None

        bag = rl.StateBag()
        bag.put_reduced_system("nl.sys", kt, first.residual().as_numpy())
        bag.invoke_op("solver.analyze", {"algebraic": "nl.sys"}, {"symbolic": "nl.sym"}, {"solver": "faer_lu"})
        r_f = bag.invoke_op("solver.factorize", {"algebraic": "nl.sys", "symbolic": "nl.sym"}, {"numeric": "nl.num"})
        assert r_f["reused"] is False

        trial = first
        for it in range(160):
            if trial.rel_residual < 1e-9 or trial.residual_norm < 1e-11:
                break
            if it > 0:
                bag.put_reduced_system("nl.sys", kt, trial.residual().as_numpy(), bump_rhs_only=True)
                total_reuse_solves += 1
            bag.invoke_op("solver.solve", {"algebraic": "nl.sys", "numeric": "nl.num"}, {"solution": "nl.du"})
            u = u + bag.get_linear_solution("nl.du").as_numpy()
            trial = stepper.evaluate_trial(u.tolist(), lam, need_tangent=False)
            assert trial.tangent() is None  # tangent re-assembly completely skipped!

        assert trial.rel_residual < 1e-9
        stepper.commit_trial(trial)

    assert total_reuse_solves >= 2
    assert stepper.max_kappa > 0.0
    assert stepper.step_id == 2


def test_python_riks_arc_length_method_over_sol106_primitives():
    """Author a linearized Riks arc-length continuation solver in ~30 lines of pure Python!"""
    sess = _drucker_prager_session()
    stepper = sess.create_sol106_stepper()

    q_ref = stepper.reference_external_force().as_numpy().copy()
    assert np.linalg.norm(q_ref) > 0.0

    # First compute elastic predictor scale so arc-length ds is well-conditioned
    t0 = stepper.evaluate_trial(stepper.committed_u().as_numpy().tolist(), 0.0, need_tangent=True)
    du_q0, _ = _native.auto_solve(t0.tangent(), q_ref)
    psi = float(np.linalg.norm(du_q0.as_numpy()))  # balances displacement & load-factor norms
    ds = 0.45 * np.sqrt(2.0) * psi  # ~0.45 load-factor increment per arc step

    steps_taken = 0
    while stepper.current_load_factor < 1.0 - 1e-9 and steps_taken < 12:
        u_base = stepper.committed_u().as_numpy().copy()
        lam_base = stepper.current_load_factor

        # Predictor along tangent (u_q, 1) normalized to arc length ds
        t_pred = stepper.evaluate_trial(u_base.tolist(), lam_base, need_tangent=True)
        du_q_buf, _ = _native.auto_solve(t_pred.tangent(), q_ref)
        du_q = du_q_buf.as_numpy()
        dlam_pred = ds / np.sqrt(float(np.dot(du_q, du_q)) + psi * psi)
        if lam_base + dlam_pred > 1.0:
            dlam_pred = 1.0 - lam_base
        du_pred = dlam_pred * du_q

        u = u_base + du_pred
        lam = lam_base + dlam_pred

        # Riks orthogonal hyperplane corrector: du_pred . delta_u + psi^2 * dlam_pred * delta_lam = 0
        converged_trial = None
        for _ in range(25):
            trial = stepper.evaluate_trial(u.tolist(), lam, need_tangent=True)
            if trial.rel_residual < 1e-9 or trial.residual_norm < 1e-11:
                converged_trial = trial
                break
            kt = trial.tangent()
            du_r = _native.auto_solve(kt, trial.residual().as_numpy())[0].as_numpy()
            du_q = _native.auto_solve(kt, q_ref)[0].as_numpy()
            denom = float(np.dot(du_pred, du_q)) + psi * psi * dlam_pred
            delta_lam = -float(np.dot(du_pred, du_r)) / denom
            delta_u = du_r + delta_lam * du_q
            u = u + delta_u
            lam = lam + delta_lam

        assert converged_trial is not None, f"Riks arc-length step {steps_taken} did not converge"
        stepper.commit_trial(converged_trial)
        steps_taken += 1

    assert steps_taken >= 2
    assert stepper.current_load_factor >= 0.99
    assert stepper.max_kappa > 0.0


def test_custom_python_batch_constitutive_inside_sol106_newton():
    """Inject a custom nonlinear cubic-hardening material law directly into SOL 106!"""
    e0 = 10_000.0
    nu = 0.0  # pure 1D-like plane stress so analytical axial relation sigma_xx = E0*eps + beta*eps^3 is exact!
    beta = 5.0e7
    traction = 250.0  # sigma_xx = 250 -> solve E0*eps + beta*eps^3 = 250 analytically

    def cubic_nonlinear_batch(strains_n6: np.ndarray, _state: np.ndarray):
        # Vectorized across ALL Gauss points in one FFI call!
        n = strains_n6.shape[0]
        g = e0 / 2.0
        ex = strains_n6[:, 0]
        ey = strains_n6[:, 1]
        gxy = strains_n6[:, 3]

        stresses = np.zeros((n, 6), dtype=np.float64)
        stresses[:, 0] = e0 * ex + beta * (ex ** 3)
        stresses[:, 1] = e0 * ey
        stresses[:, 3] = g * gxy

        tangents = np.zeros((n, 6, 6), dtype=np.float64)
        tangents[:, 0, 0] = e0 + 3.0 * beta * (ex ** 2)
        tangents[:, 1, 1] = e0
        tangents[:, 2, 2] = e0
        tangents[:, 3, 3] = g
        tangents[:, 4, 4] = g
        tangents[:, 5, 5] = g
        return stresses, tangents

    custom_mat = _native.PythonBatchConstitutive(cubic_nonlinear_batch, id="py.cubic_hardening")
    sess = rl.Session.from_builtin_uniaxial(
        length=2.0, nx=4, ny=2, e=e0, nu=nu, traction=traction, thickness=1.0
    )
    stepper = sess.create_sol106_stepper(custom_materials={1: custom_mat})

    # Solve with Python Full Newton using our injected nonlinear constitutive law!
    u = stepper.committed_u().as_numpy().copy()
    converged_trial = None
    for _ in range(25):
        trial = stepper.evaluate_trial(u.tolist(), 1.0, need_tangent=True)
        if trial.rel_residual < 1e-11 or trial.residual_norm < 1e-12:
            converged_trial = trial
            break
        du = _native.auto_solve(trial.tangent(), trial.residual().as_numpy())[0].as_numpy()
        u = u + du
    assert converged_trial is not None
    stepper.commit_trial(converged_trial)

    # Analytical root of E0 * eps + beta * eps^3 = traction
    roots = np.roots([beta, 0.0, e0, -traction])
    real_eps = float(np.real(roots[np.isclose(np.imag(roots), 0.0)][0]))
    expected_ux_tip = real_eps * 2.0  # length = 2.0
    np.testing.assert_allclose(stepper.max_displacement, expected_ux_tip, rtol=1e-8)
    # Confirm nonlinearity was genuinely active (strictly stiffer than linear traction/E0 * L = 0.05)
    assert stepper.max_displacement < (traction / e0) * 2.0 * 0.85
