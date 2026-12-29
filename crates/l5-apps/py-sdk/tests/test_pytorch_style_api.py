"""End-to-end verification of Rustulation's unified PyTorch-style multi-method API:

- `rl.F` (`rustulation.functional`): `solve`, `factorize`, `precond`, `map_field`, `profile`
- `rl.fem`: `assemble`, `apply_bc`, `recover`, `solve_static`, `nonlinear` (Newton + Riks)
- `rl.fvm`: `box_mesh`, `assemble_transport`, `solve_diffusion` -> zero-IPC `FVM x FEM` coupling
- `rl.fdm`: `grid`, `poisson`, `solve_poisson`, `heat_step_matrix` (1-factor time stepping), `grad`
"""

from __future__ import annotations

import numpy as np
import rustulation as rl
from rustulation import F


def test_fem_pytorch_style_static_and_factor_reuse():
    sess = rl.Session.from_builtin_uniaxial(
        length=2.0, nx=8, ny=2, e=200_000.0, nu=0.3, traction=100.0, thickness=1.0
    )
    ref = sess.solve_sol101()

    # 4-line PyTorch-style linear static solve
    phys = rl.fem.assemble(sess)
    K, f, rec = rl.fem.apply_bc(phys, method="elimination")
    u_red = F.solve(K, f, solver="auto")
    res = rl.fem.recover(phys, rec, u_red)

    ref_sc = ref.subcase(1)
    np.testing.assert_allclose(res.max_displacement, ref_sc.max_displacement, rtol=1e-10)
    np.testing.assert_allclose(res.max_von_mises, ref_sc.max_von_mises, rtol=1e-10)

    # Reusable Factor across scaled load vectors (zero re-factorization)
    fac = F.factorize(K, solver="faer_llt")
    u1, u2, u3 = fac.solve_many([f, 2.0 * f, 3.5 * f])
    assert fac.solve_count == 3
    np.testing.assert_allclose(u2, 2.0 * u1, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(u3, 3.5 * u1, rtol=1e-12, atol=1e-15)


def test_fem_pytorch_style_nonlinear_newton_and_riks():
    sess1 = rl.Session.from_builtin_drucker_prager(
        nx=4, ny=2, e=30_000.0, nu=0.25, cohesion=15.0,
        phi_deg=20.0, psi_deg=10.0, hardening=2000.0, traction=45.0, plane_strain=True,
    )
    nl1 = rl.fem.nonlinear(sess1)
    steps_n = nl1.solve_newton([0.5, 1.0])
    assert len(steps_n) == 2
    assert nl1.max_kappa > 0.0

    sess2 = rl.Session.from_builtin_drucker_prager(
        nx=4, ny=2, e=30_000.0, nu=0.25, cohesion=15.0,
        phi_deg=20.0, psi_deg=10.0, hardening=2000.0, traction=45.0, plane_strain=True,
    )
    nl2 = rl.fem.nonlinear(sess2)
    steps_r = nl2.solve_riks(target_load_factor=1.0, arc_step_fraction=0.45, max_steps=12)
    assert len(steps_r) >= 2
    assert nl2.load_factor >= 0.99
    assert nl2.max_kappa > 0.0


def test_fvm_diffusion_and_zero_ipc_fvm_to_fem_thermal_coupling_in_python():
    length, height = 2.0, 0.5
    alpha, t_ref = 1.2e-5, 20.0
    t_left, t_right = 100.0, 200.0

    # 1. FVM steady heat conduction on 24x6 mesh (different from FEM mesh!)
    mesh_f = rl.fvm.box_mesh(length, height, nx=24, ny=6)
    T_fluid = rl.fvm.solve_diffusion(mesh_f, gamma=50.0, bc={"left": t_left, "right": t_right})
    cx = T_fluid.centers[:, 0]
    expected_T = t_left + (t_right - t_left) * (cx / length)
    np.testing.assert_allclose(T_fluid.values, expected_T, rtol=1e-6)

    # Also prove FVM's assembled `(A, b)` feeds directly into unified `rl.F.solve`!
    A_fvm, b_fvm = rl.fvm.assemble_transport(mesh_f, gamma=50.0, bc={"left": t_left, "right": t_right})
    T_via_F = F.solve(A_fvm, b_fvm, solver="auto")
    np.testing.assert_allclose(T_via_F, T_fluid.values, rtol=1e-9)

    # 2. Zero-IPC in-process coupling onto a non-matching 16x4 FEM mesh!
    sess_fem = rl.Session.from_builtin_uniaxial(
        length=length, nx=16, ny=4, e=2.0e5, nu=0.3, traction=0.0, thickness=1.0, units_tag="SI"
    )
    mat_id = sess_fem.catalog()["materials"][0]["external_id"]
    sess_fem.apply_mutation(
        {"op": "update_material_param", "target": {"by": "external_id", "value": mat_id}, "param": "alpha", "value": alpha},
        "set thermal expansion alpha",
    )
    sess_fem.apply_mutation(
        {"op": "update_material_param", "target": {"by": "external_id", "value": mat_id}, "param": "tref", "value": t_ref},
        "set reference temperature",
    )

    fem_coords = sess_fem.node_coords().as_numpy()
    T_solid = T_fluid.map_to(fem_coords, method="idw", k=4, power=2.0)
    sess_fem.apply_nodal_temperatures(T_solid.tolist())

    res = rl.fem.solve_static(sess_fem, solver="auto")
    disp = res.displacement().as_numpy()
    right_mask = np.abs(fem_coords[:, 0] - length) < 1e-9
    avg_ux_right = float(np.mean(disp[right_mask, 0]))
    analytical_ux = alpha * (0.5 * (t_left + t_right) - t_ref) * length
    rel_err = abs(avg_ux_right - analytical_ux) / analytical_ux
    assert rel_err < 0.015, f"FVM->FEM thermal elongation rel_err={rel_err:.4%}"


def test_fdm_2d_poisson_amg_and_implicit_heat_factor_reuse_and_field_transfer():
    # 1. 2D Poisson `-Laplacian(u) = 2*pi^2*sin(pi*x)*sin(pi*y)` solved with SA-AMG PCG!
    g = rl.fdm.grid((41, 41), bounds=((0.0, 1.0), (0.0, 1.0)))
    exact = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    rhs = lambda x, y: 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)

    u_fdm = rl.fdm.solve_poisson(g, rhs=rhs, bc=0.0, solver="pcg", precond="amg")
    u_exact = g.eval_fn(exact)
    max_err = float(np.max(np.abs(u_fdm - u_exact)))
    assert max_err < 1e-3, f"2D FDM Poisson error too high: {max_err}"

    # Verify gradient operator
    gx, gy = rl.fdm.grad(g, u_fdm)
    assert gx.shape == g.shape and gy.shape == g.shape

    # 2. Implicit Backward-Euler heat equation reusing ONE `Factor` across 20 time steps!
    alpha = 0.05
    dt = 0.01
    n_steps = 20
    M = rl.fdm.heat_step_matrix(g, dt=dt, alpha=alpha)
    fac = F.factorize(M, solver="faer_llt")
    u = u_exact.copy()
    for _ in range(n_steps):
        b = rl.fdm.heat_step_rhs(g, u, dt=dt, alpha=alpha, bc=0.0)
        u = rl.fdm.embed_interior(g, fac.solve(b), bc=0.0)
    assert fac.solve_count == n_steps

    # Exact discrete/continuous decay check: exp(-2*pi^2*alpha*T)
    t_end = dt * n_steps
    expected_peak = float(np.exp(-2.0 * (np.pi ** 2) * alpha * t_end))
    actual_peak = float(np.max(u))
    assert abs(actual_peak - expected_peak) / expected_peak < 0.02

    # 3. Cross-method spatial transfer from FDM grid to arbitrary query points via `rl.F.map_field`
    query_pts = np.array([[0.5, 0.5, 0.0], [0.25, 0.5, 0.0]], dtype=np.float64)
    mapped = F.map_field(g.coords, u_fdm.ravel(), query_pts, method="idw", k=4)
    np.testing.assert_allclose(mapped[0], 1.0, rtol=2e-3)
    np.testing.assert_allclose(mapped[1], np.sin(np.pi * 0.25), rtol=5e-3)


def test_geometric_selection_and_subdomain_integration_fem_and_fvm():
    """Verify L1 EntitySet + L2 kits::spatial (KdTree3D/GeometryPredicate) + L4 FEM/FVM
    subdomain integration exposed through `rl.geo`."""
    # 1. FEM 2D bar [0, 2] x [0, 1] on 8x4 Quad4 mesh -> total area = 2.0
    sess = rl.Session.from_builtin_uniaxial(
        length=2.0, nx=8, ny=4, e=200e3, nu=0.3, traction=10.0, thickness=1.0
    )
    # Right half (x >= 1.0) intersected with y in [0, 0.5] -> area = 1.0 * 0.5 = 0.5 (height=2.0, dy=0.5)
    pred = rl.geo.half_space((1.0, 0.0), (1.0, 0.0)) & rl.geo.box((0.0, 0.0, -1.0), (2.0, 0.5, 1.0))
    dom = sess.select_elements(pred.to_dict(), mode="centroid")
    assert len(dom) == 4  # 4 cells in x * 1 cell in y (dy=0.5)

    # Integrate f(x, y) = 2*x + 1 over [1, 2] x [0, 0.5]:
    # \int_0^{0.5} \int_1^2 (2x + 1) dx dy = 0.5 * [x^2 + x]_1^2 = 0.5 * (6 - 2) = 2.0
    centroids = np.asarray(sess.element_centroids())
    f_vals = (2.0 * centroids[:, 0] + 1.0).tolist()
    integral = sess.integrate_elements(dom, f_vals)
    assert abs(integral - 2.0) < 1e-12

    # 2. FVM 2D box [0, 2] x [0, 1] x [0, 1] on 8x4 mesh -> select & integrate
    fmesh = rl.fvm.box_mesh(2.0, 1.0, 8, 4)
    fdom = fmesh.select_cells(pred.to_dict())
    assert len(fdom) == 8
    fcenters = fmesh.cell_centers().as_numpy()
    f_fvm = (2.0 * fcenters[:, 0] + 1.0).tolist()
    fvm_integral = fmesh.integrate_cells(fdom, f_fvm)
    assert abs(fvm_integral - 2.0) < 1e-12

