"""Comprehensive verification of Rustulation's Multi-Method Python SDK standards:

1. `rl.optim`: L-BFGS-B (Rosenbrock + box bounds), Svanberg MMA (5-bar cantilever + single-step),
   and box-constrained derivative-free Nelder-Mead & Powell optimizers backed by `plugin-solvers`.
2. `rl.mpm`: First-class Python MLS-MPM (`plugin-mpm`) — colliding 2D Neo-Hookean elastic disks
   with momentum conservation, plus Finite Drucker-Prager granular column collapse with Coulomb
   frictional floor & rigid obstacles, and Finite J2 plasticity.
3. `rl.fdm`: Rust `plugin-fdm` backing — 1D Sod shock tube WENO5-JS vs exact Toro Riemann solver,
   4th-order 2D Poisson (`O(h^4)` convergence), 2D Crank-Nicolson heat diffusion, and 1D viscous Burgers.
4. `rl.fvm`: Collocated SIMPLE / PISO Rhie-Chow Navier-Stokes (`2D Poiseuille < 1%`) and end-to-end
   OpenFOAM case directory loading & solving (`rl.fvm.load_openfoam_case`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rustulation as rl


# ============================================================================
# 1. `rl.optim`: L2 Pure Mathematical Optimizers
# ============================================================================


def test_optim_lbfgsb_rosenbrock_and_box_bounds():
    def rosenbrock(x: np.ndarray) -> tuple[float, np.ndarray]:
        f = float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)
        g = np.array(
            [
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2),
                200.0 * (x[1] - x[0] ** 2),
            ],
            dtype=np.float64,
        )
        return f, g

    res = rl.optim.lbfgsb(rosenbrock, [-1.2, 1.0], max_iters=500, tol=1e-9)
    assert res.converged, f"L-BFGS-B did not converge: {res}"
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-6)
    assert res.f_val < 1e-12
    assert res.grad_norm < 1e-7
    assert len(res.history) > 0

    # Active box-bound quadratic: min (x0 - 3)^2 + (x1 + 2)^2 s.t. x0 in [0, 1.5], x1 in [-1.0, 2.0]
    def quad(x: np.ndarray) -> tuple[float, np.ndarray]:
        target = np.array([3.0, -2.0])
        diff = x - target
        return float(np.dot(diff, diff)), 2.0 * diff

    res_box = rl.optim.lbfgsb(quad, [0.5, 0.5], bounds=[(0.0, 1.5), (-1.0, 2.0)], tol=1e-10)
    assert res_box.converged
    np.testing.assert_allclose(res_box.x, [1.5, -1.0], atol=1e-8)


def test_optim_mma_svanberg_5bar_cantilever_and_single_step():
    # Svanberg (1987) classic 5-bar cantilever beam benchmark:
    # min  f0(x) = 0.0624 * sum(x_j)
    # s.t. g(x)  = 61/x0^3 + 37/x1^3 + 19/x2^3 + 7/x3^3 + 1/x4^3 - 1 <= 0
    #      0.01 <= x_j <= 10.0
    # Exact analytical optimum: f0* = 0.0624 * (sum c_j^(1/4))^(4/3) ~= 1.33995636
    c = np.array([61.0, 37.0, 19.0, 7.0, 1.0], dtype=np.float64)
    c14 = c ** 0.25
    exact_x = (np.sum(c14) ** (1.0 / 3.0)) * c14
    exact_f0 = float(0.0624 * np.sum(exact_x))

    def eval_5bar(x: np.ndarray):
        f0 = float(0.0624 * np.sum(x))
        df0 = np.full(5, 0.0624, dtype=np.float64)
        g = np.array([float(np.sum(c / (x ** 3)) - 1.0)], dtype=np.float64)
        dg = (-3.0 * c / (x ** 4)).reshape(1, 5)
        return f0, df0, g, dg

    lo = np.full(5, 0.01, dtype=np.float64)
    hi = np.full(5, 10.0, dtype=np.float64)
    x0 = np.full(5, 5.0, dtype=np.float64)

    opt = rl.optim.MmaOptimizer(5, 1, lower=lo, upper=hi)
    run = opt.optimize(eval_5bar, x0, max_outer_iters=150, step_tol=1e-6, kkt_tol=1e-4)
    assert run.converged, f"MMA did not converge on Svanberg 5-bar: {run}"
    assert run.g[0] <= 1e-4
    np.testing.assert_allclose(run.f0, exact_f0, rtol=1e-3)
    np.testing.assert_allclose(run.x, exact_x, rtol=2e-2)

    # Also verify single-step helper `rl.optim.mma_step`
    f0, df0, g, dg = eval_5bar(x0)
    step_res = rl.optim.mma_step(x0, f0, df0, g, dg, lower=lo, upper=hi)
    assert step_res.outer_iter == 1
    assert step_res.dual_converged
    assert np.all(step_res.x_next >= lo) and np.all(step_res.x_next <= hi)


def test_optim_nelder_mead_and_powell_box_constrained():
    # Shifted quadratic with active lower bound on x0 and interior optimum on x1:
    # min (x0 + 1.0)^2 + 4*(x1 - 2.0)^2 + (x2 - 0.5)^2  s.t. x in [0, 5] x [0, 5] x [-1, 1]
    # Exact constrained optimum: x* = [0.0, 2.0, 0.5], f* = 1.0
    def obj(x: np.ndarray) -> float:
        return float((x[0] + 1.0) ** 2 + 4.0 * (x[1] - 2.0) ** 2 + (x[2] - 0.5) ** 2)

    bounds = [(0.0, 5.0), (0.0, 5.0), (-1.0, 1.0)]
    x0 = [2.5, 0.5, -0.5]

    nm = rl.optim.nelder_mead(obj, x0, bounds=bounds, max_evals=10_000, tol=1e-8)
    assert nm.converged, f"Nelder-Mead did not converge: {nm}"
    np.testing.assert_allclose(nm.x, [0.0, 2.0, 0.5], atol=1e-4)
    np.testing.assert_allclose(nm.f_val, 1.0, atol=1e-6)

    pw = rl.optim.powell(obj, x0, bounds=bounds, max_evals=10_000, tol=1e-8)
    assert pw.converged, f"Powell did not converge: {pw}"
    np.testing.assert_allclose(pw.x, [0.0, 2.0, 0.5], atol=1e-5)
    np.testing.assert_allclose(pw.f_val, 1.0, atol=1e-8)


# ============================================================================
# 2. `rl.mpm`: First-Class Python MLS-MPM API (`plugin-mpm`)
# ============================================================================


def test_mpm_neo_hookean_colliding_disks_momentum_conservation():
    dx = 0.05
    rho = 1000.0
    cloud = rl.mpm.ParticleCloud()
    n1 = cloud.add_disk(0.32, 0.50, radius=0.10, dx=dx, ppc_per_dim=2, rho=rho, velocity=(0.8, 0.0))
    n2 = cloud.add_disk(0.68, 0.50, radius=0.10, dx=dx, ppc_per_dim=2, rho=rho, velocity=(-0.8, 0.0))
    assert len(cloud) == n1 + n2 and len(cloud) > 40

    mat = rl.mpm.neo_hookean(e=1.0e5, nu=0.3)
    sim = rl.mpm.MpmStepper(
        lx=1.0,
        ly=1.0,
        dx=dx,
        particles=cloud,
        material=mat,
        rho=rho,
        gravity=(0.0, 0.0),
        walls="all_free",
        scheme="mls_mpm",
    )

    p0 = sim.linear_momentum.copy()
    m0 = sim.total_mass
    e0 = sim.total_energy
    np.testing.assert_allclose(p0, [0.0, 0.0], atol=1e-12)

    dt = sim.suggest_dt(cfl_factor=0.25)
    stats = sim.step_n(120, dt=dt)
    assert sim.step_count == 120
    assert stats["time"] > 0.0
    assert sim.positions.shape == (len(cloud), 2)
    assert sim.velocities.shape == (len(cloud), 2)
    assert sim.stresses.shape == (len(cloud), 6)
    assert np.all(np.isfinite(sim.positions))
    assert np.all(np.isfinite(sim.velocities))

    # Exact mass & linear momentum conservation in free space (zero external force)
    np.testing.assert_allclose(sim.total_mass, m0, rtol=1e-14)
    np.testing.assert_allclose(sim.linear_momentum, p0, atol=1e-9)
    # Energy stability (symplectic MLS-MPM stays bounded near initial kinetic energy)
    assert sim.total_energy <= e0 * 1.15
    assert sim.elastic_strain_energy > 0.0 or sim.kinetic_energy > 0.0


def test_mpm_granular_column_drucker_prager_friction_and_obstacle():
    dx = 0.025
    rho = 2000.0
    cloud = rl.mpm.cloud()
    cloud.add_rectangle(0.025, 0.025, 0.225, 0.225, dx=dx, ppc_per_dim=2, rho=rho)

    # Cohesionless granular sand (phi=30 deg) collapsing under gravity onto frictional base
    mat = rl.mpm.finite_drucker_prager(e=2.0e6, nu=0.3, cohesion=0.0, phi_deg=30.0, psi_deg=0.0)
    baffle = rl.mpm.RigidObstacle.box_2d((0.65, 0.0), (0.70, 0.15), boundary="friction", mu=0.3)

    sim = rl.mpm.MpmStepper(
        lx=0.80,
        ly=0.40,
        dx=dx,
        particles=cloud,
        material=mat,
        rho=rho,
        gravity=(0.0, -9.81),
        walls={
            "left": "slip",
            "right": "slip",
            "bottom": rl.mpm.friction_wall(0.4),
            "top": "free",
        },
        obstacles=[baffle],
        scheme="mls_mpm",
    )

    dt = sim.suggest_dt(cfl_factor=0.25)
    sim.advance_to(0.08, dt=dt)
    assert sim.time >= 0.08 - 1e-12
    assert sim.runout > 0.005, f"Expected granular column positive runout, got {sim.runout}"
    assert sim.plastic_dissipation > 0.0
    assert "kappa" in sim.fields()
    assert np.all(np.isfinite(sim.positions))

    # Also smoke-test Finite J2 plasticity constructor & stepping
    j2 = rl.mpm.finite_j2_plastic(e=1.0e6, nu=0.3, sigma_y=5.0e3, hardening=1.0e4)
    sim_j2 = rl.mpm.MpmStepper(
        lx=0.80, ly=0.40, dx=dx, particles=cloud, material=j2, rho=rho, gravity=(0.0, -9.81)
    )
    sim_j2.step_n(10)
    assert sim_j2.step_count == 10
    assert np.all(np.isfinite(sim_j2.positions))


# ============================================================================
# 3. `rl.fdm`: Rust `plugin-fdm` Backing (WENO5-JS Sod, 4th-Order Poisson, Heat, Burgers)
# ============================================================================


def test_fdm_rust_sod_shock_tube_weno5_vs_exact_riemann():
    sod = rl.fdm.solve_sod_shock_tube(nx=200, t_end=0.2, gamma=1.4, cfl=0.45, flux="hll")
    assert sod.steps > 10
    assert abs(sod.final_time - 0.2) < 1e-12
    assert np.all(sod.rho > 0.0)
    assert np.all(sod.pressure > 0.0)

    rho_ex, u_ex, p_ex = sod.exact_riemann()
    l1_rho = float(np.mean(np.abs(sod.rho - rho_ex)))
    l1_p = float(np.mean(np.abs(sod.pressure - p_ex)))
    l1_u = float(np.mean(np.abs(sod.velocity - u_ex)))
    assert l1_rho < 0.015, f"Sod WENO5 density L1 error too large: {l1_rho:.4e}"
    assert l1_p < 0.015, f"Sod WENO5 pressure L1 error too large: {l1_p:.4e}"
    assert l1_u < 0.025, f"Sod WENO5 velocity L1 error too large: {l1_u:.4e}"


def test_fdm_rust_4th_order_2d_poisson_and_grid_compat():
    rhs_fn = lambda x, y: 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    exact_fn = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    # Compare 2nd vs 4th order on identical interior grid (15x15)
    r2 = rl.fdm.solve_poisson_2d(rhs_fn, nx=15, ny=15, order=2, solver="faer_llt")
    r4 = rl.fdm.solve_poisson_2d(rhs_fn, nx=15, ny=15, order=4, solver="faer_lu")
    xx, yy = np.meshgrid(r4.x, r4.y, indexing="xy")
    u_ex = exact_fn(xx, yy)
    err2 = float(np.max(np.abs(r2.u - u_ex)))
    err4 = float(np.max(np.abs(r4.u - u_ex)))
    assert err4 < err2 * 0.05, f"4th-order ({err4:.3e}) should drastically beat 2nd-order ({err2:.3e})"

    # Verify O(h^4) mesh refinement rate from n=15 -> 31 -> 63 (halving h twice)
    r4_med = rl.fdm.solve_poisson_2d(rhs_fn, nx=31, ny=31, order=4, solver="faer_lu")
    xx_m, yy_m = np.meshgrid(r4_med.x, r4_med.y, indexing="xy")
    err4_med = float(np.max(np.abs(r4_med.u - exact_fn(xx_m, yy_m))))
    r4_fine = rl.fdm.solve_poisson_2d(rhs_fn, nx=63, ny=63, order=4, solver="faer_lu")
    xx_f, yy_f = np.meshgrid(r4_fine.x, r4_fine.y, indexing="xy")
    err4_fine = float(np.max(np.abs(r4_fine.u - exact_fn(xx_f, yy_f))))
    rate_1 = float(np.log2(err4 / err4_med))
    rate_2 = float(np.log2(err4_med / err4_fine))
    assert rate_1 > 3.80, f"Expected 4th-order Poisson rate (15->31) > 3.80, got {rate_1:.3f}"
    assert rate_2 > 3.90, f"Expected 4th-order Poisson rate (31->63) > 3.90, got {rate_2:.3f}"

    # Verify `rl.fdm.solve_poisson(g, ..., order=4)` works directly on existing `Grid` API
    g = rl.fdm.grid((17, 17), bounds=((0.0, 1.0), (0.0, 1.0)))
    u_grid4 = rl.fdm.solve_poisson(g, rhs=rhs_fn, bc=0.0, order=4)
    u_grid_ex = g.eval_fn(exact_fn)
    assert float(np.max(np.abs(u_grid4 - u_grid_ex))) < 2e-4


def test_fdm_rust_2d_heat_crank_nicolson_and_1d_burgers():
    # 2D Heat Crank-Nicolson: u(x,y,t) = exp(-2*pi^2*alpha*t) * sin(pi*x)*sin(pi*y)
    alpha = 0.05
    dt = 0.01
    steps = 20
    u0_fn = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    hres = rl.fdm.solve_heat_2d(
        u0_fn, nx=31, ny=31, diffusivity=alpha, dt=dt, steps=steps, scheme="crank_nicolson", order=2
    )
    xx, yy = np.meshgrid(hres.x, hres.y, indexing="xy")
    decay = float(np.exp(-2.0 * (np.pi ** 2) * alpha * hres.final_time))
    u_exact = decay * np.sin(np.pi * xx) * np.sin(np.pi * yy)
    err = float(np.max(np.abs(hres.u - u_exact)))
    assert err < 2e-3, f"2D Crank-Nicolson heat error too high: {err:.3e}"

    # 1D Viscous Burgers traveling wave: u(x,t) = u_mean - u_jump * tanh(u_jump*(x-x0-u_mean*t)/(2*nu))
    nx = 120
    x_min, x_max = 0.0, 1.0
    dx = (x_max - x_min) / nx
    xs = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    nu, u_mean, u_jump, x0, t_end = 0.02, 0.5, 0.4, 0.35, 0.25
    u0 = u_mean - u_jump * np.tanh(u_jump * (xs - x0) / (2.0 * nu))
    bres = rl.fdm.solve_burgers_1d(
        u0, nu=nu, t_end=t_end, cfl=0.4, bounds=(x_min, x_max), bc="zero_gradient", viscous_order=4
    )
    u_ex_b = u_mean - u_jump * np.tanh(u_jump * (bres.x - x0 - u_mean * bres.final_time) / (2.0 * nu))
    interior = (bres.x > 0.15) & (bres.x < 0.85)
    l2_err = float(np.sqrt(np.mean((bres.u[interior] - u_ex_b[interior]) ** 2)))
    assert l2_err < 2e-3, f"1D Burgers traveling-wave error too high: {l2_err:.3e}"


# ============================================================================
# 4. `rl.fvm`: Navier-Stokes (SIMPLE / PISO) & OpenFOAM Case Loading
# ============================================================================


def test_fvm_2d_poiseuille_simple_matches_analytical_parabolic_profile():
    length, height = 4.0, 1.0
    nx, ny = 32, 24
    rho, nu = 1.0, 0.05
    delta_p = 0.6

    mesh = rl.fvm.box_mesh(length, height, nx=nx, ny=ny, thickness=0.1)
    ns = rl.fvm.solve_navier_stokes(
        mesh,
        nu=nu,
        rho=rho,
        algorithm="simple",
        scheme="linear_upwind",
        alpha_u=0.75,
        alpha_p=0.35,
        tol=1e-7,
        max_iters=900,
        velocity_bc={
            "left": "zero_gradient",
            "right": "zero_gradient",
            "bottom": "no_slip",
            "top": "no_slip",
        },
        pressure_bc={
            "left": delta_p,
            "right": 0.0,
            "bottom": "zero_gradient",
            "top": "zero_gradient",
        },
    )

    assert ns.converged, f"SIMPLE did not converge: {ns.info}"
    assert ns.continuity_residual < 1e-6

    y = ns.centers[:, 1]
    u_exact = (delta_p / (2.0 * rho * nu * length)) * y * (height - y)
    u_num = ns.velocity[:, 0]
    v_num = ns.velocity[:, 1]

    rel_l2 = float(
        np.sqrt(np.sum((u_num - u_exact) ** 2 + v_num ** 2) / np.sum(u_exact ** 2))
    )
    assert rel_l2 < 0.01, f"2D Poiseuille SIMPLE relative L2 error {rel_l2:.4%} exceeds 1%"


def test_fvm_load_openfoam_case_and_solve_end_to_end(tmp_path: Path):
    case_dir = tmp_path / "poiseuille_foam"
    length, height, nu, p_in = 2.0, 1.0, 0.1, 1.6

    mesh = rl.fvm.box_mesh(length, height, nx=16, ny=16, thickness=0.1)
    mesh.write_openfoam_polymesh(str(case_dir / "constant" / "polyMesh"))

    def write_file(rel: str, content: str) -> None:
        p = case_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    write_file(
        "0/U",
        """FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    left            { type zeroGradient; }
    right           { type zeroGradient; }
    bottom          { type noSlip; }
    top             { type noSlip; }
    frontAndBack    { type empty; }
}
""",
    )
    write_file(
        "0/p",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    left            {{ type fixedValue; value uniform {p_in}; }}
    right           {{ type fixedValue; value uniform 0.0; }}
    bottom          {{ type zeroGradient; }}
    top             {{ type zeroGradient; }}
    frontAndBack    {{ type empty; }}
}}
""",
    )
    write_file(
        "constant/transportProperties",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu};
""",
    )
    write_file(
        "system/fvSchemes",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; div(phi,U) Gauss vanLeer; }
laplacianSchemes { default Gauss linear corrected; }
snGradSchemes   { default corrected; }
""",
    )
    write_file(
        "system/fvSolution",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-08; relTol 0; }
    U { solver smoothSolver; tolerance 1e-08; relTol 0; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    residualControl { p 1e-7; U 1e-7; }
}
relaxationFactors
{
    fields      { p 0.3; }
    equations   { U 0.7; }
}
""",
    )
    write_file(
        "system/controlDict",
        """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         400;
deltaT          1;
writeInterval   100;
""",
    )

    case = rl.fvm.load_openfoam_case(case_dir)
    assert case.application == "simpleFoam"
    assert case.algorithm == "simple"
    assert abs(case.nu - nu) < 1e-15
    assert case.num_cells == 16 * 16

    ns = case.solve(solver="lu")
    assert ns.converged
    assert ns.continuity_residual < 1e-6

    y = ns.centers[:, 1]
    u_exact = (p_in / (2.0 * nu * length)) * y * (height - y)
    rel_l2 = float(
        np.sqrt(np.sum((ns.velocity[:, 0] - u_exact) ** 2 + ns.velocity[:, 1] ** 2) / np.sum(u_exact ** 2))
    )
    assert rel_l2 < 0.01, f"OpenFOAM case Poiseuille relative L2 error {rel_l2:.4%} exceeds 1%"
