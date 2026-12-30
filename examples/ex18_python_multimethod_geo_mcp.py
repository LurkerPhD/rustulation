#!/usr/bin/env python3
"""Example 18: End-to-End Python Multi-Method Showcase (FVM -> KdTree3D -> FEM Coupling,
`rl.geo` Subdomain Integration, `rl.optim`, `rl.mpm`, `rl.fdm`, and Opt-In `rl.profile()`).

Run:
    /home/lurker/miniconda3/bin/python3 examples/ex18_python_multimethod_geo_mcp.py
    /home/lurker/miniconda3/bin/python3 examples/ex18_python_multimethod_geo_mcp.py --json /tmp/ex18.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_SDK_DIR = REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python"
if str(PY_SDK_DIR) not in sys.path:
    if (PY_SDK_DIR / "rustulation" / "_rustulation.so").is_file():
        sys.path.insert(0, str(PY_SDK_DIR))
    else:
        sys.path.append(str(PY_SDK_DIR))

import rustulation as rl  # noqa: E402
from rustulation import F  # noqa: E402


def run_fvm_to_fem_thermal_coupling() -> dict:
    """1. Non-matching FVM heat conduction -> KdTree3D IDW transfer -> FEM thermal expansion."""
    length, height = 2.0, 0.5
    alpha, t_ref = 1.2e-5, 20.0
    t_left, t_right = 100.0, 200.0

    # FVM 24x6 steady diffusion
    mesh_fvm = rl.fvm.box_mesh(length, height, nx=24, ny=6)
    t_fluid = rl.fvm.solve_diffusion(mesh_fvm, gamma=50.0, bc={"left": t_left, "right": t_right})
    fvm_centers = t_fluid.centers
    t_fvm = t_fluid.values

    # FEM 16x4 non-matching Quad4 mesh
    sess_fem = rl.Session.from_builtin_uniaxial(
        length=length, nx=16, ny=4, e=2.0e5, nu=0.3, traction=0.0, thickness=1.0, units_tag="SI"
    )
    mat_id = sess_fem.catalog()["materials"][0]["external_id"]
    sess_fem.apply_mutation(
        {
            "op": "update_material_param",
            "target": {"by": "external_id", "value": mat_id},
            "param": "alpha",
            "value": alpha,
        },
        "set thermal expansion alpha",
    )
    sess_fem.apply_mutation(
        {
            "op": "update_material_param",
            "target": {"by": "external_id", "value": mat_id},
            "param": "tref",
            "value": t_ref,
        },
        "set reference temperature tref",
    )

    fem_coords = sess_fem.node_coords().as_numpy()
    t_mapped, map_rep = F.map_field(
        fvm_centers, t_fluid.phi, fem_coords, method="idw", k=4, power=2.0, return_report=True
    )
    t_analytical = t_left + (t_right - t_left) * (fem_coords[:, 0] / length)
    max_temp_err = float(np.max(np.abs(t_mapped - t_analytical)))

    sess_fem.apply_nodal_temperatures(t_mapped.tolist())
    fem_res = rl.fem.solve_static(sess_fem, solver="auto")
    disp = fem_res.displacement().as_numpy()

    right_mask = np.abs(fem_coords[:, 0] - length) < 1e-9
    coupled_ux_right = float(np.mean(disp[right_mask, 0]))
    analytical_ux_right = alpha * length * (0.5 * (t_left + t_right) - t_ref)
    rel_err_pct = abs(coupled_ux_right - analytical_ux_right) / analytical_ux_right * 100.0
    assert rel_err_pct < 1.5, f"FVM->FEM thermal elongation rel_err={rel_err_pct:.4f}%"

    return {
        "length": length,
        "height": height,
        "t_left": t_left,
        "t_right": t_right,
        "fvm_grid": [24, 6],
        "fem_grid": [16, 4],
        "fvm_x": fvm_centers[:, 0].tolist(),
        "fvm_y": fvm_centers[:, 1].tolist(),
        "fvm_temp": t_fvm.tolist(),
        "fem_x": fem_coords[:, 0].tolist(),
        "fem_y": fem_coords[:, 1].tolist(),
        "fem_temp_mapped": t_mapped.tolist(),
        "fem_temp_analytical": t_analytical.tolist(),
        "fem_disp_x": disp[:, 0].tolist(),
        "fem_disp_y": disp[:, 1].tolist(),
        "max_temp_map_err": max_temp_err,
        "coupled_ux_right": coupled_ux_right,
        "analytical_ux_right": analytical_ux_right,
        "rel_err_pct": rel_err_pct,
        "transfer_report": {k: v for k, v in map_rep.items() if isinstance(v, (int, float, str, bool))},
    }


def run_geo_selection_and_integration() -> dict:
    """2. `rl.geo` declarative boolean geometry predicates & exact subdomain integration."""
    pred = rl.geo.half_space((1.0, 0.0), (1.0, 0.0)) & rl.geo.box((0.0, 0.0, -1.0), (2.0, 0.5, 1.0))

    # FEM 8x4 Quad4 bar [0, 2] x [0, 2] -> subdomain [1, 2] x [0, 0.5]
    sess = rl.Session.from_builtin_uniaxial(
        length=2.0, nx=8, ny=4, e=200e3, nu=0.3, traction=10.0, thickness=1.0
    )
    fem_dom = sess.select_elements(pred.to_dict(), mode="centroid")
    fem_centroids = np.asarray(sess.element_centroids())
    fem_f = (2.0 * fem_centroids[:, 0] + 1.0).tolist()
    fem_integral = float(sess.integrate_elements(fem_dom, fem_f))

    # FVM 16x8 box [0, 2] x [0, 1] -> subdomain [1, 2] x [0, 0.5]
    fmesh = rl.fvm.box_mesh(2.0, 1.0, 16, 8)
    fdom = fmesh.select_cells(pred.to_dict())
    fcenters = fmesh.cell_centers().as_numpy()
    f_fvm = 2.0 * fcenters[:, 0] + 1.0
    fvm_integral = float(fmesh.integrate_cells(fdom, f_fvm.tolist()))

    # Exact integral of f(x, y) = 2x + 1 over [1, 2] x [0, 0.5] = 0.5 * [x^2 + x]_1^2 = 2.0
    exact_integral = 2.0
    assert abs(fem_integral - exact_integral) < 1e-12
    assert abs(fvm_integral - exact_integral) < 1e-12

    selected_set = set(int(i) for i in fdom)
    selected_mask = [i in selected_set for i in range(len(fcenters))]

    return {
        "predicate": pred.to_dict(),
        "fvm_nx": 16,
        "fvm_ny": 8,
        "fvm_x": fcenters[:, 0].tolist(),
        "fvm_y": fcenters[:, 1].tolist(),
        "fvm_f_values": f_fvm.tolist(),
        "selected_mask": selected_mask,
        "num_selected_fvm": len(fdom),
        "num_total_fvm": len(fcenters),
        "num_selected_fem": len(fem_dom),
        "fvm_integral": fvm_integral,
        "fem_integral": fem_integral,
        "exact_integral": exact_integral,
        "fvm_integral_err": abs(fvm_integral - exact_integral),
        "fem_integral_err": abs(fem_integral - exact_integral),
    }


def run_python_optim() -> dict:
    """3. `rl.optim` — L-BFGS-B, Svanberg 5-bar MMA & Nelder-Mead."""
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

    lbfgs = rl.optim.lbfgsb(rosenbrock, [-1.2, 1.0], max_iters=500, tol=1e-9)
    assert lbfgs.converged and lbfgs.f_val < 1e-12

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

    opt_mma = rl.optim.MmaOptimizer(5, 1, lower=np.full(5, 0.01), upper=np.full(5, 10.0))
    mma_run = opt_mma.optimize(eval_5bar, np.full(5, 5.0), max_outer_iters=150, step_tol=1e-6, kkt_tol=1e-4)
    assert mma_run.converged

    def box_quad(x: np.ndarray) -> float:
        return float((x[0] + 1.0) ** 2 + 4.0 * (x[1] - 2.0) ** 2 + (x[2] - 0.5) ** 2)

    nm = rl.optim.nelder_mead(
        box_quad, [2.5, 0.5, -0.5], bounds=[(0.0, 5.0), (0.0, 5.0), (-1.0, 1.0)], max_evals=10_000, tol=1e-8
    )
    assert nm.converged

    return {
        "lbfgsb": {
            "x": lbfgs.x.tolist(),
            "f_val": float(lbfgs.f_val),
            "grad_norm": float(lbfgs.grad_norm),
            "iterations": int(lbfgs.iterations),
            "history_f": [float(r["f_val"]) for r in lbfgs.history],
        },
        "mma_5bar": {
            "x_computed": mma_run.x.tolist(),
            "x_exact": exact_x.tolist(),
            "f0_computed": float(mma_run.f0),
            "f0_exact": exact_f0,
            "g_final": float(mma_run.g[0]),
            "iterations": int(mma_run.iterations),
        },
        "nelder_mead": {
            "x": nm.x.tolist(),
            "x_exact": [0.0, 2.0, 0.5],
            "f_val": float(nm.f_val),
            "func_evals": int(nm.func_evals),
        },
    }


def run_python_mpm() -> dict:
    """4. `rl.mpm` — 2D Colliding Neo-Hookean Disks with exact momentum conservation."""
    dx, rho = 0.05, 1000.0
    cloud = rl.mpm.ParticleCloud()
    n1 = cloud.add_disk(0.32, 0.50, radius=0.10, dx=dx, ppc_per_dim=2, rho=rho, velocity=(0.8, 0.0))
    n2 = cloud.add_disk(0.68, 0.50, radius=0.10, dx=dx, ppc_per_dim=2, rho=rho, velocity=(-0.8, 0.0))
    disk_id = [0] * n1 + [1] * n2

    sim = rl.mpm.MpmStepper(
        lx=1.0,
        ly=1.0,
        dx=dx,
        particles=cloud,
        material=rl.mpm.neo_hookean(e=1.0e5, nu=0.3),
        rho=rho,
        gravity=(0.0, 0.0),
        walls="all_free",
        scheme="mls_mpm",
    )
    init_pos = sim.positions.copy()
    e0 = float(sim.total_energy)
    dt = sim.suggest_dt(cfl_factor=0.25)
    sim.step_n(120, dt=dt)
    final_pos = sim.positions.copy()
    mom_err = float(np.max(np.abs(sim.linear_momentum)))
    assert mom_err < 1e-9

    return {
        "steps": int(sim.step_count),
        "num_particles": int(len(cloud)),
        "disk_id": disk_id,
        "init_x": init_pos[:, 0].tolist(),
        "init_y": init_pos[:, 1].tolist(),
        "final_x": final_pos[:, 0].tolist(),
        "final_y": final_pos[:, 1].tolist(),
        "max_mom_err": mom_err,
        "e0": e0,
        "e_final": float(sim.total_energy),
    }


def run_python_fdm() -> dict:
    """5. `rl.fdm` — 1D Sod Shock Tube (WENO5-JS) + 4th-order 2D Poisson + SA-AMG solve."""
    sod = rl.fdm.solve_sod_shock_tube(nx=200, t_end=0.2, gamma=1.4, cfl=0.45, flux="hll")
    rho_ex, u_ex, p_ex = sod.exact_riemann()
    l1_rho = float(np.mean(np.abs(sod.rho - rho_ex)))
    assert l1_rho < 0.015

    rhs_fn = lambda x, y: 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    exact_fn = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    errs_4 = []
    for n in [15, 31, 63]:
        r4 = rl.fdm.solve_poisson_2d(rhs_fn, nx=n, ny=n, order=4, solver="faer_lu")
        xx, yy = np.meshgrid(r4.x, r4.y, indexing="xy")
        errs_4.append(float(np.max(np.abs(r4.u - exact_fn(xx, yy)))))
    rate_4 = float(np.log2(errs_4[1] / errs_4[2]))
    assert rate_4 > 3.9

    # Also exercise unified `rl.F.solve` with PCG + SA-AMG and reusable 3-stage `F.factorize`
    g = rl.fdm.grid((33, 33), bounds=((0.0, 1.0), (0.0, 1.0)))
    u_amg = rl.fdm.solve_poisson(g, rhs=rhs_fn, bc=0.0, solver="pcg", precond="amg")
    amg_err = float(np.max(np.abs(u_amg - g.eval_fn(exact_fn))))
    assert amg_err < 2e-3

    return {
        "sod": {
            "nx": 200,
            "steps": int(sod.steps),
            "x": sod.x.tolist(),
            "rho": sod.rho.tolist(),
            "rho_exact": rho_ex.tolist(),
            "p": sod.pressure.tolist(),
            "p_exact": p_ex.tolist(),
            "l1_rho": l1_rho,
        },
        "poisson_4th": {
            "sizes": [15, 31, 63],
            "linf_errors": errs_4,
            "rate_31_63": rate_4,
            "amg_33x33_max_err": amg_err,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rustulation Example 18: Python Multi-Method Showcase")
    parser.add_argument("--json", dest="json_path", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    default_prof_enabled = bool(rl.profiler_enabled())
    assert not default_prof_enabled, "Self-profiler must be OFF by default"

    with rl.profile() as prof:
        assert rl.profiler_enabled()
        coupling = run_fvm_to_fem_thermal_coupling()
        geo = run_geo_selection_and_integration()
        optim = run_python_optim()
        mpm = run_python_mpm()
        fdm = run_python_fdm()

    assert not rl.profiler_enabled()
    prof_rep = prof.report()
    entries = sorted(prof_rep["entries"], key=lambda e: float(e["self_wall_ms"]), reverse=True)
    profiler_data = {
        "default_enabled": default_prof_enabled,
        "span_count": int(prof_rep["span_count"]),
        "total_wall_ms": float(prof_rep["total_wall_ms"]),
        "sum_self_wall_ms": float(prof_rep["sum_self_wall_ms"]),
        "peak_rss_kb": int(prof_rep["peak_rss_kb"]),
        "entries": [
            {
                "name": str(e["name"]),
                "category": str(e["category"]),
                "calls": int(e["calls"]),
                "total_wall_ms": float(e["total_wall_ms"]),
                "self_wall_ms": float(e["self_wall_ms"]),
                "self_pct": float(e["self_pct"]),
            }
            for e in entries[:12]
        ],
    }

    runtime_ms = (time.perf_counter() - t0) * 1e3

    print("=== Example 18: Python Multi-Method Showcase (FVM->FEM, rl.geo, optim, mpm, fdm, profile) ===")
    print(
        f"  [1] FVM(24x6) -> KdTree3D -> FEM(16x4) : u_x(L)={coupling['coupled_ux_right']:.6e} m "
        f"(exact {coupling['analytical_ux_right']:.6e} m, err={coupling['rel_err_pct']:.3f}%)"
    )
    print(
        f"  [2] rl.geo Selection & Integration     : FVM={geo['fvm_integral']:.6f} ({geo['num_selected_fvm']}/{geo['num_total_fvm']} cells), "
        f"FEM={geo['fem_integral']:.6f} (exact {geo['exact_integral']:.6f})"
    )
    print(
        f"  [3] rl.optim                           : L-BFGS-B f={optim['lbfgsb']['f_val']:.2e} ({optim['lbfgsb']['iterations']} iters) | "
        f"MMA 5-bar f0={optim['mma_5bar']['f0_computed']:.6f} | NM f={optim['nelder_mead']['f_val']:.6f}"
    )
    print(
        f"  [4] rl.mpm Colliding Disks (120 steps) : max|p|={mpm['max_mom_err']:.2e}, E={mpm['e0']:.4f}->{mpm['e_final']:.4f}"
    )
    print(
        f"  [5] rl.fdm Sod WENO5 + Poisson O(h^4)  : Sod L1_rho={fdm['sod']['l1_rho']:.4e}, "
        f"Poisson rate={fdm['poisson_4th']['rate_31_63']:.3f}"
    )
    print(
        f"  [6] rl.profile() Opt-In Self-Profiler  : default_OFF=True, spans={profiler_data['span_count']}, "
        f"sum_self={profiler_data['sum_self_wall_ms']:.2f} ms, top={profiler_data['entries'][0]['name'] if profiler_data['entries'] else 'n/a'}"
    )
    print(f"  Total runtime: {runtime_ms:.1f} ms")

    if args.json_path:
        payload = {
            "example": "ex18_python_multimethod_geo_mcp",
            "title": "Python SDK: FVM->FEM Coupling, rl.geo, rl.optim, rl.mpm, rl.fdm & Self-Profiler",
            "category": "L5-Python-SDK",
            "runtime_ms": runtime_ms,
            "summary": {
                "coupling_rel_err_pct": coupling["rel_err_pct"],
                "geo_fvm_integral": geo["fvm_integral"],
                "geo_exact_integral": geo["exact_integral"],
                "optim_lbfgsb_f_val": optim["lbfgsb"]["f_val"],
                "optim_mma_f0": optim["mma_5bar"]["f0_computed"],
                "mpm_max_mom_err": mpm["max_mom_err"],
                "fdm_sod_l1_rho": fdm["sod"]["l1_rho"],
                "fdm_poisson_rate_4th": fdm["poisson_4th"]["rate_31_63"],
                "profiler_span_count": profiler_data["span_count"],
            },
            "plot_data": {
                "fvm_fem_coupling": coupling,
                "geo_selection": geo,
                "optim": optim,
                "mpm": mpm,
                "fdm": fdm,
                "profiler": profiler_data,
            },
        }
        out_p = Path(args.json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  JSON written to: {args.json_path}")


if __name__ == "__main__":
    main()
