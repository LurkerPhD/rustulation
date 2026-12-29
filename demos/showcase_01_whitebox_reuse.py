#!/usr/bin/env python3
"""Showcase 01: White-Box Micro-Operator Assembly & Zero-Copy 3-Stage Factor Reuse.

Highlights vs Traditional CAE (Nastran DMAP / Abaqus black-box SOL):
  - Splits linear solving into composable micro-operators inside a shared zero-copy StateBag:
    `solver.analyze -> solver.factorize -> solver.solve` and `precond.setup -> solver.iterative`.
  - Reuses the exact same `Arc` numeric factor across 20 distinct load cases (zero re-factorization),
    and interleaves a custom Python operator over zero-copy NumPy `FieldBuffer` views.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python"))

import rustulation as rl  # noqa: E402


def build_2d_poisson_spd(nx: int, ny: int) -> rl.CscMatrix:
    n = nx * ny
    rows, cols, vals = [], [], []
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            rows.append(idx)
            cols.append(idx)
            vals.append(4.0)
            if i + 1 < nx:
                rows.append(idx + 1)
                cols.append(idx)
                vals.append(-1.0)
            if j + 1 < ny:
                rows.append(idx + nx)
                cols.append(idx)
                vals.append(-1.0)
    return rl.CscMatrix.from_triplets(n, n, rows, cols, vals, storage="symmetric_lower")


def run_showcase() -> dict:
    nx, ny = 80, 80
    n = nx * ny
    n_cases = 20
    mat = build_2d_poisson_spd(nx, ny)
    rng = np.random.default_rng(42)
    rhs_cases = [rng.uniform(0.5, 2.0, size=n).astype(np.float64) for _ in range(n_cases)]

    # 1. Baseline: Traditional black-box style (re-analyze & re-factorize per load case)
    t0 = time.perf_counter()
    baseline_sols = []
    for b in rhs_cases:
        bag_tmp = rl.StateBag()
        bag_tmp.put_reduced_system("alg.sys", mat, b)
        bag_tmp.invoke_op("solver.analyze", {"algebraic": "alg.sys"}, {"symbolic": "alg.sym"}, {"solver": "faer_llt"})
        bag_tmp.invoke_op("solver.factorize", {"algebraic": "alg.sys", "symbolic": "alg.sym"}, {"numeric": "alg.num"})
        bag_tmp.invoke_op("solver.solve", {"algebraic": "alg.sys", "numeric": "alg.num"}, {"solution": "alg.sol"})
        baseline_sols.append(bag_tmp.get_linear_solution("alg.sol").as_numpy().copy())
    baseline_ms = (time.perf_counter() - t0) * 1e3

    # 2. Rustulation white-box 3-stage Arc reuse + custom Python micro-op in StateBag
    t1 = time.perf_counter()
    bag = rl.StateBag()
    bag.put_reduced_system("alg.sys", mat, rhs_cases[0])
    r_a = bag.invoke_op("solver.analyze", {"algebraic": "alg.sys"}, {"symbolic": "alg.sym"}, {"solver": "faer_llt"})
    r_f = bag.invoke_op("solver.factorize", {"algebraic": "alg.sys", "symbolic": "alg.sym"}, {"numeric": "alg.num"})
    assert r_a["reused"] is False and r_f["reused"] is False

    reused_sols = []
    reused_hits = 0
    custom_peak_energy = []
    for idx, b in enumerate(rhs_cases):
        if idx > 0:
            bag.put_reduced_system("alg.sys", mat, b, bump_rhs_only=True)
            r_f_check = bag.invoke_op(
                "solver.factorize", {"algebraic": "alg.sys", "symbolic": "alg.sym"}, {"numeric": "alg.num"}
            )
            if r_f_check["reused"]:
                reused_hits += 1
        bag.invoke_op("solver.solve", {"algebraic": "alg.sys", "numeric": "alg.num"}, {"solution": "alg.sol"})
        u_buf = bag.get_linear_solution("alg.sol")
        u_view = u_buf.as_numpy()  # zero-copy read-only view
        # Custom user Python micro-operator writing a derived field back into shared StateBag
        derived = u_buf.with_updated_values(u_view * b)
        bag.put_field(f"py.work_density_{idx}", derived)
        custom_peak_energy.append(float(bag.get_field(f"py.work_density_{idx}").as_numpy().sum()))
        reused_sols.append(u_view.copy())
    reused_ms = (time.perf_counter() - t1) * 1e3

    # 3. Also verify iterative SA-AMG preconditioner Arc reuse across RHS bumps
    bag_it = rl.StateBag()
    bag_it.put_reduced_system("alg.sys", mat, rhs_cases[0])
    p1 = bag_it.invoke_op("precond.setup", {"algebraic": "alg.sys"}, {"precond": "alg.pc"}, {"precond": "amg"})
    i1 = bag_it.invoke_op(
        "solver.iterative",
        {"algebraic": "alg.sys", "precond": "alg.pc"},
        {"solution": "alg.sol_it"},
        {"solver": "pcg", "tol": 1e-10, "max_iters": 500},
    )
    bag_it.put_reduced_system("alg.sys", mat, rhs_cases[1], bump_rhs_only=True)
    p2 = bag_it.invoke_op("precond.setup", {"algebraic": "alg.sys"}, {"precond": "alg.pc"}, {"precond": "amg"})
    i2 = bag_it.invoke_op(
        "solver.iterative",
        {"algebraic": "alg.sys", "precond": "alg.pc"},
        {"solution": "alg.sol_it"},
        {"solver": "pcg", "tol": 1e-10, "max_iters": 500},
    )
    assert p1["reused"] is False and p2["reused"] is True and i2["precond_reused"] is True

    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(baseline_sols, reused_sols))
    speedup = baseline_ms / reused_ms
    assert max_diff < 1e-12, f"unexpected diff {max_diff}"
    assert reused_hits == n_cases - 1

    result = {
        "showcase": "01_whitebox_reuse",
        "dofs": n,
        "nnz_sym": mat.nnz,
        "load_cases": n_cases,
        "baseline_refactor_ms": round(baseline_ms, 2),
        "whitebox_reuse_ms": round(reused_ms, 2),
        "speedup": round(speedup, 2),
        "factor_reuse_hits": reused_hits,
        "max_diff": max_diff,
        "amg_precond_reused": bool(p2["reused"] and i2["precond_reused"]),
        "amg_iters_case1": int(i1["iterations"]),
        "amg_iters_case2": int(i2["iterations"]),
        "custom_py_op_mean_energy": round(float(np.mean(custom_peak_energy)), 4),
    }

    print("=== Showcase 01: White-Box Micro-Ops & Zero-Copy 3-Stage Factor Reuse ===")
    print(f"Grid: {nx}x{ny} ({n} DOFs, {mat.nnz} sym nnz), {n_cases} load cases")
    print(f"  Traditional re-factorize x{n_cases} : {baseline_ms:8.2f} ms")
    print(f"  Rustulation 1x factor + {n_cases}x solve : {reused_ms:8.2f} ms  ({speedup:.2f}x faster)")
    print(f"  Numeric factor reuse hits         : {reused_hits}/{n_cases - 1} (Arc zero-copy)")
    print(f"  Max diff vs full re-solve         : {max_diff:.2e}")
    print(f"  SA-AMG preconditioner reuse       : reused={p2['reused']} (iters={i1['iterations']}->{i2['iterations']})")
    print(f"  Custom Python StateBag op energy  : mean={result['custom_py_op_mean_energy']:.4f}")
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
