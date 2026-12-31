#!/usr/bin/env python3
"""Showcase 02: O(nnz) Adaptive Matrix Solver Selector (`solver.auto`) & Automatic Fallback.

Highlights vs Traditional CAE (manual solver guessing):
  - Extracts structural/spectral features in O(nnz) (symmetry, diagonal positivity, BFS graph
    dimension heuristic `1 + log2(S(4)/S(2))`) directly from any bare sparse CSC matrix.
  - Routes automatically to Direct Cholesky, SA-AMG PCG (under tight RAM budget), Direct LU
    (for non-symmetric systems), and auto-falls back from Cholesky -> LU on deceptive indefinite
    matrices without crashing the run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python"))

import rustulation as rl  # noqa: E402
from rustulation import _native  # noqa: E402


def make_1d_tridiag(n: int) -> rl.CscMatrix:
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(4.0)
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-1.0)
    return rl.CscMatrix.from_triplets(n, n, rows, cols, vals, storage="symmetric_lower")


def make_2d_spd(nx: int, ny: int) -> rl.CscMatrix:
    n = nx * ny
    rows, cols, vals = [], [], []
    for j in range(ny):
        for i in range(nx):
            k = j * nx + i
            rows.append(k)
            cols.append(k)
            vals.append(4.0)
            if i + 1 < nx:
                rows.append(k + 1)
                cols.append(k)
                vals.append(-1.0)
            if j + 1 < ny:
                rows.append(k + nx)
                cols.append(k)
                vals.append(-1.0)
    return rl.CscMatrix.from_triplets(n, n, rows, cols, vals, storage="symmetric_lower")


def make_nonsym_convdiff(n: int) -> rl.CscMatrix:
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(5.0)
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(-2.2)  # strong upwind asymmetry
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(-0.8)
    return rl.CscMatrix.from_triplets(n, n, rows, cols, vals, storage="general")


def make_deceptive_indefinite(blocks: int) -> rl.CscMatrix:
    # Block-diagonal [[1, 3], [3, 1]]: positive diagonal, symmetric, yet INDEFINITE (eig = 4, -2)
    rows, cols, vals = [], [], []
    for b in range(blocks):
        i0, i1 = 2 * b, 2 * b + 1
        rows.extend([i0, i1, i1])
        cols.extend([i0, i0, i1])
        vals.extend([1.0, 3.0, 1.0])
    return rl.CscMatrix.from_triplets(2 * blocks, 2 * blocks, rows, cols, vals, storage="symmetric_lower")


def run_showcase() -> dict:
    cases = []

    # Case 1: 1D beam-like SPD -> Direct Cholesky
    m1 = make_1d_tridiag(1200)
    rhs1 = np.ones(1200, dtype=np.float64)
    p1 = _native.select_solver(m1)
    u1, rep1 = _native.auto_solve(m1, rhs1)
    cases.append({
        "name": "1D Beam-like SPD (1200 DOF)",
        "graph_dim": round(float(p1["profile"]["estimated_graph_dim"]), 2),
        "selected_solver": rep1["selected_solver_id"],
        "precond": rep1["selected_precond_id"],
        "used_fallback": bool(rep1["used_fallback"]),
        "backward_error": float(rep1["backward_error"]),
    })

    # Case 2: 2D Plate SPD under strict RAM budget -> Auto routes to PCG + SA-AMG
    m2 = make_2d_spd(40, 40)
    rhs2 = np.linspace(1.0, 3.0, 1600, dtype=np.float64)
    p2 = _native.select_solver(m2, memory_budget_bytes=4096)
    u2_dir, _ = _native.auto_solve(m2, rhs2)
    u2_amg, rep2 = _native.auto_solve(m2, rhs2, memory_budget_bytes=4096, tol=1e-10)
    diff2 = float(np.max(np.abs(u2_amg.as_numpy() - u2_dir.as_numpy())))
    assert diff2 < 1e-7
    cases.append({
        "name": "2D Plate SPD (1600 DOF, tight RAM)",
        "graph_dim": round(float(p2["profile"]["estimated_graph_dim"]), 2),
        "selected_solver": rep2["selected_solver_id"],
        "precond": rep2["selected_precond_id"],
        "used_fallback": bool(rep2["used_fallback"]),
        "max_diff_vs_direct": diff2,
    })

    # Case 3: Non-symmetric convection-diffusion -> Auto routes to LU
    m3 = make_nonsym_convdiff(600)
    rhs3 = np.ones(600, dtype=np.float64)
    p3 = _native.select_solver(m3)
    u3, rep3 = _native.auto_solve(m3, rhs3)
    cases.append({
        "name": "Non-Symmetric Convection-Diffusion (600 DOF)",
        "graph_dim": round(float(p3["profile"]["estimated_graph_dim"]), 2),
        "selected_solver": rep3["selected_solver_id"],
        "precond": rep3["selected_precond_id"],
        "used_fallback": bool(rep3["used_fallback"]),
        "backward_error": float(rep3["backward_error"]),
    })

    # Case 4: Deceptive positive-diagonal indefinite matrix -> Cholesky fails -> Auto LU fallback!
    m4 = make_deceptive_indefinite(200)
    rhs4 = np.full(400, 4.0, dtype=np.float64)
    p4 = _native.select_solver(m4)
    u4, rep4 = _native.auto_solve(m4, rhs4)
    err4 = float(np.max(np.abs(u4.as_numpy() - 1.0)))
    assert rep4["used_fallback"] is True and err4 < 1e-12
    cases.append({
        "name": "Deceptive Indefinite (+diag, 400 DOF)",
        "graph_dim": round(float(p4["profile"]["estimated_graph_dim"]), 2),
        "planned_primary": p4["primary"]["solver_id"],
        "selected_solver": rep4["selected_solver_id"],
        "precond": rep4["selected_precond_id"],
        "used_fallback": bool(rep4["used_fallback"]),
        "exact_solution_error": err4,
    })

    result = {"showcase": "02_adaptive_solver", "cases": cases}
    print("=== Showcase 02: O(nnz) Adaptive Solver Selector (`solver.auto`) & Auto-Fallback ===")
    for c in cases:
        fb = " [AUTO-FALLBACK]" if c["used_fallback"] else ""
        pc = f" + {c['precond']}" if c["precond"] else ""
        print(f"  {c['name']:<44} dim~{c['graph_dim']:<4} -> {c['selected_solver']}{pc}{fb}")
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
