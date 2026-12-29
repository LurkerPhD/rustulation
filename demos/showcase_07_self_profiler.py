#!/usr/bin/env python3
"""Showcase 07: Opt-In Zero-Cost-When-Off Self-Profiler (Perfetto Trace & Flamegraph).

Highlights vs Traditional CAE (coarse wall-clock logs in .f06 / external perf/VTune):
  - Default OFF: single `AtomicBool::load(Relaxed)` (~1 ns, zero heap allocation).
  - One-line ON: `with rl.profile(trace_path=...) as prof:` captures exact nested Rust kernel,
    operator, solver, and preconditioner spans with child-subtracted Self-Time, Linux RSS /
    thread CPU counters, Chrome/Perfetto JSON trace, and Flamegraph `.folded` stacks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "demos" / "out"
sys.path.insert(0, str(REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python"))

import rustulation as rl  # noqa: E402


def _make_2d_spd(nx: int, ny: int) -> rl.CscMatrix:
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


def _run_workload(mat: rl.CscMatrix, rhs1: np.ndarray, rhs2: np.ndarray) -> None:
    bag = rl.StateBag()
    bag.put_reduced_system("alg.sys", mat, rhs1)
    # Direct 3-stage
    bag.invoke_op("solver.analyze", {"algebraic": "alg.sys"}, {"symbolic": "alg.sym"}, {"solver": "faer_llt"})
    bag.invoke_op("solver.factorize", {"algebraic": "alg.sys", "symbolic": "alg.sym"}, {"numeric": "alg.num"})
    bag.invoke_op("solver.solve", {"algebraic": "alg.sys", "numeric": "alg.num"}, {"solution": "alg.sol"})
    # Iterative AMG + reuse
    bag.invoke_op("precond.setup", {"algebraic": "alg.sys"}, {"precond": "alg.pc"}, {"precond": "amg"})
    bag.invoke_op(
        "solver.iterative",
        {"algebraic": "alg.sys", "precond": "alg.pc"},
        {"solution": "alg.sol_it"},
        {"solver": "pcg", "tol": 1e-10, "max_iters": 500},
    )
    bag.put_reduced_system("alg.sys", mat, rhs2, bump_rhs_only=True)
    bag.invoke_op(
        "solver.iterative",
        {"algebraic": "alg.sys", "precond": "alg.pc"},
        {"solution": "alg.sol_it"},
        {"solver": "pcg", "tol": 1e-10, "max_iters": 500},
    )


def run_showcase() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = OUT_DIR / "showcase_07.perfetto.json"
    folded_file = OUT_DIR / "showcase_07.folded"

    nx, ny = 60, 60
    n = nx * ny
    mat = _make_2d_spd(nx, ny)
    rhs1 = np.linspace(1.0, 2.0, n, dtype=np.float64)
    rhs2 = np.linspace(2.0, 4.0, n, dtype=np.float64)

    # Warmup
    _run_workload(mat, rhs1, rhs2)

    # 1. Profiler OFF (default state)
    assert not rl.profiler_enabled()
    t0 = time.perf_counter()
    _run_workload(mat, rhs1, rhs2)
    off_ms = (time.perf_counter() - t0) * 1e3

    # 2. Profiler ON via opt-in `with rl.profile(...)`
    t1 = time.perf_counter()
    with rl.profile(trace_path=str(trace_file)) as prof:
        assert rl.profiler_enabled()
        _run_workload(mat, rhs1, rhs2)
    on_ms = (time.perf_counter() - t1) * 1e3
    assert not rl.profiler_enabled()

    rep = prof.report()
    table = prof.summary_table(10)
    folded = prof.folded_stacks()
    folded_file.write_text(folded, encoding="utf-8")
    trace_events = json.loads(trace_file.read_text(encoding="utf-8"))["traceEvents"]

    overhead_pct = ((on_ms - off_ms) / max(off_ms, 1e-6)) * 100.0
    result = {
        "showcase": "07_self_profiler",
        "dofs": n,
        "default_enabled": False,
        "off_ms": round(off_ms, 2),
        "on_ms": round(on_ms, 2),
        "overhead_pct": round(overhead_pct, 2),
        "span_count": int(rep["span_count"]),
        "trace_events": len(trace_events),
        "perfetto_json": str(trace_file.relative_to(REPO_ROOT)),
        "folded_stacks": str(folded_file.relative_to(REPO_ROOT)),
    }

    print("=== Showcase 07: Opt-In Zero-Cost-When-Off Self-Profiler ===")
    print(f"  Default profiler_enabled() : False (single AtomicBool load)")
    print(f"  Workload OFF vs ON         : {off_ms:.2f} ms vs {on_ms:.2f} ms (delta {overhead_pct:+.1f}%)")
    print(f"  Captured spans / events    : {result['span_count']} spans, {result['trace_events']} Chrome/Perfetto events")
    print(f"  Artifacts written          : {result['perfetto_json']}, {result['folded_stacks']}")
    print("\n--- Live Self-Time Top-K Table ---")
    print(table)
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
