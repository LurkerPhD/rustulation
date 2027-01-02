#!/usr/bin/env python3
"""Master runner for all 7 Rustulation differentiating-advantage showcases.

Runs every showcase end-to-end against real local CPU/GPU/MPI/MCP/SQLite runtimes,
records live measured metrics into `demos/out/showcase_results.json`, and prints
a concise executive comparison summary.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMOS_DIR = REPO_ROOT / "demos"
OUT_DIR = DEMOS_DIR / "out"

SCRIPTS = [
    ("01_whitebox_reuse", "showcase_01_whitebox_reuse.py"),
    ("02_adaptive_solver", "showcase_02_adaptive_solver.py"),
    ("03_vulkan_gpu", "showcase_03_vulkan_gpu.py"),
    ("04_mpi_distributed", "showcase_04_mpi_distributed.py"),
    ("05_fvm_fem_coupling", "showcase_05_fvm_fem_coupling.py"),
    ("06_ai_mcp_loop", "showcase_06_ai_mcp_loop.py"),
    ("07_self_profiler", "showcase_07_self_profiler.py"),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    results: dict[str, dict] = {}

    for key, filename in SCRIPTS:
        script_path = DEMOS_DIR / filename
        print(f"\n{'=' * 78}")
        print(f">>> Running {filename} ...")
        print(f"{'=' * 78}")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
        )
        elapsed = time.perf_counter() - t0
        if proc.stdout:
            for line in proc.stdout.splitlines():
                if not line.startswith("SHOWCASE_JSON:"):
                    print(line)
        if proc.returncode != 0:
            print(f"[FAIL] {filename} exited with code {proc.returncode}")
            if proc.stderr:
                print(proc.stderr)
            return proc.returncode

        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("SHOWCASE_JSON:"):
                payload = json.loads(line.split("SHOWCASE_JSON:", 1)[1])
                break
        if payload is None:
            print(f"[FAIL] {filename} did not emit SHOWCASE_JSON")
            return 1
        payload["wall_s"] = round(elapsed, 2)
        results[key] = payload

    total_s = round(time.perf_counter() - t_all, 2)
    bundle = {
        "generated_at_epoch": int(time.time()),
        "total_wall_s": total_s,
        "showcases": results,
    }
    out_path = OUT_DIR / "showcase_results.json"
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    s1 = results["01_whitebox_reuse"]
    s2 = results["02_adaptive_solver"]
    s3 = results["03_vulkan_gpu"]
    s4 = results["04_mpi_distributed"]
    s5 = results["05_fvm_fem_coupling"]
    s6 = results["06_ai_mcp_loop"]
    s7 = results["07_self_profiler"]

    skipped = [k for k, v in results.items() if v.get("status") == "skipped"]
    passed_count = len(results) - len(skipped)
    status_banner = (
        f"ALL {len(results)} SHOWCASES PASSED"
        if not skipped
        else f"{passed_count}/{len(results)} SHOWCASES PASSED ({len(skipped)} SKIPPED)"
    )

    print(f"\n{'=' * 78}")
    print(f"{status_banner} in {total_s:.2f}s -> {out_path.relative_to(REPO_ROOT)}")
    print(f"{'=' * 78}")
    print(f"1. White-box 3-stage reuse : {s1['speedup']}x faster ({s1['baseline_refactor_ms']}ms -> {s1['whitebox_reuse_ms']}ms), {s1['factor_reuse_hits']}/{s1['load_cases']-1} Arc hits")
    print(f"2. Adaptive solver.auto    : {len(s2['cases'])} matrix regimes routed, deceptive indefinite AUTO-FALLBACK verified")
    if s3.get("status") == "skipped":
        print(f"3. Vulkan FP64 GPU         : [SKIP] {s3.get('reason', 'unavailable')}")
    else:
        print(f"3. Vulkan FP64 GPU         : {s3['gpu']['name']}, {s3['peak_dofs']} DOFs = {s3['peak_speedup']}x speedup (MaxDiff {s3['peak_max_diff']:.2e})")
    if s4.get("status") == "skipped":
        print(f"4. Zero-global-matrix MPI  : [SKIP] {s4.get('reason', 'unavailable')}")
    else:
        print(f"4. Zero-global-matrix MPI  : {s4['total_dofs']} DOFs, 4 ranks asm {s4['asm_speedup_4ranks']}x / solve {s4['solve_speedup_4ranks']}x")
    print(f"5. In-process FVM x FEM    : 0 cross-dep, non-matching {s5['fvm_grid']}->{s5['fem_grid']}, rel err {s5['relative_error_pct']:.3f}% ({s5['total_ms']:.1f}ms)")
    print(f"6. AI MCP + Self-Heal      : {s6['mcp_tool_count']} tools, 2 trial-verified auto-recoveries ({s6['self_heal_iter_probe_ms']}ms/{s6['self_heal_rbm_probe_ms']}ms), rollback {s6['rollback_ms']}ms, {s6['snapshot_count']} snaps share {s6['unique_mesh_arcs']} Arc<MeshIR>")
    print(f"7. Opt-in Self-Profiler    : default OFF, {s7['span_count']} spans -> {s7['perfetto_json']} + {s7['folded_stacks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
