#!/usr/bin/env python3
"""Showcase 03: Vendor-Neutral Native FP64 GPU Acceleration (Vulkan Compute, Zero CUDA).

Highlights vs Traditional CAE (NVIDIA CUDA lock-in + HPC Pack tokens):
  - Pure-Rust SPIR-V FP64 shaders + runtime `dlopen("libvulkan.so.1")` (zero CUDA/ROCm SDK).
  - Runs live on local consumer/workstation GPUs (verified on AMD Radeon RX 9070 RADV GFX1201).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    # Prevent conda's older libstdc++ from shadowing system Mesa RADV Vulkan ICD
    ld = env.get("LD_LIBRARY_PATH", "")
    if "conda" in ld or "miniconda" in ld:
        parts = [p for p in ld.split(":") if "conda" not in p]
        if parts:
            env["LD_LIBRARY_PATH"] = ":".join(parts)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def run_showcase() -> dict:
    cmd = ["cargo", "run", "--release", "--locked", "-p", "plugin-solvers", "--example", "gpu_vs_cpu_bench"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=_clean_env(), text=True, capture_output=True, check=True)
    out = proc.stdout

    gpu_info = None
    rows = []
    for line in out.splitlines():
        m_gpu = re.search(r"Detected GPU\[(\d+)\]:\s*(.+?)\s*\(type=(\w+),\s*f64=(\w+),\s*VRAM=(\d+)\s*MiB\)", line)
        if m_gpu and gpu_info is None:
            gpu_info = {
                "name": m_gpu.group(2),
                "device_type": m_gpu.group(3),
                "shader_float64": m_gpu.group(4) == "true",
                "vram_mib": int(m_gpu.group(5)),
            }
        m_row = re.match(
            r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x\s+([0-9.eE+-]+)\s*$",
            line,
        )
        if m_row:
            rows.append({
                "dofs": int(m_row.group(1)),
                "nnz_sym": int(m_row.group(2)),
                "iters": int(m_row.group(3)),
                "cpu_ms": float(m_row.group(4)),
                "gpu_upload_ms": float(m_row.group(5)),
                "gpu_solve_ms": float(m_row.group(6)),
                "speedup": float(m_row.group(7)),
                "max_diff": float(m_row.group(8)),
            })

    assert gpu_info is not None and len(rows) >= 4, f"Unexpected gpu_vs_cpu_bench output:\n{out}"
    peak = max(rows, key=lambda r: r["dofs"])
    result = {
        "showcase": "03_vulkan_gpu",
        "gpu": gpu_info,
        "benchmarks": rows,
        "peak_dofs": peak["dofs"],
        "peak_speedup": peak["speedup"],
        "peak_max_diff": peak["max_diff"],
    }

    print("=== Showcase 03: Vendor-Neutral Native FP64 GPU Solver (Vulkan Compute) ===")
    print(f"GPU: {gpu_info['name']} | FP64={gpu_info['shader_float64']} | VRAM={gpu_info['vram_mib']} MiB")
    for r in rows:
        print(
            f"  {r['dofs']:>7} DOFs | CPU={r['cpu_ms']:8.2f} ms | GPU={r['gpu_solve_ms']:6.2f} ms "
            f"(upload {r['gpu_upload_ms']:5.2f} ms) | {r['speedup']:5.2f}x | MaxDiff={r['max_diff']:.2e}"
        )
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
