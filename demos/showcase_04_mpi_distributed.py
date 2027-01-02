#!/usr/bin/env python3
"""Showcase 04: Zero-Global-Matrix Distributed MPI Local Assembly + Local SA-AMG Scaling.

Highlights vs Traditional CAE (rank-0 global matrix bottleneck):
  - Each MPI rank assembles ONLY its owned Z-slab via `DistributedCscMatrix::from_local_triplets`.
  - No rank ever allocates the global stiffness matrix or global RHS vector.
  - Real MPICH strong scaling across 1 / 2 / 4 processes on a 48^3 = 110,592 DOF 3D system.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_mpi_env() -> tuple[str, dict[str, str]] | None:
    env = dict(os.environ)
    # Check system PATH first, then persistent user prefix, then legacy local MPICH prefix
    prefixes = [
        Path.home() / ".local" / "mpi",
        Path("/tmp/rustulation-next-1227/mpi-prefix"),
        Path("/tmp/rustulation-next-1227/mpich"),
    ]
    mpiexec = shutil.which("mpiexec")
    mpicc = shutil.which("mpicc")
    if mpiexec and mpicc:
        env.setdefault("MPICC", mpicc)
        return mpiexec, env

    for pref in prefixes:
        if (pref / "bin" / "mpiexec").is_file() and (pref / "bin" / "mpicc").is_file():
            mpiexec = str(pref / "bin" / "mpiexec")
            mpicc = str(pref / "bin" / "mpicc")
            env["PATH"] = f"{pref / 'bin'}:{env.get('PATH', '')}"
            env["MPICC"] = mpicc
            pc_dir = pref / "lib" / "pkgconfig"
            if pc_dir.is_dir():
                env["PKG_CONFIG_PATH"] = f"{pc_dir}:{env.get('PKG_CONFIG_PATH', '')}"
            lib_dir = pref / "lib"
            if lib_dir.is_dir():
                env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
            return mpiexec, env
    return None


def _emit_skip(reason: str) -> dict:
    result = {
        "showcase": "04_mpi_distributed",
        "status": "skipped",
        "reason": reason,
    }
    print("=== Showcase 04: Zero-Global-Matrix MPI Local Assembly + Local SA-AMG ===")
    print(f"[SKIP] {reason}")
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


def run_showcase() -> dict:
    found = _find_mpi_env()
    if found is None:
        return _emit_skip(
            "MPI toolchain (mpicc/mpiexec) not found on PATH, ~/.local/mpi, or /tmp/rustulation-next-1227/mpi-prefix"
        )
    mpiexec, env = found
    bin_path = REPO_ROOT / "target" / "release" / "examples" / "mpi_distributed_3d"
    if not bin_path.is_file():
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-p",
                "plugin-solvers",
                "--features",
                "mpi",
                "--example",
                "mpi_distributed_3d",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    grid_m = 48
    runs = []
    for nprocs in (1, 2, 4):
        proc = subprocess.run(
            [mpiexec, "-n", str(nprocs), str(bin_path), str(grid_m)],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        out = proc.stdout
        m = re.search(
            r"MPI_3D\s+ranks=(\d+)\s+grid=\S+\s+dofs=(\d+)\s+owned_r0=(\d+)\s+ghosts_r0=(\d+)\s+"
            r"iters=(\d+)\s+asm_ms=([\d.]+)\s+solve_ms=([\d.]+)\s+true_rel_res=([0-9.eE+-]+)",
            out,
        )
        if not m:
            raise RuntimeError(f"Could not parse mpi_distributed_3d output for n={nprocs}:\n{out}")
        runs.append({
            "ranks": int(m.group(1)),
            "total_dofs": int(m.group(2)),
            "rank0_owned_dofs": int(m.group(3)),
            "rank0_ghost_dofs": int(m.group(4)),
            "iters": int(m.group(5)),
            "asm_ms": float(m.group(6)),
            "solve_ms": float(m.group(7)),
            "true_rel_res": float(m.group(8)),
        })

    base_asm = runs[0]["asm_ms"]
    base_sol = runs[0]["solve_ms"]
    for r in runs:
        r["asm_speedup"] = round(base_asm / r["asm_ms"], 2)
        r["solve_speedup"] = round(base_sol / r["solve_ms"], 2)

    result = {
        "showcase": "04_mpi_distributed",
        "status": "passed",
        "grid": f"{grid_m}^3",
        "total_dofs": runs[0]["total_dofs"],
        "zero_global_matrix": True,
        "runs": runs,
        "asm_speedup_4ranks": runs[-1]["asm_speedup"],
        "solve_speedup_4ranks": runs[-1]["solve_speedup"],
    }

    print("=== Showcase 04: Zero-Global-Matrix MPI Local Assembly + Local SA-AMG ===")
    for r in runs:
        print(
            f"  {r['ranks']} rank(s) | owned_r0={r['rank0_owned_dofs']:>6} (ghost={r['rank0_ghost_dofs']:>4}) | "
            f"asm={r['asm_ms']:6.2f} ms ({r['asm_speedup']:.2f}x) | "
            f"solve={r['solve_ms']:6.2f} ms ({r['solve_speedup']:.2f}x) | "
            f"iters={r['iters']} | res={r['true_rel_res']:.2e}"
        )
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
