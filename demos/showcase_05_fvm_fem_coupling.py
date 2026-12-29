#!/usr/bin/env python3
"""Showcase 05: Zero-Cross-Dependency, In-Process Zero-Copy FVM x FEM Thermal-Mechanical Coupling.

Highlights vs Traditional CAE (multi-process file/socket co-simulation like preCICE):
  - `plugin-fvm` and `plugin-fem` have ZERO compile-time dependency on each other (enforced by
    Cargo dependency firewall).
  - Non-matching 24x6 FVM heat conduction -> `kits::transfer` IDW field map -> 16x4 FEM thermal
    expansion executes in ONE process, ONE `StateBag`, ONE `PortableExecutor` DAG, zero disk/IPC.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_showcase() -> dict:
    # 1. Verify compile-time cross-method isolation truthfully:
    #    - `plugin-fvm` has ZERO direct dependency on `plugin-fem` in Cargo.toml or src/
    #    - `plugin-fem` has ZERO (direct or transitive) dependency on `plugin-fvm`
    fvm_cargo = (REPO_ROOT / "crates" / "l4-methods" / "plugin-fvm" / "Cargo.toml").read_text(encoding="utf-8")
    fvm_direct_dep_fem = any(
        line.strip().startswith("plugin-fem") for line in fvm_cargo.splitlines()
    )
    fvm_src_refs_fem = any(
        "plugin_fem" in p.read_text(encoding="utf-8")
        for p in (REPO_ROOT / "crates" / "l4-methods" / "plugin-fvm" / "src").rglob("*.rs")
    )
    fem_tree = subprocess.run(
        ["cargo", "tree", "-p", "plugin-fem", "--prefix", "none"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    fem_depends_on_fvm = any(line.startswith("plugin-fvm ") for line in fem_tree.splitlines())
    assert not fvm_direct_dep_fem and not fvm_src_refs_fem and not fem_depends_on_fvm

    # 2. Run release coupled FVM -> Transfer -> FEM binary
    proc = subprocess.run(
        ["cargo", "run", "--release", "--locked", "-p", "benchmarks", "--example", "fvm_fem_showcase"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("SHOWCASE_JSON:"):
            payload = json.loads(line.split("SHOWCASE_JSON:", 1)[1])
            break
    assert payload is not None, f"Missing SHOWCASE_JSON in fvm_fem_showcase output:\n{proc.stdout}"
    payload["showcase"] = "05_fvm_fem_coupling"
    payload["fvm_direct_dep_fem"] = fvm_direct_dep_fem
    payload["fem_depends_on_fvm"] = fem_depends_on_fvm

    print("=== Showcase 05: In-Process Zero-Copy FVM x FEM Thermal-Mechanical Coupling ===")
    print(f"  Direct dep isolation (fvm->fem / fem->fvm)       : {fvm_direct_dep_fem} / {fem_depends_on_fvm} (ISOLATED)")
    print(f"  Non-matching meshes : FVM {payload['fvm_grid']} ({payload['fvm_cells']} cells) -> FEM {payload['fem_grid']} ({payload['fem_nodes']} nodes)")
    print(f"  Coupled u_x(L)      : {payload['coupled_ux_right']:.6e} m")
    print(f"  Analytical u_x(L)   : {payload['analytical_ux_right']:.6e} m (rel err = {payload['relative_error_pct']:.3f}%)")
    print(f"  End-to-end runtime  : {payload['total_ms']:.2f} ms (in-process Arc zero-copy, {payload['profile_span_count']} profile spans)")
    print("SHOWCASE_JSON:" + json.dumps(payload))
    return payload


if __name__ == "__main__":
    run_showcase()
