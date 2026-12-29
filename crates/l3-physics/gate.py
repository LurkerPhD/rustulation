#!/usr/bin/env python3
"""L3 Pointwise & Batch Physics hard gate (`crates/l3-physics/gate.py`).

Enforces:
1. No upward dependencies (`layer(dep) <= 3`: only `l1-foundation`, `l2-math`, `l3-physics`).
2. Zero mesh, element, DOF, FEM, FVM, MPM, or control-session concepts in code
   (physics models MUST remain 100% pointwise/batch & discretization-agnostic).
3. No SOL-numbered Rust engine modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _layer_gate_common import (  # noqa: E402
    check_no_sol_rust_modules,
    check_no_upward_deps,
    report_and_exit,
    scan_forbidden_code_identifiers,
)

L3_FORBIDDEN_CODE_IDENTS = (
    "fem_ir",
    "MeshIR",
    "CaseIR",
    "DofLayout",
    "DofOwner",
    "ElementBlock",
    "PhysicalSystem",
    "ElementKernel",
    "FemAssembler",
    "FvMesh",
    "ParticleCloud",
    "ControlSession",
)


def check() -> tuple[list[str], int]:
    errors, layer_crates = check_no_upward_deps(3, "l3")
    errors.extend(check_no_sol_rust_modules("l3", layer_crates))

    for _crate_name, crate_dir in sorted(layer_crates.items()):
        errors.extend(scan_forbidden_code_identifiers("l3", crate_dir, L3_FORBIDDEN_CODE_IDENTS))

    return errors, len(layer_crates)


if __name__ == "__main__":
    errs, count = check()
    raise SystemExit(report_and_exit("L3-physics", errs, count))
