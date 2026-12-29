#!/usr/bin/env python3
"""L2 Pure Math hard gate (`crates/l2-math/gate.py`).

Enforces:
1. No upward dependencies (`layer(dep) <= 2`: only `l1-foundation` & `l2-math` allowed).
2. `kits` Cargo.toml capped strictly at `{kernel, serde, thiserror}`.
3. Zero physics/continuum/material/mesh/element/FEM/FVM/MPM semantics in code
   (zero `continuum`, `fem_ir`, `Stress`, `EngineeringStrain`, `ConstitutiveModel`,
   `MaterialSpec`, `MeshIR`, `CaseIR`, `DofLayout`, `PhysicalSystem`, `FvMesh`, `ParticleCloud`).
4. No SOL-numbered Rust engine modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _layer_gate_common import (  # noqa: E402
    check_no_sol_rust_modules,
    check_no_upward_deps,
    parse_dependencies_section,
    report_and_exit,
    scan_forbidden_code_identifiers,
)

L2_FORBIDDEN_CODE_IDENTS = (
    "fem_ir",
    "Stress",
    "EngineeringStrain",
    "ConstitutiveModel",
    "FiniteStrainConstitutiveModel",
    "MaterialSpec",
    "MaterialId",
    "MeshIR",
    "CaseIR",
    "DofLayoutBuilder",
    "DofOwner",
    "DofKind",
    "ElementBlock",
    "PhysicalSystem",
    "ElementKernel",
    "FvMesh",
    "ParticleCloud",
    "ControlSession",
)


def check() -> tuple[list[str], int]:
    errors, layer_crates = check_no_upward_deps(2, "l2")
    errors.extend(check_no_sol_rust_modules("l2", layer_crates))

    for crate_name, crate_dir in sorted(layer_crates.items()):
        if crate_name == "kits":
            deps = parse_dependencies_section((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
            allowed_kits = {"kernel", "serde", "thiserror"}
            bad = sorted(d for d in deps if d not in allowed_kits)
            if bad:
                errors.append(f"[l2-deps] kits/Cargo.toml has forbidden deps: {bad}")

        errors.extend(scan_forbidden_code_identifiers("l2", crate_dir, L2_FORBIDDEN_CODE_IDENTS))
        for rs_file in sorted((crate_dir / "src").rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            if "continuum::" in text or "use continuum" in text:
                errors.append(
                    f"[l2-purity] L2 crate `{crate_name}` must not import `continuum` in {rs_file.relative_to(REPO_ROOT)}"
                )

    return errors, len(layer_crates)


if __name__ == "__main__":
    errs, count = check()
    raise SystemExit(report_and_exit("L2-math", errs, count))
