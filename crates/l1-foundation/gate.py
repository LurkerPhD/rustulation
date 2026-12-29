#!/usr/bin/env python3
"""L1 Foundation & Protocol hard gate (`crates/l1-foundation/gate.py`).

Enforces:
1. Zero workspace dependencies (no upward or peer workspace deps).
2. `kernel` external dependencies capped strictly at `{serde, serde_json, rayon, thiserror}`.
3. Zero physics, continuum, solver-math, mesh, element, FEM/FVM/MPM, or domain-IO concepts.
4. Zero static `Rank` capability fields in `kernel/src/plugin.rs`.
5. No SOL-numbered Rust engine modules.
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

L1_FORBIDDEN_FULL_TEXT = (
    "GaussPoint",
    "NegativeJacobian",
    "ReturnMappingDiverged",
    "EngineeringStrain",
    "ConstitutiveModel",
    "MeshIR",
    "CaseIR",
    "DofOwner",
    "ElementBlock",
)

L1_FORBIDDEN_CODE_IDENTS = (
    "Stress",
    "EngineeringStrain",
    "ConstitutiveModel",
    "MaterialSpec",
    "GaussPoint",
    "NegativeJacobian",
    "ReturnMappingDiverged",
    "MeshIR",
    "CaseIR",
    "DofOwner",
    "DofLayoutBuilder",
    "DofKind",
    "ElementBlock",
    "PhysicalSystem",
    "FvMesh",
    "ParticleCloud",
    "Nastran",
    "Abaqus",
    "VtuPvdSink",
    "XdmfSink",
)


def check() -> tuple[list[str], int]:
    errors, layer_crates = check_no_upward_deps(1, "l1")
    errors.extend(check_no_sol_rust_modules("l1", layer_crates))

    for crate_name, crate_dir in sorted(layer_crates.items()):
        if crate_name == "kernel":
            deps = parse_dependencies_section((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
            allowed_ext = {"serde", "serde_json", "rayon", "thiserror"}
            bad_ext = sorted(d for d in deps if d not in allowed_ext)
            if bad_ext:
                errors.append(f"[l1-deps] kernel/Cargo.toml has forbidden deps: {bad_ext}")

            # Strict full-file scan matching m0_compile_time_dependency_firewall
            for rs_file in sorted((crate_dir / "src").rglob("*.rs")):
                text = rs_file.read_text(encoding="utf-8")
                rel = rs_file.relative_to(REPO_ROOT)
                for term in L1_FORBIDDEN_FULL_TEXT:
                    if term in text:
                        errors.append(f"[l1-purity] Forbidden domain term '{term}' in {rel}")
                if rs_file.name == "plugin.rs":
                    if "enum Rank" in text or "struct Rank" in text or "pub rank:" in text:
                        errors.append(f"[l1-purity] Static Rank field forbidden in {rel}")

        errors.extend(scan_forbidden_code_identifiers("l1", crate_dir, L1_FORBIDDEN_CODE_IDENTS))

    return errors, len(layer_crates)


if __name__ == "__main__":
    errs, count = check()
    raise SystemExit(report_and_exit("L1-foundation", errs, count))
