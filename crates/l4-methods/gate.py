#!/usr/bin/env python3
"""L4 Numerical Methods & Domain IO hard gate (`crates/l4-methods/gate.py`).

Enforces:
1. No upward dependencies (`layer(dep) <= 4`: never depend on `l5-apps`).
2. Strict horizontal isolation among L4 numerical method plugins (`plugin-fem`, `plugin-fvm`,
   `plugin-mpm`, `plugin-fdm`, `plugin-xfem` MUST NEVER depend on each other).
3. Non-FEM method plugins MUST NEVER depend on `fem-ir`, `deck`, `plugin-io`, or `control`,
   and MUST NEVER reference `fem_ir` / `MeshIR` / `CaseIR` / `ControlSession` in code.
4. `control` MUST NEVER depend on non-FEM method plugins (`plugin-fvm`, `plugin-mpm`, ...)
   and `control/src/lib.rs` MUST NEVER `pub use plugin_*::` directly across the L4 -> L5 boundary.
5. No SOL-numbered Rust engine modules (`sol10*.rs` / `sol11*.rs`).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _layer_gate_common import (  # noqa: E402
    check_no_sol_rust_modules,
    check_no_upward_deps,
    discover_all_layered_crates,
    parse_dependencies_section,
    report_and_exit,
    scan_forbidden_code_identifiers,
)

FEM_ONLY_L4_CRATES = {"fem-ir", "plugin-fem", "deck", "plugin-io", "control"}

FORBIDDEN_CONTROL_REEXPORTS = (
    "pub use plugin_io::",
    "pub use plugin_fem::",
    "pub use plugin_materials::",
    "pub use plugin_solvers::",
    "pub use plugin_fvm::",
    "pub use plugin_mpm::",
    "pub use plugin_fdm::",
    "pub use plugin_xfem::",
)

NON_FEM_FORBIDDEN_IDENTS = (
    "fem_ir",
    "MeshIR",
    "CaseIR",
    "FemAssembler",
    "ControlSession",
)


def check() -> tuple[list[str], int]:
    errors, layer_crates = check_no_upward_deps(4, "l4")
    errors.extend(check_no_sol_rust_modules("l4", layer_crates))
    all_crates = discover_all_layered_crates()

    for crate_name, crate_dir in sorted(layer_crates.items()):
        deps = parse_dependencies_section((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
        ws_deps = sorted(d for d in deps if d in all_crates)

        if crate_name.startswith("plugin-") and crate_name != "plugin-io":
            for dep in ws_deps:
                dep_layer, _ = all_crates[dep]
                if dep_layer == 4 and dep.startswith("plugin-"):
                    errors.append(
                        f"[l4-isolation] Method plugin `{crate_name}` must NOT depend on sibling L4 plugin `{dep}`"
                    )
            if crate_name != "plugin-fem":
                bad_fem = sorted(d for d in ws_deps if d in FEM_ONLY_L4_CRATES)
                if bad_fem:
                    errors.append(
                        f"[l4-isolation] Non-FEM method `{crate_name}` must NOT depend on FEM/control crates: {bad_fem}"
                    )
                errors.extend(
                    scan_forbidden_code_identifiers("l4-isolation", crate_dir, NON_FEM_FORBIDDEN_IDENTS)
                )

        if crate_name == "control":
            bad_ctrl = sorted(
                d
                for d in ws_deps
                if all_crates[d][0] == 4 and d.startswith("plugin-") and d not in {"plugin-fem", "plugin-io"}
            )
            if bad_ctrl:
                errors.append(
                    f"[l4-control] `control` must NOT depend on non-FEM method plugins: {bad_ctrl}"
                )
            control_lib = crate_dir / "src" / "lib.rs"
            control_text = control_lib.read_text(encoding="utf-8")
            for bad in FORBIDDEN_CONTROL_REEXPORTS:
                if bad in control_text:
                    errors.append(
                        f"[l4-reexport] {control_lib.relative_to(REPO_ROOT)} contains `{bad}`; wrap behind a control facade"
                    )

    return errors, len(layer_crates)


if __name__ == "__main__":
    errs, count = check()
    raise SystemExit(report_and_exit("L4-methods", errs, count))
