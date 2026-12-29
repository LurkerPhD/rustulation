#!/usr/bin/env python3
"""Fast (<0.2s) mechanical 5-layer architecture invariant gate for Rustulation.

Enforces automatically from physical directory topology (`crates/l{1..5}-*/<crate>`)
with pure Python stdlib (zero external deps):
1. Per-layer `AGENTS.md` presence in every `crates/l{1..5}-*` directory.
2. Automatic unidirectional layer firewall (`layer(dep) <= layer(crate)`) across ALL
   discovered crates in `l1-foundation` .. `l5-apps` (new crates are governed automatically!).
3. Strict L1 `kernel` purity (`{serde, serde_json, rayon, thiserror}` cap + zero physics/FEM terms),
   L2 `l2-math` zero physics/FEM (`continuum`/`fem_ir`), L3 `l3-physics` zero `fem_ir`.
4. Strict L4 horizontal method isolation: `plugin-fem` / `plugin-fvm` / `plugin-mpm` /
   future `plugin-fdm` NEVER depend on each other; non-FEM method plugins NEVER depend
   on `fem-ir`, `deck`, `plugin-io`, or `control`.
5. L4 -> L5 boundary firewall: zero `pub use plugin_*::` leaks in `control/src/lib.rs`,
   zero `plugin_*` symbol leaks in `mcp/src/`, `plugin-tui` depends ONLY on `kernel`.
6. No SOL-numbered Rust engine modules (`sol10*.rs`/`sol11*.rs`) anywhere under `crates/`.
7. Python SDK acyclic module DAG in `crates/l5-apps/py-sdk/python/rustulation/`.
8. Optional `--staged` check blocking generated runtime outputs / scratch debris.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LAYER_DIRS: dict[int, str] = {
    1: "l1-foundation",
    2: "l2-math",
    3: "l3-physics",
    4: "l4-methods",
    5: "l5-apps",
}

FEM_ONLY_L4_CRATES = {"fem-ir", "plugin-fem", "deck", "plugin-io", "control"}

FORBIDDEN_KERNEL_TERMS = (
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

FORBIDDEN_CONTROL_REEXPORTS = (
    "pub use plugin_io::",
    "pub use plugin_fem::",
    "pub use plugin_materials::",
    "pub use plugin_solvers::",
    "pub use plugin_fvm::",
    "pub use plugin_mpm::",
)

FORBIDDEN_MCP_SYMBOLS = (
    "plugin_fem",
    "plugin_materials",
    "plugin_solvers",
    "plugin_io",
    "plugin_fvm",
    "plugin_mpm",
    "TraceProfilerPlugin",
)


def parse_dependencies_section(toml_text: str) -> set[str]:
    deps: set[str] = set()
    in_deps = False
    for raw in toml_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            in_deps = line == "[dependencies]"
            continue
        if in_deps and "=" in line:
            key = line.split("=", 1)[0].strip()
            deps.add(key)
    return deps


def parse_package_name(toml_text: str) -> str:
    in_pkg = False
    for raw in toml_text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            in_pkg = line == "[package]"
            continue
        if in_pkg and line.startswith("name"):
            m = re.search(r'"([^"]+)"', line)
            if m:
                return m.group(1)
    raise ValueError("Missing [package] name in Cargo.toml")


def discover_layered_crates() -> tuple[dict[str, tuple[int, Path]], list[str]]:
    """Returns `{crate_name: (layer_num, crate_dir)}` and any layout errors."""
    crates: dict[str, tuple[int, Path]] = {}
    errors: list[str] = []

    for layer_num, dir_name in LAYER_DIRS.items():
        layer_root = REPO_ROOT / "crates" / dir_name
        if not layer_root.is_dir():
            errors.append(f"[layer-layout] Missing layer directory: crates/{dir_name}")
            continue
        agents_md = layer_root / "AGENTS.md"
        if not agents_md.is_file() or agents_md.stat().st_size < 40:
            errors.append(f"[layer-agents] Missing or empty per-layer constitution: crates/{dir_name}/AGENTS.md")

        for sub in sorted(layer_root.iterdir()):
            if not sub.is_dir():
                continue
            toml_path = sub / "Cargo.toml"
            if not toml_path.is_file():
                continue
            pkg_name = parse_package_name(toml_path.read_text(encoding="utf-8"))
            crates[pkg_name] = (layer_num, sub)

    return crates, errors


def check_rust_firewall() -> tuple[list[str], int]:
    crates, errors = discover_layered_crates()
    all_layered = set(crates.keys())

    # 1. Automatic unidirectional layer check: layer(dep) <= layer(crate) + L4 horizontal rules
    for crate_name, (layer_num, crate_dir) in sorted(crates.items()):
        toml_path = crate_dir / "Cargo.toml"
        deps = parse_dependencies_section(toml_path.read_text(encoding="utf-8"))
        ws_deps = sorted(d for d in deps if d in all_layered)

        for dep in ws_deps:
            dep_layer, _ = crates[dep]
            if dep_layer > layer_num:
                errors.append(
                    f"[layer-firewall] L{layer_num} `{crate_name}` ({toml_path.relative_to(REPO_ROOT)}) "
                    f"forbids upward dep on L{dep_layer} `{dep}`"
                )
            elif layer_num == 1:
                errors.append(
                    f"[l1-purity] L1 `{crate_name}` must have ZERO workspace deps, found `{dep}`"
                )

        # L1 kernel strict external dep cap
        if crate_name == "kernel":
            allowed_ext = {"serde", "serde_json", "rayon", "thiserror"}
            bad_ext = sorted(d for d in deps if d not in allowed_ext)
            if bad_ext:
                errors.append(f"[l1-purity] kernel Cargo.toml has forbidden deps: {bad_ext}")

        # L4 strict horizontal isolation between numerical method plugins
        if layer_num == 4 and crate_name.startswith("plugin-") and crate_name != "plugin-io":
            for dep in ws_deps:
                dep_layer, _ = crates[dep]
                if dep_layer == 4 and dep.startswith("plugin-"):
                    errors.append(
                        f"[l4-isolation] L4 method plugin `{crate_name}` must NOT depend on sibling L4 plugin `{dep}`"
                    )
            if crate_name != "plugin-fem":
                bad_fem = sorted(d for d in ws_deps if d in FEM_ONLY_L4_CRATES)
                if bad_fem:
                    errors.append(
                        f"[l4-isolation] Non-FEM L4 method `{crate_name}` must NOT depend on FEM/control crates: {bad_fem}"
                    )

        # L4 control must never pull in non-FEM method plugins
        if crate_name == "control":
            bad_ctrl = sorted(
                d for d in ws_deps if crates[d][0] == 4 and d.startswith("plugin-") and d not in {"plugin-fem", "plugin-io"}
            )
            if bad_ctrl:
                errors.append(f"[l4-control] `control` must NOT depend on non-FEM method plugins: {bad_ctrl}")

        # L5 plugin-tui depends ONLY on L1 kernel
        if crate_name == "plugin-tui":
            bad_tui = [d for d in ws_deps if d != "kernel"]
            if bad_tui:
                errors.append(f"[l5-tui] `plugin-tui` must depend ONLY on `kernel`, found: {bad_tui}")

        # L5 mcp depends ONLY on {kernel, kits, fem-ir, deck, control} (zero plugin_*)
        if crate_name == "mcp":
            allowed_mcp = {"kernel", "kits", "fem-ir", "deck", "control"}
            bad_mcp = [d for d in ws_deps if d not in allowed_mcp]
            if bad_mcp:
                errors.append(f"[l5-mcp] `mcp` has forbidden workspace deps: {bad_mcp}")

    # 2. L1 kernel source purity
    if "kernel" in crates:
        kernel_src = crates["kernel"][1] / "src"
        for rs_file in sorted(kernel_src.rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            for term in FORBIDDEN_KERNEL_TERMS:
                if term in text:
                    errors.append(
                        f"[l1-purity] Forbidden domain term '{term}' in {rs_file.relative_to(REPO_ROOT)}"
                    )
            if rs_file.name == "plugin.rs":
                if "enum Rank" in text or "struct Rank" in text or "pub rank:" in text:
                    errors.append(f"[l1-purity] Static Rank field forbidden in {rs_file.relative_to(REPO_ROOT)}")

    # 3. L2 math zero physics/FEM (`continuum` / `fem_ir`) and L3 physics zero `fem_ir`
    for crate_name, (layer_num, crate_dir) in sorted(crates.items()):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            if layer_num == 2 and ("continuum::" in text or "use continuum" in text or "fem_ir::" in text or "use fem_ir" in text):
                errors.append(
                    f"[l2-purity] L2 math crate `{crate_name}` references physics/FEM crate in {rs_file.relative_to(REPO_ROOT)}"
                )
            if layer_num == 3 and ("fem_ir::" in text or "use fem_ir" in text):
                errors.append(
                    f"[l3-purity] L3 physics crate `{crate_name}` references `fem_ir` in {rs_file.relative_to(REPO_ROOT)}"
                )
            if layer_num == 4 and crate_name.startswith("plugin-") and crate_name not in {"plugin-fem", "plugin-io"}:
                if "fem_ir::" in text or "use fem_ir" in text:
                    errors.append(
                        f"[l4-isolation] Non-FEM L4 crate `{crate_name}` references `fem_ir` in {rs_file.relative_to(REPO_ROOT)}"
                    )

    # 4. L4 control re-export facade check
    if "control" in crates:
        control_lib = crates["control"][1] / "src" / "lib.rs"
        control_text = control_lib.read_text(encoding="utf-8")
        for bad in FORBIDDEN_CONTROL_REEXPORTS:
            if bad in control_text:
                errors.append(
                    f"[reexport-leak] {control_lib.relative_to(REPO_ROOT)} contains `{bad}`; wrap behind a control facade instead"
                )

    # 5. L5 mcp zero plugin_* symbols check
    if "mcp" in crates:
        mcp_src = crates["mcp"][1] / "src"
        for rs_file in sorted(mcp_src.rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            for sym in FORBIDDEN_MCP_SYMBOLS:
                if sym in text:
                    errors.append(
                        f"[mcp-firewall] Forbidden plugin symbol '{sym}' in {rs_file.relative_to(REPO_ROOT)}"
                    )

    # 6. Ban SOL-numbered Rust engine modules across ALL crates
    for rs_file in sorted((REPO_ROOT / "crates").rglob("*.rs")):
        if "/src/" not in rs_file.as_posix():
            continue
        stem = rs_file.stem.lower()
        if stem.startswith(("sol10", "sol11", "sol_10", "sol_11")):
            errors.append(
                f"[layer-naming] Upper-layer SOL module '{rs_file.relative_to(REPO_ROOT)}' must not live in Rust `src/`."
            )

    return errors, len(crates)


def check_python_sdk_dag() -> list[str]:
    errors: list[str] = []
    pkg_dir = REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python" / "rustulation"
    py_files = sorted(pkg_dir.glob("*.py"))
    mod_names = {p.stem for p in py_files}

    edges: dict[str, set[str]] = {m: set() for m in mod_names}
    for py_file in py_files:
        mod = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    target = node.module.split(".")[0]
                    if target in mod_names:
                        edges[mod].add(target)
                else:
                    for alias in node.names:
                        if alias.name in mod_names:
                            edges[mod].add(alias.name)
                        else:
                            edges[mod].add("__init__")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "rustulation":
                        edges[mod].add("__init__")
                    elif alias.name.startswith("rustulation."):
                        sub = alias.name.split(".")[1]
                        if sub in mod_names:
                            edges[mod].add(sub)

    if edges.get("_native"):
        errors.append(f"[py-dag] _native.py must be a leaf module, found sibling imports: {sorted(edges['_native'])}")

    for mod, targets in sorted(edges.items()):
        if mod != "__init__" and "__init__" in targets:
            errors.append(
                f"[py-dag] {mod}.py eagerly imports package `__init__`; import native symbols from `._native` instead"
            )

    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(u: str) -> None:
        state[u] = 1
        stack.append(u)
        for v in sorted(edges.get(u, ())):
            st = state.get(v, 0)
            if st == 1:
                cycle = stack[stack.index(v) :] + [v]
                errors.append(f"[py-dag] Module-scope import cycle detected: {' -> '.join(cycle)}")
            elif st == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for m in sorted(mod_names):
        if state.get(m, 0) == 0:
            dfs(m)

    return errors


def check_staged_debris() -> list[str]:
    errors: list[str] = []
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    for rel in proc.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        if rel.startswith("demos/out/") or rel.endswith((".sqlite", ".sqlite3", ".folded")):
            errors.append(f"[staged-debris] Do not commit generated runtime artifact: {rel}")
        if ".visual-check." in rel or rel.endswith(".delivery.json"):
            errors.append(f"[staged-debris] Do not commit Archify review/sidecar file: {rel}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Rustulation 5-layer architectural invariants.")
    parser.add_argument("--staged", action="store_true", help="Also verify git staged files for debris.")
    args = parser.parse_args()

    errors, crate_count = check_rust_firewall()
    errors.extend(check_python_sdk_dag())
    if args.staged:
        errors.extend(check_staged_debris())

    if errors:
        print("ARCHITECTURE INVARIANT CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"OK: 5-layer directory-topology firewall ({crate_count} layered crates, 5 AGENTS.md) + Python SDK acyclic DAG verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
