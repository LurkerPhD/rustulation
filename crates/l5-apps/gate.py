#!/usr/bin/env python3
"""L5 Apps & Interaction hard gate (`crates/l5-apps/gate.py`).

Enforces:
1. `mcp` depends ONLY on `{kernel, kits, fem-ir, deck, control}` and contains ZERO
   `plugin_*` or `TraceProfilerPlugin` symbols in `mcp/src/`.
2. `plugin-tui` and `plugin-viz` depend ONLY on L1 `kernel`.
3. No SOL-numbered Rust engine modules in `l5-apps/*/src/`.
4. Strict acyclic Python SDK import DAG in `crates/l5-apps/py-sdk/python/rustulation/`
   (`_native` pure leaf, no sibling back-imports into `__init__`, zero module cycles).
"""

from __future__ import annotations

import ast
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
)

FORBIDDEN_MCP_SYMBOLS = (
    "plugin_fem",
    "plugin_materials",
    "plugin_solvers",
    "plugin_io",
    "plugin_fvm",
    "plugin_fdm",
    "plugin_mpm",
    "plugin_xfem",
    "plugin_tui",
    "plugin_viz",
    "TraceProfilerPlugin",
)


def check_python_sdk_dag(pkg_dir: Path) -> list[str]:
    errors: list[str] = []
    if not pkg_dir.is_dir():
        return [f"[l5-py-dag] Missing Python SDK package dir: {pkg_dir}"]
    py_files = sorted(pkg_dir.glob("*.py"))
    mod_names = {p.stem for p in py_files}

    edges: dict[str, set[str]] = {m: set() for m in mod_names}
    for py_file in py_files:
        mod = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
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
        errors.append(
            f"[l5-py-dag] _native.py must be a leaf module, found sibling imports: {sorted(edges['_native'])}"
        )

    for mod, targets in sorted(edges.items()):
        if mod != "__init__" and "__init__" in targets:
            errors.append(
                f"[l5-py-dag] {mod}.py eagerly imports `__init__`; import native symbols from `._native`"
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
                errors.append(f"[l5-py-dag] Module-scope import cycle detected: {' -> '.join(cycle)}")
            elif st == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for m in sorted(mod_names):
        if state.get(m, 0) == 0:
            dfs(m)

    return errors


def check() -> tuple[list[str], int]:
    errors, layer_crates = check_no_upward_deps(5, "l5")
    errors.extend(check_no_sol_rust_modules("l5", layer_crates))
    all_crates = discover_all_layered_crates()

    for crate_name, crate_dir in sorted(layer_crates.items()):
        deps = parse_dependencies_section((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
        ws_deps = sorted(d for d in deps if d in all_crates)

        if crate_name == "plugin-tui":
            bad_tui = [d for d in ws_deps if d != "kernel"]
            if bad_tui:
                errors.append(f"[l5-tui] `plugin-tui` must depend ONLY on `kernel`, found: {bad_tui}")

        if crate_name == "plugin-viz":
            bad_viz = [d for d in ws_deps if d != "kernel"]
            if bad_viz:
                errors.append(f"[l5-viz] `plugin-viz` must depend ONLY on `kernel`, found: {bad_viz}")

        if crate_name == "mcp":
            allowed_mcp = {"kernel", "kits", "fem-ir", "deck", "control"}
            bad_mcp = [d for d in ws_deps if d not in allowed_mcp]
            if bad_mcp:
                errors.append(f"[l5-mcp] `mcp` has forbidden workspace deps: {bad_mcp}")
            for rs_file in sorted((crate_dir / "src").rglob("*.rs")):
                text = rs_file.read_text(encoding="utf-8")
                for sym in FORBIDDEN_MCP_SYMBOLS:
                    if sym in text:
                        errors.append(
                            f"[l5-mcp] Forbidden plugin symbol `{sym}` leaked into {rs_file.relative_to(REPO_ROOT)}"
                        )

    if "py-sdk" in layer_crates:
        errors.extend(check_python_sdk_dag(layer_crates["py-sdk"] / "python" / "rustulation"))

    return errors, len(layer_crates)


if __name__ == "__main__":
    errs, count = check()
    raise SystemExit(report_and_exit("L5-apps", errs, count))
