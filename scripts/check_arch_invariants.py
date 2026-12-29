#!/usr/bin/env python3
"""Fast (<0.2s) mechanical architecture invariant gate for Rustulation.

Enforces without external dependencies (pure Python stdlib):
1. Rust workspace crate layer firewall (`Cargo.toml` unidirectional DAG + zero `pub use plugin_*::`
   re-export leaks in `crates/control/src/lib.rs` + zero `plugin_*` symbol leaks in `crates/mcp/src/`
   + zero domain terms in `crates/kernel/src/`).
2. Python SDK acyclic module DAG in `crates/py-sdk/python/rustulation/` (`_native` leaf, zero eager
   import cycles, no sibling module importing back into `__init__.py`).
3. Optional `--staged` check blocking accidental commits of generated demo outputs or scratch debris.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

WORKSPACE_CRATES = {
    "kernel",
    "kits",
    "fem-ir",
    "deck",
    "plugin-fem",
    "plugin-materials",
    "plugin-solvers",
    "plugin-io",
    "plugin-tui",
    "plugin-fvm",
    "plugin-mpm",
    "control",
    "mcp",
    "benchmarks",
}

ALLOWED_WS_DEPS: dict[str, set[str]] = {
    "kernel": set(),
    "kits": {"kernel"},
    "plugin-solvers": {"kernel", "kits"},
    "plugin-materials": {"kernel", "kits"},
    "fem-ir": {"kernel", "kits"},
    "deck": {"kernel", "kits", "fem-ir"},
    "plugin-fem": {"kernel", "kits", "fem-ir"},
    "plugin-io": {"kernel", "kits", "fem-ir"},
    "plugin-tui": {"kernel"},
    "control": {
        "kernel",
        "kits",
        "fem-ir",
        "deck",
        "plugin-fem",
        "plugin-materials",
        "plugin-solvers",
        "plugin-io",
    },
    "plugin-fvm": {"kernel", "kits", "plugin-solvers"},
    "plugin-mpm": {"kernel", "kits", "plugin-materials"},
    "mcp": {"kernel", "kits", "fem-ir", "deck", "control"},
}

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


def check_rust_firewall() -> list[str]:
    errors: list[str] = []

    for crate, allowed in ALLOWED_WS_DEPS.items():
        toml_path = REPO_ROOT / "crates" / crate / "Cargo.toml"
        deps = parse_dependencies_section(toml_path.read_text(encoding="utf-8"))
        forbidden = sorted(d for d in deps if d in WORKSPACE_CRATES and d not in allowed)
        if forbidden:
            errors.append(
                f"[rust-firewall] crates/{crate}/Cargo.toml has forbidden workspace deps: {forbidden}"
            )

    kernel_src = REPO_ROOT / "crates" / "kernel" / "src"
    for rs_file in sorted(kernel_src.glob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        for term in FORBIDDEN_KERNEL_TERMS:
            if term in text:
                errors.append(f"[kernel-purity] Forbidden domain term '{term}' in {rs_file.relative_to(REPO_ROOT)}")

    control_lib = REPO_ROOT / "crates" / "control" / "src" / "lib.rs"
    control_text = control_lib.read_text(encoding="utf-8")
    for bad in FORBIDDEN_CONTROL_REEXPORTS:
        if bad in control_text:
            errors.append(
                f"[reexport-leak] {control_lib.relative_to(REPO_ROOT)} contains `{bad}`; wrap behind a control facade instead"
            )

    mcp_src = REPO_ROOT / "crates" / "mcp" / "src"
    for rs_file in sorted(mcp_src.glob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        for sym in FORBIDDEN_MCP_SYMBOLS:
            if sym in text:
                errors.append(f"[mcp-firewall] Forbidden plugin symbol '{sym}' in {rs_file.relative_to(REPO_ROOT)}")

    # L2 math (`kits`, `plugin-solvers`), L3 physics (`plugin-materials`), and non-FEM L4 plugins
    # (`plugin-fvm`, `plugin-mpm`) MUST NEVER reference `fem_ir`!
    for crate in ("kits", "plugin-solvers", "plugin-materials", "plugin-fvm", "plugin-mpm"):
        for rs_file in sorted((REPO_ROOT / "crates" / crate / "src").rglob("*.rs")):
            text = rs_file.read_text(encoding="utf-8")
            if "fem_ir::" in text or "use fem_ir" in text:
                errors.append(
                    f"[layer-purity] Non-FEM crate `{crate}` references `fem_ir` in {rs_file.relative_to(REPO_ROOT)}"
                )

    # Upper-layer NASTRAN SOL sequence numbers (sol101/sol106/...) belong in Python orchestration,
    # never as Rust engine module filenames under `crates/*/src/`.
    for rs_file in sorted((REPO_ROOT / "crates").glob("*/src/**/*.rs")):
        stem = rs_file.stem.lower()
        if stem.startswith(("sol10", "sol11", "sol_10", "sol_11")):
            errors.append(
                f"[layer-naming] Upper-layer SOL sequence module '{rs_file.relative_to(REPO_ROOT)}' must not live in Rust `src/`; use domain-general module naming (e.g. `nonlinear.rs`)."
            )

    return errors


def check_python_sdk_dag() -> list[str]:
    errors: list[str] = []
    pkg_dir = REPO_ROOT / "crates" / "py-sdk" / "python" / "rustulation"
    py_files = sorted(pkg_dir.glob("*.py"))
    mod_names = {p.stem for p in py_files}

    # Build top-level (module-scope) eager import graph inside `rustulation`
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
                            # `from . import Symbol` imports package `__init__`!
                            edges[mod].add("__init__")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "rustulation":
                        edges[mod].add("__init__")
                    elif alias.name.startswith("rustulation."):
                        sub = alias.name.split(".")[1]
                        if sub in mod_names:
                            edges[mod].add(sub)

    # 1. `_native` must remain a pure leaf with zero sibling imports
    if edges.get("_native"):
        errors.append(f"[py-dag] _native.py must be a leaf module, found sibling imports: {sorted(edges['_native'])}")

    # 2. No sibling module may import `__init__`
    for mod, targets in sorted(edges.items()):
        if mod != "__init__" and "__init__" in targets:
            errors.append(
                f"[py-dag] {mod}.py eagerly imports package `__init__`; import native symbols from `._native` instead"
            )

    # 3. General DFS cycle detection across all modules
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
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
    parser = argparse.ArgumentParser(description="Check Rustulation architectural invariants.")
    parser.add_argument("--staged", action="store_true", help="Also verify git staged files for debris.")
    args = parser.parse_args()

    errors = []
    errors.extend(check_rust_firewall())
    errors.extend(check_python_sdk_dag())
    if args.staged:
        errors.extend(check_staged_debris())

    if errors:
        print("ARCHITECTURE INVARIANT CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OK: Rust workspace firewall (13 crates) + Python SDK acyclic DAG verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
