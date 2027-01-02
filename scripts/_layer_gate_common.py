"""Shared pure-stdlib helpers for per-layer Rustulation hard gates (`crates/l{1..5}-*/gate.py`)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - fallback for Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]

LAYER_DIRS: dict[int, str] = {
    1: "l1-foundation",
    2: "l2-math",
    3: "l3-physics",
    4: "l4-methods",
    5: "l5-apps",
}

_DEP_SECTIONS = ("dependencies", "dev-dependencies", "build-dependencies")
_DEP_HEADER_RE = re.compile(
    r"^\[(?:target\.[^]]+\.)?(?:dependencies|dev-dependencies|build-dependencies)\]$"
)


def _collect_dep_table(table: Any, out: set[str]) -> None:
    if not isinstance(table, dict):
        return
    for key, spec in table.items():
        if isinstance(key, str) and key:
            out.add(key)
        if isinstance(spec, dict):
            pkg = spec.get("package")
            if isinstance(pkg, str) and pkg:
                out.add(pkg)


def parse_dependencies_section(
    toml_text: str,
    *,
    include_dev: bool = True,
    include_build: bool = True,
) -> set[str]:
    """Parses Cargo dependencies across `[dependencies]`, `[dev-dependencies]`,
    `[build-dependencies]`, and all `[target.*.{dependencies,dev-dependencies,build-dependencies}]`
    tables using stdlib `tomllib` (with a safe fallback for Python <3.11).
    """
    sections = ["dependencies"]
    if include_dev:
        sections.append("dev-dependencies")
    if include_build:
        sections.append("build-dependencies")

    if tomllib is not None:
        data = tomllib.loads(toml_text)
        deps: set[str] = set()
        for sec in sections:
            _collect_dep_table(data.get(sec), deps)
        targets = data.get("target")
        if isinstance(targets, dict):
            for target_tbl in targets.values():
                if isinstance(target_tbl, dict):
                    for sec in sections:
                        _collect_dep_table(target_tbl.get(sec), deps)
        return deps

    # Fallback scanner for Python <3.11 without tomli
    deps = set()
    in_deps = False
    for raw in toml_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            in_deps = bool(_DEP_HEADER_RE.match(line)) and any(
                line.endswith(f"{sec}]") for sec in sections
            )
            continue
        if in_deps and "=" in line:
            deps.add(line.split("=", 1)[0].strip().strip('"'))
            m_pkg = re.search(r'\bpackage\s*=\s*"([^"]+)"', line)
            if m_pkg:
                deps.add(m_pkg.group(1))
    return deps


def parse_package_name(toml_text: str) -> str:
    if tomllib is not None:
        data = tomllib.loads(toml_text)
        pkg = data.get("package")
        if isinstance(pkg, dict) and isinstance(pkg.get("name"), str):
            return pkg["name"]
        raise ValueError("Missing [package] name in Cargo.toml")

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


def discover_all_layered_crates() -> dict[str, tuple[int, Path]]:
    crates: dict[str, tuple[int, Path]] = {}
    for layer_num, dir_name in LAYER_DIRS.items():
        layer_root = REPO_ROOT / "crates" / dir_name
        if not layer_root.is_dir():
            continue
        for sub in sorted(layer_root.iterdir()):
            if not sub.is_dir():
                continue
            toml_path = sub / "Cargo.toml"
            if not toml_path.is_file():
                continue
            crates[parse_package_name(toml_path.read_text(encoding="utf-8"))] = (layer_num, sub)
    return crates


def strip_rust_comments(src: str) -> str:
    """Strips `// ...` line comments and `/* ... */` block comments for exact code-token scanning."""
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def scan_forbidden_code_identifiers(
    layer_tag: str,
    crate_dir: Path,
    forbidden_idents: tuple[str, ...],
) -> list[str]:
    errors: list[str] = []
    src_dir = crate_dir / "src"
    if not src_dir.is_dir():
        return errors
    patterns = [(ident, re.compile(rf"\b{re.escape(ident)}\b")) for ident in forbidden_idents]
    for rs_file in sorted(src_dir.rglob("*.rs")):
        code = strip_rust_comments(rs_file.read_text(encoding="utf-8"))
        rel = rs_file.relative_to(REPO_ROOT)
        for ident, pat in patterns:
            if pat.search(code):
                errors.append(f"[{layer_tag}-purity] Forbidden identifier `{ident}` in {rel}")
    return errors


def check_no_upward_deps(layer_num: int, layer_tag: str) -> tuple[list[str], dict[str, Path]]:
    all_crates = discover_all_layered_crates()
    layer_crates = {name: path for name, (ln, path) in all_crates.items() if ln == layer_num}
    errors: list[str] = []

    layer_dir = REPO_ROOT / "crates" / LAYER_DIRS[layer_num]
    agents_md = layer_dir / "AGENTS.md"
    if not agents_md.is_file() or agents_md.stat().st_size < 40:
        errors.append(f"[{layer_tag}-agents] Missing or empty {agents_md.relative_to(REPO_ROOT)}")

    for crate_name, crate_dir in sorted(layer_crates.items()):
        toml_path = crate_dir / "Cargo.toml"
        deps = parse_dependencies_section(toml_path.read_text(encoding="utf-8"))
        for dep in sorted(deps):
            if dep in all_crates:
                dep_layer, _ = all_crates[dep]
                if dep_layer > layer_num:
                    errors.append(
                        f"[{layer_tag}-no-upward] L{layer_num} `{crate_name}` cannot depend upward on L{dep_layer} `{dep}`"
                    )
                elif layer_num == 1:
                    errors.append(
                        f"[{layer_tag}-zero-ws-deps] L1 `{crate_name}` must have ZERO workspace deps, found `{dep}`"
                    )
    return errors, layer_crates


def check_no_sol_rust_modules(layer_tag: str, layer_crates: dict[str, Path]) -> list[str]:
    errors: list[str] = []
    for crate_dir in sorted(layer_crates.values()):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            stem = rs_file.stem.lower()
            if stem.startswith(("sol10", "sol11", "sol_10", "sol_11")):
                errors.append(
                    f"[{layer_tag}-naming] Upper-layer SOL module '{rs_file.relative_to(REPO_ROOT)}' forbidden in Rust `src/`"
                )
    return errors


def report_and_exit(layer_label: str, errors: list[str], crate_count: int) -> int:
    if errors:
        print(f"{layer_label} GATE FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"OK [{layer_label}]: {crate_count} crate(s) passed all layer invariants.")
    return 0
