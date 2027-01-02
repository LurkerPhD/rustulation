#!/usr/bin/env python3
"""Auto-generates and drift-checks `docs/PLUGIN_INDEX.md` from live workspace crates.

Usage:
  python3 scripts/gen_plugin_index.py          # Regenerate docs/PLUGIN_INDEX.md
  python3 scripts/gen_plugin_index.py --check  # Fail (exit 1) if docs/PLUGIN_INDEX.md is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _layer_gate_common import (  # noqa: E402
    LAYER_DIRS,
    discover_all_layered_crates,
    parse_dependencies_section,
)

INDEX_PATH = REPO_ROOT / "docs" / "PLUGIN_INDEX.md"

LAYER_TITLES: dict[int, str] = {
    1: "L1 · Foundation Protocol (`crates/l1-foundation/`)",
    2: "L2 · Pure Math, Solvers & Spatial Transfer (`crates/l2-math/`)",
    3: "L3 · Mesh-Free Physics, Materials & Interface Laws (`crates/l3-physics/`)",
    4: "L4 · Numerical Methods, Domain IR & IO (`crates/l4-methods/`)",
    5: "L5 · Applications, SDK, MCP & Visualization (`crates/l5-apps/`)",
}

PUB_MOD_RE = re.compile(r"^\s*pub\s+mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.MULTILINE)
OP_CONST_RE = re.compile(
    r'pub\s+const\s+(OP_[A-Z0-9_]+|OPTIM_[A-Z0-9_]+_ID)\s*:\s*&str\s*=\s*"([^"]+)"\s*;'
)
WORKFLOW_OP_IMPL_RE = re.compile(
    r"impl\s+(?:[A-Za-z0-9_]+::)*WorkflowOperator\s+for\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{[^}]{0,1200}?fn\s+op_id\s*\(\s*&self\s*\)\s*->\s*&(?:'static\s+)?str\s*\{\s*(?:\"([^\"]+)\"|(?:[A-Za-z0-9_]+::)*([A-Z0-9_]+))\s*\}",
    re.DOTALL,
)
MAT_ID_RE = re.compile(r'"(mat\.[a-z0-9_.-]+)"')


def strip_cfg_test_tail(src: str) -> str:
    """Drops trailing `#[cfg(test)]` module section so test-only dummy IDs are excluded."""
    idx = src.find("#[cfg(test)]")
    return src[:idx] if idx != -1 else src


def extract_crate_summary(crate_dir: Path) -> str:
    """Extracts the first non-empty `//!` doc sentence from `src/lib.rs` (or `src/main.rs`)."""
    for entry in (crate_dir / "src" / "lib.rs", crate_dir / "src" / "main.rs"):
        if not entry.is_file():
            continue
        lines: list[str] = []
        for raw in entry.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s.startswith("//!"):
                text = s[3:].strip()
                if not text or text.startswith("#"):
                    if lines:
                        break
                    continue
                lines.append(text)
            elif lines:
                break
            elif s and not s.startswith("#!"):
                break
        if lines:
            joined = " ".join(lines).replace("|", "\\|")
            return joined[:180] + ("…" if len(joined) > 180 else "")
    return "—"


def extract_pub_modules(crate_dir: Path) -> list[str]:
    lib_rs = crate_dir / "src" / "lib.rs"
    if not lib_rs.is_file():
        return []
    mods = PUB_MOD_RE.findall(strip_cfg_test_tail(lib_rs.read_text(encoding="utf-8")))
    return sorted(dict.fromkeys(mods))


def discover_operators(all_crates: dict[str, tuple[int, Path]]) -> list[tuple[str, str, int, str, str]]:
    """Returns sorted `(op_id, impl_struct, layer, crate_name, rel_path)` tuples for every
    actual `impl WorkflowOperator for ...` across all L1-L5 crates.
    """
    seen: dict[tuple[str, str], tuple[str, str, int, str, str]] = {}
    for crate_name, (layer, crate_dir) in sorted(all_crates.items()):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        # Collect OP_* / OPTIM_*_ID constants only to resolve `fn op_id(&self) { CONST_NAME }`.
        # Constants without an actual `impl WorkflowOperator` are never emitted.
        const_map: dict[str, str] = {}
        files_text: list[tuple[str, str]] = []
        for rs_file in sorted(src_dir.rglob("*.rs")):
            text = strip_cfg_test_tail(rs_file.read_text(encoding="utf-8"))
            rel = rs_file.relative_to(REPO_ROOT).as_posix()
            files_text.append((rel, text))
            for cname, cid in OP_CONST_RE.findall(text):
                const_map[cname] = cid

        for rel, text in files_text:
            for struct_name, lit_id, const_id in WORKFLOW_OP_IMPL_RE.findall(text):
                op_id = lit_id or const_map.get(const_id, "")
                if not op_id:
                    continue
                seen[(crate_name, op_id)] = (op_id, struct_name, layer, crate_name, rel)

    ops = list(seen.values())
    ops.sort(key=lambda r: (r[2], r[3], r[0]))
    return ops


def discover_material_ids(all_crates: dict[str, tuple[int, Path]]) -> list[str]:
    mat_ids: set[str] = set()
    if "plugin-materials" in all_crates:
        src_dir = all_crates["plugin-materials"][1] / "src"
        for rs_file in sorted(src_dir.rglob("*.rs")):
            text = strip_cfg_test_tail(rs_file.read_text(encoding="utf-8"))
            for mid in MAT_ID_RE.findall(text):
                if mid != "mat.unknown":
                    mat_ids.add(mid)
    return sorted(mat_ids)


def generate_markdown() -> str:
    all_crates = discover_all_layered_crates()
    ops = discover_operators(all_crates)
    mat_ids = discover_material_ids(all_crates)

    lines: list[str] = [
        "# Rustulation Plugin & Capability Index (`docs/PLUGIN_INDEX.md`)",
        "",
        "> **AUTO-GENERATED — DO NOT EDIT BY HAND.**",
        "> Regenerate with `python3 scripts/gen_plugin_index.py`. Checked for zero drift by `scripts/check_arch_invariants.py` (`.githooks/pre-commit` & `.githooks/pre-push`).",
        ">",
        "> **Rule for Agents & Contributors:** Before implementing any solver, constitutive law, contact/interface law, spatial transfer, micro-operator, or numerical method, check this index first and reuse the lowest valid layer (`L1 → L4`) instead of duplicating logic.",
        "",
        "## Quick Reuse Guide (Before Writing New Code, Check Here)",
        "",
        "| Need | Reuse Here (Layer / Crate) | Key Entry Points |",
        "| :--- | :--- | :--- |",
        "| Micro-operator pipeline, `StateBag`, `VersionChain`, cancellation, opt-in profiler | **L1** [`kernel`](../crates/l1-foundation/kernel/src/lib.rs) | `OperatorRegistry`, `MicroPipeline`, `StateBag`, `profiler` |",
        "| Sparse CSC algebra, `ReducedSystem`/`SystemPass`, `ExprIR`, `TimeStepper`, spatial field transfer | **L2** [`kits`](../crates/l2-math/kits/src/lib.rs) | `CscMatrix`, `ReducedSystem`, `expr`, `time`, `transfer` |",
        "| Direct/Krylov/AMG/GPU/MPI linear solvers, eigensolvers, nonlinear Newton, optimization (`L-BFGS-B`/`MMA`) | **L2** [`plugin-solvers`](../crates/l2-math/plugin-solvers/src/lib.rs) | `faer_llt`, `faer_lu`, `krylov`, `amg`, `eigen`, `nonlinear`, `optim`, `vulkan_gpu`, `mpi_comm` |",
        "| Stress/strain Voigt tensors, `MaterialSpec`, **mesh-free Contact/Friction/CZM interface laws** | **L3** [`continuum`](../crates/l3-physics/continuum/src/lib.rs) | `Stress`, `EngineeringStrain`, `interface` (`Signorini`, `Coulomb`, `Uzawa`, `BilinearCohesiveLaw`) |",
        "| Bulk constitutive models (Elastic, Anisotropic, J2, Drucker–Prager, Hyperelastic, Viscoelastic, Creep, C-ABI `.so`) | **L3** [`plugin-materials`](../crates/l3-physics/plugin-materials/src/lib.rs) | " + ", ".join(f"`{m}`" for m in mat_ids) + " |",
        "| FEM assembly, element kernels, NTS & Dual-Mortar contact kinematics, `*TIE` | **L4** [`plugin-fem`](../crates/l4-methods/plugin-fem/src/lib.rs) | `assembly`, `contact`, `mortar_contact`, `tie`, `elements`, `thermal` |",
        "| 2D/3D XFEM fracture, Level-Set, M-integral SIFs, crack-face contact & Wing Crack growth | **L4** [`plugin-xfem`](../crates/l4-methods/plugin-xfem/src/lib.rs) | `solver`, `xfem3d`, `solver3d_general`, `propagation3d`, `contact2d`, `contact3d` |",
        "| Standalone non-FEM PDE/particle methods (strictly horizontally isolated from FEM) | **L4** `plugin-fvm` / `plugin-fdm` / `plugin-mpm` | Cell-centered FVM, Finite-Difference PDEs, Explicit APIC-MPM (2D/3D) |",
        "| Mesh/Case IR, `.bdf`/`.inp` deck parsers, VTU/XDMF/SQLite IO, `SnapshotTree` session | **L4** `fem-ir` / `deck` / `plugin-io` / `control` | `MeshIR`, `CaseIR`, `ControlSession`, `SnapshotTree` |",
        "| Interactive WebGL / VTU / VTP visualization, PyTorch-style Python SDK (`sol101..112`), MCP server | **L5** `plugin-viz` / `py-sdk` / `mcp` / `plugin-tui` | `rustulation` Python package, MCP read-only failure diagnosis, WebGL scene exporter |",
        "",
        "## 5-Layer Crate & Module Inventory",
        "",
    ]

    for layer_num in sorted(LAYER_DIRS.keys()):
        lines.append(f"### {LAYER_TITLES[layer_num]}")
        lines.append("")
        lines.append("| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        layer_crates = [
            (name, path)
            for name, (ln, path) in sorted(all_crates.items())
            if ln == layer_num
        ]
        for crate_name, crate_dir in layer_crates:
            rel_dir = crate_dir.relative_to(REPO_ROOT).as_posix()
            deps = parse_dependencies_section((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
            ws_deps = sorted(d for d in deps if d in all_crates)
            deps_str = ", ".join(f"`{d}`" for d in ws_deps) if ws_deps else "_none_"
            pub_mods = extract_pub_modules(crate_dir)
            mods_str = ", ".join(f"`{m}`" for m in pub_mods) if pub_mods else "_single-file / binary_"
            summary = extract_crate_summary(crate_dir)
            lines.append(
                f"| **`{crate_name}`** | [`{rel_dir}`](../{rel_dir}) | {deps_str} | {mods_str} | {summary} |"
            )
        lines.append("")

    layer_counts: dict[int, int] = {}
    l2_ids: set[str] = set()
    l4_ids: set[str] = set()
    for op_id, _impl_name, layer, _crate_name, _rel in ops:
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        if layer == 2:
            l2_ids.add(op_id)
        elif layer == 4:
            l4_ids.add(op_id)
    unique_ids = {op[0] for op in ops}
    shared_l2_l4 = len(l2_ids & l4_ids)
    breakdown = ", ".join(f"L{ln}: {cnt}" for ln, cnt in sorted(layer_counts.items()))
    summary_line = (
        f"Total discovered `WorkflowOperator` implementations: **{len(ops)}** ({breakdown}; "
        f"**{len(unique_ids)}** unique operator IDs"
        + (
            f" — {shared_l2_l4} pure-L2 math/transfer IDs also have L4 `control` session-aware wrappers)."
            if shared_l2_l4
            else ")."
        )
    )

    lines.extend(
        [
            "## Registered Micro-Operators (`WorkflowOperator` across L1–L5)",
            "",
            summary_line,
            "",
            "| Operator ID | Implementation | Layer / Crate | Source |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for op_id, impl_name, layer, crate_name, rel in ops:
        lines.append(
            f"| `{op_id}` | `{impl_name}` | L{layer} `{crate_name}` | [`{rel}`](../{rel}) |"
        )
    lines.append("")

    return "\n".join(lines)


def check_index_up_to_date() -> list[str]:
    expected = generate_markdown()
    if not INDEX_PATH.is_file():
        return [
            "[plugin-index] Missing `docs/PLUGIN_INDEX.md`. Run `python3 scripts/gen_plugin_index.py`."
        ]
    actual = INDEX_PATH.read_text(encoding="utf-8")
    if actual != expected:
        return [
            "[plugin-index] `docs/PLUGIN_INDEX.md` is out of date with workspace crates/modules/operators. "
            "Run `python3 scripts/gen_plugin_index.py` and stage the updated file."
        ]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify docs/PLUGIN_INDEX.md.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify docs/PLUGIN_INDEX.md matches current workspace without modifying it.",
    )
    args = parser.parse_args()

    if args.check:
        errs = check_index_up_to_date()
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            return 1
        print("OK [plugin-index]: docs/PLUGIN_INDEX.md is up to date.")
        return 0

    content = generate_markdown()
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(content, encoding="utf-8")
    print(f"GENERATED: {INDEX_PATH.relative_to(REPO_ROOT)} ({len(content.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
