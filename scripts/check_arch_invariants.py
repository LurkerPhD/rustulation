#!/usr/bin/env python3
"""Top-level orchestrator running EVERY per-layer hard gate (`crates/l{1..5}-*/gate.py`)
plus optional `--staged` debris guard for `.githooks/pre-commit`.

Each layer owns and runs its own standalone gate (`python3 crates/l{k}-*/gate.py`):
- `crates/l1-foundation/gate.py`: zero workspace deps, zero physics/math/mesh/domain-IO terms
- `crates/l2-math/gate.py`: `layer <= 2`, zero physics/continuum/mesh/FEM/FVM/MPM semantics
- `crates/l3-physics/gate.py`: `layer <= 3`, zero mesh/element/DOF/FEM/FVM/MPM semantics
- `crates/l4-methods/gate.py`: `layer <= 4`, horizontal method isolation, facade & SOL-naming rules
- `crates/l5-apps/gate.py`: `mcp` firewall, `plugin-tui` purity, Python SDK acyclic DAG
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _layer_gate_common import LAYER_DIRS  # noqa: E402
from gen_plugin_index import check_index_up_to_date  # noqa: E402


def run_layer_gate(layer_num: int, dir_name: str) -> tuple[list[str], int]:
    gate_path = REPO_ROOT / "crates" / dir_name / "gate.py"
    if not gate_path.is_file():
        return [f"[missing-gate] Missing per-layer gate script: {gate_path.relative_to(REPO_ROOT)}"], 0
    spec = importlib.util.spec_from_file_location(f"layer_gate_l{layer_num}", gate_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check()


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
        if rel.startswith("demos/out/") or rel.endswith(
            (".sqlite", ".sqlite3", ".folded", ".perfetto.json")
        ):
            errors.append(f"[staged-debris] Do not commit generated runtime artifact: {rel}")
        if ".visual-check." in rel or rel.endswith(".delivery.json"):
            errors.append(f"[staged-debris] Do not commit Archify review/sidecar file: {rel}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all 5 per-layer Rustulation hard gates.")
    parser.add_argument("--staged", action="store_true", help="Also verify git staged files for debris.")
    args = parser.parse_args()

    errors: list[str] = []
    total_crates = 0
    for layer_num, dir_name in sorted(LAYER_DIRS.items()):
        l_errs, l_count = run_layer_gate(layer_num, dir_name)
        errors.extend(l_errs)
        total_crates += l_count

    errors.extend(check_index_up_to_date())

    if args.staged:
        errors.extend(check_staged_debris())

    if errors:
        print("ARCHITECTURE INVARIANT CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK: All 5 per-layer hard gates passed ({total_crates} layered crates, 5 AGENTS.md, 5 gate.py) + Python SDK acyclic DAG + PLUGIN_INDEX.md verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
