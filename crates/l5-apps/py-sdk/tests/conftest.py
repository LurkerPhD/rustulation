"""Pytest bootstrap: puts `crates/l5-apps/py-sdk/python` on `sys.path` and loads the freshly built
native `_rustulation` extension (`lib_rustulation.*` / `_rustulation.*` across `.so`, `.dylib`,
`.pyd`, `.dll`, and `importlib.machinery.EXTENSION_SUFFIXES`) without requiring committed binaries.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

PY_SDK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_SDK_DIR.parents[2]
PYTHON_SRC = PY_SDK_DIR / "python"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

if "_rustulation" not in sys.modules:
    suffixes: list[str] = []
    for suf in (*importlib.machinery.EXTENSION_SUFFIXES, ".so", ".dylib", ".pyd", ".dll"):
        if suf not in suffixes:
            suffixes.append(suf)

    found: dict[Path, Path] = {}
    for directory in (
        PY_SDK_DIR / "target" / "release",
        PY_SDK_DIR / "target" / "debug",
        PYTHON_SRC / "rustulation",
    ):
        if not directory.is_dir():
            continue
        for stem in ("_rustulation", "lib_rustulation"):
            for suf in suffixes:
                direct = directory / f"{stem}{suf}"
                if direct.is_file():
                    found[direct.resolve()] = direct
            for match in sorted(directory.glob(f"{stem}*")):
                if match.is_file() and any(match.name.endswith(suf) for suf in suffixes):
                    found[match.resolve()] = match

    existing = sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in existing:
        spec = importlib.util.spec_from_file_location("_rustulation", candidate)
        if spec is None or spec.loader is None:
            loader = importlib.machinery.ExtensionFileLoader("_rustulation", str(candidate))
            spec = importlib.util.spec_from_file_location("_rustulation", candidate, loader=loader)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_rustulation"] = mod
            spec.loader.exec_module(mod)
            break
