"""Pytest bootstrap: puts `crates/py-sdk/python` on `sys.path` and loads the freshly built
`crates/py-sdk/target/{debug,release}/lib_rustulation.so` without requiring committed `.so` files.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PY_SDK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_SDK_DIR.parents[2]
PYTHON_SRC = PY_SDK_DIR / "python"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

if "_rustulation" not in sys.modules:
    existing = [
        p
        for p in (
            PY_SDK_DIR / "target" / "release" / "lib_rustulation.so",
            PY_SDK_DIR / "target" / "debug" / "lib_rustulation.so",
            PYTHON_SRC / "rustulation" / "_rustulation.so",
        )
        if p.is_file()
    ]
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in existing:
        spec = importlib.util.spec_from_file_location("_rustulation", candidate)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_rustulation"] = mod
            spec.loader.exec_module(mod)
            break
