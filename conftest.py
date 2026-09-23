"""Pytest configuration for the CPU backend.

Collects the lit-style `.mlir` tests in `test/` as pytest items, using
triton-ext's collector (see `triton-ext/conftest.py`): each `// RUN:` line is
run as a shell pipeline with `%s`, `%filecheck` and bare `<name>.py` driver
scripts substituted. triton-ext's own `conftest.py` cannot be loaded as-is
because it prunes collection to triton-ext's extension directories, so only
its collector classes are reused here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent


def _load_triton_ext_conftest():
    path = _REPO_ROOT / "triton-ext" / "conftest.py"
    spec = importlib.util.spec_from_file_location("triton_ext_conftest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_triton_ext = _load_triton_ext_conftest()


def pytest_collect_file(parent, file_path):
    path = Path(file_path)
    if path.suffix == ".mlir":
        return _triton_ext.MlirFile.from_parent(parent, path=file_path)
    return None
