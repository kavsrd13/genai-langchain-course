"""Shared notebook execution helper for pytest lab checks.

Loads a Jupyter notebook, executes its code cells in order (skipping the final
``Check your work`` pytest cell so checks never recurse), and caches the resulting
namespace per notebook path for fast multi-test assertions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
import nbformat

matplotlib.use("Agg")

COURSE_ROOT = Path(__file__).resolve().parent.parent
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

_NAMESPACE_CACHE: dict[str, dict[str, Any]] = {}


def resolve_lab_notebook(default_filename: str) -> Path:
    """Resolve the target notebook from ``LAB_NOTEBOOK_PATH`` or default to ``labs/solutions/<name>``."""
    override = os.getenv("LAB_NOTEBOOK_PATH", "").strip()
    if override:
        p = Path(override)
        if p.exists():
            return p
    return COURSE_ROOT / "labs" / "solutions" / default_filename


def load_lab_namespace(default_filename: str) -> dict[str, Any]:
    """Execute code cells of ``default_filename`` (excluding pytest cells) and return its namespace."""
    nb_path = resolve_lab_notebook(default_filename)
    key = str(nb_path.resolve())
    if key in _NAMESPACE_CACHE:
        return _NAMESPACE_CACHE[key]

    nb = nbformat.read(nb_path, as_version=4)
    ns: dict[str, Any] = {"__name__": "__main__", "COURSE_ROOT": COURSE_ROOT}
    old_cwd = Path.cwd()
    os.chdir(nb_path.parent)
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            src = cell.source or ""
            # Skip the self-check cell to prevent recursive pytest invocation
            if "pytest" in src or "LAB_NOTEBOOK_PATH" in src:
                continue
            # Strip IPython magic lines if a student added any
            cleaned_lines = [
                line for line in src.splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            code = "\n".join(cleaned_lines)
            if code.strip():
                exec(compile(code, f"{nb_path.name}", "exec"), ns)
    finally:
        os.chdir(old_cwd)

    _NAMESPACE_CACHE[key] = ns
    return ns
