"""Utilities for creating clean nbformat v4 Jupyter notebooks for demos and labs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import nbformat as nbf


def make_notebook(cells: Sequence[tuple[str, str]]) -> nbf.NotebookNode:
    """Create a Jupyter NotebookNode from a list of ``(cell_type, source)`` tuples."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.11",
    }
    nb_cells = []
    for cell_type, src in cells:
        clean_src = src.strip("\n")
        if cell_type == "markdown":
            nb_cells.append(nbf.v4.new_markdown_cell(clean_src))
        elif cell_type == "code":
            nb_cells.append(nbf.v4.new_code_cell(clean_src))
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}")
    nb["cells"] = nb_cells
    return nb


def save_notebook(path: Path, cells: Sequence[tuple[str, str]]) -> Path:
    """Write a notebook to ``path``, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cell_list = list(cells)
    if "labs" in path.parts and len(cell_list) >= 2 and "Step 0:" not in cell_list[1][1]:
        try:
            course_root = next(p for p in path.parents if (p / "common").is_dir())
            rel_nb = path.relative_to(course_root).as_posix()
        except StopIteration:
            rel_nb = path.name
        cell_list.insert(1, ("markdown", student_step0_markdown(rel_nb)))
    nb = make_notebook(cell_list)
    nbf.write(nb, path)
    return path


BOOTSTRAP_CODE = '''import sys
from pathlib import Path

# Locate course root so `from common...` works from any notebook subfolder
_cwd = Path.cwd().resolve()
COURSE_ROOT = next((p for p in [_cwd, *_cwd.parents] if (p / "common").is_dir()), _cwd)
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))
print(f"Course root: {COURSE_ROOT}")'''


def student_step0_markdown(rel_nb_path: str) -> str:
    """Return a beginner-friendly Step 0 setup guide for students starting from scratch."""
    return f"""### Step 0: First-Time Setup (Do This Once Before Running Any Cells)

If you have not downloaded the course repository yet, open a terminal (**PowerShell** on Windows or **Terminal** on macOS/Linux) and run these commands from scratch:

```bash
# 1. Clone the repository from GitHub and enter the folder
git clone https://github.com/kavsrd13/genai-langchain-course.git
cd genai-langchain-course

# 2. Create and activate a Python 3.11+ virtual environment
# Windows PowerShell:
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
# macOS / Linux:
# python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies and create your local .env config
pip install -r requirements.txt
cp .env.example .env      # On Windows Command Prompt use: copy .env.example .env

# 4. Generate synthetic datasets & verify your environment
python data/generate_data.py
python setup_check.py
```

**Working on this exercise:**
1. Open `{rel_nb_path}` in **VS Code** (select the `.venv` Python kernel) or launch **JupyterLab** (`jupyter lab {rel_nb_path}`).
2. Run each cell top-to-bottom (`Shift + Enter`) and complete every `# TODO` block.
3. **Save the notebook (`Ctrl+S` / `Cmd+S`)** before running the final **Check your work** cell at the bottom!
> **No API key yet?** Leave `PROVIDER=demo` in `.env` — every lab, agent, and RAG pipeline runs 100% offline with zero cost."""


def lab_check_cell(lab_id: str, rel_nb_path: str) -> str:
    """Return a clean self-check cell that invokes pytest from COURSE_ROOT."""
    return f'''# Check your work! Save the notebook (Ctrl+S) before running this cell.
import os
import subprocess
import sys

env = os.environ.copy()
env["LAB_NOTEBOOK_PATH"] = str(COURSE_ROOT / "{rel_nb_path}")
res = subprocess.run(
    [sys.executable, "-m", "pytest", str(COURSE_ROOT / "checks" / "test_{lab_id}.py"), "-v"],
    cwd=str(COURSE_ROOT),
    env=env,
    capture_output=True,
    text=True,
)
print(res.stdout)
if res.stderr:
    print(res.stderr)
assert res.returncode == 0, "Some checks failed — review the pytest output above!"'''
