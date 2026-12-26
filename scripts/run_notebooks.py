"""Execute Jupyter notebooks via nbclient and optionally export cached text outputs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

COURSE_ROOT = Path(__file__).resolve().parent.parent


def extract_text_output(nb: nbformat.NotebookNode) -> str:
    """Extract cell code + text outputs into a plain-text fallback file for instructors."""
    lines: list[str] = []
    for idx, cell in enumerate(nb.cells, start=1):
        if cell.cell_type == "markdown":
            first_line = (cell.source or "").splitlines()[0] if cell.source else ""
            if first_line.startswith("#"):
                lines.append(f"\n=== {first_line} ===")
            continue
        if cell.cell_type != "code":
            continue
        outputs = cell.get("outputs", [])
        if not outputs:
            continue
        lines.append(f"\n--- Cell {idx} Output ---")
        for out in outputs:
            otype = out.get("output_type")
            if otype == "stream":
                lines.append(out.get("text", "").rstrip())
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "text/plain" in data:
                    lines.append(str(data["text/plain"]).rstrip())
                if "image/png" in data:
                    lines.append("[Rendered matplotlib figure / chart]")
            elif otype == "error":
                lines.append(f"ERROR: {out.get('ename')}: {out.get('evalue')}")
    return "\n".join(lines).strip() + "\n"


def run_notebook(nb_path: Path, write_cached: bool = False, timeout: int = 180) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    os.environ["MPLBACKEND"] = "Agg"
    client.execute()
    nbformat.write(nb, nb_path)

    if write_cached and "demos" in nb_path.parts:
        cached_dir = nb_path.parent / "cached_outputs"
        cached_dir.mkdir(parents=True, exist_ok=True)
        cached_file = cached_dir / f"{nb_path.stem}.txt"
        cached_file.write_text(extract_text_output(nb), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Glob patterns relative to course root")
    parser.add_argument("--cache", action="store_true", help="Write cached_outputs/*.txt for demos")
    args = parser.parse_args()

    paths: list[Path] = []
    for pat in args.patterns:
        paths.extend(sorted(COURSE_ROOT.glob(pat)))
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique_paths = [p for p in paths if not (p in seen or seen.add(p))]

    if not unique_paths:
        print("No notebooks matched:", args.patterns)
        return 1

    for p in unique_paths:
        rel = p.relative_to(COURSE_ROOT)
        print(f"Running {rel} ...", flush=True)
        run_notebook(p, write_cached=args.cache)
        print(f"  OK: {rel}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
