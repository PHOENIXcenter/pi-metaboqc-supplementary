"""Run an independent workflow comparison from the three submission notebooks."""
import argparse
import os
from pathlib import Path
import re

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

SECTION = Path(__file__).resolve().parents[1]
RUNS = SECTION / "outputs" / "runs"
STAGES = (
    ("W", "run_metaboqc_notame_pmp_workflows.ipynb", "metaboqc"),
    ("C", "run_pcpfm_py312_workflow.ipynb", "pcpfm_py312"),
    ("G", "summarize_workflow_comparison.ipynb", "metaboqc"),
)


def prepare(filename, kernel, name):
    """Keep the source and its replay outputs untouched on disk."""
    notebook = nbformat.read(SECTION / filename, as_version=4)
    if notebook.metadata.kernelspec.name != kernel:
        raise ValueError(f"Expected the {kernel} kernel in {filename}")
    changes = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
        cell.source, count = re.subn(
            r"(?m)^RUN_NAME = None(?=[ \t]*(?:#|$))", f"RUN_NAME = {name!r}", cell.source
        )
        changes += count
        compile(cell.source, filename, "exec")
    if changes != 1:
        raise ValueError(f"Expected exactly one default RUN_NAME in {filename}")
    nbformat.validate(notebook)
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="Unused folder name under outputs/runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Start the full fit and report")
    mode.add_argument("--dry-run", action="store_true", help="Check the plan only (default)")
    args = parser.parse_args()
    name = args.run_name
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name)
            or name.lower() in {"archive", "current", "portable", "full_workflow_comparison-demo"}
            or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", name)):
        parser.error("Use a new run name starting with a letter or digit, e.g. plasma-01.")
    run = RUNS / name
    if run.resolve() != run or os.path.lexists(run):
        parser.error(f"Expected an unused local directory under outputs/runs. Refusing {run}")
    source = SECTION.parent / "data/processed/pi-metaboqc"
    for path in (source / "project_intensity.csv", source / "project_meta.csv",
                 SECTION / "inputs/Table_S7.csv", SECTION.parent / "study_runtime/execution.py"):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    kernels = KernelSpecManager()
    plan = []
    print(f"RUN_NAME = {name!r} -> {run}", flush=True)
    for stage, filename, kernel in STAGES:
        kernels.get_kernel_spec(kernel)
        plan.append((stage, filename, kernel, prepare(filename, kernel, name)))
        print(f"{stage}  {kernel}  {filename}", flush=True)
    if not args.execute:
        print("Dry run passed. No kernels started or results written.")
        return

    # Reserve an empty directory. The primary notebook requires it to be empty.
    run.mkdir(parents=True, exist_ok=False)
    destination = run / "notebooks"
    for stage, filename, kernel, notebook in plan:
        print(f"Starting {stage} in {kernel}", flush=True)
        client = NotebookClient(notebook, kernel_name=kernel, timeout=None,
                                allow_errors=False, force_raise_errors=True)
        try:
            client.execute(cwd=str(SECTION))
        finally:
            # Preserve the partial notebook on failure and let the exception stop the run.
            destination.mkdir(exist_ok=True)
            with (destination / filename).open("x", encoding="utf-8") as stream:
                nbformat.write(notebook, stream)
        print(f"Finished {stage} -> {destination / filename}", flush=True)


if __name__ == "__main__":
    main()
