"""Run a copy of the core tutorial without changing its notebook or outputs."""
import argparse
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from study_runtime.execution import StudyRun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--core", type=Path, default=Path(__file__).resolve().parent.parent / "pi-metaboqc")
    parser.add_argument("--kernel", default="metaboqc")
    a = parser.parse_args()
    original = a.core.resolve() / "examples/tutorial.ipynb"
    notebook = nbformat.read(original, as_version=4)
    if sum("EXPORT_PDF = True" in cell.source for cell in notebook.cells) != 1:
        raise ValueError("Check the tutorial export settings before running.")
    run = StudyRun("recompute", a.run_id)
    work = Path(__file__).resolve().parent / ".runs" / run.run_id / "tutorial"
    work.mkdir(parents=True, exist_ok=False)
    os.environ["PIMQC_OUTPUT_DIR"] = str(work / "tutorial_output")
    os.environ.pop("PIMQC_CONFIG", None)
    os.environ["PYTHONPATH"] = str(original.parents[1] / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.source = cell.source.replace("EXPORT_PDF = True", "EXPORT_PDF = False")
    def save_cell(cell, cell_index, **_):
        print("Finished tutorial cell", cell_index, flush=True)
        temp = work / "progress.part"
        nbformat.write(notebook, temp)
        temp.replace(work / "progress.ipynb")
    NotebookClient(notebook, kernel_name=a.kernel, timeout=7200,
                   resources={"metadata":{"path":str(work)}},
                   on_cell_executed=save_cell).execute()
    nbformat.write(notebook, work / "tutorial.ipynb")
    print(work, flush=True)


if __name__ == "__main__":
    main()
