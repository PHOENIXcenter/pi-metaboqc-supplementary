"""Check embedded figures or replay the reporting path in fresh kernels."""
import argparse
import ast
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import tempfile

ROOT = Path(__file__).resolve().parent
BOOKS = {
    "I": ("07_upstream_compatibility/inspect_upstream_exports", ""),
    "P": ("02_case_studies/reproduce_plasma_stages", "S1ABC F2A S2A S3A S3B S3C S1DEF F2B S2B S5A S5B S5C S7A S7B F2C S2C S2D S6A S6B S6C S8A S8BC S8DE"),
    "M": ("03_imputation_and_missingness_validation/validate_imputation", "S4AB S4C"),
    "H": ("05_internal_standard_validation/validate_heldout_internal_standards", ""),
    "B": ("01_python_r_comparison/compare_stage_backends", "F3Ac F3Bc F3Ai F3Bi F3An"),
    "W": ("06_workflow_comparison/run_metaboqc_notame_pmp_workflows", ""),
    "C": ("06_workflow_comparison/run_pcpfm_py312_workflow", ""),
    "G": ("06_workflow_comparison/summarize_workflow_comparison", "F4A F4B F4C"),
    "F": ("04_st002251_reanalysis/reanalyze_st002251_features", "S9A S9B S9C"),
    "E": ("02_case_studies/run_case_studies", ""),
    "S": ("02_case_studies/summarize_case_studies", ""),
}
GUARDS = {
    "I": {"RUN_MODE": "read_saved"},
    "E": {"RUN_ID": None, "SELECTED_CASES": ()},
    "H": {"RUN_MODE": "read_only"},
    "S": {"RUN_ID": None},
    **{tag: {"RUN_NAME": None} for tag in "WCG"},
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf-8") as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def check_book(book, key, executed=True, guard=True):
    expected = BOOKS[key][1].split()
    controls = GUARDS.get(key, {}) if guard else {}
    seen, panels = set(), []
    code = [c for c in book.cells if c.cell_type == "code" and c.source.strip()]
    for c in code:
        tree = ast.parse(c.source)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in controls:
                        if ast.literal_eval(node.value) != controls[target.id]:
                            raise ValueError(f"{key} needs its reporting default for {target.id}")
                        seen.add(target.id)
        if executed and (c.execution_count is None or any(o.output_type=="error" for o in c.outputs)):
            raise RuntimeError(f"{key} has an unexecuted or failed cell: {c.source[:80]}")
        label = c.metadata.get("paper_panel")
        if label:
            panels.append(label)
            if executed and not any(o.get("data", {}).get(m) for o in c.outputs
                                    for m in ("image/png","image/svg+xml","image/jpeg")):
                raise ValueError(f"No embedded figure at {label}")
    if panels != expected or set(controls) != seen or not code:
        raise RuntimeError(f"Unexpected cells in {key}, panels={panels}, controls={seen}")
    return dict(code_cells=len(code), panels=panels)


def replay(key, execute=False, setup=None, destination=None):
    import nbformat
    file = ROOT / (BOOKS[key][0] + ".ipynb")
    book = nbformat.read(file, as_version=4)
    nbformat.validate(book)
    kernel = "pcpfm_py312" if key == "C" else "metaboqc"
    if execute:
        from nbclient import NotebookClient
        check_book(book, key, executed=False)
        if setup:
            if not destination:
                raise ValueError("Parameterized runs need a separate notebook path")
            setup(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
                cell.metadata.pop("execution", None)
        NotebookClient(book, kernel_name=kernel, timeout=3600, allow_errors=False,
                       resources={"metadata":{"path":str(file.parent)}}).execute()
    info = check_book(book, key, guard=not setup)
    if execute:
        nbformat.validate(book)
        save(destination or file, nbformat.writes(book))
    return dict(notebook=file.name, kernel=kernel, **info)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-only", action="store_true", help="Check saved cells and images without running kernels")
    group.add_argument("--execute", action="store_true", help="Refresh the selected reporting notebooks after validation")
    ap.add_argument("--only", nargs="+", choices=BOOKS)
    ap.add_argument("--status", type=Path)
    args = ap.parse_args()
    keys = args.only or list(BOOKS)
    if len(set(keys)) != len(keys):
        ap.error("Select each notebook once")
    results = {}
    for key in keys:
        try:
            results[key] = dict(status="ok", **replay(key, execute=args.execute))
            print(key, results[key]["notebook"], len(results[key]["panels"]), flush=True)
        except Exception as exc:
            results[key] = dict(status="error", error=str(exc))
            raise
        finally:
            if args.status:
                save(args.status, json.dumps(dict(reexecuted=args.execute,
                     checked_utc=datetime.now(timezone.utc).isoformat(), books=results),
                     ensure_ascii=False, indent=2))
    print("Validated", len(results), "notebooks and", sum(len(r["panels"]) for r in results.values()), "inline panels.")


if __name__ == "__main__":
    main()
