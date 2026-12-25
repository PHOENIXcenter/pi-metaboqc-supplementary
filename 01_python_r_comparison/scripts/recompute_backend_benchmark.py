"""Run a fresh, isolated Python/R benchmark, or one QRILC recovery pair for a smoke test."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

SCRIPTS = Path(__file__).resolve().parent
SECTION = SCRIPTS.parent
sys.path.insert(0, str(SECTION.parent))
from study_runtime.execution import StudyRun, resolve_workers
from study_runtime.file_identity import file_sha256
from current_stage_inputs import ANNOTATIONS, CURRENT


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class FreshRun:
    """A single writer owns a new folder. Failed fits stay there for inspection."""

    def __init__(self, run_id):
        self.run_id = StudyRun("recompute", run_id).run_id
        if self.run_id.casefold() == "current":
            raise ValueError("The current reference is read-only. Choose a new --run-id.")
        self.folder = SECTION / "outputs" / self.run_id
        self.folder.mkdir(parents=True, exist_ok=False)
        self.completed = []

    def task(self, section, name, *, identity, produce, required):
        target = self.folder / name
        if section != SECTION.name or target.resolve().parent != self.folder.resolve():
            raise ValueError(f"Invalid task destination {target}")
        target.mkdir()
        print(f"Computing {name}", flush=True)
        start = perf_counter()
        produce(target)
        files = {f.relative_to(target).as_posix(): file_sha256(f) for f in sorted(target.rglob("*")) if f.is_file()}
        missing = set(required).difference(files)
        if missing:
            raise FileNotFoundError(f"{name} missing {sorted(missing)}")
        manifest = target / "experiment_manifest.json"
        write_json(manifest, dict(section=section, task=name, run_id=self.run_id, requested_id=self.run_id,
                                  identity=identity, files=files, required=required,
                                  created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=perf_counter()-start))
        self.completed.append({"task": name, "manifest_sha256": file_sha256(manifest)})
        return target


def validate_smoke(pair, run):
    import numpy as np
    import pandas as pd
    from stage_comparison_metrics import read_input
    from imputation_output_agreement import _verified_holdouts, _verified_matrix
    from types import SimpleNamespace

    inputs = run.folder / "inputs"
    params = json.loads((inputs / "context/pipeline_parameters.json").read_text(encoding="utf-8"))
    frame, _ = read_input(inputs / "imputation_input.csv", params["Dataset"])
    observed = np.isfinite(frame.to_numpy()) & (frame.to_numpy() > 0)
    counts = {}
    masks = []
    for backend in ("python", "r"):
        folder = pair / backend
        row = SimpleNamespace(path=folder / "output.csv.gz", holdout_path=folder / "holdouts.csv.gz")
        matrix = _verified_matrix(SECTION, row, frame)
        held, mask = _verified_holdouts(SECTION, row, frame, observed, matrix)
        masks.append(mask)
        counts[backend] = int(np.isfinite(held.prediction_log2p1).sum())
    if not np.array_equal(*masks) or int(masks[0].sum()) != 5408 or set(counts.values()) != {5408}:
        raise ValueError("The Python and R predictions must cover the same 5408 measured positions.")
    return counts


def summarize(run, annotations):
    import pandas as pd
    from summarize_backend_benchmark import main as build_tables

    table_dir = run.folder / "stage_backend_comparison"
    frames = [pd.read_csv(table_dir / f"{stage}_timing.csv").assign(stage=stage)
              for stage in ("correction", "imputation", "normalization")]
    timing = pd.concat(frames, ignore_index=True)
    groups = timing.groupby(["stage", "method", "seed", "phase"]).backend.agg(list)
    if (len(groups) != 95 or not groups.map(lambda x: sorted(x) == ["python", "r"]).all()
            or timing.phase.value_counts().to_dict() != {"full": 160, "recovery": 30}):
        raise ValueError("Expected 190 backend records across 80 Full and 15 recovery pairs.")
    args = []
    for key in ("correction", "imputation", "normalization", "output"):
        args.extend([f"--{key}-run-id", run.run_id])
    build_tables([*args, "--annotations", str(annotations)])
    return {p.name: file_sha256(p) for p in sorted((run.folder / "publication").glob("*.csv"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Unused directory name under section 01 outputs")
    parser.add_argument("--inputs", type=Path, default=CURRENT, help="Registered three-stage tutorial handoff")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS, help="Matching serialized stage datasets")
    parser.add_argument("--jobs", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Fit just the QRILC recovery pair for seed 123")
    mode.add_argument("--full", action="store_true", help="Run 95 pairs, seven upstream checks and publication tables")
    args = parser.parse_args(argv)
    run = FreshRun(args.run_id)
    start = perf_counter()
    state = dict(run_id=run.run_id, mode="smoke" if args.smoke else "full", status="running",
                 requested_jobs=args.jobs, completed=run.completed,
                 started_utc=datetime.now(timezone.utc).isoformat())
    marker = run.folder / "run_status.json"
    write_json(marker, state)
    try:
        from stage_backend_comparison import SEEDS, run_backend_comparison
        state["effective_jobs"] = resolve_workers(args.jobs)
        state["seeds"] = [123] if args.smoke else list(SEEDS)
        result = run_backend_comparison(run, n_jobs=args.jobs, smoke=args.smoke,
                                        source=args.inputs.resolve(), annotations=args.annotations.resolve())
        if args.smoke:
            state["measured_predictions"] = validate_smoke(result, run)
        else:
            state["publication_sha256"] = summarize(run, args.annotations.resolve())
        state["input_manifest_sha256"] = file_sha256(run.folder / "inputs/input_manifest.json")
        state["status"] = "ok"
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        state["elapsed_seconds"] = perf_counter() - start
        write_json(marker, state)
    print(f"Completed {run.folder.relative_to(SECTION)}")


if __name__ == "__main__":
    main()
