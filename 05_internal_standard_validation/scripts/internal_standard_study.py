"""Compute the two independent experiments for Table S6 in new output folders."""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from study_runtime.case_paths import prepared_cases_root
from study_runtime.execution import resolve_workers, task_identity
from study_runtime.file_identity import file_sha256

SECTION = Path(__file__).resolve().parents[1]
SCRIPTS = SECTION / "scripts"


def _compute(run, name, inputs, settings, produce, required):
    """Keep every successful or interrupted fit separate from the reference tables."""
    from threadpoolctl import threadpool_info, threadpool_limits

    if run.mode != "recompute" or not run.requested_id or run.run_id.casefold() == "current":
        raise ValueError("Fitting requires recompute and a new, non-current RUN_ID.")
    output = SECTION / "outputs" / run.run_id / name
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "experiment_manifest.json"
    info = dict(section=SECTION.name, task=name, run_id=run.run_id, requested_id=run.requested_id,
                created_utc=datetime.now(timezone.utc).isoformat(), required=list(required))
    start = perf_counter()
    try:
        info["identity"] = task_identity([*inputs, Path(__file__)], settings)
        with threadpool_limits(limits=settings["jobs"]):
            produce(output)
            info["thread_pools"] = [
                {k: pool[k] for k in ("internal_api", "num_threads", "prefix")}
                for pool in threadpool_info()
            ]
        info["files"] = {key: file_sha256(output / key) for key in required}
        info["status"] = "ok"
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        info["elapsed_seconds"] = perf_counter() - start
        manifest.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def run_internal_standards(run, *, jobs=1):
    """Fit one global spline and five leave-one-standard-out RUV-III models, then audit."""
    from fit_internal_standard_holdout import STANDARDS, fit_and_audit, save_run
    from summarize_internal_standard_holdout import summarize_holdout, pairwise_changes

    jobs = resolve_workers(jobs)
    source = Path(prepared_cases_root()) / "pi-metaboqc"
    inputs = [source / name for name in ("project_meta.csv", "project_intensity.csv", "pipeline_parameters.toml")]

    def produce(output):
        matrices, metadata, audit, projection, manifest = fit_and_audit(jobs=jobs)
        save_run(matrices, audit, projection, manifest, output)
        summary, by_batch = summarize_holdout(matrices, metadata)
        summary.to_csv(output / "standard_endpoints.csv", index=False)
        by_batch.to_csv(output / "standard_batch_endpoints.csv", index=False)
        pairwise_changes(summary).to_csv(output / "paired_changes.csv", index=False)

    return _compute(
        run, "standard_holdout",
        [*inputs, SCRIPTS / "fit_internal_standard_holdout.py", SCRIPTS / "summarize_internal_standard_holdout.py"],
        {"panel": STANDARDS, "k": 1, "jobs": jobs}, produce,
        ("standard_intensities.csv", "standard_holdout_audit.csv", "factor_projection_support.csv",
         "standard_endpoints.csv", "standard_batch_endpoints.csv", "paired_changes.csv", "run_manifest.json"),
    )


def run_normalization_holdout(run, *, jobs=1, quality_table=None):
    """Fit normalization from measured, quality-filtered pooled QCs before imputation."""
    from normalization_holdout import METHODS, QUALITY_TABLE, STANDARDS, evaluate, measured_qcs

    jobs = resolve_workers(jobs)
    source = QUALITY_TABLE if quality_table is None else Path(quality_table)

    def produce(output):
        frame = measured_qcs(source)
        frame.to_csv(output / "measured_qc_intensities.csv")
        cells, summary = evaluate(frame, jobs=jobs)
        cells.to_csv(output / "heldout_qc_predictions.csv", index=False)
        summary.to_csv(output / "internal_standard_precision.csv", index=False)

    return _compute(
        run, "normalization_holdout", [source, SCRIPTS / "normalization_holdout.py"],
        {"jobs": jobs, "panel": STANDARDS, "methods": METHODS, "folds": 5,
         "allocation": "round-robin by injection order within batch"}, produce,
        ("measured_qc_intensities.csv", "heldout_qc_predictions.csv", "internal_standard_precision.csv"),
    )
