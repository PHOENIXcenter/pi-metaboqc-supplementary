"""Rebuild manuscript tables from per-input evidence without starting an estimator."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from study_inputs import LABELS, EXTERNAL, MODES, checked_bundle, labeled
from run_cohort_qc import OUTPUTS, _verify_files, write_table
from cohort_endpoints import paired_summary
from cohort_review import write_review
from study_runtime.execution import StudyRun, _lock
from study_runtime.file_identity import file_sha256

TABLES = ("acquisition_batches", "measured_correction_by_batch",
          "correction_delivery_by_batch", "correction_candidates", "correction_skipped_candidates",
          "correction_failed_candidates", "stage_coverage", "imputation_route_counts",
          "imputation_candidates", "normalization_candidates")
REQUIRED = ("acquisition_batches", "measured_correction_by_batch", "correction_delivery_by_batch",
            "correction_candidates", "stage_coverage", "acquisition_summary", "qc_summary")
FEATURES = "measured_correction_by_feature_batch.csv.gz"


def new_folder(run_id):
    if not run_id or run_id.lower() in {"current", "summary"}:
        raise ValueError("Set an independent run ID.")
    return OUTPUTS / "refits" / StudyRun("recompute", run_id).run_id


def plasma_rankings(row, parts):
    """Use the same three scorecards as the plasma notebook, at their configured weights."""
    from pimqc.statistics.sensitivity import reweight_scorecard
    from plasma_panels_correction import SCORECARD

    rankings = []
    for stage, directory, count in (("Correction", None, 12), ("Imputation", "05_Imputation", 6),
                                    ("Normalization", "06_Normalized_Data", 7)):
        if directory is None:
            card, source = SCORECARD, "scripts/plasma_panels_correction.py"
        else:
            path = (OUTPUTS / "tutorial_sensitivity" / directory / "Weight_Sensitivity"
                    / f"{stage}_Weight_Sensitivity_Scorecard.json")
            card = json.loads(path.read_text(encoding="utf-8-sig"))
            source = path.relative_to(OUTPUTS.parent).as_posix()
        key = stage.lower()
        scored = reweight_scorecard(card)
        if (card["stage"] != key or scored["winner"] != row[key] or len(scored["candidates"]) != count
                or not all(item["eligible"] for item in scored["candidates"])):
            raise ValueError(f"Unexpected plasma {key} scorecard or winner")
        candidates = []
        for item in sorted(scored["candidates"], key=lambda x: x["rank"]):
            common = {k: item[k] for k in ("method", "rank", "selected", "eligible")}
            rankings.append(dict(case=row["case"], stage=stage, **common, score=item["score"],
                                 status=scored["status"], scorecard_source=source))
            candidates.append(dict(**common, auto_score=item["score"], **item["components"]))
        table = pd.DataFrame(candidates).round(4)
        if key == "correction":
            table.insert(4, "implementation", row["correction_backend"])
            table.insert(5, "status", "ok")
            parts["correction_candidates"] = table.assign(case=row["case"])
        else:
            archived = parts[f"{key}_candidates"].sort_values("rank").reset_index(drop=True)
            pd.testing.assert_frame_equal(table, archived[table.columns], check_exact=True)
    return pd.DataFrame(rankings)


def read_evidence(case, folder, *, run_id=None):
    """Verify tabular evidence only. Legacy images and reports are never opened."""
    path = folder / "status.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    identity = record["identity"]
    if record["state"] != "completed" or identity["case"] != case or record["schema"] != 1:
        raise ValueError(f"Invalid study manifest {path}")
    if run_id is not None and (record.get("origin") != "refit" or record.get("run_id") != run_id):
        raise ValueError(f"Expected an independent refit for {LABELS[case]} in run {run_id}: {path}")
    bundle = checked_bundle(case)
    for name, key in (("project_intensity.csv", "input_sha256"), ("project_meta.csv", "metadata_sha256")):
        source = bundle / name
        if file_sha256(source) != identity[key]:
            # Tutorial exports used CRLF whereas the prepared release uses LF.
            windows = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if case != "pi-metaboqc" or hashlib.sha256(windows).hexdigest() != identity[key]:
                raise ValueError(f"Different input in {path}: {name}")
    needed = {name + ".csv" for name in REQUIRED} | {FEATURES}
    if case == "pi-metaboqc":
        # The legacy plasma correction ranking predates the revised scorecard.
        needed.remove("correction_candidates.csv")
        needed.update(("imputation_candidates.csv", "normalization_candidates.csv"))
    files = {name: sha for name, sha in record["evidence_files"].items()
             if name in needed or name in {n + ".csv" for n in TABLES}}
    if case == "pi-metaboqc" and not (folder / "correction_candidates.csv").exists():
        files.pop("correction_candidates.csv", None)
    _verify_files(folder, files, needed)
    row = dict(case=case, fit_status="completed", evidence_available=True)
    for name in ("acquisition_summary", "qc_summary"):
        raw = pd.read_csv(folder / (name + ".csv"))
        if len(raw) != 1 or raw.at[0, "case"] != case:
            raise ValueError(f"Incorrect study in {name}")
        for field in ("input_sha256", "metadata_sha256", "parameters_sha256"):
            if raw.at[0, field] != identity[field]:
                raise ValueError(f"Inconsistent {field} in {folder}")
        row.update(raw.iloc[0].to_dict())
    pairs = pd.read_csv(folder / FEATURES)
    if not pairs["case"].eq(case).all() or pairs.duplicated(["batch", "feature"]).any():
        raise ValueError(f"Invalid pairing in {folder}")
    for key, value in paired_summary(pairs).items():
        np.testing.assert_allclose(value, row[key], rtol=1e-9, atol=1e-10, equal_nan=True,
                                   err_msg=f"{case}, {key}")
        row[key] = value
    parts = {}
    for name in TABLES:
        filename = name + ".csv"
        if filename in files and (folder / filename).stat().st_size > 3:
            frame = pd.read_csv(folder / filename)
            if "case" in frame and not frame["case"].eq(case).all():
                raise ValueError(f"Mixed study keys in {folder / filename}")
            parts[name] = frame.assign(case=case)
    if case == "pi-metaboqc":
        parts["stage_candidate_rankings"] = plasma_rankings(row, parts)
    row["max_qc_rank_gap"] = parts["acquisition_batches"].largest_inter_qc_rank_gap.max()
    row["eligible_candidates"] = int(parts["correction_candidates"].eligible.eq(True).sum())
    row["ion_mode"] = MODES[case]
    row["evidence_manifest_sha256"] = file_sha256(path)
    return row, parts


def display_tables(frame):
    groups = {
        "A": ["ion_mode", "batches", "source_samples", "source_qc", "source_blanks",
              "source_min_qc_per_batch", "source_max_qc_per_batch", "max_qc_rank_gap", "sample_source_na_pct"],
        "B": ["origin", "input_features", "effective_features", "output_features", "retained_features_pct",
              "correction", "imputation", "normalization", "eligible_candidates", "correction_selection_mode"],
        "C": [f"{key}_{suffix}" for key in ("qc_rsd_pct", "d_ratio_pct") for suffix in
              ("paired_blocks", "before_median", "after_median", "change_median")],
        "D": ["abs_qc_order_rho_paired_blocks", "abs_qc_order_rho_before_median",
              "abs_qc_order_rho_after_median", "qc_batch_span_paired_features",
              "qc_batch_span_before_median_log2", "qc_batch_span_after_median_log2",
              "applied_eligible_cells_pct"]
    }
    return {key: frame[["dataset", *cols]].copy() for key, cols in groups.items()}


def rebuild(run_id=None):
    """An explicit refit requires all four inputs. Never fill gaps from the archive."""
    release = OUTPUTS / "summary"
    destination = new_folder(run_id) if run_id is not None else release
    rows, tables, origins = [], {n: [] for n in (*TABLES, "stage_candidate_rankings")}, {}
    for key in LABELS:
        fitted = run_id is not None and key in EXTERNAL
        folder = (destination if fitted else release) / "cases" / key
        row, parts = read_evidence(key, folder, run_id=run_id if fitted else None)
        origins[key] = ("rerun" if fitted else "released") if key in EXTERNAL else (
            "tutorial" if key == "pi-metaboqc" else "archive")
        rows.append(row)
        for name, frame in parts.items():
            tables[name].append(frame)
    with _lock(OUTPUTS / ".summary.lock"):
        for name, parts in tables.items():
            if parts:
                write_table(labeled(pd.concat(parts, ignore_index=True)), destination / (name + ".csv"), index=False)
        write_table(labeled(pd.DataFrame(rows)), destination / "study_results.csv", index=False)
        frame = write_review(destination, tuple(LABELS), origins=origins)
        for tag, panel in display_tables(frame).items():
            write_table(panel, destination / f"Table_S9_{tag}.csv", index=False)
    return frame
