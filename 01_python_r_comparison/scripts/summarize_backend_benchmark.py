"""Build publication tables from saved Python/R benchmark outputs."""

import argparse
import json
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from stage_comparison_metrics import (
    SECTION, SEEDS, analysis_sample_ids, log_positive, read_input,
    read_matrix, safe_rmse, sha, support_mask,
)

DEFAULT_RUN = "current"
STAGES = ("Correction", "Imputation", "Normalization")
BACKENDS = ("python", "r")
CONTRASTS = ("Python/R", "R/R", "Python/Python")


def read_stage(source, stage, suffix):
    return pd.read_csv(source / f"{stage.lower()}_{suffix}.csv")


def verify_published(source, inputs):
    manifest = json.loads((source / "experiment_manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest["files"].items():
        if sha(source / name) != checksum:
            raise ValueError(f"Published summary has changed: {name}")
    input_key = (inputs / "input_manifest.json").relative_to(SECTION.parent).as_posix()
    registered_inputs = manifest["identity"]["files"].get(input_key)
    if registered_inputs and sha(inputs / "input_manifest.json") != registered_inputs:
        raise ValueError(f"Input manifest does not match the saved benchmark: {inputs}")
    manifest = json.loads((inputs / "input_manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest["files"].items():
        if sha(inputs / name) != checksum:
            raise ValueError(f"Saved benchmark input has changed: {name}")


def seed_distances(sources, input_dirs, imputation_pairs):
    rows = []
    for stage in ("Correction", "Normalization"):
        key = stage.lower()
        config = json.loads((input_dirs[stage] / "context/pipeline_parameters.json").read_text(encoding="utf-8"))["Dataset"]
        qc = config["sample_dict"]["QC sample"]
        study = config["sample_dict"]["Actual sample"]
        raw, meta = read_input(input_dirs[stage] / f"{key}_input.csv", config)
        roles = meta[config["sample_type"]]
        if stage == "Normalization":
            samples = analysis_sample_ids(raw.columns, roles, qc, study)
            raw, roles = raw.loc[:, samples], roles.loc[samples]
        observed = np.isfinite(raw.to_numpy()) & (raw.to_numpy() > 0)
        analytical = roles.isin([qc, study]).to_numpy()
        domain = observed & analytical if stage == "Correction" else observed & roles.eq(study).to_numpy()
        matrices = read_stage(sources[stage], stage, "matrices").query("phase == 'full'")
        for method, fits in matrices.groupby("method", sort=False):
            values = {}
            common = domain.copy()
            for fit in fits.itertuples():
                path = SECTION / fit.path
                audit_path = path.with_name("audit.json")
                manifest_path = path.parents[1] / "experiment_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for file in (path, audit_path):
                    registered = file.relative_to(path.parents[1]).as_posix()
                    if sha(file) != manifest["files"][registered]:
                        raise ValueError(f"Saved benchmark result has changed: {file}")
                matrix = read_matrix(path, raw)
                result = matrix if stage == "Normalization" else log_positive(matrix)
                values[fit.backend, fit.seed] = result
                common &= np.isfinite(result)
                if stage == "Correction":
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    common &= support_mask(audit, raw, meta, config)
            expected = {(backend, seed) for backend in BACKENDS for seed in SEEDS}
            if set(values) != expected or len(fits) != len(expected) or not common.any():
                raise ValueError(f"Incomplete or empty Full comparison for {method}")
            for contrast, (left, right) in zip(CONTRASTS, (("python", "r"), ("r", "r"), ("python", "python"))):
                pairs = ((seed, seed) for seed in SEEDS) if left != right else combinations(SEEDS, 2)
                for first, second in pairs:
                    delta = values[left, first][common] - values[right, second][common]
                    rows.append(dict(
                        stage=stage, method=method, comparison=contrast, first_seed=first,
                        second_seed=second, metric="RMSE",
                        scale="signed native glog2" if stage == "Normalization" else "log2(1+x)",
                        cells=int(common.sum()), strata=None, distance=safe_rmse(delta),
                        first_backend=left, second_backend=right,
                        position_set="measured Study" if stage == "Normalization" else "measured Study/QC",
                    ))
    result = pd.concat([pd.DataFrame(rows), imputation_pairs], ignore_index=True)
    count = result.groupby(["method", "comparison"]).size().unstack()
    from correction_stage_tables import STUDIES
    from stage_imputation_normalization_tables import METHODS

    expected_methods = set(STUDIES).union(*METHODS.values())
    n = len(SEEDS)
    if set(count.index) != expected_methods or not count[list(CONTRASTS)].eq([n, n * (n - 1) // 2, n * (n - 1) // 2]).all().all():
        raise ValueError(f"Unexpected seed-pair counts for the configured {n} seeds.")
    return result


def ordered(frame):
    stage = frame["stage"].map({name: i for i, name in enumerate(STAGES)})
    return frame.assign(_stage=stage).sort_values(["_stage", "method"], kind="stable").drop(columns="_stage")


def stage_tables(imputation_precision, imputation_summary, pairs, sources, input_dirs):
    def table(stage, suffix):
        return read_stage(sources[stage], stage, suffix)

    correction = table("Correction", "precision").query("population == 'Study + QC'").copy()
    cfg_path = input_dirs["Correction"] / "context/pipeline_parameters.json"
    dataset = json.loads(cfg_path.read_text(encoding="utf-8"))["Dataset"]
    raw, meta = read_input(input_dirs["Correction"] / "correction_input.csv", dataset)
    roles = dataset["sample_dict"]
    analytical = meta[dataset["sample_type"]].isin([roles["QC sample"], roles["Actual sample"]])
    input_cells = int(((raw > 0) & np.isfinite(raw)).loc[:, analytical].to_numpy().sum())
    correction["coverage_pct"] = 100 * correction.paired_cells / correction.observed_cells
    correction["input_coverage_pct"] = 100 * correction.paired_cells / input_cells
    corr = correction.groupby(["method", "scale"]).agg(
        seed_pairs=("seed", "size"), eligible_measured_cells_min=("observed_cells", "min"),
        eligible_measured_cells_max=("observed_cells", "max"),
        paired_cells_min=("paired_cells", "min"), paired_cells_max=("paired_cells", "max"),
        common_eligible_coverage_pct_min=("coverage_pct", "min"),
        all_measured_input_coverage_pct_min=("input_coverage_pct", "min"),
        rmse_median=("rmse", "median"), rmse_min=("rmse", "min"), rmse_max=("rmse", "max"),
        pooled_spearman_median=("spearman_pooled", "median"),
        finite_mask_disagreements_max=("finite_mask_disagreements", "max"),
    ).reset_index()
    corr.insert(3, "measured_input_cells", input_cells)
    quality = table("Correction", "quality")
    all_batch_quality = quality.query("scope == 'all_batches_equal_weight'")
    for col in ("qc_rsd_pct", "sample_rsd_pct", "d_ratio_pct"):
        summary = all_batch_quality.pivot(index=["method", "seed"], columns="backend", values=col)
        for backend in ("input", *BACKENDS):
            corr[f"{backend}_median_{col}"] = corr.method.map(summary.groupby("method")[backend].median())
    quality_summary = table("Correction", "quality_summary")
    quality_summary = quality_summary.query("scope == 'all_batches_equal_weight'")
    for metric in ("qc_rsd_pct", "sample_rsd_pct", "d_ratio_pct"):
        for backend in ("input", *BACKENDS):
            selected = quality_summary.query("metric == @metric and backend == @backend").set_index("method")
            corr[f"{backend}_mean_{metric}"] = corr.method.map(selected["mean"])
            corr[f"{backend}_{metric}_ci_low"] = corr.method.map(selected["ci_low"])
            corr[f"{backend}_{metric}_ci_high"] = corr.method.map(selected["ci_high"])

    imp = imputation_summary.copy()
    imp["metric"] = "Python/R output agreement"

    recovery = imputation_precision.query("phase == 'recovery'").copy()
    rec = recovery.groupby(["method", "backend"]).agg(
        masks=("seed", "size"), heldout_cells_per_mask=("heldout_cells", "min"),
        delivered_holdouts_min=("predicted_cells", "min"), nrmse_median=("NRMSE_Total", "median"),
        nrmse_min=("NRMSE_Total", "min"), nrmse_max=("NRMSE_Total", "max"),
        nrmse_low_median=("NRMSE_Low", "median"), nrmse_high_median=("NRMSE_High", "median"),
    ).reset_index()
    for col in ("heldout_cells_per_mask", "delivered_holdouts_min"):
        rec[col] = rec[col].astype(int)

    norm = table("Normalization", "precision")
    norm_summary = norm.groupby(["method", "population", "scale"]).agg(
        seed_pairs=("seed", "size"), paired_cells=("paired_cells", "min"), rmse_median=("rmse", "median"),
        rmse_min=("rmse", "min"), rmse_max=("rmse", "max"),
        pooled_spearman_median=("spearman_pooled", "median"),
    ).reset_index()

    times = ordered(pd.concat([
        table(stage, "full_fit_timing_summary").assign(stage=stage) for stage in STAGES
    ], ignore_index=True))
    times.insert(0, "stage", times.pop("stage"))
    variability = ordered(pairs.groupby(
        ["stage", "method", "metric", "scale", "comparison"], sort=False,
    ).agg(seed_pairs=("distance", "size"), cells=("cells", "min"), strata=("strata", "min"),
          distance_median=("distance", "median"), distance_min=("distance", "min"),
          distance_max=("distance", "max")).reset_index())
    return {
        "correction_agreement": corr, "imputation_agreement": imp, "imputation_recovery_accuracy": rec,
        "normalization_agreement": norm_summary, "full_fit_runtime": times,
        "seed_variability": variability, "seed_pair_distances": ordered(pairs),
    }, correction, recovery


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value) or value.endswith("."):
        raise argparse.ArgumentTypeError("Provide a run directory name without path separators.")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction-run-id", type=run_name, default=DEFAULT_RUN)
    parser.add_argument("--imputation-run-id", type=run_name, default=DEFAULT_RUN)
    parser.add_argument("--normalization-run-id", type=run_name, default=DEFAULT_RUN)
    parser.add_argument("--output-run-id", type=run_name,
                        help="Publication directory name (defaults to the correction run ID).")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--check-downstream", action="store_true",
                        help="Compare saved downstream inputs to the verified demo handoff without writing outputs.")
    args = parser.parse_args(argv)
    run_ids = {"Correction": args.correction_run_id, "Imputation": args.imputation_run_id,
               "Normalization": args.normalization_run_id}
    sources = {stage: SECTION / "outputs" / run_id / "stage_backend_comparison"
               for stage, run_id in run_ids.items()}
    input_dirs = {stage: (SECTION / "inputs" if rid == DEFAULT_RUN else SECTION / "outputs" / rid / "inputs")
                  for stage, rid in run_ids.items()}
    output_dir = SECTION / "outputs" / (args.output_run_id or args.correction_run_id) / "publication"
    # A direct script invocation only puts scripts/ on the import path.
    if str(SECTION.parent) not in sys.path:
        sys.path.insert(0, str(SECTION.parent))
    from current_stage_inputs import ANNOTATIONS, downstream_reuse_status

    downstream = {stage: input_dirs[stage] for stage in STAGES if stage != "Correction"}
    checks = downstream_reuse_status(downstream, directory=input_dirs["Correction"],
                                     annotations=args.annotations or ANNOTATIONS)
    if args.check_downstream:
        print(checks[["stage", "same_matrix", "same_settings", "recompute", "reason"]].to_string(index=False))
        return
    stale = checks.loc[checks["recompute"], ["stage", "reason"]]
    if not stale.empty:
        raise ValueError("Refresh the outdated downstream benchmarks before combining stages.\n"
                         + stale.to_string(index=False))
    for stage in STAGES:
        verify_published(sources[stage], input_dirs[stage])
    imputation_precision = read_stage(sources["Imputation"], "Imputation", "precision")
    from imputation_output_agreement import compute_imputation_output_metrics

    if output_dir.parent.name.casefold() == "current":
        raise ValueError("A new --output-run-id is required to preserve the reference tables.")
    output_dir.mkdir(parents=True, exist_ok=False)
    _, imputation_summary, imputation_pairs = compute_imputation_output_metrics(
        run_ids["Imputation"], output_dir=output_dir, input_dir=input_dirs["Imputation"]
    )
    pairs = seed_distances(sources, input_dirs, imputation_pairs)
    tables, correction, recovery = stage_tables(
        imputation_precision, imputation_summary, pairs, sources, input_dirs
    )
    tables["benchmark_sources"] = pd.DataFrame([
        {"stage": stage, "run_id": run_ids[stage],
         "input_manifest_sha256": sha(input_dirs[stage] / "input_manifest.json"),
         "result_manifest_sha256": sha(sources[stage] / "experiment_manifest.json")}
        for stage in STAGES
    ])
    tables["downstream_input_checks"] = checks.drop(columns="saved_input")
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
