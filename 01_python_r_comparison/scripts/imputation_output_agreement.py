"""Compare saved Python/R imputation outputs at native and masked positions."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage_comparison_metrics import (
    SEEDS,
    correlation,
    interval,
    log_positive,
    read_input,
    read_matrix,
    safe_rmse,
    sha,
)


SECTION = Path(__file__).resolve().parents[1]
METHODS = ("BPCA", "RF", "QRILC")
POSITION_SETS = (
    ("native_full", "full", "Original missing positions from the Full fit", "native"),
    ("native_recovery", "recovery", "Original missing positions from the recovery fit", "native"),
    ("masked_recovery", "recovery", "Artificially masked positions from the recovery fit", "mask"),
    ("all_missing_recovery", "recovery", "Original missing plus masked positions from the recovery fit", "all"),
)


def _verified_matrix(section, row, reference):
    path = (section / row.path).resolve()
    manifest_path = path.parents[1] / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel = path.relative_to(path.parents[1]).as_posix()
    if rel not in manifest.get("files", {}) or sha(path) != manifest["files"][rel]:
        raise ValueError(f"Saved imputation matrix does not match its manifest: {path}")
    return read_matrix(path, reference)


def _verified_holdouts(section, row, raw, observed, matrix):
    if pd.isna(row.holdout_path):
        raise ValueError(f"Missing holdout file for {row.method}, {row.seed}, {row.backend}.")
    path = (section / row.holdout_path).resolve()
    manifest_path = path.parents[1] / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel = path.relative_to(path.parents[1]).as_posix()
    if rel not in manifest.get("files", {}) or sha(path) != manifest["files"][rel]:
        raise ValueError(f"Saved holdouts do not match their manifest: {path}")
    held = pd.read_csv(path, float_precision="round_trip")
    required = ["feature", "sample", "truth_log2p1", "prediction_log2p1"]
    if list(held.columns) != required or held.duplicated(["feature", "sample"]).any():
        raise ValueError(f"Invalid recovery holdout schema or duplicate coordinates: {path}")
    r = raw.index.get_indexer(held.feature)
    c = raw.columns.get_indexer(held["sample"])
    if (r < 0).any() or (c < 0).any() or not observed[r, c].all():
        raise ValueError(f"Recovery coordinates are not observed input cells: {path}")
    truth = log_positive(raw.to_numpy(float))[r, c]
    np.testing.assert_allclose(held.truth_log2p1.to_numpy(float), truth, rtol=1e-12, atol=1e-12)
    predicted = log_positive(matrix)[r, c]
    np.testing.assert_allclose(held.prediction_log2p1.to_numpy(float), predicted,
                               rtol=1e-12, atol=1e-12, equal_nan=True)
    mask = np.zeros(raw.shape, dtype=bool)
    mask[r, c] = True
    return held, mask


def _feature_median_rho(first, second, keep):
    rhos = []
    for row in range(keep.shape[0]):
        selected = keep[row]
        if int(selected.sum()) >= 3:
            rhos.append(correlation(first[row, selected], second[row, selected]))
    rhos = np.asarray(rhos, dtype=float)
    finite = rhos[np.isfinite(rhos)]
    return (float(np.median(finite)) if len(finite) else np.nan, int(len(finite)))


def _spearman_interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return dict(mean=np.nan, ci_low=np.nan, ci_high=np.nan, status="undefined_replicate")
    if np.ptp(values) == 0 and abs(values[0]) == 1:
        return dict(mean=float(values[0]), ci_low=float(values[0]),
                    ci_high=float(values[0]), status="identical")
    z = np.arctanh(np.clip(values, -1 + 1e-12, 1 - 1e-12))
    ci = interval(z)
    return dict(mean=float(np.tanh(ci["mean"])), ci_low=float(np.tanh(ci["ci_low"])),
                ci_high=float(np.tanh(ci["ci_high"])), status=ci["status"])


def compute_imputation_output_metrics(run_id="current", output_dir=None, *, input_dir=None):
    """Recompute paired agreement and seed distances from archived matrices only."""
    run_id = str(run_id)
    input_dir = SECTION / "inputs" if input_dir is None else Path(input_dir)
    result_dir = SECTION / "outputs" / run_id / "stage_backend_comparison"
    context_path = input_dir / "context/pipeline_parameters.json"
    cfg = json.loads(context_path.read_text(encoding="utf-8"))["Dataset"]
    raw, meta = read_input(input_dir / "imputation_input.csv", cfg)
    roles = meta[cfg["sample_type"]]
    analytical = roles.isin([cfg["sample_dict"]["QC sample"],
                             cfg["sample_dict"]["Actual sample"]]).to_numpy()
    values = raw.to_numpy(float)
    observed = np.isfinite(values) & (values > 0)
    native = (~observed) & analytical[None, :]

    input_manifest = json.loads((input_dir / "input_manifest.json").read_text(encoding="utf-8"))
    registered_inputs = input_manifest.get("files", {})
    checksum = sha(input_dir / "imputation_input.csv")
    if registered_inputs and checksum not in registered_inputs.values():
        raise ValueError("The imputation input no longer matches the registered input manifest.")
    manifest = pd.read_csv(result_dir / "imputation_matrices.csv")
    manifest = manifest.query("protocol == 'paired_public_full'").copy()
    expected = {(method, seed, backend, phase)
                for method in METHODS for seed in SEEDS for backend in ("python", "r")
                for phase in ("full", "recovery")}
    observed_keys = set(zip(manifest.method, manifest.seed, manifest.backend, manifest.phase))
    if observed_keys != expected or len(manifest) != len(expected):
        raise ValueError("Saved imputation matrices are incomplete or duplicated.")

    records = {(row.method, int(row.seed), row.backend, row.phase): row
               for row in manifest.itertuples(index=False)}
    arrays, masks, heldouts = {}, {}, {}
    for key, row in records.items():
        matrix = np.asarray(_verified_matrix(SECTION, row, raw), dtype=float)
        arrays[key] = log_positive(matrix)
        if key[3] == "recovery":
            held, mask = _verified_holdouts(SECTION, row, raw, observed, matrix)
            masks[key] = mask & analytical[None, :]
            heldouts[key] = held

    for method in METHODS:
        for seed in SEEDS:
            py_mask = masks[method, seed, "python", "recovery"]
            r_mask = masks[method, seed, "r", "recovery"]
            if not np.array_equal(py_mask, r_mask):
                raise ValueError(f"Python/R recovery masks differ for {method}, seed {seed}.")
            py = heldouts[method, seed, "python", "recovery"]
            r = heldouts[method, seed, "r", "recovery"]
            coordinate_columns = ["feature", "sample", "truth_log2p1"]
            pd.testing.assert_frame_equal(py[coordinate_columns], r[coordinate_columns],
                                          check_dtype=False, check_exact=True)

    rows = []
    for method in METHODS:
        for position_set, phase, description, support_kind in POSITION_SETS:
            for seed in SEEDS:
                py = arrays[method, seed, "python", phase]
                r = arrays[method, seed, "r", phase]
                if support_kind == "native":
                    eligible = native.copy()
                elif support_kind == "mask":
                    eligible = masks[method, seed, "python", "recovery"].copy()
                else:
                    eligible = native | masks[method, seed, "python", "recovery"]
                keep = eligible & np.isfinite(py) & np.isfinite(r)
                if not keep.any():
                    raise ValueError(f"No paired predictions for {method}, {position_set}, seed {seed}.")
                feature_rho, feature_count = _feature_median_rho(py, r, keep)
                rmse_value = safe_rmse(py[keep] - r[keep])
                if method == "BPCA" and rmse_value <= 1e-12:
                    rmse_value = 0.0
                rows.append(dict(
                    method=method, seed=seed, position_set=position_set,
                    fit_phase=phase, interpretation=description, scale="log2(1+x)",
                    eligible_cells=int(eligible.sum()), paired_cells=int(keep.sum()),
                    coverage_pct=100 * int(keep.sum()) / int(eligible.sum()),
                    rmse=rmse_value,
                    spearman_pooled=correlation(py[keep], r[keep]),
                    spearman_feature_median=feature_rho,
                    spearman_feature_count=feature_count,
                ))
    runs = pd.DataFrame(rows)

    summaries = []
    for keys, part in runs.groupby(["method", "position_set", "fit_phase", "interpretation"], sort=False):
        method, position_set, phase, interpretation = keys
        rmse_values = part.rmse.to_numpy(float)
        # BPCA is deterministic in both backends. Differences at machine
        # precision are numerical noise, so report a fixed zero error without
        # a seed-based interval.
        if method == "BPCA" and np.max(np.abs(rmse_values)) <= 1e-12:
            rmse_values = np.zeros_like(rmse_values)
            rmse_ci = dict(mean=0.0, ci_low=np.nan, ci_high=np.nan, status="fixed_zero")
        else:
            rmse_ci = interval(rmse_values)
        rho_ci = _spearman_interval(part.spearman_pooled.to_numpy(float))
        feature_rho_ci = _spearman_interval(part.spearman_feature_median.to_numpy(float))
        summaries.append(dict(
            method=method, position_set=position_set, fit_phase=phase,
            interpretation=interpretation, scale="log2(1+x)", seed_count=len(part),
            paired_cells_min=int(part.paired_cells.min()), paired_cells_max=int(part.paired_cells.max()),
            coverage_pct_min=float(part.coverage_pct.min()),
            rmse_mean=rmse_ci["mean"], rmse_ci95_low=rmse_ci["ci_low"],
            rmse_ci95_high=rmse_ci["ci_high"], rmse_ci_status=rmse_ci["status"],
            spearman_mean=rho_ci["mean"], spearman_ci95_low=rho_ci["ci_low"],
            spearman_ci95_high=rho_ci["ci_high"], spearman_ci_status=rho_ci["status"],
            spearman_feature_median_mean=feature_rho_ci["mean"],
            spearman_feature_median_ci95_low=feature_rho_ci["ci_low"],
            spearman_feature_median_ci95_high=feature_rho_ci["ci_high"],
            spearman_feature_count_median=float(part.spearman_feature_count.median()),
        ))
    summary = pd.DataFrame(summaries)

    # The boxplot uses native gaps from Full fits. Its cell support is fixed
    # across all five seeds and both implementations for each method.
    seed_pairs = []
    for method in METHODS:
        common = native.copy()
        full = {}
        for backend in ("python", "r"):
            for seed in SEEDS:
                matrix = arrays[method, seed, backend, "full"]
                common &= np.isfinite(matrix)
                full[backend, seed] = matrix
        if not common.any():
            raise ValueError(f"No common native-gap cells for {method} seed distances.")
        contrasts = (
            ("Python/R", "python", "r", [(seed, seed) for seed in SEEDS]),
            ("R/R", "r", "r", list(combinations(SEEDS, 2))),
            ("Python/Python", "python", "python", list(combinations(SEEDS, 2))),
        )
        for comparison, first_backend, second_backend, pairs in contrasts:
            for first_seed, second_seed in pairs:
                delta = full[first_backend, first_seed][common] - full[second_backend, second_seed][common]
                distance = safe_rmse(delta)
                if method == "BPCA" and distance <= 1e-12:
                    distance = 0.0
                seed_pairs.append(dict(
                    stage="Imputation", method=method, comparison=comparison,
                    first_backend=first_backend, second_backend=second_backend,
                    first_seed=first_seed, second_seed=second_seed,
                    position_set="native_full", metric="RMSE", scale="log2(1+x)",
                    cells=int(common.sum()), strata=np.nan, distance=distance,
                ))
    pair_frame = pd.DataFrame(seed_pairs)

    out = Path(output_dir) if output_dir is not None else SECTION / "outputs" / run_id / "publication"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "imputation_output_agreement_runs.csv", index=False)
    summary.to_csv(out / "imputation_output_agreement_summary.csv", index=False)
    pair_frame.to_csv(out / "imputation_seed_pair_rmse.csv", index=False)
    return runs, summary, pair_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="current")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    runs, summary, pairs = compute_imputation_output_metrics(args.run_id, args.output_dir)
    print(f"Agreement rows: {len(runs)}")
    print(f"Summary rows: {len(summary)}")
    print(f"Seed-distance rows: {len(pairs)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
