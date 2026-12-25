"""Compute stage-level agreement, recovery and dispersion from paired Full fits."""


from __future__ import annotations
import hashlib
from itertools import combinations
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats


SECTION = Path(__file__).resolve().parents[1]


RECOVERY_MASKS = SECTION / "inputs/context/recovery_masks"


SEEDS = (123, 37, 307, 601, 911)


INPUTS = {stage: f"{stage}_input.csv" for stage in
          ("correction", "imputation", "normalization")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def stage_of(method):
    if method in {"BPCA", "QRILC", "RF"}:
        return "imputation"
    return "normalization" if method == "VSN" else "correction"


def interval(values):
    """Untruncated arithmetic t CI; undefined replicates never silently dropped."""
    x = np.asarray(values, dtype=float)
    result = dict(
        mean=np.nan,
        ci_low=np.nan,
        ci_high=np.nan,
        n=len(x),
        finite_n=int(np.isfinite(x).sum()),
        nan_n=int(np.isnan(x).sum()),
        posinf_n=int(np.isposinf(x).sum()),
        neginf_n=int(np.isneginf(x).sum()),
        status="undefined_replicate",
    )
    if not len(x):
        result["status"] = "unavailable"
    elif np.isfinite(x).all():
        scale = float(np.max(np.abs(x)))
        unit = x / scale if scale else x
        center = float(unit.mean() * scale)
        half = (
            float(stats.t.ppf(0.975, len(x) - 1) * stats.sem(unit) * scale)
            if len(x) > 1
            else np.nan
        )
        result.update(
            mean=center,
            ci_low=center - half,
            ci_high=center + half,
            status="ok" if len(x) > 1 else "one_replicate_no_ci",
        )
    return result


def safe_rmse(values):
    x = np.asarray(values, float)
    if not x.size or not np.isfinite(x).all():
        return np.nan
    scale = float(np.max(np.abs(x)))
    return (
        float(scale * np.sqrt(np.mean(np.square(x / scale)))) if scale else 0.0
    )


def finite_median(values):
    x = np.asarray(values, float)
    return (
        float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else np.nan
    )


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    x, y = a[keep], b[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(stats.spearmanr(x, y).statistic)


def log_positive(values):
    x = np.asarray(values, float)
    with np.errstate(invalid="ignore", over="ignore"):
        return np.log2(1 + np.where(np.isfinite(x) & (x > 0), x, np.nan))


def agreement(a, b, keep):
    if not (np.isfinite(a[keep]).all() and np.isfinite(b[keep]).all()):
        raise ValueError("Agreement support contains unavailable output.")
    rho = [correlation(x[mask], y[mask]) for x, y, mask in zip(a, b, keep)]
    with np.errstate(over="ignore", invalid="ignore"):
        error = a[keep] - b[keep]
    return dict(
        rmse=safe_rmse(error),
        spearman_pooled=correlation(a[keep], b[keep]),
        spearman_feature_median=finite_median(rho),
        spearman_feature_count=int(np.isfinite(rho).sum()),
        cells=int(keep.sum()),
    )


def read_input(path, cfg):
    frame = pd.read_csv(
        path, header=list(range(6)), index_col=0, float_precision="round_trip"
    )
    metadata = frame.columns.to_frame(index=False).set_index(cfg["sample_name"])
    frame.columns = metadata.index
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"Duplicate input axes: {path}")
    return frame, metadata


def read_matrix(path, reference):
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    pd.testing.assert_index_equal(
        frame.index, reference.index, check_names=False
    )
    pd.testing.assert_index_equal(
        frame.columns, reference.columns, check_names=False
    )
    return frame.to_numpy(float)


def analysis_sample_ids(columns, roles, qc_label, sample_label):
    """Select the normalization output domain in original acquisition order."""
    if not columns.is_unique or not roles.index.is_unique:
        raise ValueError("Expected unique sample IDs in the matrix and metadata.")
    keep = roles.loc[columns].isin([qc_label, sample_label]).to_numpy()
    return columns[keep]


def decode_frame(value):
    if not isinstance(value, dict) or value.get("type") != "DataFrame":
        raise ValueError("Missing serialized audit DataFrame.")
    return pd.DataFrame(
        value["data"], index=value["index"], columns=value["columns"]
    )


def support_mask(audit, raw, metadata, cfg):
    table = decode_frame(audit.get("support", {}).get("full_eligible"))
    table.index, table.columns = (
        table.index.astype(str),
        table.columns.astype(str),
    )
    batches = metadata[cfg["batch"]].astype(str).to_numpy()
    aligned = table.reindex(index=raw.index.astype(str), columns=batches)
    if aligned.isna().any().any():
        raise ValueError("Incomplete frozen Full support manifest.")
    keep = aligned.to_numpy(bool)
    diagnostics = audit.get("native_diagnostics", {})
    config = audit.get("effective_config", {})
    # All correctors inherit spline_scope. Only Cubic spline emits feature/scope pairs.
    if config.get("base_est") == "Cubic spline correction" and "full" in diagnostics.get("fits", {}):
        scope = config.get("spline_scope")
        if scope in {"global", "batch"}:
            fitted = {(str(row["feature"]), str(row["scope"])) for row in diagnostics["fits"]["full"]
                      if row["status"] == "ok"}
            for batch in np.unique(batches):
                key = "global" if scope == "global" else batch
                rows = np.array([(str(feature), key) not in fitted for feature in raw.index])
                keep[np.ix_(rows, batches == batch)] = False
    degenerate = diagnostics.get("degenerate_projection", {}).get(
        "feature_ids", []
    )
    if degenerate:
        keep[raw.index.astype(str).isin([str(x) for x in degenerate])] = False
    for block in diagnostics.get("full_no_forest_blocks", []):
        keep[
            np.ix_(
                raw.index.astype(str) == str(block["feature"]),
                batches == str(block["batch"]),
            )
        ] = False
    return keep


def summarize_columns(frame, group_names, columns):
    rows = []
    if frame.empty:
        return pd.DataFrame(
            columns=[
                *group_names,
                "metric",
                "mean",
                "ci_low",
                "ci_high",
                "n",
                "status",
            ]
        )
    for values, group in frame.groupby(group_names, sort=False, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        labels = dict(zip(group_names, values))
        for column in columns:
            if column in group:
                rows.append(
                    dict(**labels, metric=column, **interval(group[column]))
                )
    return pd.DataFrame(rows)


def paired_differences(frame, columns):
    rows = []
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "method",
                "metric",
                "mean",
                "ci_low",
                "ci_high",
                "n",
                "status",
            ]
        )
    for method, part in frame.groupby("method", sort=False):
        py, r = (
            part[part.backend == b].set_index("seed") for b in ("python", "r")
        )
        seeds = [seed for seed in SEEDS if seed in py.index and seed in r.index]
        for column in columns:
            if column in part:
                rows.append(
                    dict(
                        method=method,
                        metric=column,
                        direction="Python minus R",
                        **interval(
                            py.loc[seeds, column].to_numpy(float)
                            - r.loc[seeds, column].to_numpy(float)
                        ),
                    )
                )
    return pd.DataFrame(rows)


def check_holdouts(key, run, raw, observed, matrix):
    held = pd.read_csv(
        run["folder"] / "holdouts.csv.gz", float_precision="round_trip"
    )
    original = pd.read_csv(
        run["mask_path"],
        float_precision="round_trip",
    )
    columns = ["feature", "sample", "truth_log2p1"]
    pd.testing.assert_frame_equal(held[columns], original[columns])
    if held.duplicated(["feature", "sample"]).any():
        raise ValueError("Duplicated recovery coordinates.")
    rows, cols = (
        raw.index.get_indexer(held.feature),
        raw.columns.get_indexer(held["sample"]),
    )
    if (rows < 0).any() or (cols < 0).any() or not observed[rows, cols].all():
        raise ValueError(
            "Recovery mask is not a subset of original observations."
        )
    np.testing.assert_allclose(
        held.truth_log2p1,
        log_positive(raw.to_numpy())[rows, cols],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        held.prediction_log2p1,
        log_positive(matrix)[rows, cols],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    return held, (rows, cols)


def group_contrast_error(held, raw, meta, cfg):
    if (
        not np.isfinite(held.prediction_log2p1).all()
        or cfg["bio_group"] not in meta
    ):
        return np.nan, 0
    reference = pd.DataFrame(
        log_positive(raw.to_numpy()), index=raw.index, columns=raw.columns
    )
    restored = reference.copy()
    for item in held.itertuples():
        restored.at[item.feature, item.sample] = item.prediction_log2p1
    study = meta[cfg["sample_type"]].eq(cfg["sample_dict"]["Actual sample"])
    groups = meta.loc[study, cfg["bio_group"]].dropna().unique()
    errors = []
    for first, second in combinations(groups, 2):
        a = (study & meta[cfg["bio_group"]].eq(first)).to_numpy()
        b = (study & meta[cfg["bio_group"]].eq(second)).to_numpy()
        original = reference.loc[:, a].mean(axis=1) - reference.loc[:, b].mean(
            axis=1
        )
        after = restored.loc[:, a].mean(axis=1) - restored.loc[:, b].mean(
            axis=1
        )
        valid = original.notna() & after.notna()
        errors.extend((after[valid] - original[valid]).tolist())
    return safe_rmse(errors), len(errors)


def imputation_tables(runs, matrices, audits, inputs, cfg):
    raw, meta = inputs["imputation"]
    original = raw.to_numpy(float)
    roles = meta[cfg["sample_type"]]
    analytical = roles.isin(
        [cfg["sample_dict"]["QC sample"], cfg["sample_dict"]["Actual sample"]]
    ).to_numpy()
    observed = np.isfinite(original) & (original > 0) & analytical[None, :]
    native = (~np.isfinite(original) | (original <= 0)) & analytical[None, :]
    logged = pd.DataFrame(
        log_positive(original), index=raw.index, columns=raw.columns
    )
    iqr = logged.loc[:, analytical].quantile(0.75, axis=1) - logged.loc[
        :, analytical
    ].quantile(0.25, axis=1)
    recovery, feature_rows, comparison, distribution, strata_rows, internal = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for key, run in runs.items():
        method, seed, backend, phase = key
        if stage_of(method) != "imputation":
            continue
        matrix = matrices[key]
        finite = np.isfinite(matrix) & (matrix > 0)
        preserved = observed.copy()
        if phase == "recovery":
            held, indices = check_holdouts(key, run, raw, observed, matrix)
            preserved[indices] = False
            prediction = held.prediction_log2p1.to_numpy(float)
            truth = held.truth_log2p1.to_numpy(float)
            valid = np.isfinite(prediction)
            error = prediction - truth
            perfeature_rhos = []
            for feature, part in held.groupby("feature", sort=False):
                rho = correlation(part.truth_log2p1, part.prediction_log2p1)
                perfeature_rhos.append(rho)
                feature_rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        backend=backend,
                        feature=feature,
                        heldout_cells=len(part),
                        predicted_cells=int(
                            np.isfinite(part.prediction_log2p1).sum()
                        ),
                        rmse_log2p1=safe_rmse(
                            part.prediction_log2p1 - part.truth_log2p1
                        ),
                        spearman_rho=rho,
                    )
                )
            contrast, contrast_count = group_contrast_error(
                held, raw, meta, cfg
            )
            with np.errstate(over="ignore", invalid="ignore"):
                raw_error = np.exp2(prediction) - np.exp2(truth)
            from pimqc.processing.imputation.analysis import MissingValueImputer
            mask = pd.DataFrame(False, index=raw.index, columns=raw.columns)
            mask.values[indices] = True
            final_logged = pd.DataFrame(log_positive(matrix), index=raw.index, columns=raw.columns)
            nrmse, _, _ = MissingValueImputer.compute_stratified_nrmse(
                logged.loc[:, analytical], final_logged.loc[:, analytical], mask.loc[:, analytical]
            )
            recovery.append(
                dict(
                    method=method,
                    seed=seed,
                    backend=backend,
                    interpretation="recovery against shared artificially withheld observations",
                    **nrmse,
                    evaluation="final delivered predictions after fallback",
                    spearman_pooled=correlation(truth, prediction),
                    spearman_feature_median=finite_median(perfeature_rhos),
                    spearman_feature_count=int(
                        np.isfinite(perfeature_rhos).sum()
                    ),
                    group_contrast_rmse=contrast,
                    group_contrast_count=contrast_count,
                    heldout_cells=len(held),
                    predicted_cells=int(valid.sum()),
                )
            )
        if not finite[preserved].all():
            raise ValueError(
                f"Imputation lost original unmasked observations: {key}"
            )
        np.testing.assert_allclose(
            matrix[preserved], original[preserved], rtol=1e-12, atol=1e-12
        )
        routing = audits[key].get("stage_audit", {}).get("route_entries")
        counts = {}
        if isinstance(routing, dict) and routing.get("type") == "DataFrame":
            routes = decode_frame(routing)
            if "delivery_action" in routes:
                counts = routes.delivery_action.value_counts().to_dict()
        internal.append(
            dict(
                method=method,
                seed=seed,
                backend=backend,
                phase=phase,
                audit_only=True,
                native_gap_cells=int(native.sum()),
                native_completed_cells=int((native & finite).sum()),
                original_unmasked_cells=int(preserved.sum()),
                delivery_action_counts=json.dumps(
                    clean(counts), sort_keys=True
                ),
            )
        )
    for method in ("BPCA", "RF", "QRILC"):
        keys = [
            key for key in matrices if key[0] == method and key[3] == "full"
        ]
        common = native.copy()
        for key in keys:
            common &= np.isfinite(matrices[key]) & (matrices[key] > 0)
        for seed in SEEDS:
            pykey, rkey = (
                (method, seed, "python", "full"),
                (method, seed, "r", "full"),
            )
            if pykey not in matrices or rkey not in matrices:
                continue
            py, r = log_positive(matrices[pykey]), log_positive(matrices[rkey])
            if method != "QRILC":
                comparison.append(
                    dict(
                        method=method,
                        seed=seed,
                        scale="log2(1+x)",
                        interpretation="native-gap implementation agreement; unobserved truth unavailable",
                        **agreement(py, r, common),
                    )
                )
            else:
                distances = []
                for row in np.flatnonzero(native.any(axis=1)):
                    if not np.isfinite(iqr.iloc[row]) or iqr.iloc[row] <= 0:
                        continue
                    for role, cols in meta.groupby(cfg["sample_type"], sort=False).indices.items():
                        chosen = np.asarray(cols)[native[row, cols]]
                        if len(chosen) < 5 or not common[row, chosen].all():
                            continue
                        distance = float(
                            stats.wasserstein_distance(
                                py[row, chosen], r[row, chosen]
                            )
                            / iqr.iloc[row]
                        )
                        distances.append(distance)
                        strata_rows.append(
                            dict(
                                method=method,
                                seed=seed,
                                feature=raw.index[row],
                                role=role,
                                cells=len(chosen),
                                observed_feature_iqr=iqr.iloc[row],
                                normalized_wasserstein=distance,
                            )
                        )
                distribution.append(
                    dict(
                        method=method,
                        seed=seed,
                        interpretation="distribution discrepancy, not pointwise recovery accuracy",
                        normalized_wasserstein_median=finite_median(distances),
                        strata=len(distances),
                    )
                )
    rec, comp, dist = (
        pd.DataFrame(recovery),
        pd.DataFrame(comparison),
        pd.DataFrame(distribution),
    )
    metrics = [
        "NRMSE_Total",
        "NRMSE_Low",
        "NRMSE_High",
        "spearman_pooled",
        "spearman_feature_median",
        "group_contrast_rmse",
    ]
    return {
        "imputation_recovery_runs.csv": rec,
        "imputation_recovery_summary.csv": summarize_columns(
            rec, ["method", "backend"], metrics
        ),
        "imputation_recovery_paired_differences.csv": paired_differences(
            rec, metrics
        ),
        "imputation_recovery_feature_metrics.csv": pd.DataFrame(feature_rows),
        "imputation_native_agreement_runs.csv": comp,
        "imputation_native_agreement_summary.csv": summarize_columns(
            comp,
            ["method"],
            ["rmse", "spearman_pooled", "spearman_feature_median"],
        ),
        "imputation_qrilc_distribution_runs.csv": dist,
        "imputation_qrilc_distribution_summary.csv": summarize_columns(
            dist, ["method"], ["normalized_wasserstein_median"]
        ),
        "imputation_qrilc_distribution_strata.csv": pd.DataFrame(strata_rows),
        "internal_imputation_delivery.csv": pd.DataFrame(internal),
    }


def normalization_tables(runs, matrices, inputs, cfg):
    raw, meta = inputs["normalization"]
    original = raw.to_numpy(float)
    qc = meta[cfg["sample_type"]].eq(cfg["sample_dict"]["QC sample"]).to_numpy()
    study = (
        meta[cfg["sample_type"]]
        .eq(cfg["sample_dict"]["Actual sample"])
        .to_numpy()
    )
    common = np.isfinite(original) & (original > 0) & (qc | study)[None, :]
    keys = [key for key in runs if key[0] == "VSN" and key[3] == "full"]
    for key in keys:
        common &= np.isfinite(matrices[key])
    quality, features, comparisons = [], [], []
    for key in keys:
        matrix = matrices[key]
        row = dict(
            method="VSN",
            seed=key[1],
            backend=key[2],
            scale="signed native glog2",
            interpretation="QC dispersion and mean-SD association, not ground-truth accuracy",
        )
        for prefix, columns in (("qc", qc), ("study", study)):
            selected = np.where(common[:, columns], matrix[:, columns], np.nan)
            baseline = np.where(
                common[:, columns], log_positive(original)[:, columns], np.nan
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                center, spread = (
                    np.nanmean(selected, axis=1),
                    np.nanstd(selected, axis=1, ddof=1),
                )
                raw_center, raw_spread = (
                    np.nanmean(baseline, axis=1),
                    np.nanstd(baseline, axis=1, ddof=1),
                )
                mad = np.nanmedian(
                    np.abs(selected - np.nanmedian(selected, axis=1)[:, None]),
                    axis=1,
                )
            keep = np.sum(np.isfinite(selected), axis=1) >= 3
            spread, mad = (
                np.where(keep, spread, np.nan),
                np.where(keep, mad, np.nan),
            )
            row.update(
                {
                    f"{prefix}_sd_median": finite_median(spread),
                    f"{prefix}_mad_median": finite_median(mad),
                    f"{prefix}_mean_sd_spearman": correlation(
                        center[keep], spread[keep]
                    ),
                    f"{prefix}_abs_mean_sd_spearman": abs(
                        correlation(center[keep], spread[keep])
                    ),
                    f"raw_log2p1_{prefix}_sd_median": finite_median(
                        raw_spread[keep]
                    ),
                    f"raw_log2p1_{prefix}_mean_sd_spearman": correlation(
                        raw_center[keep], raw_spread[keep]
                    ),
                    f"{prefix}_feature_count": int(keep.sum()),
                }
            )
            features.extend(
                dict(
                    method="VSN",
                    seed=key[1],
                    backend=key[2],
                    role=prefix,
                    feature=feature,
                    mean_glog2=center[i],
                    sd_glog2=spread[i],
                    mad_glog2=mad[i],
                    raw_mean_log2p1=raw_center[i],
                    raw_sd_log2p1=raw_spread[i],
                    eligible=keep[i],
                )
                for i, feature in enumerate(raw.index)
            )
        quality.append(row)
    for seed in SEEDS:
        pykey, rkey = (
            ("VSN", seed, "python", "full"),
            ("VSN", seed, "r", "full"),
        )
        if pykey in matrices and rkey in matrices:
            comparisons.append(
                dict(
                    method="VSN",
                    seed=seed,
                    scale="signed native glog2",
                    interpretation="implementation agreement, not accuracy",
                    **agreement(
                        matrices[pykey], matrices[rkey], common & study[None, :]
                    ),
                )
            )
    qframe, aframe = pd.DataFrame(quality), pd.DataFrame(comparisons)
    columns = [
        name
        for name in qframe.columns
        if "median" in name or "spearman" in name
    ]
    return {
        "normalization_quality_runs.csv": qframe,
        "normalization_quality_summary.csv": summarize_columns(
            qframe, ["method", "backend"], columns
        ),
        "normalization_quality_paired_differences.csv": paired_differences(
            qframe, [name for name in columns if not name.startswith("raw_")]
        ),
        "normalization_feature_metrics.csv": pd.DataFrame(features),
        "normalization_agreement_runs.csv": aframe,
        "normalization_agreement_summary.csv": summarize_columns(
            aframe,
            ["method"],
            ["rmse", "spearman_pooled", "spearman_feature_median"],
        ),
    }


def qrilc_rng_tables(matrices, inputs, cfg):
    """All within-backend seed pairs, with the exact cross-backend W1 estimand.

    Seed-pair values share seeds and are dependent; summaries are descriptive,
    and deliberately do not provide a naive t CI over the ten pair distances.
    """
    raw, meta = inputs["imputation"]
    values = raw.to_numpy(float)
    roles = meta[cfg["sample_type"]]
    analytical = roles.isin(
        [cfg["sample_dict"]["QC sample"], cfg["sample_dict"]["Actual sample"]]
    ).to_numpy()
    native = (~np.isfinite(values) | (values <= 0)) & analytical[None, :]
    keys = [key for key in matrices if key[0] == "QRILC" and key[3] == "full"]
    common = native.copy()
    for key in keys:
        common &= np.isfinite(matrices[key]) & (matrices[key] > 0)
    logs = pd.DataFrame(
        log_positive(values), index=raw.index, columns=raw.columns
    )
    iqr = logs.loc[:, analytical].quantile(0.75, axis=1) - logs.loc[
        :, analytical
    ].quantile(0.25, axis=1)
    strata = []
    for row in np.flatnonzero(native.any(axis=1)):
        if not np.isfinite(iqr.iloc[row]) or iqr.iloc[row] <= 0:
            continue
        for role, columns in meta.groupby(cfg["sample_type"], sort=False).indices.items():
            selected = np.asarray(columns)[native[row, columns]]
            if len(selected) >= 5 and common[row, selected].all():
                strata.append(
                    (row, selected, float(iqr.iloc[row]), role)
                )
    pairs, detail, summaries = [], [], []
    for backend in ("python", "r"):
        seeds = [s for s in SEEDS if ("QRILC", s, backend, "full") in matrices]
        for first, second in combinations(seeds, 2):
            a, b = (
                log_positive(matrices["QRILC", seed, backend, "full"])
                for seed in (first, second)
            )
            distances = []
            for row, selected, scale, role in strata:
                distance = float(
                    stats.wasserstein_distance(
                        a[row, selected], b[row, selected]
                    )
                    / scale
                )
                distances.append(distance)
                detail.append(
                    dict(
                        backend=backend,
                        first_seed=first,
                        second_seed=second,
                        feature=raw.index[row],
                        role=role,
                        cells=len(selected),
                        observed_feature_iqr=scale,
                        normalized_wasserstein=distance,
                    )
                )
            pairs.append(
                dict(
                    method="QRILC",
                    backend=backend,
                    first_seed=first,
                    second_seed=second,
                    normalized_wasserstein_median=finite_median(distances),
                    strata=len(distances),
                    interpretation="within-language stochastic baseline; dependent seed pairs",
                )
            )
        data = [
            row["normalized_wasserstein_median"]
            for row in pairs
            if row["backend"] == backend
        ]
        if data:
            x = np.asarray(data, float)
            summaries.append(
                dict(
                    method="QRILC",
                    backend=backend,
                    seed_count=len(seeds),
                    seed_pair_count=len(x),
                    mean=float(np.mean(x)),
                    median=finite_median(x),
                    minimum=float(np.min(x)),
                    maximum=float(np.max(x)),
                    ci_status="not computed: seed pairs are dependent",
                    strata=len(strata),
                )
            )
    return {
        "imputation_qrilc_within_language_pairs.csv": pd.DataFrame(pairs),
        "imputation_qrilc_within_language_strata.csv": pd.DataFrame(detail),
        "imputation_qrilc_within_language_summary.csv": pd.DataFrame(summaries),
    }
