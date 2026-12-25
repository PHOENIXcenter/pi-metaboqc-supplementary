"""Describe acquisition support and compare the same measured cells before/after correction."""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from pimqc.processing.correction.qc_validation import (
    QC_SUPPORT_POLICY, QCSupportPolicy, build_feature_batch_qc_support, resolve_correction_qc_options,
)
from pimqc.statistics.dispersion import stable_cv, stable_d_ratio
from study_runtime.case_paths import prepared_cases_root
from study_runtime.config_files import config_sha256
from study_runtime.file_identity import file_sha256


def acquisition_profile(case, raw, meta, params):
    """Summarize original positive observations and the span of QC anchors in acquisition order."""
    schema = params["Dataset"]
    labels = schema["sample_dict"]
    m = meta.set_index(schema["sample_name"], verify_integrity=True)
    if not raw.columns.is_unique or set(raw.columns) != set(m.index):
        raise ValueError(f"{case}: input injection identifiers do not match the acquisition sheet")
    m = m.loc[raw.columns]
    role = schema["sample_type"]
    batch = schema["batch"]
    order = schema["inject_order"]
    if m[[batch, role, order]].isna().any().any() or not m[role].isin(labels.values()).all():
        raise ValueError(f"{case}: incomplete or unmapped acquisition annotations")
    rows = []
    for name, subset in m.groupby(batch, sort=False):
        positions = pd.to_numeric(subset[order], errors="raise")
        if not np.isfinite(positions).all() or positions.duplicated().any():
            raise ValueError(f"{case}/{name}: resolve repeated or invalid source injection positions")
        qc = positions[subset[role].eq(labels["QC sample"])].sort_values()
        samples = positions[subset[role].eq(labels["Actual sample"])]
        # Use injection ranks for spacing, since some registered orders are nonconsecutive.
        qc_ranks = positions.rank().loc[qc.index]
        rows.append(dict(case=case, batch=name, injections=len(subset), qc=len(qc),
                         samples=len(samples), blanks=int(subset[role].eq(labels["Blank sample"]).sum()),
                         qc_fraction=len(qc) / len(subset), first_qc_order=qc.min(), last_qc_order=qc.max(),
                         largest_inter_qc_rank_gap=qc_ranks.diff().max(),
                         samples_outside_qc_range=int((~samples.between(qc.min(), qc.max())).sum())))
    batches = pd.DataFrame(rows)
    policy, _ = resolve_correction_qc_options(params["SignalCorrector"], int(batches.qc.min()))
    batches["batch_qc_count_allows_full"] = batches.qc >= policy.min_qc_for_correction
    batches["batch_qc_count_allows_oof"] = batches.qc >= policy.min_qc_for_oof
    summary = dict(case=case, method_mode_from_toml=schema["mode"], input_features=len(raw),
                   injections=len(meta), batches=len(batches), source_min_qc_per_batch=batches.qc.min(),
                   source_max_qc_per_batch=batches.qc.max(), source_qc=int(batches.qc.sum()),
                   source_samples=int(batches.samples.sum()), source_blanks=int(batches.blanks.sum()),
                   source_samples_outside_qc_range=int(batches.samples_outside_qc_range.sum()),
                   min_count_supported_full_batches=int(batches.batch_qc_count_allows_full.sum()),
                   min_count_supported_oof_batches=int(batches.batch_qc_count_allows_oof.sum()))
    for key, label in (("sample", labels["Actual sample"]), ("qc", labels["QC sample"])):
        x = raw.loc[:, m[role].eq(label)].to_numpy(dtype=float)
        summary.update({f"{key}_cells": x.size, f"{key}_source_na": int(np.isnan(x).sum()),
                        f"{key}_source_zero": int((x == 0).sum()),
                        f"{key}_source_negative": int((x < 0).sum()),
                        f"{key}_source_infinite": int(np.isinf(x).sum()),
                        f"{key}_positive_observation_pct": 100 * (np.isfinite(x) & (x > 0)).sum() / x.size
                        if x.size else np.nan})
    folder = os.path.join(prepared_cases_root(), case)
    for key, name in (("input_sha256", "project_intensity.csv"), ("metadata_sha256", "project_meta.csv")):
        summary[key] = file_sha256(os.path.join(folder, name))
    summary["parameters_sha256"] = config_sha256(os.path.join(folder, "pipeline_parameters.toml"))
    return summary, batches


def _order_correlation(qc, order):
    """Absolute Spearman rho within each feature's own measured QC positions."""
    if qc.shape[1] == 0:
        return np.full(qc.shape[0], np.nan)
    ranks = rankdata(qc, axis=1, nan_policy="omit")
    time = rankdata(np.where(np.isfinite(qc), order[None, :], np.nan), axis=1, nan_policy="omit")
    count = np.isfinite(qc).sum(axis=1)
    ranks -= np.nansum(ranks, axis=1)[:, None] / np.maximum(1, count[:, None])
    time -= np.nansum(time, axis=1)[:, None] / np.maximum(1, count[:, None])
    denominator = np.sqrt(np.nansum(ranks**2, axis=1) * np.nansum(time**2, axis=1))
    return np.divide(np.abs(np.nansum(ranks*time, axis=1)), denominator,
                     out=np.full(len(count), np.nan), where=(denominator > 0) & (count >= 4))


def _paired_levels(rows, metric, left, right, eligible):
    keep = eligible & np.isfinite(left) & np.isfinite(right)
    for name, values in (("before", left), ("after", right), ("change", right - left)):
        rows[f"{metric}_{name}"] = np.where(keep, values, np.nan)


def summarize_pairs(features):
    """Give each evaluable feature-by-batch block one vote and state the denominator."""
    result = {"feature_batch_blocks": len(features), "full_eligible_blocks": int(features.full_eligible.sum()),
              "source_qc_cells": int(features.source_qc_cells.sum()),
              "paired_qc_cells": int(features.paired_qc_cells.sum())}
    for endpoint in ("qc_rsd_pct", "d_ratio_pct", "abs_qc_order_rho"):
        result[f"{endpoint}_paired_blocks"] = int(features[f"{endpoint}_change"].count())
        for phase in ("before", "after", "change"):
            column = features[f"{endpoint}_{phase}"].dropna()
            result[f"{endpoint}_{phase}_median"] = column.median() if len(column) else np.nan
    return result


def correction_delivery(result):
    """Use the winning worker's own model evidence and count disjoint delivery outcomes."""
    selection = result.stage_results["signal_correction"].audit.metrics["selection"]
    blocks = pd.DataFrame(selection["full_blocks"]["by_batch"])
    disjoint = ["applied_blocks", "unsupported_passthrough_blocks", "no_model_blocks",
                "failed_output_blocks", "no_observed_input_blocks"]
    if not blocks[disjoint].sum(axis=1).eq(blocks["blocks"]).all():
        raise ValueError("Full-correction block counts must partition each acquisition batch.")
    summary = {"correction_fit_scope": selection["full_blocks"]["fit_scope"],
               "correction_backend": selection["implementation"],
               "correction_selection_mode": selection["selection_mode"]}
    for field in [*disjoint, "eligible_blocks", "partial_output_blocks",
                  "fitted_blocks_with_native_evidence", "eligible_observed_cells", "applied_observed_cells"]:
        # An opaque worker cannot supply the number of identifiable native model fits.
        summary[f"correction_{field}"] = blocks[field].sum(min_count=len(blocks))
    imputation = result.stage_results["missing_value_imputation"].audit
    summary["imputation_backend"] = imputation.metrics.get("selection", {}).get("implementation")
    norm = result.stage_results.get("normalization")
    summary["normalization_backend"] = norm.audit.selection.get("implementation") if norm else None
    return summary, blocks


def measured_correction_pairs(case, result):
    """Use original positive cells and Full support for descriptive technical endpoints."""
    before = result.stage_tables["high_mv_filtered"]
    after = list(result.stage_results["signal_correction"].data.values())[-1]
    if before.context.is_logged or after.context.is_logged or before.context.is_scaled or after.context.is_scaled:
        raise ValueError("QC dispersion endpoints require unscaled linear correction matrices.")
    pd.testing.assert_index_equal(before.intensity.index, after.intensity.index)
    pd.testing.assert_index_equal(before.intensity.columns, after.intensity.columns)
    meta = before.sample_metadata.loc[before.intensity.columns]
    schema = before.schema
    batches = meta[schema.batch]
    qc = meta[schema.sample_type].eq(schema.roles.qc)
    subjects = meta[schema.sample_type].eq(schema.roles.actual)
    orders = pd.to_numeric(meta[schema.injection_order])
    selection = result.stage_results["signal_correction"].audit.metrics["selection"]
    # Older checkpoints preceding the configurable policy used the four-QC default.
    settings = selection.get("qc_support_policy", QC_SUPPORT_POLICY.as_dict())
    policy = QCSupportPolicy(**settings)
    full = build_feature_batch_qc_support(before.intensity, batches.to_numpy(), qc.to_numpy(),
                                          orders.to_numpy(), support_policy=policy)["full_eligible"]
    rows = []
    for batch in pd.unique(batches):
        input_groups, output_groups, counts = [], [], []
        for role in (qc, subjects):
            ids = (batches.eq(batch) & role).to_numpy()
            left = before.intensity.iloc[:, ids].to_numpy(dtype=float)
            right = after.intensity.iloc[:, ids].to_numpy(dtype=float)
            measured = np.isfinite(left) & (left > 0)
            paired = measured & np.isfinite(right) & (right > 0)
            input_groups.append(np.where(paired, left, np.nan))
            output_groups.append(np.where(paired, right, np.nan))
            counts.append((measured.sum(axis=1), paired.sum(axis=1)))
        qi, si = input_groups
        qo, so = output_groups
        (native_q, paired_q), (native_s, paired_s) = counts
        eligible = full[batch].to_numpy()
        record = pd.DataFrame(dict(case=case, batch=batch, feature=before.intensity.index,
                                   full_eligible=eligible, source_qc_cells=native_q, paired_qc_cells=paired_q,
                                   source_sample_cells=native_s, paired_sample_cells=paired_s))
        q_enough = eligible & (paired_q >= policy.min_qc_for_metric)
        d_enough = q_enough & (paired_s >= policy.min_subject_for_d_ratio)
        for phase, values in (("before", qi), ("after", qo)):
            centers = pd.DataFrame(np.log2(values)).median(axis=1).to_numpy()
            record[f"qc_log2_median_{phase}"] = np.where(q_enough, centers, np.nan)
        _paired_levels(record, "qc_rsd_pct", 100 * stable_cv(qi), 100 * stable_cv(qo), q_enough)
        _paired_levels(record, "d_ratio_pct", stable_d_ratio(qi, si), stable_d_ratio(qo, so), d_enough)
        times = orders[batches.eq(batch) & qc].to_numpy()
        _paired_levels(record, "abs_qc_order_rho", _order_correlation(qi, times),
                       _order_correlation(qo, times), eligible)
        rows.append(record)
    features = pd.concat(rows, ignore_index=True)
    batches = pd.DataFrame([dict(case=case, batch=name, **summarize_pairs(group))
                            for name, group in features.groupby("batch", sort=False)])
    return features, batches, paired_summary(features)


def paired_summary(features):
    """Use the same measured endpoints for fitting and independent re-aggregation."""
    summary = summarize_pairs(features)
    # Compare each feature on the same eligible batches. QC composition may differ between studies.
    centers = features.groupby("feature")[["qc_log2_median_before", "qc_log2_median_after"]]
    spans = (centers.max() - centers.min()).loc[centers.count().min(axis=1).ge(2)]
    summary["qc_batch_span_paired_features"] = len(spans)
    summary["qc_batch_span_before_median_log2"] = spans.qc_log2_median_before.median() if len(spans) else np.nan
    summary["qc_batch_span_after_median_log2"] = spans.qc_log2_median_after.median() if len(spans) else np.nan
    change = spans.qc_log2_median_after - spans.qc_log2_median_before
    summary["qc_batch_span_change_median_log2"] = change.median() if len(spans) else np.nan
    return summary
