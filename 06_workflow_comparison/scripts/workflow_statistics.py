"""SI Table S8 and Section S9, using only verified intensity data and saved fold assignments."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr, t as student_t

from fig4_metrics import HeldOutQC, QCSupportPolicy
from run_native_full_workflows import ARMS
from workflow_report import verify_portable
from pimqc.processing.correction.oof_consistency import (
    _canberra_agreement, original_oof_support,
)
from pimqc.processing.correction.qc_validation import (
    build_feature_batch_evaluation_support, build_feature_batch_qc_support,
)


def _paired_ranks(raw, final, ids):
    """Rank on matching observed positions per feature without filling raw gaps."""
    x = raw.loc[final.index, ids].to_numpy(dtype=float)
    y = final.loc[:, ids].to_numpy(dtype=float)
    valid = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y > 0)
    return tuple(rankdata(np.where(valid, a, np.nan), axis=1, method="average", nan_policy="omit")
                 for a in (x, y))


def _distance_signature(ranks):
    """RMS distance over observed feature pairs. Equivalent to scaled Euclidean on complete panels."""
    mask = np.isfinite(ranks)
    if not mask.any():
        return np.array([])
    z = (ranks - np.nanmean(ranks, axis=1, keepdims=True)) / np.nanstd(ranks, axis=1, ddof=1, keepdims=True)
    if mask.all():
        return pdist(z.T, metric="euclidean") / np.sqrt(len(z))
    z = np.where(mask, z, 0.)
    valid = mask.astype(float)
    counts = valid.T @ valid
    partial = (z * z).T @ valid
    ss = np.maximum(partial + partial.T - 2 * (z.T @ z), 0.)
    result = np.divide(ss, counts, out=np.full_like(ss, np.nan), where=counts > 0)
    return np.sqrt(result[np.triu_indices(len(result), 1)])


def _structure_row(raw, matrix, sample_ids, scope, arm, seed):
    a, b = _paired_ranks(raw, matrix, sample_ids)
    # Drop only rows that cannot define a paired, nonconstant standardized rank.
    valid = (np.isfinite(a).sum(axis=1) >= 2)
    for ranks in (a, b):
        valid &= (np.max(np.where(np.isfinite(ranks), ranks, -np.inf), axis=1) >
                  np.min(np.where(np.isfinite(ranks), ranks, np.inf), axis=1))
    a, b = a[valid], b[valid]

    def estimate(keep):
        x, y = _distance_signature(a[keep]), _distance_signature(b[keep])
        match = np.isfinite(x) & np.isfinite(y)
        rho = spearmanr(x[match], y[match]).statistic if match.sum() > 2 else np.nan
        return float(rho), int(match.sum())

    point, n_pairs = estimate(slice(None))
    replicates = []
    if len(a) >= 20:
        blocks = np.array_split(np.random.default_rng(seed).permutation(len(a)), 10)
        for omitted in blocks:
            value, _ = estimate(np.setdiff1d(np.arange(len(a)), omitted))
            if np.isfinite(value):
                replicates.append(value)
    lo = hi = np.nan
    if len(replicates) >= 2 and np.isfinite(point):
        se = np.sqrt((len(replicates) - 1) * np.var(replicates))
        margin = student_t.ppf(.975, len(replicates) - 1) * se
        lo, hi = max(-1., point - margin), min(1., point + margin)
    presence = np.isfinite(a).astype(float)
    overlap = (presence.T @ presence)[np.triu_indices(len(sample_ids), 1)]
    return {"dataset": "demo", "arm": arm, "scope": scope, "final_features": len(matrix),
            "paired_variable_features": len(a), "samples": len(sample_ids),
            "paired_sample_distances": n_pairs, "min_features_per_pair": int(overlap.min()),
            "max_features_per_pair": int(overlap.max()), "distance_rank_spearman_rho_vs_raw": point,
            "ci95_low": lo, "ci95_high": hi, "ci_method": "delete-10%-feature-block jackknife t interval",
            "interpretation": "RMS distance of standardized feature ranks on within-workflow paired observations."}


def _permanova_components(values: np.ndarray, labels: np.ndarray):
    """Return Euclidean PERMANOVA R2 and pseudo-F from sample-by-feature values."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    n_samples = len(labels)
    levels = list(dict.fromkeys(labels.tolist()))
    n_groups = len(levels)
    grand = values.mean(axis=0)
    total_by_feature = np.sum((values - grand) ** 2, axis=0)
    between_by_feature = np.zeros(values.shape[1], dtype=float)
    for level in levels:
        group = values[labels == level]
        if len(group):
            between_by_feature += len(group) * (group.mean(axis=0) - grand) ** 2
    total = float(total_by_feature.sum())
    between = float(between_by_feature.sum())
    within = total - between
    r2 = between / total if total > 0 else np.nan
    denominator = within / (n_samples - n_groups) if n_samples > n_groups and within > 0 else np.nan
    pseudo_f = (between / (n_groups - 1)) / denominator if n_groups > 1 and np.isfinite(denominator) else np.nan
    return r2, pseudo_f, total_by_feature, between_by_feature


def _batch_association_endpoints(metadata: pd.DataFrame,
                                 finals: dict[str, pd.DataFrame], *,
                                 draws: int = 2000, permutations: int = 999):
    """Measure final-matrix association with batch using linear-intensity inputs."""
    study = metadata.loc[metadata["Sample Type"].eq("Sample")]
    sample_ids = study.index
    labels = study["Batch"].astype(str).to_numpy()
    if len(set(labels)) < 2:
        return pd.DataFrame()
    rows = []
    for arm, matrix in finals.items():
        final_values = matrix.loc[:, sample_ids].to_numpy(dtype=float)
        valid = (np.isfinite(final_values) & (final_values > 0)).all(axis=1)
        if valid.sum() < 3:
            rows.append({"dataset": "demo", "arm": arm, "status": "insufficient_complete_features"})
            continue
        fit_log = np.log2(final_values[valid]).T
        means = fit_log.mean(axis=0)
        scales = fit_log.std(axis=0, ddof=1)
        usable = np.isfinite(scales) & (scales > 0)
        fit_z = ((fit_log[:, usable] - means[usable]) / scales[usable])
        if fit_z.shape[1] < 2:
            rows.append({"dataset": "demo", "arm": arm, "status": "insufficient_variable_features"})
            continue

        observed_r2, observed_f, total_by_feature, between_by_feature = _permanova_components(fit_z, labels)
        rng = np.random.default_rng(83000 + ARMS.index(arm) if arm in ARMS else 83000)
        bootstrap_indices = rng.integers(0, fit_z.shape[1], size=(draws, fit_z.shape[1]))
        total_draws = total_by_feature[bootstrap_indices].sum(axis=1)
        between_draws = between_by_feature[bootstrap_indices].sum(axis=1)
        r2_draws = np.divide(between_draws, total_draws,
                             out=np.full(draws, np.nan), where=total_draws > 0)
        n_groups = len(set(labels))
        n_samples = len(labels)
        within_draws = total_draws - between_draws
        f_draws = np.divide(
            between_draws / max(1, n_groups - 1),
            within_draws / max(1, n_samples - n_groups),
            out=np.full(draws, np.nan), where=within_draws > 0,
        )

        permutation_f = np.empty(permutations, dtype=float)
        for i in range(permutations):
            _, permutation_f[i], _, _ = _permanova_components(fit_z, rng.permutation(labels))
        p_value = float((1 + np.sum(permutation_f >= observed_f)) / (permutations + 1))
        r2_low, r2_high = np.nanquantile(r2_draws, (0.025, 0.975))
        f_low, f_high = np.nanquantile(f_draws, (0.025, 0.975))
        rows.append({
            "dataset": "demo", "arm": arm, "status": "estimated", "scope": "all_study",
            "samples": n_samples, "batches": n_groups, "features": int(fit_z.shape[1]),
            "pseudo_f": observed_f, "pseudo_f_ci95_low": float(f_low),
            "pseudo_f_ci95_high": float(f_high), "r2": observed_r2,
            "r2_ci95_low": float(r2_low), "r2_ci95_high": float(r2_high),
            "permutation_p_value": p_value, "permutations": permutations,
            "ci_method": "percentile bootstrap over features",
            "interpretation": "PERMANOVA-style multivariate batch association on log2-transformed linear final values, standardized within feature.",
        })
    return pd.DataFrame(rows)


def table_s8(verified):
    raw, meta, finals = verified["raw"], verified["meta"], verified["finals"]
    study = meta.index[meta["Sample Type"].eq("Sample")]
    structure = pd.DataFrame([
        _structure_row(raw, finals[arm], study, "all_study", arm, 82000) for arm in ARMS
    ])
    batch = _batch_association_endpoints(meta, finals)
    if not batch.status.eq("estimated").all():
        raise ValueError("Insufficient data for batch association.")
    return structure.merge(batch, on=["dataset", "arm", "samples", "scope"], validate="one_to_one",
                           suffixes=("_distance", "_batch"))


def sum_squares(qc, scopes):
    """Return total and within-batch sums of squares for each feature."""
    total = qc.sub(qc.mean(axis=1), axis=0).pow(2).sum(axis=1)
    within = sum(
        part.sub(part.mean(axis=1), axis=0).pow(2).sum(axis=1)
        for part in (qc.loc[:, mask] for mask in scopes.values())
    )
    return total, within


def residual_batch(run, verified):
    folder, manifest = verify_portable(run, verified)
    policy = QCSupportPolicy(**verified["info"]["qc_support_policy"])
    model = HeldOutQC(verified["raw"], verified["meta"], verified["folds"], policy)
    method = "TIGER"
    scopes = model.scopes(False)
    frames = {m: model.pi(folder, m) for m in (method, "SERRF", "QC-RSC")}
    shared = frames[method]["Raw"].notna()
    for candidate in ("SERRF", "QC-RSC"):
        shared &= frames[candidate]["Raw"].notna().reindex(
            index=shared.index, columns=shared.columns, fill_value=False
        )
    shared = shared.loc[model.batch_support(shared.where(shared)).ge(3).all(axis=1)]
    fractions = {}
    for state, matrix in frames[method].items():
        total, within = sum_squares(matrix.loc[shared.index].where(shared), scopes)
        fractions[state] = float(((total - within) / total.where(total > 0)).median())
    original, full, held, evidence = model.pi_inputs(folder, method)
    b, q, s = model.batches, model.qc, model.study
    eligible = build_feature_batch_qc_support(
        original, b, q, model.order, blank_mask=~(q | s),
        fold_ids=model.fold_ids, support_policy=policy,
    )["oof_eligible"].loc[:, b].to_numpy(bool)
    expected = original_oof_support(original, b, q, s, model.fold_ids, eligible)
    common = expected.to_numpy()
    for matrix in (full, held):
        values = matrix.to_numpy()
        common = common & np.isfinite(values) & (values > 0)
    valid = build_feature_batch_evaluation_support(
        original, full, b, q, s, support_mask=common, require_subject=True,
        support_policy=policy,
    )["evaluation_support_mask"].to_numpy()
    evidence = evidence.reindex(original.index)
    use = evidence["paired"].eq(True)
    f_q, h_q = (v.where(valid).loc[use, q] for v in (full, held))
    np.testing.assert_array_equal(f_q.count(axis=1), evidence.loc[use, "paired_qc_count"])
    study_sd = full.where(valid).loc[use, s].std(axis=1)

    def metrics(matrix, drop_batch_centers):
        total_ss, within_ss = sum_squares(matrix, scopes)
        ss = within_ss if drop_batch_centers else total_ss
        sd = np.sqrt(ss / (matrix.count(axis=1) - 1))
        return (sd / matrix.mean(axis=1), 100 * sd / np.hypot(sd, study_sd))

    def agreement(remove):
        left, right = (metrics(frame, remove) for frame in (f_q, h_q))
        if not remove:
            for x, col in zip((*left, *right), (
                "full_qc_rsd", "full_d_ratio", "oof_qc_rsd", "oof_d_ratio",
            )):
                np.testing.assert_allclose(x, evidence.loc[use, col], rtol=1e-9, atol=1e-12)
        return float(np.mean([
            _canberra_agreement(x.to_numpy(), y.to_numpy()).mean()
            for x, y in zip(left, right)
        ]))

    pooled = agreement(False)
    np.testing.assert_allclose(pooled, manifest["conditional_scores"][method])
    return {
        "common_three_candidate_features": int(len(shared)),
        "common_measured_qc_positions": int(shared.to_numpy().sum()),
        "median_between_batch_share_of_qc_sum_of_squares": fractions,
        "features_with_informative_tiger_agreement": int(use.sum()),
        "tiger_agreement": pooled,
        "tiger_agreement_qc_variance_with_batch_centers_removed": agreement(True),
    }

