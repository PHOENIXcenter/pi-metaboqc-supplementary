"""Paired dispersion, batch and acquisition-order endpoints for measured isotope standards."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr



def summarize_holdout(matrices, meta):
    """Use identical originally measured analytical injections for every arm."""
    overall = []
    within = []
    for method, matrix in matrices.items():
        for role in ("Sample", "QC"):
            samples = meta.index[meta["Sample Type"].eq(role)]
            for feature, row in matrix.loc[:, samples].iterrows():
                if not np.isfinite(row).all() or not row.gt(0).all():
                    raise ValueError(f"Incomplete common support for {method} / {feature} / {role}")
                median = row.median()
                per_batch = []
                for batch_name, block in meta.loc[samples].groupby("Batch"):
                    values = row.loc[block.index]
                    rho = spearmanr(block["Inject Order"], values).statistic
                    record = {"method": method, "standard": feature, "role": role,
                              "batch": batch_name, "n": len(values),
                              "CV_pct": 100 * values.std(ddof=1) / values.mean(),
                              "median_deviation_pct": 100 * (values.median() / median - 1),
                              "order_rho": rho}
                    within.append(record)
                    per_batch.append(record)
                detail = pd.DataFrame(per_batch)
                overall.append({"method": method, "standard": feature, "role": role, "n": len(row),
                                "CV_pct": 100 * row.std(ddof=1) / row.mean(),
                                "robust_CV_pct": 100 * 1.4826 * (row - median).abs().median() / median,
                                "max_batch_offset_pct": detail.median_deviation_pct.abs().max(),
                                "max_abs_order_rho": detail.order_rho.abs().max()})
    return pd.DataFrame(overall), pd.DataFrame(within)


ENDPOINTS = {
    "CV_pct": "Conventional CV (%)",
    "robust_CV_pct": "Robust CV (%)",
    "max_batch_offset_pct": "Maximum absolute batch median deviation (%)",
    "max_abs_order_rho": "Maximum within-batch |order correlation|",
}


def pairwise_changes(summary):
    sample = summary.loc[summary.role.eq("Sample")].set_index(["method", "standard"])
    before = sample.xs("Raw")[list(ENDPOINTS)]
    rows = []
    for method in sample.index.get_level_values("method").unique().difference(["Raw"], sort=False):
        after = sample.xs(method)[list(ENDPOINTS)].reindex(before.index)
        for endpoint, label in ENDPOINTS.items():
            change = after[endpoint] - before[endpoint]
            rows.append({"method": method, "endpoint": label, "standards": len(change),
                         "lower_after": int(change.lt(0).sum()), "unchanged": int(change.eq(0).sum()),
                         "higher_after": int(change.gt(0).sum()), "median_paired_change": change.median()})
    return pd.DataFrame(rows)
