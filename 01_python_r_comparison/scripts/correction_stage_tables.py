"""Summarize current paired correction Full fits on common measured support."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pimqc.statistics.dispersion import stable_cv, stable_d_ratio
from stage_comparison_metrics import SEEDS, read_input, read_matrix, safe_rmse, sha


SECTION = Path(__file__).resolve().parents[1]
PRODUCTION = "five_seed"
SPLINE = "five_seed_spline"
SINGLE_SEED = "single_seed"
STUDIES = {
    "SERRF": PRODUCTION,
    "RUV-III": PRODUCTION,
    "WaveICA 2.0": PRODUCTION,
    "QC-RLSC": PRODUCTION,
    "QC-RSC": PRODUCTION,
    "MetaNorm-rLOESS": PRODUCTION,
    "MetaNorm-rGAM": PRODUCTION,
    "MetaNorm-tGAM": PRODUCTION,
    "QC-SVR": PRODUCTION,
    "TIGER": PRODUCTION,
    "QC-RFSC": PRODUCTION,
    "Cubic spline correction": SPLINE,
}








def agreement_rows(method, seed, original, outputs, roles, *, support=None, protocol=None):
    left, right = outputs["python"], outputs["r"]
    observed = np.isfinite(original) & (original > 0)
    if support is not None:
        observed &= support
    comparable = observed & np.isfinite(left) & (left > 0) & np.isfinite(right) & (right > 0)
    rows = []
    for name, columns in (("Study", roles == "Sample"), ("QC", roles == "QC"), ("Study + QC", np.isin(roles, ["QC", "Sample"]))):
        selected = comparable & columns
        eligible = observed & columns
        python, r = left[selected], right[selected]
        rho, p_value = (spearmanr(python, r)
                        if len(python) >= 3 and np.ptp(python) > 0 and np.ptp(r) > 0
                        else (np.nan, np.nan))
        rows.append(dict(protocol=protocol or STUDIES[method], method=method, seed=seed, population=name,
                         observed_cells=int(eligible.sum()), paired_cells=len(python), scale="log2(1+x)",
                         rmse=safe_rmse(np.log2(1 + python) - np.log2(1 + r)), spearman_pooled=rho,
                         spearman_p_value=p_value,
                         finite_mask_disagreements=int(np.sum(eligible & (np.isfinite(left) != np.isfinite(right))))))
    return rows, comparable


def quality_rows(method, seed, original, outputs, roles, comparable, batches, *, protocol=None):
    rows = []
    frames = {"input": original, **outputs}
    batch_labels = list(dict.fromkeys(np.asarray(batches, dtype=str)))
    vectors = {backend: {"qc_rsd_pct": {}, "sample_rsd_pct": {}, "d_ratio_pct": {}}
               for backend in frames}
    for batch in batch_labels:
        in_batch = np.asarray(batches, dtype=str) == batch
        qc, study = (roles == "QC") & in_batch, (roles == "Sample") & in_batch
        for backend, frame in frames.items():
            qc_values = np.where(comparable[:, qc], frame[:, qc], np.nan)
            study_values = np.where(comparable[:, study], frame[:, study], np.nan)
            rsd = 100 * stable_cv(qc_values)
            sample_rsd = 100 * stable_cv(study_values)
            d_ratio = stable_d_ratio(qc_values, study_values)
            values = {"qc_rsd_pct": rsd, "sample_rsd_pct": sample_rsd, "d_ratio_pct": d_ratio}
            record = dict(protocol=protocol or STUDIES[method], method=method, seed=seed,
                          backend=backend, scope=batch)
            for name, vector in values.items():
                record[name] = float(np.nanmedian(vector)) if np.isfinite(vector).any() else np.nan
                record[name.replace("_pct", "_features")] = int(np.isfinite(vector).sum())
                vectors[backend][name][batch] = vector
            rows.append(record)
    # Retain a transparent equal-batch summary for compact cross-seed tables.
    for backend in frames:
        record = dict(protocol=protocol or STUDIES[method], method=method, seed=seed,
                      backend=backend, scope="all_batches_equal_weight")
        for name in ("qc_rsd_pct", "sample_rsd_pct", "d_ratio_pct"):
            by_batch = pd.DataFrame(vectors[backend][name], index=np.arange(original.shape[0]))
            common_features = by_batch.notna().all(axis=1)
            equal_batch_feature_values = by_batch.loc[common_features].mean(axis=1).to_numpy(dtype=float)
            record[name] = (float(np.nanmedian(equal_batch_feature_values))
                            if equal_batch_feature_values.size else np.nan)
            record[name.replace("_pct", "_features")] = int(equal_batch_feature_values.size)
        rows.append(record)
    return rows


