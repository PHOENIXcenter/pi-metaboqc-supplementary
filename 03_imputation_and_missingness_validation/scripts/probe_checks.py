"""Recompute outer errors from saved predictions, coordinates and truth."""
import os
import numpy as np
import pandas as pd
from imputation_evaluation import MECHANISMS, RATES
from independent_probe_recovery import METHODS as PROBE_METHODS, TRUTHS, BASELINES, SEEDS, unpack


def verify(root, data):
    for (seed, mech, pct), block in data.groupby(
        ["matrix_seed", "mechanism", "baseline_nominal"]
    ):
        truth, _, native, outer = unpack(
            os.path.join(root, "datasets"), seed, mech, pct
        )
        with np.load(
            os.path.join(root, "predictions", f"s{seed}_{mech}_p{pct}.npz")
        ) as archive:
            rr, cc = archive["outer_coords"].T
            np.testing.assert_array_equal(
                archive["outer_coords"], np.argwhere(outer.to_numpy())
            )
            ref = np.log1p(truth.to_numpy()[rr, cc]) / np.log(2.0)
            np.testing.assert_allclose(ref, archive["outer_truth_log2p1"], atol=1e-12)
            for (mask_seed, rate), rows in block.groupby(["mask_seed", "mask_ratio"]):
                key = "base" if not rate else f"s{mask_seed}_r{int(round(rate * 100))}"
                if rate:
                    i, j = archive[key + "_inner_coords"].T
                    assert not (outer | native).to_numpy()[i, j].any()
                rows = rows.set_index("method").loc[list(PROBE_METHODS)]
                pred = archive[key + "_pred"]
                code = archive[key + "_source"]
                for k, name in enumerate(("unresolved", "native", "fallback")):
                    np.testing.assert_array_equal((code == k).sum(axis=1), rows[name])
                valid_pred = np.where(code == 0, np.nan, pred)
                nrmse = np.sqrt(np.mean((valid_pred - ref) ** 2, axis=1)) / np.ptp(ref)
                np.testing.assert_allclose(
                    nrmse, rows.full_nrmse, atol=1e-12, equal_nan=True
                )


def checked_frequencies(root):
    data = pd.read_csv(os.path.join(root, "outer_recovery.csv"))
    data = data.loc[data.mechanism.isin(MECHANISMS)].copy()
    if len(data) != 4428 or data.mask_ratio.eq(0).sum() != 108:
        raise ValueError("Expected 4,320 candidate estimates and 108 zero-mask baselines.")
    verify(root, data)
    selected = pd.read_csv(os.path.join(root, "selected_outer_recovery.csv"))
    keys = ["matrix_seed", "mechanism", "baseline_nominal", "mask_ratio", "mask_seed"]
    evaluations = data.loc[data.mask_ratio.gt(0), keys + ["selected"]].drop_duplicates()
    if evaluations.duplicated(keys).any():
        raise ValueError("Inconsistent winners among methods for the same mask.")
    expected = len(TRUTHS) * len(BASELINES) * len(MECHANISMS) * len(SEEDS)
    if (
        not evaluations.groupby("mask_ratio")
        .size()
        .reindex(RATES, fill_value=0)
        .eq(expected)
        .all()
    ):
        raise ValueError("Incomplete independent probe design.")
    freq = (
        evaluations.assign(winner=evaluations.selected.fillna("Unscored"))
        .groupby(["mask_ratio", "winner"])
        .size()
        .unstack(fill_value=0)
    )
    freq = freq.reindex(
        columns=[*PROBE_METHODS, "Unscored"], fill_value=0
    )
    if len(selected) != 720 or selected.duplicated(keys).any():
        raise ValueError("Incomplete or duplicated outer-mask winners.")
    aligned = selected.merge(evaluations, on=keys, validate="one_to_one", how="outer", suffixes=("_saved", "_computed"))
    if not aligned.selected_saved.eq(aligned.selected_computed).all():
        raise ValueError("The selected methods do not match the evaluation grid.")
    return freq
