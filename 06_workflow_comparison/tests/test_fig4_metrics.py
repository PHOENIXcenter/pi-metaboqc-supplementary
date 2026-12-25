"""Regression tests for the metric definition, aggregation, and saved fit."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SECTION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SECTION), str(SECTION.parent), str(SECTION / "scripts")]
from fig4_metrics import HeldOutQC, d_ratio, prepare_figure_data, rsd


def test_d_ratio_uses_project_denominator_and_handles_constant_groups():
    qc = pd.DataFrame([[1, 2, 3], [2, 2, 2], [1, 2, 3], [1, 1, 1], [1, 2, np.nan]])
    study = pd.DataFrame([[2, 4, 6], [1, 2, 3], [4, 4, 4], [7, 7, 7], [2, 4, 6]])
    np.testing.assert_allclose(d_ratio(qc, study), [100 / np.sqrt(5), 0, 100, np.nan, np.nan])


def test_pooled_qc_rsd_uses_observations_rather_than_an_average_of_batch_rsds():
    q = pd.DataFrame([[9, 10, 11, 19, 20, 21, 20]])
    evaluator = HeldOutQC.__new__(HeldOutQC)
    evaluator.batch_ids = ["B1", "B2"]
    evaluator.batches = np.array(["B1"] * 3 + ["B2"] * 4)
    evaluator.qc = np.ones(7, dtype=bool)
    out = evaluator.summarize({"Raw": q}, include_pooled=True).set_index("scope")
    np.testing.assert_allclose(out.loc["Pooled", "value_pct"], rsd(q).iloc[0])
    assert out.loc["Pooled", "qc_observations"] == 7
    assert out.loc["Pooled", "value_pct"] > out.loc[["B1", "B2"], "value_pct"].max()


def test_verified_demo_retains_approved_panel_support_and_values():
    root = SECTION / "outputs/current/full_workflow_comparison-demo"
    a, b, c, support, details = prepare_figure_data(root)
    assert c.groupby("scope").size().to_dict() == dict(B1=3042, B2=3042, B3=3042, Pooled=3042)
    assert details["pooled_candidate_qc_cells"] == 14765
    for actual, name in (
        (a, "Fig4A_By_Feature.csv"), (b, "Fig4B_Held_Out_By_Feature.csv"),
        (c, "Fig4C_Internal_By_Feature.csv"), (support, "Fig4_QC_Support.csv.gz"),
    ):
        expected = pd.read_csv(root / "figure4" / name)
        actual = actual.reset_index(drop=True).copy()
        for key in ("qc_observations", "study_observations"):
            if key in actual:
                actual[key] = pd.to_numeric(actual[key])
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-10)
    a = a.query("support == 'available'").groupby(["arm", "metric", "state"]).value_pct.median()
    np.testing.assert_allclose(
        [a.loc[(arm, "D-ratio", "Workflow endpoint")] for arm in ("pi_auto", "pmp", "notame", "pcpfm")],
        [6.35958, 5.19141, 14.457, 26.732], atol=.012, rtol=0,
    )
    assert b.groupby("arm").feature_id.nunique().to_dict() == {"pi_auto": 247, "pmp": 287}
    pmp = b.query("arm == 'pmp'").pivot(index=["scope", "feature_id"], columns="state", values="value_pct")
    change = (pmp["Held-out"] - pmp["Raw"]).groupby(level="scope").median()
    assert change.loc[["B1", "B2", "B3"]].gt(0).all() and change.loc["Pooled"] < 0
    assert details["matched_candidate_features"] == c.feature_id.nunique() == 338
    assert details["matched_candidate_qc_cells"] == len(support.query("panel == 'C'")) == 14765


def test_workflow_names_protect_the_saved_fit():
    from workflow_report import REFERENCE, RUNS, select_run, verify_run

    assert select_run() == REFERENCE
    assert select_run("trial-1") == RUNS / "trial-1"
    for unsafe in ("", ".", "..", "../current", str(REFERENCE)):
        with pytest.raises(ValueError):
            select_run(unsafe)
    with pytest.raises(ValueError, match="unfinished"):
        verify_run(REFERENCE, pending_pcpfm=True)


def test_supplementary_statistics_on_portable_data():
    from workflow_report import REFERENCE, verify_run
    from workflow_statistics import residual_batch, table_s8

    run = verify_run(REFERENCE)
    actual = table_s8(run)
    expected = pd.read_csv(SECTION / "outputs/portable/Table_S8.csv")
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-10)
    assert actual.samples.eq(398).all() and actual.paired_sample_distances.eq(79003).all()
    diagnostic = residual_batch(REFERENCE, run)
    assert diagnostic["features_with_informative_tiger_agreement"] == 345
    np.testing.assert_allclose(list(diagnostic["median_between_batch_share_of_qc_sum_of_squares"].values()),
                               [.74043, .00442, .01459], atol=5e-6)
    assert diagnostic["tiger_agreement"] == pytest.approx(.66954227)
    assert diagnostic["tiger_agreement_qc_variance_with_batch_centers_removed"] == pytest.approx(.6713102)
