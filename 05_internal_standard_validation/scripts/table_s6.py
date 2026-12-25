"""Build both parts of Table S6 from CSV records without importing a fitting backend."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from study_runtime.file_identity import file_sha256

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
STANDARDS = ["CA-d4", "CDCA-d4", "Carnitine C10:0-d3", "Choline-d4", "Phenylalanine-d5"]
CORRECTION = ["Raw", "RUV-III (leave one out)", "Cubic spline correction"]
NORMALIZATION = ["Log only", "TIC", "Median", "PQN", "MDFC"]
TABLES = {
    "standard_holdout": ("standard_endpoints.csv", "standard_holdout_audit.csv"),
    "normalization_holdout": ("internal_standard_precision.csv", "heldout_qc_predictions.csv"),
}


def report_inputs(run_id=None):
    """Check only the files consumed by the report. Missing tables never trigger a fit."""
    directory = OUTPUTS / (run_id or "current")
    if directory.resolve().parent != OUTPUTS.resolve():
        raise ValueError("Select a run under the module's outputs directory.")
    paths = [directory / task / name for task, names in TABLES.items()
             for name in (*names, "experiment_manifest.json")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Table S6 inputs\n" + "\n".join(missing))
    for task, names in TABLES.items():
        folder = directory / task
        manifest = json.loads((folder / "experiment_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status", "ok") != "ok" or manifest["run_id"] != directory.name:
            raise ValueError(f"Run identity or status mismatch in {folder}")
        for name in names:
            if file_sha256(folder / name) != manifest["files"][name]:
                raise ValueError(f"Input checksum mismatch for {folder / name}")
    return directory


def correction_table(directory):
    """Summarize the five measured standards separately for each analytical role."""
    base = directory / "standard_holdout"
    audit = pd.read_csv(base / "standard_holdout_audit.csv").set_index("target")
    if (sorted(audit.index) != sorted(STANDARDS) or audit.target_in_control_set.any()
            or not audit.observed_supported_controls.eq(4).all()
            or not audit.study_responses_for_calibration.eq(0).all()
            or not audit.max_target_shift_change_after_study_mutation.le(1e-9).all()):
        raise ValueError("The leave-one-standard-out audit failed.")
    endpoints = pd.read_csv(base / "standard_endpoints.csv")
    keys = ["method", "role", "standard"]
    expected = pd.MultiIndex.from_product([CORRECTION, ["Sample", "QC"], STANDARDS], names=keys)
    metrics = ["CV_pct", "robust_CV_pct", "max_batch_offset_pct", "max_abs_order_rho"]
    rows = endpoints.set_index(keys, verify_integrity=True).reindex(expected)
    n = rows.index.get_level_values("role").map({"Sample": 398, "QC": 44})
    if len(endpoints) != len(expected) or not rows.n.eq(n).all() or not np.isfinite(rows[metrics]).all().all():
        raise ValueError("Incomplete measured support across methods, standards or roles.")
    table = rows.groupby(level=["method", "role"], sort=False)[["n", *metrics]].median().reset_index()
    table["n"] = table.n.astype(int)
    table["method"] = table.method.replace({"Raw": "Raw data"})
    table.columns = ["Method", "Role", "Injections / standard", "CV (%)", "Robust CV (%)",
                     "Maximum batch offset (%)", "Maximum |order ρ|"]
    return table


def normalization_table(directory):
    """Recalculate bias, RMSE and absolute error from individual held-out QC errors."""
    base = directory / "normalization_holdout"
    cells = pd.read_csv(base / "heldout_qc_predictions.csv")
    keys = ["method", "standard"]
    expected = pd.MultiIndex.from_product([NORMALIZATION, STANDARDS], names=keys)
    if (len(cells) != 1100 or cells.duplicated([*keys, "sample"]).any()
            or cells["sample"].nunique() != 44 or set(cells.fold) != set(range(1, 6))
            or not cells.groupby("sample").fold.nunique().eq(1).all()
            or not np.isfinite(cells.log2_error).all()):
        raise ValueError("Expected five folds and one measured error per QC, method and standard.")
    np.testing.assert_allclose(cells.log2_error, cells.heldout_log2_intensity - cells.training_log2_median,
                               rtol=0, atol=1e-12)
    detail = cells.groupby(keys).log2_error.agg(
        heldout_qcs="size", measured_pairs="count", mean_log2_bias="mean",
        rmse_log2=lambda x: np.sqrt(x.pow(2).mean()),
        median_abs_log2_error=lambda x: x.abs().median(),
    ).reindex(expected)
    saved = pd.read_csv(base / "internal_standard_precision.csv").set_index(keys, verify_integrity=True)
    if len(saved) != len(expected) or not detail.measured_pairs.eq(44).all():
        raise ValueError("Expected 44 QC pairs for each of 25 method and standard combinations.")
    pd.testing.assert_frame_equal(detail, saved.reindex(expected), atol=1e-12, rtol=1e-12)
    metrics = ["measured_pairs", "mean_log2_bias", "rmse_log2", "median_abs_log2_error"]
    table = detail[metrics].abs().groupby(level="method", sort=False).median().reset_index()
    table["measured_pairs"] = table.measured_pairs.astype(int)
    table.columns = ["Normalization method", "QC pairs / standard", "Median absolute bias (log₂)",
                     "Median RMSE (log₂)", "Median absolute error (log₂)"]
    rmse = detail.rmse_log2.unstack("method").loc[STANDARDS, NORMALIZATION]
    return table, rmse


def save_report(directory):
    """Export the two SI tables for a new fit, retaining the original analytical records."""
    target = directory / "report"
    if directory.resolve() == (OUTPUTS / "current").resolve():
        raise ValueError("The reference directory is read-only.")
    upper = correction_table(directory)
    lower, _ = normalization_table(directory)
    target.mkdir(exist_ok=False)
    upper.to_csv(target / "Table_S6_correction.csv", index=False, float_format="%.2f")
    lower.to_csv(target / "Table_S6_normalization.csv", index=False, float_format="%.3f")
    return target
