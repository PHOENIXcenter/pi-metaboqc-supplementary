"""Assemble stage input and backend values for the notebooks' paired comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from stage_comparison_metrics import analysis_sample_ids, read_input, read_matrix


def paired_values(section, stage, matrices, seed, output_dir, cells=None, *, input_dir=None):
    """Export all coordinates at one seed and return the requested preview in long form."""
    section = Path(section)
    input_dir = section / "inputs" if input_dir is None else Path(input_dir)
    original, metadata = read_input(input_dir / f"{stage}_input.csv", {"sample_name": "Sample Name"})
    selected = matrices.loc[matrices["seed"].eq(seed) & matrices["phase"].eq("full")]
    if selected.empty:
        raise ValueError(f"No saved Full fits for seed {seed} in {stage}.")
    if stage == "normalization" and "sample_scope" in selected:
        if not selected["sample_scope"].eq("QC_and_study").all():
            raise ValueError("Normalization matrices must use the same sample domain.")
        samples = analysis_sample_ids(original.columns, metadata["Sample Type"], "QC", "Sample")
        original, metadata = original.loc[:, samples], metadata.loc[samples]
    if cells is None:
        observed = np.isfinite(original) & (original > 0)
        mask = ~observed if stage == "imputation" else observed
        cells = []
        for role in ("Sample", "QC"):
            samples = metadata.index[metadata["Sample Type"].eq(role)]
            available = np.argwhere(mask.loc[:, samples].to_numpy())
            if available.size:
                row, col = available[0]
                cells.append((original.index[row], samples[col]))
    if not cells:
        raise ValueError("Select at least one (feature, sample) pair.")
    for feature, sample in cells:
        if feature not in original.index or sample not in original.columns:
            raise KeyError(f"Unknown coordinate in {stage}: {feature}, {sample}")

    index = pd.MultiIndex.from_product([original.index, original.columns], names=["feature", "sample"])
    columns = {"role": np.tile(metadata["Sample Type"].to_numpy(), len(original)),
               "input": original.to_numpy().ravel()}
    preview = []
    for method, runs in selected.groupby("method", sort=False):
        paths = runs.set_index("backend", verify_integrity=True)["path"]
        frames = {}
        for backend in ("python", "r"):
            values = read_matrix(section / paths.at[backend], original)
            columns[f"{method} [{backend}]"] = values.ravel()
            frames[backend] = pd.DataFrame(values, index=original.index, columns=original.columns)
        for feature, sample in cells:
            preview.append({"method": method, "seed": seed, "feature": feature, "sample": sample,
                            "role": metadata.at[sample, "Sample Type"], "input": original.at[feature, sample],
                            "python": frames["python"].at[feature, sample], "r": frames["r"].at[feature, sample]})
    target = Path(output_dir) / f"{stage}_raw_values_seed{seed}.csv.gz"
    pd.DataFrame(columns, index=index).to_csv(target, compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
    return pd.DataFrame(preview)


def full_fit_times(timing):
    """Pair recorded wall times within method and seed, then summarize each method."""
    full = timing.loc[timing["phase"].eq("full")]
    full = full.copy()
    full["workers"] = full.get("workers", pd.Series("unrecorded", index=full.index)).fillna("unrecorded")
    keys = ["protocol", "method", "timing_scope", "workers"]
    pairs = full.pivot(index=[*keys, "seed"], columns="backend", values="seconds")[["python", "r"]]
    if pairs.isna().any().any() or (pairs <= 0).any().any():
        raise ValueError("Every Full-fit time requires a positive same-seed Python and R measurement.")
    pairs["log_ratio"] = np.log(pairs["python"] / pairs["r"])
    summary = pairs.groupby(keys, sort=False).agg(
        paired_seeds=("python", "size"), python_mean_seconds=("python", "mean"),
        r_mean_seconds=("r", "mean"), mean_log_ratio=("log_ratio", "mean"),
        sd_log_ratio=("log_ratio", "std")
    )
    repeats = summary["paired_seeds"]
    mean = summary.pop("mean_log_ratio")
    standard_error = summary.pop("sd_log_ratio") / np.sqrt(repeats)
    margin = t.ppf(0.975, repeats - 1) * standard_error
    summary["geometric_python_over_r"] = np.exp(mean)
    summary["python_over_r_ci95_lower"] = np.exp(mean - margin)
    summary["python_over_r_ci95_upper"] = np.exp(mean + margin)
    return summary.reset_index()

