"""Compare multiplicative normalization methods on held-out pooled QC injections."""
from pathlib import Path

import numpy as np
import pandas as pd
from pimqc import DataNormalizer


SECTION = Path(__file__).resolve().parents[1]
QUALITY_TABLE = (SECTION.parent / "02_case_studies/outputs/pi-metaboqc/04_Quality_Filtered"
                 / "Filtered_Data_Low-quality_Features.csv")


def measured_qcs(source):
    """Select the measured QCs directly from the quality-filtered tutorial export."""
    data = pd.read_csv(source, header=list(range(6)), index_col=0, float_precision="round_trip")
    metadata = data.columns.to_frame(index=False)
    qc = metadata["Sample Type"].eq("QC")
    frame = data.loc[:, qc.to_numpy()].copy()
    frame.columns = pd.MultiIndex.from_frame(metadata.loc[qc, ["Sample Name", "Batch", "Inject Order"]])
    if frame.shape != (250, 44) or frame.columns.get_level_values("Batch").nunique() != 3:
        raise ValueError("Expected 250 features and 44 pooled QC injections across three batches.")
    return frame


STANDARDS = ("CA-d4", "CDCA-d4", "Carnitine C10:0-d3", "Choline-d4", "Phenylalanine-d5")
METHODS = ("Log only", "TIC", "Median", "PQN", "MDFC")


def scaling_factors(frame, train, method, jobs):
    """Estimate per-injection divisors using only nonstandard measured features."""
    if method == "Log only":
        return pd.Series(1.0, index=frame.columns)
    if method in ("TIC", "Median"):
        sample_values = (frame.sum(axis=0, min_count=1) if method == "TIC"
                         else frame.median(axis=0))
        return sample_values / sample_values.loc[train].median()
    if method == "PQN":
        scaled = DataNormalizer.calc_pqn_normalization(frame, train)
    else:
        audit = {}
        scaled = DataNormalizer.calc_mdfc_normalization(frame, train, n_jobs=jobs, audit=audit)
        if audit["scaled_samples"] != frame.shape[1]:
            raise ValueError("MDFC passed through an injection without a scale estimate.")
    # Both native methods apply a single multiplicative divisor per injection.
    ratios = frame / scaled.where(scaled.gt(0))
    factor = ratios.median(axis=0)
    if not np.allclose(ratios.min(), factor) or not np.allclose(ratios.max(), factor):
        raise ValueError(f"{method} did not return a uniform per-injection divisor.")
    return factor


def evaluate(source, *, jobs=1):
    frame = source.copy()
    metadata = frame.columns.to_frame(index=False).set_index("Sample Name")
    metadata["Inject Order"] = pd.to_numeric(metadata["Inject Order"], errors="raise")
    if not metadata.index.is_unique or not frame.index.is_unique:
        raise ValueError("Expected unique injection and feature identifiers.")
    frame.columns = metadata.index
    frame = frame.where(np.isfinite(frame) & frame.gt(0))
    targets = frame.loc[list(STANDARDS)]
    donors = frame.drop(index=list(STANDARDS))
    # Distribute acquisition order within every batch across the five folds.
    ordered = metadata.sort_values(["Batch", "Inject Order"], kind="stable")
    fold = ordered.groupby("Batch", sort=False).cumcount().mod(5).reindex(frame.columns)
    if metadata.groupby("Batch").size().min() < 5:
        raise ValueError("Each analytical batch needs at least five QC injections.")
    rows = []
    for k in range(5):
        train = frame.columns[fold.ne(k)]
        test = frame.columns[fold.eq(k)]
        for method in METHODS:
            factor = scaling_factors(donors, train, method, jobs)
            if not np.isfinite(factor).all() or not factor.gt(0).all():
                raise ValueError(f"{method} returned an invalid scaling factor.")
            values = np.log2(targets.div(factor))
            reference = values[train].median(axis=1)
            for name in STANDARDS:
                for sample in test:
                    actual = values.at[name, sample]
                    rows.append({"method": method, "fold": k + 1, "batch": metadata.at[sample, "Batch"],
                                 "sample": sample, "standard": name, "training_qcs": len(train),
                                 "measured_training_qcs": int(values.loc[name, train].count()),
                                 "training_log2_median": reference[name], "heldout_log2_intensity": actual,
                                 "log2_error": actual - reference[name]})
    cells = pd.DataFrame(rows)
    summary = cells.groupby(["method", "standard"], sort=False).log2_error.agg(
        heldout_qcs="size", measured_pairs="count", mean_log2_bias="mean",
        rmse_log2=lambda s: np.sqrt(s.pow(2).mean()),
        median_abs_log2_error=lambda s: s.abs().median(),
    ).reset_index()
    return cells, summary
