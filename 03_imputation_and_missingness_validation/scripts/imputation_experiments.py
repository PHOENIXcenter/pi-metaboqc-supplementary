"""Reproduce the known-truth and real-dilution experiments from registered sources."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from study_runtime.file_identity import file_sha256

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
def independent_probe(output, *, workers=None):
    """Freeze outer cells before inner-mask selection and quantify recovery."""
    from independent_probe_recovery import run_probe_experiment
    from probe_checks import checked_frequencies

    run_probe_experiment(output, rscript=os.environ.get("PIMQC_RSCRIPT", "Rscript"), workers=workers)
    checked_frequencies(output).to_csv(output / "selection_frequencies.csv")


def dilution_detection(output):
    """Estimate detection frequencies over independently recorded dilutions."""


    inputs = ROOT / "07_upstream_compatibility/inputs/xcms/mtbls694"
    with open(os.path.join(inputs, "source.json"), encoding="utf-8") as handle:
        source = json.load(handle)
    for record in source["files"]:
        path = inputs / record["filename"]
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"Dilution source differs from its registered checksum: {path}")
    meta = pd.read_csv(os.path.join(inputs, "DEVSET U RPOS Basic CSV.csv"))
    chosen = meta.loc[meta["AssayRole"].eq("Linearity Reference") & meta["SampleType"].eq("Study Pool")
                      & meta["Include Sample"].astype(str).str.lower().eq("true")].copy()
    assert len(chosen) == 92 and chosen["Sample File Name"].is_unique
    path = os.path.join(inputs, "DEVSET U RPOS xcms.csv")
    first = pd.read_csv(path, nrows=0).columns[0]
    matrix = pd.read_csv(path, usecols=[first, *chosen["Sample File Name"]]).set_index(first)
    assert matrix.index.is_unique and chosen["Correction Batch"].nunique() == 1
    print(f"{len(matrix):,} XCMS features; {len(chosen)} included dilution injections.")

    blocks = []
    for level, group in chosen.groupby("Dilution", sort=True):
        raw = matrix[group["Sample File Name"]]
        positive = raw.gt(0) & np.isfinite(raw)
        measured = raw.where(positive)
        counts = positive.sum(axis=1)
        blocks.append(pd.DataFrame({"feature_id": raw.index, "dilution_percent": level, "acquired": len(group),
                                    "positive": counts, "positive_fraction": counts / len(group),
                                    "zero": raw.eq(0).sum(axis=1), "missing": raw.isna().sum(axis=1),
                                    "other_invalid": ((raw.lt(0) | np.isinf(raw))).sum(axis=1),
                                    "median_positive_area": measured.median(axis=1),
                                    "observed_cv_pct": (100*measured.std(axis=1)/measured.mean(axis=1)).where(counts >= 3)}))
    details = pd.concat(blocks, ignore_index=True)
    assert (details[["positive","zero","missing","other_invalid"]].sum(axis=1) == details.acquired).all()
    summary = details.groupby("dilution_percent").agg(features=("feature_id","size"), injections=("acquired","first"),
        eligible_cells=("acquired","sum"), positive_cells=("positive","sum"), zero_cells=("zero","sum"),
        missing_cells=("missing","sum"), features_detected_once=("positive", lambda x: int(x.gt(0).sum())),
        features_with_three_observations=("observed_cv_pct","count"), median_observed_cv_pct=("observed_cv_pct","median"))
    summary["positive_fraction"] = summary.positive_cells / summary.eligible_cells
    fractions = details.pivot(index="feature_id",columns="dilution_percent",values="positive_fraction")
    delta = fractions[100] - fractions[1]
    summary.to_csv(os.path.join(output, "dilution_summary.csv"))
    details.to_csv(os.path.join(output, "feature_dilution_detection.csv.gz"), index=False,
                   compression={"method":"gzip","compresslevel":1})
    chosen.to_csv(os.path.join(output,"injections.csv"),index=False)
    identity = {"input_files": source["files"], "features": len(matrix),
                "higher_detection_at_100_vs_1": int(delta.gt(0).sum()), "equal": int(delta.eq(0).sum()),
                "lower_detection_at_100_vs_1": int(delta.lt(0).sum()), "positive_definition": "finite XCMS area > 0"}
    with open(os.path.join(output,"source_and_counts.json"),"w",encoding="utf-8") as handle:
        json.dump(identity,handle,indent=2)
    print({key: identity[key] for key in ("higher_detection_at_100_vs_1","equal","lower_detection_at_100_vs_1")})

