"""Stage tables for current imputation and normalization backend comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage_comparison_metrics import INPUTS, SEEDS, read_input, read_matrix, sha


METHODS = {"imputation": ("BPCA", "QRILC", "RF"), "normalization": ("VSN",)}




def imputation_metrics(table):
    native = table("imputation_native_agreement_runs").rename(columns={"cells": "paired_cells"})
    native = native.assign(phase="full", backend="python vs r", population="Native gaps in Study + QC")
    distribution = table("imputation_qrilc_distribution_runs")
    counts = table("imputation_qrilc_distribution_strata").groupby(["method", "seed"])["cells"].sum()
    distribution = distribution.join(counts.rename("paired_cells"), on=["method", "seed"], validate="one_to_one")
    distribution = distribution.assign(phase="full", backend="python vs r",
                                       population="Native gaps in eligible feature/role strata across batches",
                                       scale="log2(1+x), W1 divided by observed feature IQR")
    recovery = table("imputation_recovery_runs")
    recovery = recovery.assign(phase="recovery", population="Shared withheld observations in Study + QC",
                               scale="log2(1+x)")
    within = table("imputation_qrilc_within_language_pairs")
    within = within.rename(columns={"first_seed": "seed", "second_seed": "comparison_seed"})
    within = within.assign(phase="full", population=distribution.population.iloc[0],
                           scale=distribution.scale.iloc[0])
    precision = pd.concat([native, distribution, recovery, within], ignore_index=True)
    # Delivery counts distinguish available predictions from the underlying native gaps.
    quality = table("internal_imputation_delivery").drop(columns=["audit_only"])
    return precision, quality


def normalization_metrics(table):
    precision = table("normalization_agreement_runs").rename(columns={"cells": "paired_cells"})
    precision = precision.assign(phase="full", backend="python vs r", population="Study")
    return precision, table("normalization_quality_runs").assign(phase="full")


