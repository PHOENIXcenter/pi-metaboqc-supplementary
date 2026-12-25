"""Shared evaluation of imputation on observed and known-truth matrices."""

import numpy as np
import pandas as pd
import os
import psutil
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from study_runtime.execution import resolve_workers
from pimqc.core import MetaboDataset
from pimqc.processing.imputation import MissingValueImputer

from importlib.resources import files
from pimqc.io import load_pipeline_config
METHODS = tuple(load_pipeline_config(files("pimqc") / "resources/demo/pipeline_parameters.toml")["MissingValueImputer"]["auto_methods"])
MODEL_SEED = 123
RATES = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
MECHANISMS = ("MCAR", "MAR", "MNAR")



def evaluate_scenarios(evaluate, cases, *, workers=None, memory_per_fit=None):
    """Fit independent scenarios in design order with a shared CPU budget."""
    cases = list(cases)
    if not cases:
        return []
    budget = resolve_workers(workers)
    processes = min(budget, len(cases))
    if memory_per_fit is not None:
        processes = min(processes, max(1, psutil.virtual_memory().available // memory_per_fit))
    if processes == 1:
        with threadpool_limits(limits=budget):
            return [evaluate(case) for case in cases]
    with parallel_config(backend="loky", n_jobs=processes, inner_max_num_threads=budget // processes):
        return Parallel(batch_size=1, pre_dispatch=processes, verbose=5)(delayed(evaluate)(case) for case in cases)


def read_scenario(directory, record):
    truth = pd.read_csv(os.path.join(directory, record["truth_path"]), index_col=0)
    meta = pd.read_csv(os.path.join(directory, record["metadata_path"]), index_col=0)
    mask = pd.read_csv(os.path.join(directory, record["mask_path"]), index_col=0)
    if not truth.index.equals(mask.index) or not truth.columns.equals(mask.columns):
        raise ValueError(f"Mask axes differ from truth for {record['scenario_id']}.")
    if not truth.columns.equals(meta.index) or not mask.isin([0, 1]).all().all():
        raise ValueError(f"Invalid metadata or mask for {record['scenario_id']}.")
    if not np.isfinite(truth.to_numpy()).all() or not truth.gt(0).all().all():
        raise ValueError(f"Invalid complete truth for {record['scenario_id']}.")
    return truth, truth.mask(mask.astype(bool)), meta, mask.to_numpy(dtype=bool)


def fit_data(intensity, meta):
    dataset = MetaboDataset.from_tables(intensity, meta)
    processor = MissingValueImputer(
        dataset, implementation="python", completion_policy="complete", auto_methods=METHODS
    )
    columns = processor.frame.columns
    mapping = processor.dataset.schema
    columns = columns[
        columns.get_level_values(mapping.sample_type).isin(
            [mapping.roles.actual, mapping.roles.qc]
        )
    ]
    train = np.log1p(processor.frame.loc[:, columns]) / np.log(2.0)
    return dataset, processor, train


def standardized_loss(truth, predicted, mask, meta, common, fallback=None):
    raw = predicted.reindex(index=truth.index, columns=truth.columns)
    expected = np.log2(1 + truth.to_numpy())
    measured = raw.to_numpy()
    valid = np.isfinite(measured) & (measured > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_pred = np.log2(1 + np.where(valid, measured, np.nan))
    delta = log_pred - expected
    groups = meta["Bio Group"].to_numpy()
    types = meta["Sample Type"].to_numpy()
    subject = types == "Sample"
    group_levels = [v for v in pd.unique(groups[subject]) if pd.notna(v)]
    effect_stats = {}
    if len(group_levels) == 2:
        a = subject & (groups == group_levels[0])
        b = subject & (groups == group_levels[1])
        expected_effect = expected[:, b].mean(axis=1) - expected[:, a].mean(axis=1)
        counts_a = valid[:, a].sum(axis=1)
        counts_b = valid[:, b].sum(axis=1)
        estimated = np.divide(
            np.nansum(log_pred[:, b], axis=1),
            counts_b,
            out=np.full(len(raw), np.nan),
            where=counts_b > 0,
        ) - np.divide(
            np.nansum(log_pred[:, a], axis=1),
            counts_a,
            out=np.full(len(raw), np.nan),
            where=counts_a > 0,
        )
        affected = mask[:, subject].any(axis=1)
        effect_ok = affected & np.isfinite(estimated)
        effect_stats = {
            "affected_features": int(affected.sum()),
            "evaluable_effects": int(effect_ok.sum()),
            "effect_mae": float(
                np.abs(estimated[effect_ok] - expected_effect[effect_ok]).mean()
            )
            if effect_ok.any()
            else np.nan,
        }
    low = np.quantile(np.median(expected[:, subject], axis=1), 0.25)
    low_rows = np.median(expected[:, subject], axis=1) <= low
    for role, columns in (("Subject", subject), ("QC", types == "QC")):
        if not columns.any():
            continue
        for stratum, row_mask in (
            ("All", np.ones(len(raw), bool)),
            ("Low abundance", low_rows),
        ):
            test = mask & columns[None, :] & row_mask[:, None]
            scale = np.ptp(expected[test]) if test.any() else np.nan
            scored = test & valid
            identical_cells = scored & common
            errors = delta[scored]
            rmse = np.sqrt(np.mean(errors**2)) if errors.size else np.nan
            q10_error = (
                np.quantile(log_pred[scored], 0.1) - np.quantile(expected[scored], 0.1)
                if errors.size
                else np.nan
            )
            coverage_counts = {}
            if fallback is not None:
                fallback_count = int((scored & fallback).sum())
                coverage_counts = {
                    "native": int(scored.sum()) - fallback_count,
                    "fallback": fallback_count,
                    "unresolved": int(test.sum()) - int(scored.sum()),
                }
            yield {
                "role": role,
                "stratum": stratum,
                "fixed_reference_range": scale,
                "hidden": int(test.sum()),
                "predicted": int(scored.sum()),
                "coverage": scored.sum() / test.sum() if test.any() else np.nan,
                "nrmse": rmse / scale if scale > 0 and valid[test].all() else np.nan,
                "common_scored": int(identical_cells.sum()),
                "common_nrmse": (
                    np.sqrt(np.mean(delta[identical_cells] ** 2)) / scale
                    if identical_cells.any() and scale > 0
                    else np.nan
                ),
                "log2p1_rmse_diagnostic": rmse,
                "log2_bias": errors.mean() if errors.size else np.nan,
                "log2_q10_error": q10_error,
                **coverage_counts,
                **(effect_stats if role == "Subject" and stratum == "All" else {}),
            }


def fit_candidate(processor, train, observed, plan, method):
    """Recover outer hidden cells with training-only candidate fits and local fallback."""
    if method == "Retain NA":
        return (
            observed.copy(),
            "",
            pd.DataFrame(False, index=observed.index, columns=observed.columns),
        )
    processor._imputation_phase = "evaluation_mar"
    processor._strict_fixed_r_fit = False
    processor._block_fit_failures = []
    try:
        proposed = processor._run_mar_method(train, method, MODEL_SEED)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        proposed = train.copy()
        processor._block_fit_failures.append({"reason": str(exc)})
    targets = train.isna()
    delivered, source, _ = processor._deliver_masked_candidate(
        proposed, train, targets, method, plan
    )
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        predicted = np.expm1(delivered * np.log(2.0))
    ids = train.columns.get_level_values(processor.dataset.schema.sample_id)
    predicted.columns = ids
    data = predicted.where(
        observed.loc[:, ids].isna() | predicted.isna(), observed.loc[:, ids]
    )
    fallback = np.zeros(train.shape, dtype=bool)
    fallback[targets.to_numpy()] = source == "fallback"
    failure = "; ".join(record["reason"] for record in processor._block_fit_failures)
    return data, failure, pd.DataFrame(fallback, index=data.index, columns=ids)


def evaluate_recovery(directory, record):
    truth, observed, meta, mask = read_scenario(directory, record)
    _, processor, train = fit_data(observed, meta)
    processor._validate_implementation()
    processor._implementation_provenance = []
    plan = processor._prepare_masked_delivery(train, MODEL_SEED, validation_mask=train.isna())
    methods = (*METHODS, "Retain NA")
    fits = {
        name: fit_candidate(processor, train, observed, plan, name) for name in methods
    }
    common = np.ones(truth.shape, dtype=bool)
    for method in METHODS:
        values = fits[method][0].reindex_like(truth).to_numpy()
        common &= np.isfinite(values) & (values > 0)
    return [
        {**record, "method": method, "error": failure, **metrics}
        for method, (fitted, failure, fallback) in fits.items()
        for metrics in standardized_loss(
            truth,
            fitted,
            mask,
            meta,
            common,
            fallback.reindex_like(truth).fillna(False).to_numpy(dtype=bool),
        )
    ]


def evaluate_mask_grid(directory, record):
    _, observed, metadata, _ = read_scenario(directory, record)
    _, processor, _ = fit_data(observed, metadata)
    result = processor.run_imputation(
        global_seed=MODEL_SEED,
        mask_strategy="random",
        mask_sensitivity=True,
        mask_sensitivity_ratios=RATES,
        mask_sensitivity_seeds=(37, 123),
        mask_sensitivity_scopes=["all_observed"],
        mask_sensitivity_strategies=["random"],
    )
    rows = result.mask_sensitivity["scenarios"].copy()
    candidates = result.mask_sensitivity["candidates"].copy()
    keys = ["scope", "strategy", "mask_seed", "model_seed", "requested_fraction"]
    selected = candidates.loc[candidates["selected"].eq(True), keys + ["method", "nrmse", "coverage"]]
    selected = selected.rename(columns={"method": "selected_method", "nrmse": "selected_nrmse",
                                        "coverage": "selected_coverage"})
    rows = rows.merge(selected, on=keys + ["selected_method"], how="left", validate="one_to_one")
    for table in (rows, candidates):
        table.insert(0, "scenario_id", record["scenario_id"])
    return rows, candidates
