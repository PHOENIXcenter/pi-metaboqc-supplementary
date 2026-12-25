"""Measure six reconstruction methods on a frozen outer panel."""
from study_runtime.file_identity import file_sha256

from hashlib import sha256
from itertools import product
import glob
import json
import os
import platform
import subprocess

from loguru import logger
import numpy as np
import pandas as pd
import scipy

from imputation_evaluation import (
    evaluate_scenarios,
    fit_data,
    MECHANISMS,
    MODEL_SEED,
    RATES,
    METHODS,
)
from pimqc.processing import imputation
from pimqc.processing.imputation import MissingValueImputer

HERE = os.path.dirname(os.path.realpath(__file__))
TRUTHS = (4117, 8123)
BASELINES = (10, 20, 50)
RATIOS = RATES
SEEDS = (37, 123, 211, 307, 401)
SOURCES = {"native": 1, "fallback": 2, "unresolved": 0}


class OuterPanelImputer(MissingValueImputer):
    """Capture the delivered matrix alongside its paired inner-mask evaluation."""

    def _deliver_masked_candidate(self, proposed, training, mask, method, plan):
        # Capture the fixed outer positions in the same delivery pass. Return
        # just the original inner mask to the production ranking code.
        if method in METHODS:
            combined = mask | self.outer_mask
            result, source, domain = super()._deliver_masked_candidate(
                proposed, training, combined, method, plan
            )
            codes = np.full(training.shape, "", dtype=object)
            codes[combined.to_numpy()] = source
            sources = pd.DataFrame(
                codes, index=training.index, columns=training.columns
            )
            self.outputs[method] = (result, sources.eq("native"))
            return (
                result,
                sources.to_numpy()[mask.to_numpy()],
                {
                    **domain,
                    "target_count": int(mask.to_numpy().sum()),
                    "predicted_count": int(
                        (mask & sources.isin(["native", "fallback"])).to_numpy().sum()
                    ),
                    **{
                        f"{name}_count": int((mask & sources.eq(name)).to_numpy().sum())
                        for name in SOURCES
                    },
                },
            )
        return super()._deliver_masked_candidate(proposed, training, mask, method, plan)


def unpack(directory, seed, mechanism, baseline):
    prefix = f"s{seed}_"
    truth = pd.read_csv(os.path.join(directory, prefix + "truth.csv.gz"), index_col=0)
    metadata = pd.read_csv(
        os.path.join(directory, prefix + "metadata.csv"), index_col=0
    )

    def binary(suffix):
        frame = pd.read_csv(os.path.join(directory, prefix + suffix), index_col=0)
        assert frame.index.equals(truth.index) and frame.columns.equals(truth.columns)
        assert frame.isin((0, 1)).all().all()
        return frame.astype(bool)

    if mechanism not in MECHANISMS or baseline not in BASELINES:
        raise ValueError((mechanism, baseline))
    probe = binary(mechanism + "_probe.csv.gz")
    baseline_mask = binary(f"{mechanism}_p{baseline}.csv.gz")
    return truth, metadata, baseline_mask, probe


def metrics(outputs, probe, truth, training, groups):
    held = probe.to_numpy()
    truth_values = truth.to_numpy()[held]
    scale = np.ptp(truth_values)
    assert len(truth_values) >= 2 and scale > 0
    result, predictions, sources = [], [], []
    # Track changes in the A-vs-B contrast alongside single-cell recovery.
    group_a, group_b = groups == "A", groups == "B"

    def contrast(mat):
        return mat.iloc[:, group_b].mean(axis=1) - mat.iloc[:, group_a].mean(axis=1)

    correct = contrast(truth)
    untreated = contrast(training)
    affected = probe.any(axis=1)
    for method in METHODS:
        completed, native = outputs.get(method, (training, probe & False))
        pred = completed.to_numpy()[held]
        valid = np.isfinite(pred) & (pred > 0)
        code = np.where(valid, np.where(native.to_numpy()[held], 1, 2), 0).astype(
            "uint8"
        )
        assert np.isfinite(truth_values).all() and np.array_equal(valid, code != 0)
        deviation = pred[valid] - truth_values[valid]
        available = np.sqrt(np.mean(deviation**2)) / scale if valid.any() else np.nan
        delta = contrast(completed)
        paired = affected & untreated.notna() & delta.notna()
        error = (delta[paired] - correct[paired]).abs().mean()
        no_fill_error = (untreated[paired] - correct[paired]).abs().mean()
        result.append(
            dict(
                method=method,
                outer_cells=len(pred),
                native=int((code == 1).sum()),
                fallback=int((code == 2).sum()),
                unresolved=int((code == 0).sum()),
                truth_range=scale,
                full_nrmse=available if valid.all() else np.nan,
                covered_nrmse=available,
                paired_contrast_features=int(paired.sum()),
                contrast_mae=error,
                retain_na_contrast_mae=no_fill_error,
                contrast_mae_change=error - no_fill_error,
            )
        )
        predictions.append(pred)
        sources.append(code)
    return result, np.asarray(predictions), np.asarray(sources)


def scan(task, *, input_dir=None, registered_predictions=None):
    out, seed, mechanism, pct = task
    logger.disable("pimqc")
    truth, meta, native, outer = unpack(
        input_dir or os.path.join(out, "datasets"), seed, mechanism, pct
    )
    ds, _, matrix = fit_data(truth.mask(native | outer), meta)
    engine = OuterPanelImputer(ds, completion_policy="complete")
    engine._validate_implementation()
    engine._strict_fixed_r_fit = False
    engine._imputation_phase = "mask_sensitivity"
    engine._block_fit_failures = []
    engine._implementation_provenance = []
    truth = np.log1p(truth) / np.log(2.0)
    # Check all axes before replacing sample IDs with the package's metadata MultiIndex.
    ids = matrix.columns.get_level_values(engine.dataset.schema.sample_id)
    assert ids.equals(truth.columns) and matrix.index.equals(truth.index)
    outer.columns = truth.columns = matrix.columns
    engine.outer_mask = outer
    target = matrix.isna()
    assert (target & outer).equals(outer)
    rows, inner_rows, archive = [], [], {}
    archive["outer_coords"] = np.argwhere(outer.to_numpy())
    archive["outer_truth_log2p1"] = truth.to_numpy()[outer.to_numpy()]
    frozen_masks = {}
    if registered_predictions is not None:
        with np.load(registered_predictions, allow_pickle=False) as saved:
            if (not np.array_equal(archive["outer_coords"], saved["outer_coords"])
                or not np.allclose(archive["outer_truth_log2p1"], saved["outer_truth_log2p1"],
                                   rtol=0, atol=1e-14)):
                raise ValueError("Registered probe positions or truth differ from the loaded dataset.")
            frozen_masks = {key: saved[key] for key in saved.files if key.endswith("_inner_coords")}
    groups = meta.loc[ids, "Bio Group"].to_numpy()
    base = dict(
        matrix_seed=seed,
        mechanism=mechanism,
        baseline_nominal=pct,
        baseline_realized=native.to_numpy().mean(),
        pre_inner_missing=target.to_numpy().mean(),
    )

    def save(current_train, info, key):
        records, values, codes = metrics(
            engine.outputs, outer, truth, current_train, groups
        )
        rows.extend({**base, **info, **r} for r in records)
        archive[key + "_pred"] = values
        archive[key + "_source"] = codes

    engine.outputs = {}
    plan = engine._prepare_masked_delivery(matrix, MODEL_SEED, validation_mask=outer)
    for method in METHODS:
        proposed = engine._run_mar_method(matrix, method, MODEL_SEED)
        engine._deliver_masked_candidate(proposed, matrix, outer, method, plan)
    save(
        matrix,
        dict(
            mask_seed=0,
            mask_ratio=0.0,
            mask_realized=0.0,
            total_train_missing=target.to_numpy().mean(),
        ),
        "base",
    )
    for mask_seed, rate in product(SEEDS, RATIOS):
        key = f"s{mask_seed}_r{int(round(rate * 100))}"
        if registered_predictions is None:
            mask = engine._plan_evaluation_mask(matrix, rate, mask_seed, None, record_cells=False)
        else:
            coords = frozen_masks[key + "_inner_coords"]
            values = np.zeros(matrix.shape, dtype=bool)
            values[coords[:, 0], coords[:, 1]] = True
            mask = pd.DataFrame(values, index=matrix.index, columns=matrix.columns)
        assert not (target & mask).to_numpy().any()
        engine._evaluation_route_targets = target
        engine.outputs = {}
        winner, cache = engine._select_best_imputation_method(
            matrix,
            matrix.index,
            matrix.columns,
            rate,
            MODEL_SEED,
            evaluation_mask=mask,
            require_eligible=False,
        )
        info = dict(
            mask_seed=mask_seed,
            mask_ratio=rate,
            mask_realized=float(mask.sum().sum() / matrix.count().sum()),
            total_train_missing=(target | mask).to_numpy().mean(),
            selected=winner,
        )
        for method, (e, _, _) in cache.items():
            domain = e["numerical_domain"]
            assert sum(
                domain[k]
                for k in ("native_count", "fallback_count", "unresolved_count")
            ) == int(mask.sum().sum())
            inner_rows.append(
                {
                    **base,
                    **info,
                    "method": method,
                    "status": e["status"],
                    "reason": e.get("reason"),
                    "eligible_for_auto": e["eligible_for_auto"],
                    "auto_score": e.get("Auto_Score"),
                    "nrmse": e.get("NRMSE_Total"),
                    **{
                        k: domain[k]
                        for k in (
                            "native_count",
                            "fallback_count",
                            "unresolved_count",
                        )
                    },
                }
            )
        archive[key + "_inner_coords"] = np.argwhere(mask.to_numpy()).astype(
            "uint16"
        )
        save(matrix.mask(mask), info, key)
    name = f"s{seed}_{mechanism}_p{pct}"
    np.savez_compressed(os.path.join(out, "predictions", name + ".npz"), **archive)
    return rows, inner_rows


def run_probe_experiment(out, rscript="Rscript", workers=None):
    out = os.path.realpath(out)
    subprocess.run(
        [
            rscript,
            "--vanilla",
            os.path.join(HERE, "simulate_independent_probes.R"),
            os.path.join(out, "datasets"),
        ],
        check=True,
    )
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    tasks = [
        (out, *x) for x in product(TRUTHS, MECHANISMS, BASELINES)
    ]
    records, inner = [], []
    for rows, scores in evaluate_scenarios(scan, tasks, workers=workers):
        records.extend(rows)
        inner.extend(scores)
    order = [
        "matrix_seed",
        "mechanism",
        "baseline_nominal",
        "mask_seed",
        "mask_ratio",
        "method",
    ]
    result = pd.DataFrame(records).sort_values(order)
    result.to_csv(os.path.join(out, "outer_recovery.csv"), index=False)
    pd.DataFrame(inner).sort_values(order).to_csv(
        os.path.join(out, "inner_selection.csv"), index=False
    )
    base = result.loc[
        result.mask_ratio.eq(0), [*order[:3], "method", "full_nrmse", "unresolved"]
    ]
    ranked = result.loc[result.selected.eq(result.method)].merge(
        base,
        on=[*order[:3], "method"],
        suffixes=("_thinned", "_refit"),
        validate="many_to_one",
    )
    ranked.to_csv(os.path.join(out, "selected_outer_recovery.csv"), index=False)
    inputs = glob.glob(os.path.join(out, "datasets", "s*"))
    scripts = [
        __file__,
        os.path.join(HERE, "simulate_independent_probes.R"),
        os.path.join(HERE, "simulate_missingness.R"),
        os.path.join(HERE, "imputation_evaluation.py"),
        *sorted(glob.glob(os.path.join(os.path.dirname(imputation.__file__), "*.py"))),
    ]
    provenance = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        model_seed=MODEL_SEED,
        mask_seeds=SEEDS,
        ratios=RATIOS,
        methods=METHODS,
        source_codes=SOURCES,
        outer_scale="log2(raw+1), max minus min of frozen outer truth",
        datasets_sha256={os.path.basename(f): file_sha256(f) for f in sorted(inputs)},
        scripts_sha256={os.path.basename(f): file_sha256(f) for f in scripts},
    )
    with open(
        os.path.join(out, "provenance.json"), "w", encoding="utf-8"
    ) as manifest_file:
        json.dump(provenance, manifest_file, indent=2)

    return result, ranked
