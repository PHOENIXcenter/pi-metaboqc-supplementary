"""Run the pmp signal-correction vignette through embedded R."""

from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from pimqc.processing.r_backend import RBackendError, RBackendUnavailable, _R_LOCK, _load_r
from study_runtime.file_identity import file_sha256
from workflow_files import SCENARIOS
from run_native_full_workflows import HOLDOUT_PRODUCTS

SOURCE = Path(__file__).with_suffix(".R")
VERSION = "1.26.0"
SOURCE_COMMIT = "f46e77237b0706e3a6ece7264d7de665b1f98047"
PRODUCTS = (
    "corrected.csv.gz", "normalized.csv.gz", "imputed.csv.gz", "final.csv.gz",
    "final_linear.csv.gz", "feature_flags.csv", "R_session.txt",
)


def check_pmp_environment():
    with _R_LOCK:
        ro = _load_r()
        paths = [Path(path) for path in os.environ.get("PIMQC_R_LIBS", "").split(os.pathsep) if path]
        if missing := [str(path) for path in paths if not path.is_dir()]:
            raise RBackendUnavailable(f"PIMQC_R_LIBS contains missing library directories: {missing}")
        local = SOURCE.parents[1] / "environment/Rlib"
        if local.is_dir():
            paths.append(local)
        ro.r(".libPaths")(ro.StrVector([*(path.resolve().as_posix() for path in paths), *ro.r(".libPaths()")]))
        pkg = ro.r('function() if (requireNamespace("pmp", quietly=TRUE)) find.package("pmp") else ""')()
        if not pkg[0] or str(ro.r('as.character(packageVersion("pmp"))')[0]) != VERSION:
            raise RBackendUnavailable(
                f"Install pmp {VERSION} by running "
                "Rscript 06_workflow_comparison/environment/install_pmp.R. "
                "Use PIMQC_R_LIBS to select the installation when needed."
            )
        install = Path(str(pkg[0]))
        files = sorted(install.glob("R/*.rd[bx]"))
        return {
            "R": str(ro.r("R.version.string")[0]),
            "rpy2": version("rpy2"),
            "packages": {
                name: str(ro.r("function(pkg) as.character(packageVersion(pkg))")(name)[0])
                for name in ("pmp", "impute", "matrixStats", "SummarizedExperiment", "data.table")
            },
            "pmp_source": {path.name: file_sha256(path) for path in files},
        }


def _holdout(env, intensity, metadata, manifest, out):
    """Keep the outer-fold diagnostic separate from Full fit and runtime."""
    from pimqc.processing.correction.oof_consistency import (
        featurewise_heldout_qc_gain, featurewise_oof_consistency, original_oof_support,
    )
    from pimqc.processing.correction.qc_validation import (
        QCSupportPolicy, build_feature_batch_qc_support, validate_fold_manifest,
    )

    fold_path = metadata.parent / "qc_fold_assignments.csv"
    if not fold_path.exists():
        return "unavailable", "Shared QC fold assignments missing."
    if file_sha256(fold_path) != manifest.get("folds_sha256"):
        raise ValueError("Shared QC fold checksum mismatch.")
    meta = pd.read_csv(metadata, dtype={"Batch": str, "Sample Name": str}).set_index("Sample Name")
    batches = meta["Batch"].to_numpy()
    qc = meta["Sample Type"].eq("QC").to_numpy()
    study = meta["Sample Type"].eq("Sample").to_numpy()
    order = meta["Inject Order"].to_numpy(float)
    folds = validate_fold_manifest(
        pd.read_csv(fold_path, dtype={"sample_id": str, "batch": str}), meta.index, batches, qc, order
    )
    if not (folds >= 0).any():
        return "unavailable", "No shared QC folds supported."
    with _R_LOCK:
        available = env["fit_pmp_holdout"](
            *(path.resolve().as_posix() for path in (intensity, metadata, fold_path, out))
        )[0]
    if not available:
        return "unavailable", "No finite held-out predictions under the native filters and minQC=5."

    def read(path):
        frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
        frame.index = frame.index.map(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"Duplicate identities in {path.name}")
        return frame

    raw = read(intensity)
    full = read(out / "corrected.csv.gz").reindex_like(raw)
    predicted = read(out / "pmp_holdout_oof_qc.csv.gz")
    if (not raw.columns.equals(meta.index) or not predicted.index.equals(raw.index)
            or not predicted.columns.equals(meta.index[folds >= 0])):
        raise ValueError("The pmp held-out QC matrix does not match the shared input.")
    # Full Study values are the common denominator for both D-ratios.
    # Reserved training anchors never substitute for held-out predictions.
    held = predicted.reindex_like(raw)
    held.loc[:, study] = full.loc[:, study]
    policy = QCSupportPolicy(**manifest["qc_support_policy"])
    support = build_feature_batch_qc_support(
        raw, batches, qc, order, blank_mask=~(qc | study), fold_ids=folds, support_policy=policy,
    )["oof_eligible"]
    allowed = support.loc[:, batches].to_numpy(bool)
    expected = original_oof_support(raw, batches, qc, study, folds, allowed)
    gain = featurewise_heldout_qc_gain(
        raw, held, allowed, batches, qc, folds, min_qc=policy.min_qc_for_metric,
        seed=manifest["qc_fold_options"]["random_state"],
    )
    consistency = featurewise_oof_consistency(raw, full, held, expected, batches, qc, study)
    if gain["score"] is None or consistency["score"] is None:
        return "unavailable", "Insufficient paired held-out evidence for both diagnostics."
    units = pd.DataFrame(gain["feature_evidence"])
    units.to_csv(out / "pmp_holdout_gain_units.csv", index=False)
    complete = units.loc[units["complete_prediction"]]
    conditional_gain = complete.groupby(["feature_id", "batch"])["gain_score"].mean().groupby(level=0).mean()
    features = pd.DataFrame(consistency["feature_evidence"])
    features.to_csv(out / "pmp_holdout_consistency_features.csv", index=False)
    # The unconditional agreement includes zero contributions from unmatched
    # features, following the native score's fixed, pre-fit denominator.
    scores = features["agreement"].fillna(0).to_numpy(dtype=float)
    rng = np.random.default_rng(manifest["qc_fold_options"]["random_state"])
    draws = rng.choice(scores, size=(1000, len(scores)), replace=True).mean(axis=1)
    bounds = np.quantile(draws, [0.025, 0.975]) if len(scores) >= 2 else [None, None]
    metrics = {
        "fold_count": len(np.unique(folds[folds >= 0])), "heldout_qcs": int((folds >= 0).sum()),
        "heldout_qc_gain": gain["score"], "gain_ci95_low": gain["ci95"][0], "gain_ci95_high": gain["ci95"][1],
        "expected_units": gain["expected_unit_count"], "complete_units": gain["scored_unit_count"],
        "conditional_gain": conditional_gain.mean(), "gain_prediction_coverage": gain["prediction_coverage"],
        "oof_consistency": consistency["score"], "conditional_consistency": consistency["conditional_score"],
        "consistency_ci95_low": bounds[0], "consistency_ci95_high": bounds[1],
        "paired_features": consistency["paired_feature_count"], "expected_features": consistency["expected_feature_count"],
        "predicted_qc_cells": consistency["predicted_qc_count"], "expected_qc_cells": consistency["expected_qc_count"],
        "full_qc_rsd_pct": 100 * consistency["full_rsd_on_oof_support"],
        "oof_qc_rsd_pct": 100 * consistency["oof_rsd_on_oof_support"],
        "full_d_ratio_pct": consistency["full_d_ratio_on_oof_support"],
        "oof_d_ratio_pct": consistency["oof_d_ratio_on_oof_support"],
    }
    pd.DataFrame([metrics]).to_csv(out / "pmp_holdout_metrics.csv", index=False)
    return "ok", ""


def run(dataset, scenario, prepared_root, output_root):
    if dataset not in {"demo", "waveica"} or scenario not in SCENARIOS:
        raise ValueError(f"Unknown pmp workflow dataset/scenario: {dataset}/{scenario}")
    inputs = Path(prepared_root) / dataset
    manifest_path = inputs / scenario / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    intensity = inputs / scenario / "intensity.csv"
    metadata = inputs / "metadata.csv"
    paths = {"matrix_sha256": intensity, "metadata_sha256": metadata}
    if scenario != "base":
        paths["mask_sha256"] = inputs / scenario / "mask.npz"
    if (manifest["dataset"], manifest["scenario"]) != (dataset, scenario) or any(
        file_sha256(path) != manifest[key] for key, path in paths.items()
    ):
        raise ValueError(f"Invalid prepared input provenance for pmp {dataset}/{scenario}")

    began = perf_counter()
    identity = {
        "worker_sha256": file_sha256(Path(__file__)),
        "r_source_sha256": file_sha256(SOURCE),
        "manifest_sha256": file_sha256(manifest_path),
        "runtime": check_pmp_environment(),
    }
    result = Path(output_root) / "workflows" / dataset / "pmp" / scenario
    result.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{scenario}-", dir=result.parent) as directory:
        temporary = Path(directory)
        with _R_LOCK:
            ro = _load_r()
            # Keep the supplementary wrapper local to this invocation.
            env = ro.r("new.env()")
            ro.r("sys.source")(SOURCE.as_posix(), envir=env)
            try:
                values = env["fit_pmp"](
                    intensity.resolve().as_posix(), metadata.resolve().as_posix(), temporary.resolve().as_posix()
                )
            except Exception as exc:
                raise RBackendError(f"pmp Full failed for {dataset}/{scenario}: {exc}") from exc
        stats = {
            str(key): list(value) if str(key) in {"warnings", "final_linear_samples"} else value[0]
            for key, value in zip(values.names, values)
        }
        full_seconds = perf_counter() - began
        started = perf_counter()
        holdout_hashes = {}
        try:
            state, reason = _holdout(env, intensity, metadata, manifest, temporary)
            if state == "ok":
                holdout_hashes = {name: file_sha256(temporary / name) for name in HOLDOUT_PRODUCTS}
        except Exception as exc:
            state, reason = "failed", f"{type(exc).__name__}: {exc}"
        hashes = {name: file_sha256(temporary / name) for name in PRODUCTS}
        status = dict(
            status="ok", dataset=dataset, scenario=scenario, arm="pmp",
            source_commit=SOURCE_COMMIT, manifest=manifest, fit_identity=identity,
            corrected_scale="linear", final_scale="generalized_log",
            selected_methods={"correction": "QC-RSC", "normalization": "PQN", "imputation": "KNN"},
            output_sha256=hashes,
            output_support="native QC-RSC finite positive output",
            holdout_method="Shared QC folds, native fold-specific Blank and QC filters, pmp::QCRSC with Study and training-QC median",
            holdout_status=state, holdout_reason=reason, holdout_sha256=holdout_hashes,
            holdout_seconds=perf_counter() - started, elapsed_seconds=full_seconds, **stats,
        )
        marker = temporary / "status.json"
        marker.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result.mkdir(exist_ok=True)
        for name in (*PRODUCTS, *holdout_hashes):
            (temporary / name).replace(result / name)
        for name in set(HOLDOUT_PRODUCTS) - holdout_hashes.keys():
            (result / name).unlink(missing_ok=True)
        marker.replace(result / marker.name)
    return result
