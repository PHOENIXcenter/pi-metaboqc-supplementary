"""Evaluate measured study-sample responses for five isotope standards on the current core."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pimqc
from pimqc import MetaboDataset, SignalCorrector
from pimqc.io import load_pipeline_config, pipeline_config_paths
from pimqc.processing.correction.ruv_original import OriginalRUVIIICorrector
from threadpoolctl import threadpool_limits

from study_runtime.case_paths import prepared_cases_root
from study_runtime.execution import resolve_workers
from study_runtime.file_identity import file_sha256

SECTION = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
STANDARDS = ("CA-d4", "CDCA-d4", "Carnitine C10:0-d3", "Choline-d4", "Phenylalanine-d5")
METHODS = ("Raw", "Cubic spline correction", "RUV-III (leave one out)")


def core_identity():
    """Capture the actual installed local worktree, including uncommitted Python code."""
    source = os.path.dirname(os.path.realpath(inspect.getfile(pimqc)))
    expected = os.environ.get("PIMQC_SOURCE_ROOT")
    if expected:
        checkout = os.path.realpath(os.path.join(os.path.dirname(SECTION), expected))
        if not os.path.samefile(source, os.path.join(checkout, "src", "pimqc")):
            raise RuntimeError("The notebook kernel did not import the selected pi-metaboqc checkout.")
    paths = sorted(os.path.join(folder, name) for folder, _, files in os.walk(source)
                   for name in files if name.endswith(".py"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.relpath(path, source).replace(os.sep, "/").encode())
        with open(path, "rb") as stream:
            digest.update(stream.read())
    return {"version": pimqc.__version__, "core_source_sha256": digest.hexdigest(),
            "core_python_files": len(paths), "core_source": "pimqc",
            "python_version": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__}


def fit_explicit(data, meta, params, method, controls=None, *, jobs=None):
    """Use public correction entry points on a fixed target panel without AUTO selection."""
    options = ({"ruv_k": 1, "ruv_control_features": list(controls)}
               if method == "RUV-III" else {"spline_scope": "global"})
    dataset = MetaboDataset.from_tables(data, meta)
    result = SignalCorrector(dataset, pipeline_params=params, base_est=method,
                             implementation="python", n_jobs=resolve_workers(jobs), **options).transform_correction()
    if result.audit.selected_method != method:
        raise ValueError(f"Requested {method}, obtained {result.audit.selected_method}")
    corrected = next(reversed(result.data.values())).intensity.reindex_like(data)
    pd.testing.assert_frame_equal(corrected.loc[:, meta["Sample Type"].eq("Blank")],
                                  data.loc[:, meta["Sample Type"].eq("Blank")],
                                  check_names=False)
    return corrected


def fit_and_audit(jobs=None):
    jobs = resolve_workers(jobs)
    identity = core_identity()
    case = os.path.join(prepared_cases_root(), "pi-metaboqc")
    paths = {name: os.path.join(case, name) for name in
             ("project_intensity.csv", "project_meta.csv", "pipeline_parameters.toml")}
    paths.update({path.relative_to(Path(case).resolve()).as_posix(): path
                  for path in pipeline_config_paths(paths["pipeline_parameters.toml"])})
    raw = pd.read_csv(paths["project_intensity.csv"], index_col=0)
    meta = pd.read_csv(paths["project_meta.csv"]).set_index("Sample Name")
    pd.testing.assert_index_equal(raw.columns, meta.index, check_names=False)
    params = load_pipeline_config(paths["pipeline_parameters.toml"])
    declared = list(dict.fromkeys(params["Dataset"]["internal_standard"]
                                  + params["Dataset"]["outlier_ref_feat"]))
    available = raw.index.intersection(declared)
    if set(available) != set(STANDARDS):
        raise ValueError(f"Reviewed five-reference panel has changed: {available.tolist()}")
    panel = raw.loc[list(STANDARDS)].where(lambda frame: frame > 0)
    qc = meta["Sample Type"].eq("QC")
    sample = meta["Sample Type"].eq("Sample")
    blank = meta["Sample Type"].eq("Blank")
    if not (qc | sample | blank).all() or not qc.any() or not sample.any():
        raise ValueError("Expected registered QC, study sample and blank roles.")
    if panel.loc[:, qc | sample].isna().any().any():
        raise ValueError("The fixed measured-standard endpoint requires a complete positive analytical panel.")

    # Alter study responses by a varying factor. Identical adjustment factors
    # up to the QC intercept demonstrate that these responses did not estimate the drift.
    multiplier = np.linspace(1.05, 1.85, int(sample.sum()))
    evidence = []
    projection = []
    matrices = {METHODS[0]: panel, METHODS[2]: panel.copy()}
    with threadpool_limits(limits=jobs):
        matrices[METHODS[1]] = fit_explicit(panel, meta, params, "Cubic spline correction", jobs=jobs)
        altered = panel.copy()
        altered.loc[:, sample] = altered.loc[:, sample].mul(multiplier, axis=1)
        altered_spline = fit_explicit(altered, meta, params, "Cubic spline correction", jobs=jobs)
        np.testing.assert_allclose(matrices[METHODS[1]].loc[:, ~blank] / panel.loc[:, ~blank],
                                   altered_spline.loc[:, ~blank] / altered.loc[:, ~blank], rtol=1e-9)
        for target in STANDARDS:
            controls = [value for value in STANDARDS if value != target]
            # Access the fitted RUV-III factor for calibration support only.
            # The reported corrected intensities come from the public stage.
            estimator = OriginalRUVIIICorrector(k=1).fit(panel, qc.to_numpy(), controls, blank.to_numpy())
            factor = np.log2(1 + panel.loc[panel.index[estimator.control_mask_]].T)
            factor -= estimator.training_feature_means_[estimator.control_mask_]
            score = pd.Series((factor.to_numpy() @ estimator.alpha_[:, estimator.control_mask_].T).ravel(), index=meta.index)
            low, high = score[qc].min(), score[qc].max()
            if high <= low:
                raise ValueError("No QC variation in the single declared-control factor.")
            fitted = fit_explicit(panel, meta, params, "RUV-III", controls, jobs=jobs).loc[target]
            if not np.isfinite(fitted[~blank]).all() or not fitted[~blank].gt(0).all():
                raise ValueError("The public RUV-III result lost measured analytical intensities.")
            matrices[METHODS[2]].loc[target] = fitted
            altered = panel.copy()
            altered.loc[target, sample] *= multiplier
            repeated = fit_explicit(altered, meta, params, "RUV-III", controls, jobs=jobs).loc[target]
            shift = np.log2(1 + fitted[~blank]) - np.log2(1 + panel.loc[target, ~blank])
            alt_shift = np.log2(1 + repeated[~blank]) - np.log2(1 + altered.loc[target, ~blank])
            np.testing.assert_allclose(shift, alt_shift, rtol=1e-9, atol=1e-9)
            evidence.append({"target": target, "k": 1, "declared_controls": "; ".join(controls),
                             "target_in_control_set": target in controls,
                             "observed_supported_controls": estimator.diagnostics["observed_supported_control_count"],
                             "qc_residual_rank": estimator.diagnostics["control_residual_rank"],
                             "qc_for_target_calibration": int(qc.sum()),
                             "study_responses_for_calibration": 0,
                             "max_target_shift_change_after_study_mutation": float(np.max(np.abs(shift-alt_shift))),
                             "study_injections": int(sample.sum()),
                             "study_outside_qc_factor_range": int((sample & ((score < low) | (score > high))).sum())})
            projection.append(pd.DataFrame({"standard": target, "injection": meta.index,
                                            "role": meta["Sample Type"], "batch": meta["Batch"],
                                            "factor_score": score, "qc_min": low, "qc_max": high,
                                            "outside_qc_factor_range": (score < low) | (score > high)}).loc[~blank])
    provenance = {**identity, "input_sha256": {key: file_sha256(path) for key, path in paths.items()},
                  "case_directory": os.path.relpath(case, SECTION),
                  "declared_controls_present": available.tolist(), "methods": list(METHODS),
                  "settings": {"spline_scope": "global", "spline_spar_range": list(params["SignalCorrector"].get("spline_spar_range", params["SignalCorrector"].get("notame_spar_range", [0.5, 1.5]))),
                               "ruv_k": 1, "implementation": "python", "n_jobs": jobs,
                               "global_seed": params["Dataset"]["global_seed"]},
                  "sample_role_counts": meta["Sample Type"].value_counts().to_dict(),
                  "sample_spline_factor_mutation_test": "allclose, rtol=1e-9",
                  "total_batches": int(meta["Batch"].nunique())}
    return matrices, meta, pd.DataFrame(evidence), pd.concat(projection, ignore_index=True), provenance


def save_run(matrices, evidence, projection, provenance, tables):
    os.makedirs(tables, exist_ok=True)
    panel = pd.concat(matrices, names=["method", "standard"])
    panel.to_csv(os.path.join(tables, "standard_intensities.csv"))
    evidence.to_csv(os.path.join(tables, "standard_holdout_audit.csv"), index=False)
    projection.to_csv(os.path.join(tables, "factor_projection_support.csv"), index=False)
    with open(os.path.join(tables, "run_manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, ensure_ascii=False)

