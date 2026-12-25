"""Replay the public processing stages on the registered workflow inputs.

The baseline and each perturbation have separate filtering checkpoints.
Each arm has its own correction and quality filters. QA, manuscript plots and
optional sensitivity diagnostics do not contribute to these delivered matrices.
"""
from workflow_files import OUTPUTS, PREPARED_INPUTS, digest_record, pi_fit_identity, read_json, workflow_writer, verified_fit_key
from study_runtime.file_identity import file_sha256
from study_runtime.execution import ROOT
import json
import hashlib
import os
import pickle
import sys
import time
import tempfile

import numpy as np
import pandas as pd
import pimqc
from pimqc import (DataNormalizer, FeatureMissingValueFilter, FeatureQualityFilter,
                   MetaboDatasetBuilder, MissingValueImputer, SampleMissingValueFilter,
                   SignalCorrector)
from pimqc.io import load_pipeline_config, pipeline_config_paths
from pimqc.pipeline import normalization_skip_reason
from pimqc.runtime.checkpoints import pipeline_checkpoints


INPUTS = PREPARED_INPUTS
CHECKPOINTS = os.environ.get("PIMQC_FIT_CACHE", str(ROOT / ".codex/checkpoints/workflow/fits"))
RESULTS = os.path.join(OUTPUTS, "workflows")
ORIGINAL = os.path.join(os.path.dirname(pimqc.__file__), "resources", "demo")


def _linearize_pi_final(frame, scale, attrs):
    """Invert only documented, parameter-complete final value transforms."""
    values = frame.to_numpy(dtype=float)
    if scale in {"linear", "raw_positive"}:
        return frame.astype(float).copy()
    if scale == "log2":
        linear = np.exp2(values)
        return pd.DataFrame(linear, index=frame.index, columns=frame.columns)
    if scale == "vsn_glog":
        required = ("vsn_sample_ids", "vsn_sample_offsets", "vsn_sample_slopes", "vsn_shift")
        if any(key not in attrs for key in required):
            raise ValueError("VSN output is missing fitted coefficients required for exact linearization.")
        ids = list(map(str, attrs["vsn_sample_ids"]))
        offsets = np.asarray(attrs["vsn_sample_offsets"], dtype=float)
        slopes = np.asarray(attrs["vsn_sample_slopes"], dtype=float)
        positions = {sample: pos for pos, sample in enumerate(ids)}
        if any(str(sample) not in positions for sample in frame.columns):
            raise ValueError("VSN fitted coefficients do not cover final Study samples.")
        selected = np.asarray([positions[str(sample)] for sample in frame.columns], dtype=int)
        intercept = offsets[selected][None, :]
        slope = slopes[selected][None, :]
        linear = (np.sinh((values - float(attrs["vsn_shift"])) * np.log(2.0)) - intercept) / slope
        if not np.isfinite(linear[np.isfinite(values)]).all():
            raise ValueError("Exact VSN inverse produced non-finite values.")
        return pd.DataFrame(linear, index=frame.index, columns=frame.columns)
    raise ValueError(f"No exact linear-scale inverse is implemented for pi final scale {scale!r}.")



def save_json(path, data):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), mode="w", encoding="utf-8",
                                     delete=False) as stream:
        tmp = stream.name
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False, default=str)
        except BaseException:
            stream.close()
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_checkpoint(path, data):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as handle:
        tmp = handle.name
        try:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            handle.close()
            os.remove(tmp)
            raise
    try:
        os.replace(tmp, path)
    except OSError:
        os.remove(tmp)
        raise


def read_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def configure(arm, dataset, jobs):
    from study_runtime.execution import resolve_workers
    jobs = resolve_workers(jobs)
    params = load_pipeline_config(os.path.join(ORIGINAL, "pipeline_parameters.toml"))
    params["SignalCorrector"]["n_jobs"] = jobs
    params["DataNormalizer"]["n_jobs"] = jobs
    # These are optional per-feature descriptions. The explicit R/S quality
    # rules and role-aware imputation do not consume their test statistics.
    params["FeatureFilter"].update(joint_test_routing=False, missingness_diagnostics=False,
                                   rescued_qc_rsd_policy="evaluate")
    params["WeightSensitivity"]["enabled"] = False
    params["MissingValueImputer"]["mask_sensitivity"] = False
    if dataset == "waveica":
        params["Dataset"].update(internal_standard=[], outlier_ref_feat=[])
    if arm == "pi_fixed":
        params["SignalCorrector"]["base_est"] = "QC-SVR"
        params["MissingValueImputer"]["mar_method"] = "KNN"
        params["DataNormalizer"]["norm_method"] = "PQN"
    return params


def filter_input(dataset, scenario, params, excluded_samples=()):
    parent = os.path.join(INPUTS, dataset)
    metadata = pd.read_csv(os.path.join(parent, "metadata.csv"))
    intensity = pd.read_csv(os.path.join(parent, scenario, "intensity.csv"), index_col=0)
    return screen_training_input(intensity, metadata, params, excluded_samples)


def screen_training_input(intensity, metadata, params, excluded_samples=()):
    """Filter assay rows and injections after removing external test QCs."""
    if len(excluded_samples):
        metadata = metadata.loc[~metadata["Sample Name"].isin(excluded_samples)].copy()
        intensity = intensity.drop(columns=excluded_samples)
    intensity = intensity.rename(index=str)
    raw = MetaboDatasetBuilder(meta_info=metadata, int_df=intensity, pipeline_params=params).run_build().data
    samples = SampleMissingValueFilter(raw, pipeline_params=params).run_filter_samples_by_missingness()
    features = FeatureMissingValueFilter(samples.data, pipeline_params=params, sample_result=samples)
    filtered = features.run_filter_features_by_missingness()
    if not filtered.data.intensity.columns.isin(intensity.columns).all():
        raise ValueError("A production sample identifier is missing from the common input.")
    return filtered.data, filtered.audit.feature_tracking


def fitted_cell_support(processor, correction, data):
    """Recover calculated feature support without counting input passthrough as a fitted value."""
    from pimqc.processing.correction.cubic_spline import CUBIC_SPLINE

    raw = data.intensity
    meta = data.sample_metadata.loc[raw.columns]
    batches = meta[data.schema.batch].astype(str)
    selected = processor.config["selection"]
    diagnostic = selected["native_diagnostics"]
    if correction.audit.selected_method == CUBIC_SPLINE:
        records = pd.DataFrame(diagnostic["fits"]["full"], columns=["feature", "scope", "status"])
        fitted = {(feature, scope) for feature, scope in records.loc[records.status.eq("ok"), ["feature", "scope"]].itertuples(index=False)}
        scopes = ["global"] * len(batches) if processor.config["spline_scope"] == "global" else batches.tolist()
        groups = {scope: np.array([(str(feature), scope) in fitted for feature in raw.index]) for scope in set(scopes)}
        mask = pd.DataFrame({sample: groups[scope] for sample, scope in zip(raw.columns, scopes)}, index=raw.index)
    else:
        records = pd.DataFrame(processor.config["feature_batch_qc_support"]["records"])
        table = records.pivot(index="feature_id", columns="batch", values="full_eligible")
        mask = table.loc[raw.index.astype(str), batches.tolist()].set_axis(raw.index).set_axis(raw.columns, axis=1)
        for block in diagnostic.get("full_no_forest_blocks", []):
            mask.loc[raw.index.astype(str) == str(block["feature"]), batches.eq(str(block["batch"])).to_numpy()] = False
        degenerate = diagnostic.get("degenerate_projection", {}).get("feature_ids", [])
        if degenerate:
            mask.loc[raw.index.astype(str).isin(map(str, degenerate))] = False
    return mask & raw.gt(0) & np.isfinite(raw)


def run(dataset, scenario, arm, stage, jobs):
    out = os.path.join(RESULTS, dataset, arm, scenario)
    with workflow_writer(out):
        with pipeline_checkpoints(os.path.join(CHECKPOINTS, "stages", dataset, scenario, arm)):
            _run(dataset, scenario, arm, stage, jobs, out)


def _run(dataset, scenario, arm, stage, jobs, out):
    params = configure(arm, dataset, jobs)
    identity = pi_fit_identity(INPUTS, dataset, scenario, arm, params)
    key = digest_record(identity)
    work = os.path.join(CHECKPOINTS, dataset, scenario, key)
    os.makedirs(work, exist_ok=True)
    status_file = os.path.join(out, "status.json")
    old_status = read_json(status_file) if os.path.isfile(status_file) else {}
    final_file = os.path.join(out, "final.csv.gz")
    if stage == "full" and old_status.get("status") == "ok":
        try:
            original_key = verified_fit_key(old_status, identity)
            previous = read_json(os.path.join(out, "correction.json"))
            original_work = os.path.join(CHECKPOINTS, dataset, scenario, original_key)
            verified = previous == old_status.get("correction") and all(
                os.path.isfile(path) and previous.get(field) == file_sha256(path)
                for field, path in (
                    ("filtered_sha256", os.path.join(original_work, "filtered.pkl")),
                    ("quality_sha256", os.path.join(original_work, "quality.pkl")),
                    ("support_sha256", os.path.join(out, "native_corrected_support.csv.gz")),
                    ("corrected_sha256", os.path.join(out, "corrected.csv.gz")),
                )
            )
            if verified and file_sha256(final_file) == old_status.get("final_sha256"):
                return
        except (OSError, ValueError, KeyError):
            pass
    filter_file = os.path.join(work, "filtered.pkl")
    if not os.path.exists(filter_file):
        save_checkpoint(filter_file, filter_input(dataset, scenario, params))
    if stage == "filter":
        return
    quality_file = os.path.join(work, "quality.pkl")
    correction_file = os.path.join(out, "correction.json")
    corrected_file = os.path.join(out, "corrected.csv.gz")
    support_file = os.path.join(out, "native_corrected_support.csv.gz")
    previous = read_json(correction_file) if os.path.isfile(correction_file) else {}
    valid = previous.get("fit_key") == key and all(
        os.path.isfile(path) and previous.get(field) == file_sha256(path)
        for field, path in (("filtered_sha256", filter_file), ("quality_sha256", quality_file),
                            ("support_sha256", support_file), ("corrected_sha256", corrected_file))
    )
    if (valid and stage == "full" and old_status.get("status") == "ok"
            and old_status.get("fit_key") == key and old_status.get("correction") == previous
            and os.path.isfile(final_file) and old_status.get("final_sha256") == file_sha256(final_file)):
        return
    if not valid:
        if previous.get("filtered_sha256") and previous["filtered_sha256"] != file_sha256(filter_file):
            save_checkpoint(filter_file, filter_input(dataset, scenario, params))
        save_json(status_file, {"status": "running", "fit_key": key, "stage": "correction", "fit_identity": identity})
        started = time.perf_counter()
        filtered, tracking = read_checkpoint(filter_file)
        processor = SignalCorrector(filtered, pipeline_params=params)
        correction = processor.run_signal_correction()
        fitted_cell_support(processor, correction, filtered).astype("uint8").to_csv(support_file)
        corrected = list(correction.data.values())[-1]
        corrected.intensity.to_csv(corrected_file, compression={"method":"gzip", "compresslevel":1})
        quality = FeatureQualityFilter(corrected, pipeline_params=params, missingness_metadata=tracking)
        before_imputation = quality.run_filter_features_by_quality().data
        save_checkpoint(quality_file, before_imputation)
        save_json(correction_file, dict(filtered_sha256=file_sha256(filter_file),
                  quality_sha256=file_sha256(quality_file), method=correction.audit.selected_method,
                  fit_key=key, corrected_sha256=file_sha256(corrected_file), support_sha256=file_sha256(support_file),
                  shape=list(corrected.intensity.shape), filtered=list(before_imputation.intensity.shape),
                  seconds=time.perf_counter()-started))
    if stage == "correction":
        return
    started = time.perf_counter()
    save_json(status_file, {"status": "running", "fit_key": key, "stage": "imputation", "fit_identity": identity})
    qcdata = read_checkpoint(quality_file)
    with pipeline_checkpoints(os.path.join(work, "imputation")):
        imp = MissingValueImputer(qcdata, pipeline_params=params).run_imputation()
    norm_reason = normalization_skip_reason(imp)
    if norm_reason:
        final, scale, norm_method = imp.data, "linear", None
    else:
        with pipeline_checkpoints(os.path.join(work, "normalization")):
            final = DataNormalizer(imp.data, pipeline_params=params).run_normalization().data
        scale = {"vsn_glog":"generalized_log", "raw_positive":"linear", "log2":"log2"}[final.context.extra_attrs["value_scale"]]
        norm_method = final.context.extra_attrs["norm_method"]
    matrix = final.actual_data
    matrix.to_csv(os.path.join(out, "final.csv.gz"), compression={"method":"gzip", "compresslevel":1})
    save_json(status_file, dict(status="ok", final_scale=scale, shape=list(matrix.shape),
              fit_key=key, fit_identity=identity, input_sha256=identity["input_manifest"]["matrix_sha256"],
              final_sha256=file_sha256(os.path.join(out, "final.csv.gz")),
              imputation_method=imp.audit.selected_method, normalization_method=norm_method,
              normalization_skip=norm_reason, correction=read_json(os.path.join(out, "correction.json")),
              seconds_after_correction=time.perf_counter()-started, config=params,
              python=sys.version, pi_version=pimqc.__version__))


def load_native_pi_profile():
    """Load the two bundled demo TOMLs and reject a stale core installation."""
    config_path = os.path.join(ORIGINAL, "pipeline_parameters.toml")
    params = load_pipeline_config(config_path)
    config = params["SignalCorrector"]
    if (
        config.get("base_est", "").upper() != "AUTO"
        or "QC-RSC" not in config.get("auto_methods", ())
        or set(config.get("score_weights_complete", {})) != {
            "qc_performance", "heldout_qc_gain", "oof_consistency", "sample_structure",
        }
        or set(config.get("score_weights_full_fallback", {})) != {
            "qc_performance", "sample_structure",
        }
    ):
        raise ValueError(
            "The π-MetaboQC workflow comparison requires the bundled QC-RSC "
            "AUTO profile with four correction components and two Full fallback components. "
            "Install the current core checkout in the metaboqc environment."
        )
    return params, pipeline_config_paths(config_path)


def run_native_full_auto(output_dir, workers=-1):
    """Run π AUTO through the public full-pipeline API on frozen demo inputs."""
    from pathlib import Path
    from pimqc.processing.correction.qc_validation import (
        QCSupportPolicy, build_feature_batch_qc_support,
    )
    from pimqc.processing.audit import CorrectionAuditPayload, ImputationAuditPayload
    from pimqc.runtime.checkpoints import stage_source_identity
    from pimqc.statistics.sensitivity import reweight_scorecard
    from study_runtime.execution import resolve_workers

    output_dir = Path(output_dir).resolve()
    input_dir = output_dir / "prepared_inputs" / "demo"
    matrix_path = input_dir / "base" / "intensity.csv"
    metadata_path = input_dir / "metadata.csv"
    matrix = pd.read_csv(matrix_path, index_col=0, float_precision="round_trip")
    matrix.index = matrix.index.map(str)
    matrix.columns = matrix.columns.map(str)
    metadata = pd.read_csv(metadata_path, dtype={"Sample Name": str, "Batch": str})
    if not matrix.columns.equals(pd.Index(metadata["Sample Name"].astype(str))):
        raise ValueError("Frozen π AUTO matrix and metadata sample identities are not aligned.")
    params, config_paths = load_native_pi_profile()
    jobs = resolve_workers(workers)
    params["SignalCorrector"]["n_jobs"] = jobs
    params["DataNormalizer"]["n_jobs"] = jobs
    params["WeightSensitivity"]["enabled"] = False
    params["MissingValueImputer"]["mask_sensitivity"] = False

    from pimqc import run_pipeline
    started = time.perf_counter()
    result = run_pipeline(metadata, matrix, params, output_dir=None,
                          weight_sensitivity=False, mask_sensitivity=False,
                          checkpoint_dir=output_dir / ".checkpoints" / "pi_auto",
                          resume=False)
    correction = result.stage_results["signal_correction"]
    correction_audit = correction.require_audit(CorrectionAuditPayload)
    correction_input = result.stage_results["high_mv_feature_filtering"].data
    imputation_result = result.stage_results.get("missing_value_imputation")
    normalization_result = result.stage_results.get("normalization")
    corrected_data = list(correction.data.values())[-1]
    corrected = corrected_data.intensity.reindex(index=matrix.index, columns=matrix.columns)
    delivered = result.data.actual_data.copy()
    final_scale = result.data.context.extra_attrs.get("value_scale", "linear")
    final_linear = _linearize_pi_final(
        delivered, final_scale, result.data.context.extra_attrs,
    )
    if not final_linear.index.equals(delivered.index) or not final_linear.columns.equals(delivered.columns):
        raise ValueError("Linearized final matrix changed Study feature or sample identities.")
    selected = correction_audit.selected_method
    selected_label = correction_audit.selected_label
    selection = correction_audit.metrics["selection"]
    scorecard = selection["scorecard"]
    replay = reweight_scorecard(scorecard)
    score_profile = {
        "mode": selection["selection_mode"],
        "configured_candidates": list(params["SignalCorrector"]["auto_methods"]),
        "configured_ratios": {
            "oof_scored": params["SignalCorrector"]["score_weights_complete"],
            "full_fallback": params["SignalCorrector"]["score_weights_full_fallback"],
        },
        "applied_ratios": scorecard["weight_provenance"]["raw_ratios"],
        "effective_weights": replay["effective_weights"],
        "selected_label": selection["selected_label"],
        "selected_score": selection["selected_score"],
        "selection_margin": selection["selection_margin"],
    }
    evaluations = correction_audit.candidate_results
    audit_rows = {item["method"]: item for item in selection["candidate_results"]}
    for key in ("skipped_candidates", "disabled_candidates", "failed_candidates"):
        for item in selection[key]:
            audit_rows.setdefault(item["method"], item)
    candidates = []
    for label, row in audit_rows.items():
        record = evaluations.get(label, {})
        blocks = record.get("full_blocks", {})
        validation = record.get("validation", {})
        gain = record.get("heldout_qc_gain") or {}
        gain_ci = gain.get("ci95") or [None, None]
        consistency = record.get("oof_constraint") or {}
        candidates.append({
            "method": str(label),
            "selected": str(label) == str(selected_label),
            "implementation": row.get("implementation"),
            "selection_mode": score_profile["mode"],
            "rank": row.get("rank"),
            "auto_score": record.get("auto_score"),
            "status": row.get("status") or validation.get("status"),
            "reason": row.get("reason") or row.get("error") or validation.get("reason"),
            "eligible_for_auto": validation.get("eligible_for_auto", False),
            "heldout_qc_gain_ci95_low": gain_ci[0],
            "heldout_qc_gain_ci95_high": gain_ci[1],
            "heldout_qc_gain_prediction_coverage": gain.get("prediction_coverage"),
            "heldout_qc_gain_expected_unit_count": gain.get("expected_unit_count"),
            "oof_consistency_conditional_score": consistency.get("conditional_score"),
            "oof_consistency_feature_coverage": consistency.get("feature_coverage"),
            "full_status": blocks.get("status"),
            "full_observed_coverage": blocks.get("observed_coverage"),
            "full_blocks_by_batch": json.dumps(blocks.get("by_batch", []), ensure_ascii=False),
            **{f"{name}_score": record.get(f"{name}_score") for name in (
                "qc_performance", "heldout_qc_gain", "oof_consistency", "sample_structure",
            )},
            **{f"{name}_weight": score_profile["effective_weights"].get(name, 0.0)
               for name in ("qc_performance", "heldout_qc_gain", "oof_consistency", "sample_structure")},
        })
    root = output_dir / "workflows" / "demo" / "pi_auto" / "base"
    root.mkdir(parents=True, exist_ok=True)
    corrected_path = root / "corrected.csv.gz"
    final_path = root / "final.csv.gz"
    final_linear_path = root / "final_linear.csv.gz"
    support_path = root / "native_qc_eligibility.csv.gz"
    candidate_path = root / "correction_candidates.csv"
    corrected.to_csv(corrected_path, compression={"method": "gzip", "compresslevel": 1})
    delivered.to_csv(final_path, compression={"method": "gzip", "compresslevel": 1})
    final_linear.to_csv(final_linear_path, compression={"method": "gzip", "compresslevel": 1})
    pd.DataFrame(candidates).to_csv(candidate_path, index=False)

    fit_matrix = correction_input.intensity
    fit_meta = correction_input.sample_metadata.loc[fit_matrix.columns]
    schema = correction_input.schema
    batches = fit_meta[schema.batch].astype(str).to_numpy()
    qc = fit_meta[schema.sample_type].eq(schema.roles.qc).to_numpy()
    blank = fit_meta[schema.sample_type].eq(schema.roles.blank).to_numpy()
    policy = QCSupportPolicy(**selection["qc_support_policy"])
    eligible = build_feature_batch_qc_support(
        fit_matrix, batches, qc, fit_meta[schema.injection_order].to_numpy(dtype=float),
        blank_mask=blank, support_policy=policy,
    )["full_eligible"]
    support = pd.DataFrame(False, index=fit_matrix.index, columns=fit_matrix.columns)
    for batch in eligible.columns:
        sample_ids = fit_matrix.columns[(batches == batch) & ~blank]
        support.loc[:, sample_ids] = np.repeat(eligible[batch].to_numpy()[:, None], len(sample_ids), axis=1)
    selected_record = evaluations[selected_label]
    diagnostics = selected_record.get("native_diagnostics", {})
    assignments = diagnostics.get("execution", {}).get("fold_assignments")
    shared_path = input_dir / "qc_fold_assignments.csv"
    if assignments is not None and shared_path.is_file():
        folds = pd.read_csv(shared_path, dtype={"sample_id": str}).set_index("sample_id")["fold_id"]
        observed = pd.Series(assignments, index=fit_matrix.columns).loc[qc]
        expected = folds.loc[folds >= 0]
        actual = observed.loc[observed >= 0]
        score_profile["shared_folds_match"] = (
            len(expected) == len(actual) and bool(actual.reindex(expected.index).eq(expected).all())
        )
        score_profile["shared_folds_sha256"] = file_sha256(shared_path)
    for block in diagnostics.get("full_no_forest_blocks", []):
        feature, batch = str(block.get("feature")), str(block.get("batch"))
        samples = fit_matrix.columns[batches == batch]
        if feature in support.index:
            support.loc[feature, samples] = False
    degenerate = diagnostics.get("degenerate_projection", {}).get("feature_ids", [])
    if degenerate:
        support.loc[support.index.isin(map(str, degenerate)), :] = False
    if selected_label == "Cubic spline correction":
        fit_records = diagnostics.get("fits", {}).get("full", [])
        valid_fits = {(str(row.get("feature")), str(row.get("scope")))
                      for row in fit_records if row.get("status") == "ok"}
        global_scope = params["SignalCorrector"].get("spline_scope") == "global"
        for batch in eligible.columns:
            scope = "global" if global_scope else str(batch)
            samples = fit_matrix.columns[batches == batch]
            failed = [feature for feature in support.index if (str(feature), scope) not in valid_fits]
            support.loc[failed, samples] = False
    if selected_label == "QC-RSC" and selection["implementation"] == "python":
        # Shared correction support can include four-QC features. The native
        # pmp-style smoother requires five distinct QC orders for each fit.
        valid_fits = {(int(row["feature_position"]), str(row["batch"]))
                      for row in diagnostics["fits"]["full"] if row["status"] == "ok"}
        for batch in eligible.columns:
            failed = [feature for position, feature in enumerate(fit_matrix.index)
                      if (position, str(batch)) not in valid_fits]
            support.loc[failed, fit_matrix.columns[batches == batch]] = False
    support.reindex(index=matrix.index, columns=matrix.columns, fill_value=False).astype("uint8").to_csv(
        support_path, compression={"method": "gzip", "compresslevel": 1},
    )

    source_identity = stage_source_identity(None)
    status = {
        "status": "ok", "dataset": "demo", "arm": "pi_auto", "scenario": "base",
        "source": "pimqc.run_pipeline; complete native AUTO workflow",
        "pi_version": pimqc.__version__, "python": sys.version,
        "input_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "config_files_sha256": {path.name: file_sha256(path) for path in config_paths},
        "correction_auto_profile": score_profile,
        "input_blank_samples": int(metadata["Sample Type"].eq("Blank").sum()),
        "correction_input_blank_samples": int(blank.sum()),
        "blank_handling": "Keep Blank through correction and apply the native post-correction Blank/QC feature filter.",
        "source_identity": source_identity, "corrected_scale": "linear",
        "final_scale": final_scale,
        "final_linear_scale": "linear",
        "final_linear_method": "exact inverse using recorded log2/VSN fit parameters",
        "selected_methods": {
            "correction": selected,
            "imputation": (
                imputation_result.require_audit(ImputationAuditPayload).selected_method
                if imputation_result else None
            ),
            "normalization": (
                normalization_result.audit.selection.get("selected_label")
                or normalization_result.audit.selection.get("selected_method")
                if normalization_result else None
            ),
        },
        "optional_analysis": {"weight_sensitivity": False, "mask_sensitivity": False},
        "shape": list(delivered.shape), "elapsed_seconds": time.perf_counter() - started,
        "output_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("corrected.csv.gz", "final.csv.gz", "final_linear.csv.gz",
                         "native_qc_eligibility.csv.gz", "correction_candidates.csv")
        },
    }
    save_json(root / "status.json", status)
    return status
