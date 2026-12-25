"""Bind the paired fits to the three actual tutorial CSVs and verified dataset annotations."""
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

SECTION = Path(__file__).resolve().parents[1]
CURRENT = SECTION / "inputs"
STAGE_KEYS = {"correction": "high_mv_filtered", "imputation": "quality_filtered", "normalization": "imputed"}
METRICS = {"correction": "signal_correction", "imputation": "missing_value_imputation",
           "normalization": "normalization"}
ANNOTATIONS = SECTION.parent / "02_case_studies/outputs/summary/cases/pi-metaboqc"


def stage_handoff(destination, *, source=CURRENT, annotations=ANNOTATIONS):
    """Copy only the registered stage inputs into a new run. Regenerate its masks separately."""
    from study_runtime.file_identity import file_sha256

    source, destination = Path(source), Path(destination)
    manifest = json.loads((source / "input_manifest.json").read_text(encoding="utf-8"))
    (destination / "context").mkdir(parents=True, exist_ok=False)
    for name in ["context/pipeline_parameters.json", "context/tutorial.json",
                 *(f"{stage}_input.csv" for stage in STAGE_KEYS)]:
        shutil.copyfile(source / name, destination / name)
        if file_sha256(destination / name) != manifest["files"][name]:
            raise ValueError(f"Source file differs from registered tutorial handoff: {name}")
    return load_current_inputs(directory=destination, annotations=annotations)


def _with_annotations(stage, frame, meta, annotations):
    """Keep feature flags, missingness routes and context only after exact alignment."""
    from pimqc.serialization import read_metabo_dataset
    data = read_metabo_dataset(annotations / STAGE_KEYS[stage], strict=True)
    pd.testing.assert_frame_equal(frame, data.intensity, check_dtype=False,
                                  check_names=False, check_exact=True)
    pd.testing.assert_frame_equal(meta.astype(str), data.sample_metadata.loc[:, meta.columns].astype(str),
                                  check_names=False, check_exact=True)
    data.intensity.iloc[:, :] = frame.to_numpy(copy=True)
    return data


def load_current_inputs(stages=tuple(STAGE_KEYS), *, directory=CURRENT, annotations=ANNOTATIONS):
    from stage_comparison_metrics import read_input
    from study_runtime.file_identity import file_sha256
    evidence = directory / "context"
    params = json.loads((evidence / "pipeline_parameters.json").read_text(encoding="utf-8"))
    origin = json.loads((evidence / "tutorial.json").read_text(encoding="utf-8"))
    inputs = {}
    for stage in stages:
        filename = directory / f"{stage}_input.csv"
        if file_sha256(filename) != origin["sources"][stage]["sha256"]:
            raise ValueError(f"Tutorial input changed: {filename}")
        inputs[stage] = _with_annotations(stage, *read_input(filename, params["Dataset"]), annotations)
    if "correction" in stages:
        from pimqc.config.schema import CORRECTION_COMPLETE_WEIGHTS, CORRECTION_FULL_WEIGHTS

        correction = params["SignalCorrector"]
        if (
            correction["score_weights_complete"] != CORRECTION_COMPLETE_WEIGHTS
            or correction["score_weights_full_fallback"] != CORRECTION_FULL_WEIGHTS
            or "QC-RSC" not in (correction.get("auto_methods") or [])
        ):
            raise ValueError(
                "The demonstration cohort handoff does not contain the current "
                "QC-RSC candidate and correction AUTO scoring. Refresh the "
                "demonstration handoff before benchmarking."
            )
    return evidence, params, inputs


def downstream_reuse_status(destinations, *, directory=CURRENT, annotations=ANNOTATIONS):
    """Check saved downstream stage inputs against the verified demo handoff."""
    from pandas.testing import assert_frame_equal
    from stage_comparison_metrics import read_input

    sections = {"imputation": "MissingValueImputer", "normalization": "DataNormalizer"}
    destinations = {stage.lower(): directory for stage, directory in destinations.items()}
    evidence, params, inputs = load_current_inputs(tuple(destinations), directory=directory, annotations=annotations)
    source_hash = json.loads((evidence / "tutorial.json").read_text(encoding="utf-8"))["sources"]
    rows = []
    for stage, directory in destinations.items():
        data = inputs[stage]
        snapshot = directory / f"{stage}_input.csv"
        saved = json.loads((directory / "context/pipeline_parameters.json").read_text(encoding="utf-8"))
        frame, metadata = read_input(snapshot, saved["Dataset"])
        expected_metadata = data.sample_metadata.loc[:, metadata.columns].astype(str)
        same_values = False
        reason = None
        if frame.shape != data.intensity.shape:
            reason = f"saved input {frame.shape} vs refreshed demo input {data.intensity.shape}"
        else:
            try:
                assert_frame_equal(frame, data.intensity, check_exact=True, check_dtype=False, check_names=False)
                assert_frame_equal(metadata.astype(str), expected_metadata,
                                   check_exact=True, check_dtype=False, check_names=False)
                same_values = True
            except AssertionError:
                reason = "stage intensity values, sample/feature identities or aligned metadata differ"
        present = saved[sections[stage]]
        current = params[sections[stage]]
        # These switches affect optional diagnostics only, outside the paired Full and
        # five fixed-mask benchmark; the mask strategy and ratio remain checked.
        diagnostics = {"weight_sensitivity", "mask_sensitivity"}
        settings_changed = {key for key in present.keys() | current.keys()
                            if key not in diagnostics and present.get(key) != current.get(key)}
        if saved["Dataset"] != params["Dataset"]:
            settings_changed.add("Dataset")
        if settings_changed and reason is None:
            reason = "stage settings differ: " + ", ".join(sorted(settings_changed))
        rows.append({"stage": stage, "saved_input": str(snapshot),
                     "tutorial_csv_sha256": source_hash[stage]["sha256"],
                     "same_matrix": same_values, "same_settings": not settings_changed,
                     "recompute": not same_values or bool(settings_changed), "reason": reason})
    return pd.DataFrame(rows)


def publish_current_inputs(seeds, evidence, params, inputs, destination, *, original=CURRENT):
    from pimqc import MissingValueImputer
    from study_runtime.file_identity import file_sha256

    if destination.resolve() in {CURRENT.resolve(), original.resolve()}:
        raise ValueError("Recovery masks must be generated in a fresh run.")
    files = [evidence / "pipeline_parameters.json", evidence / "tutorial.json"]
    for stage in STAGE_KEYS:
        files.append(destination / f"{stage}_input.csv")
    mask_dir = destination / "context/recovery_masks"
    if "imputation" in inputs:
        mask_dir.mkdir(exist_ok=True)
    for seed in seeds if "imputation" in inputs else ():
        data = inputs["imputation"]
        engine = MissingValueImputer(data.copy(), pipeline_params=params, mask_seed=seed)
        logged = np.log2(1 + engine.frame.where(engine.frame.gt(0)))
        mask = engine._plan_evaluation_mask(
            logged, params["MissingValueImputer"]["sim_mask_ratio"], seed, None
        )
        plan = engine._mask_summary
        sample_ids = logged.columns.get_level_values(data.schema.sample_id)
        rows, columns = np.where(mask.to_numpy())
        if len(rows) != 5408:
            raise ValueError(f"Expected 5408 measured holdouts for seed {seed}, got {len(rows)}.")
        path = mask_dir / f"measured_holdout_seed{seed}.csv"
        pd.DataFrame({"feature": logged.index[rows], "sample": sample_ids[columns],
                      "truth_log2p1": logged.to_numpy()[rows, columns]}).to_csv(path, index=False)
        reference = original / "context/recovery_masks" / path.name
        if reference.is_file():
            columns = ["feature", "sample"]
            recorded = pd.read_csv(reference, float_precision="round_trip").sort_values(columns)
            fresh = pd.read_csv(path, float_precision="round_trip").sort_values(columns)
            pd.testing.assert_frame_equal(recorded.reset_index(drop=True), fresh.reset_index(drop=True),
                                          rtol=1e-12, atol=1e-12)
        path.with_suffix(".json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        files.extend((path, path.with_suffix(".json")))
    if "imputation" not in inputs:
        files.extend(sorted(mask_dir.glob("measured_holdout_seed*.*")))
    record = {"cohort": "pi-metaboqc", "stage_boundaries": {stage: STAGE_KEYS[stage] for stage in STAGE_KEYS},
              "source_manifest_sha256": file_sha256(evidence / "tutorial.json"),
              "files": {p.relative_to(destination).as_posix(): file_sha256(p) for p in files}}
    (destination / "input_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return files
