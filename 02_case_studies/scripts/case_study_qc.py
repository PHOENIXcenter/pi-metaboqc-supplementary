"""Run manuscript case studies through the public pipeline and expose their QC evidence."""
from study_runtime.case_paths import prepared_cases_root
from study_runtime.execution import resolve_workers
from study_runtime.file_identity import file_sha256
from study_runtime.config_files import config_sha256
import hashlib
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SECTION = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
REPOSITORY = os.path.dirname(SECTION)
CASES = ("pi-metaboqc", "notame", "MetNormalizer", "SERRF", "WaveICA",
         "ST002251_Pos", "ST002251_Neg")


def _source_digest(package_file):
    root = os.path.dirname(os.path.dirname(os.path.realpath(package_file)))
    digest = hashlib.sha256()
    files = [os.path.join(folder, name) for folder, _, names in os.walk(os.path.join(root, "pimqc"))
             for name in names if name.endswith((".py", ".j2", ".R", ".r"))]
    for path in sorted(files, key=lambda item: tuple(os.path.normcase(item).split(os.sep))):
        digest.update(os.path.relpath(path, root).replace(os.sep, "/").encode())
        with open(path, "rb") as stream:
            digest.update(stream.read())
    return digest.hexdigest()


def select_core_checkout():
    """Apply the optional local checkout before recording software or loading package data."""
    checkout = os.environ.get("PIMQC_SOURCE_ROOT")
    if checkout:
        source = os.path.realpath(os.path.join(REPOSITORY, os.path.expanduser(checkout), "src"))
        if not os.path.isfile(os.path.join(source, "pimqc", "__init__.py")):
            raise FileNotFoundError(source)
        loaded = sys.modules.get("pimqc")
        if loaded and os.path.normcase(os.path.dirname(os.path.dirname(loaded.__file__))) != os.path.normcase(source):
            raise RuntimeError("Restart the kernel before selecting another core checkout.")
        if source not in sys.path:
            sys.path.insert(0, source)


def case_workers(params, jobs=None):
    override = jobs
    if jobs in (None, -1):
        override = os.environ.get("PIMQC_CASE_JOBS", os.environ.get("PIMQC_JOBS"))
    return {stage: resolve_workers(override if override is not None else params[stage]["n_jobs"])
            for stage in ("SignalCorrector", "DataNormalizer")}


def load_case(case, *, jobs=None):
    """Read the case using the same core checkout, TOML and feature identities for all consumers."""
    if case not in CASES:
        raise ValueError(f"Unknown case: {case}")
    select_core_checkout()
    import pimqc
    from pimqc.io import load_pipeline_config

    directory = os.path.join(prepared_cases_root(), case)
    intensity_path = os.path.join(directory, "project_intensity.csv")
    config_path = os.path.join(directory, "pipeline_parameters.toml")
    raw = pd.read_csv(intensity_path, index_col=0)
    meta = pd.read_csv(os.path.join(directory, "project_meta.csv"))
    params = load_pipeline_config(config_path)
    for stage, workers in case_workers(params, jobs).items():
        params[stage]["n_jobs"] = workers
    if case.startswith("ST002251_"):
        identifiers = pd.Series(raw.index, dtype="string").fillna("").str.strip()
        for position in np.flatnonzero(identifiers.eq("").to_numpy()):
            identifiers.iloc[position] = f"{case}__unnamed_row_{position + 1:06d}"
        if not identifiers.is_unique:
            raise ValueError("Feature identifiers must be unique before QC.")
        raw.index = pd.Index(identifiers, name="Metabolite")
    pimqc.init(check_hardware=False, log_level="INFO", show_progress=False)
    return meta, raw, params


def run_case(case, *, output_dir, prepared=None, source_sha256=None, resume=True, checkpoint_dir=None):
    """Run the standard pipeline on the checked tables and resolved study TOML."""
    meta, raw, params = prepared if prepared is not None else load_case(case)
    import pimqc

    directory = os.path.join(prepared_cases_root(), case)
    intensity_path = os.path.join(directory, "project_intensity.csv")
    config_path = os.path.join(directory, "pipeline_parameters.toml")
    source_sha256 = source_sha256 or _source_digest(pimqc.__file__)
    run_started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    # Keep the stable ST002251 row IDs assigned during preflight. The CLI
    # rereads the source CSV, where the unnamed rows share one empty ID.
    result = pimqc.run_pipeline(
        meta_df=meta,
        int_df=raw,
        params=params,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir or os.path.join(REPOSITORY, ".codex/checkpoints/cohorts", case),
        resume=resume,
        weight_sensitivity=False,
        mask_sensitivity=False,
    )
    if output_dir is not None and not result.report_generated:
        raise RuntimeError(f"{case}: standard pipeline PDF export failed. Check the report diagnostics.")
    elapsed = time.perf_counter() - started
    stages = result.stage_results
    normalized = stages.get("normalization")
    for dataset in result.stage_tables.values():
        pd.testing.assert_index_equal(dataset.intensity.columns, dataset.sample_metadata.index, check_names=False)
        pd.testing.assert_index_equal(dataset.intensity.index, dataset.feature_metadata.index, check_names=False)
    if _source_digest(pimqc.__file__) != source_sha256:
        raise RuntimeError("The core source changed during the fit. Restart the kernel and repeat this case.")
    summary = dict(case=case, input_features=len(raw), injections=len(meta), output_features=result.data.intensity.shape[0],
                   output_injections=result.data.intensity.shape[1], correction=stages["signal_correction"].audit.selected_label,
                   imputation=stages["missing_value_imputation"].audit.selected_label,
                   normalization=normalized.audit.selection.get("selected_method") if normalized else None,
                   remaining_nonfinite=int((~np.isfinite(result.data.intensity.to_numpy())).sum()),
                   metadata_sha256=file_sha256(os.path.join(directory, "project_meta.csv")),
                   core_version=pimqc.__version__, pipeline_seconds=elapsed,
                   correction_n_jobs=params["SignalCorrector"]["n_jobs"],
                   normalization_n_jobs=params["DataNormalizer"]["n_jobs"],
                   input_sha256=file_sha256(intensity_path), parameters_sha256=config_sha256(config_path),
                   source_sha256=source_sha256, run_started_utc=run_started_utc)
    return result, summary
