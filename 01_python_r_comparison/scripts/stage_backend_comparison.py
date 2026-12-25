"""Paired Full fits and stage-level reviewer tables on the registered analytical inputs."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from study_runtime.execution import resolve_workers, task_identity
from correction_stage_tables import (
    SINGLE_SEED, STUDIES, agreement_rows, quality_rows,
)
from stage_comparison_view import full_fit_times
from stage_imputation_normalization_tables import (
    METHODS, imputation_metrics, normalization_metrics,
)
from stage_comparison_metrics import (
    SEEDS, imputation_tables, normalization_tables, qrilc_rng_tables, read_input,
    analysis_sample_ids, read_matrix, support_mask, log_positive,
)

SECTION = Path(__file__).resolve().parents[1]
SCRIPTS = SECTION / "scripts"
STAGES = {"correction": tuple(STUDIES), **METHODS}
SPLINE = "Cubic spline correction"
REFERENCE_METHODS = ("QC-SVR", "MetaNorm-rLOESS", "QC-RFSC", SPLINE, "SERRF", "QC-RLSC", "QC-RSC")


def measured_mask(input_dir, seed):
    return input_dir / "context/recovery_masks" / f"measured_holdout_seed{seed}.csv"


def _save_call(folder, result, data, workers, held=None):
    from study_runtime.serialization import json_value

    folder.mkdir(parents=True, exist_ok=True)
    frame = result.frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(data.schema.sample_id)
    pd.testing.assert_index_equal(frame.index, data.intensity.index, check_names=False)
    expected = data.intensity.columns
    if result.method == "VSN":
        schema = data.schema
        expected = analysis_sample_ids(expected, data.sample_metadata[schema.sample_type],
                                       schema.roles.qc, schema.roles.actual)
    pd.testing.assert_index_equal(frame.columns, expected, check_names=False)
    if result.implementation != folder.name or not np.isfinite(result.seconds) or result.seconds <= 0:
        raise ValueError(f"Unexpected Full-fit implementation or timer in {folder}.")
    frame.to_csv(folder / "output.csv.gz", compression={"method": "gzip", "mtime": 0})
    if held is not None:
        rows = frame.index.get_indexer(held.feature)
        cols = frame.columns.get_indexer(held["sample"])
        held.assign(prediction_log2p1=log_positive(frame.to_numpy()[rows, cols])).to_csv(
            folder / "holdouts.csv.gz", index=False
        )
    audit = json_value(result.audit)
    if result.implementation == "r":
        import rpy2.robjects as ro
        packages = ro.r("vapply(loadedNamespaces(), function(p) as.character(packageVersion(p)), character(1))")
        audit["r_session"] = {"version": str(ro.r("R.version.string")[0]),
                              "loaded_namespaces": dict(zip(map(str, packages.names), map(str, packages)))}
    (folder / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    config = audit.get("effective_config", {})
    record = dict(seconds=result.seconds, timing_scope=audit["timing_scope"], method=result.method,
                  backend=result.implementation, workers=workers, estimator_n_jobs=config.get("n_jobs"),
                  provenance=audit.get("provenance", {}))
    if result.method == "RF":
        record["rf_n_jobs"] = config["rf_n_jobs"]
    (folder / "timing.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


@lru_cache(maxsize=1)
def _r_environment():
    """Discover and preload the reference libraries once, outside Full-fit timers."""
    from stage_fit_runtime import R_PACKAGES, extra_libraries, runtime_callback

    packages = (*R_PACKAGES, "notame", "TIGERr", "mgcv", "massdataset", "e1071",
                "impute", "waveslim", "ica", "JADE", "corpcor")
    return runtime_callback(extra_libraries([]), packages)()


def _include_r_identity(identity):
    report = _r_environment()["R"]
    import rpy2.robjects as ro
    namespaces = ro.r("vapply(sort(loadedNamespaces()), function(p) as.character(packageVersion(p)), character(1))")
    identity["r_environment"] = {
        "r_version": report["r_version"], "rpy2_version": report["rpy2_version"],
        "declared_packages": {pkg: detail["version"] for pkg, detail in report["packages"].items()},
        "loaded_namespaces": dict(zip(map(str, namespaces.names), map(str, namespaces))),
    }
    return identity


def _fit_pair(folder, stage, method, seed, phase, workers, data, params, input_dir):
    from stage_fit_runtime import processor
    from threadpoolctl import threadpool_limits

    _r_environment()
    held = None
    if phase == "recovery":
        held = pd.read_csv(measured_mask(input_dir, seed), float_precision="round_trip")
        rows = data.intensity.index.get_indexer(held.feature)
        cols = data.intensity.columns.get_indexer(held["sample"])
        if min(rows.min(), cols.min()) < 0 or held.duplicated(["feature", "sample"]).any():
            raise ValueError(f"Invalid measured holdout coordinates for seed {seed}.")
        np.testing.assert_allclose(np.log2(1 + data.intensity.to_numpy()[rows, cols]), held.truth_log2p1,
                                   atol=1e-12, rtol=1e-12)
        data = data.copy()
        array = data.intensity.to_numpy(copy=True)
        array[rows, cols] = np.nan
        data.intensity.iloc[:, :] = array

    with threadpool_limits(limits=workers):
        if method == SPLINE:
            from pimqc import compare_cubic_spline_full
            fits = compare_cubic_spline_full(data, pipeline_params=params, n_jobs=workers,
                                            spline_scope="global", global_seed=seed)
            for backend in ("python", "r"):
                _save_call(folder / backend, fits[backend], data, workers)
            return
        providers = ("python", "r") if SEEDS.index(seed) % 2 == 0 else ("r", "python")
        for backend in providers:
            fit = processor(method, backend, seed, data, params, workers).fit_full()
            _save_call(folder / backend, fit, data, workers, held)
            if stage == "normalization":
                evaluator = processor(method, backend, seed, data, params, workers)
                from pimqc import DataNormalizer
                reference = DataNormalizer(data.copy(), pipeline_params=params, norm_method="ROBUST_LOG_ONLY").fit_full()
                records = []
                for label, frame in (("ROBUST_LOG_ONLY", reference.frame), (method, fit.frame)):
                    records.append(dict(method=label, status="ok", eligible_for_auto=True,
                                        **evaluator.calc_auto_norm_candidate_results(frame)))
                scores = evaluator._score_normalization_candidates(records)
                scores.assign(seed=seed, backend=backend).to_csv(folder / backend / "current_quality.csv", index=False)


def _paired_tasks(run, stage, base_identity, workers, data, params, input_dir, *, smoke=False):
    paths = {}
    for method in STAGES[stage]:
        seeds = (123,) if STUDIES.get(method) == SINGLE_SEED else SEEDS
        phases = ("full", "recovery") if stage == "imputation" else ("full",)
        for seed in seeds:
            for phase in phases:
                if smoke and (method, seed, phase) != ("QRILC", 123, "recovery"):
                    continue
                files = []
                if method == "SERRF":
                    files.append(SECTION.parent / "06_workflow_comparison/environment/Shiny-SERRF-fb19f2a-app.R")
                if phase == "recovery":
                    files.append(measured_mask(input_dir, seed))
                identity = dict(base_identity, settings=dict(base_identity["settings"], stage=stage,
                                                             method=method, seed=seed, phase=phase,
                                                             backends=["python", "r"], workers=workers))
                identity["files"] = {**base_identity["files"], **task_identity(files, core=False)["files"]}
                name = f"{stage}-{method.replace(' ', '_')}-{seed}-{phase}"
                needs = ("output.csv.gz", "audit.json", "timing.json")
                if phase == "recovery":
                    needs += ("holdouts.csv.gz",)
                if stage == "normalization":
                    needs += ("current_quality.csv",)
                required = [f"{backend}/{n}" for backend in ("python", "r") for n in needs]
                path = run.task(SECTION.name, name, identity=identity,
                                produce=lambda dest, m=method, s=seed, p=phase: _fit_pair(
                                    dest, stage, m, s, p, workers, data, params, input_dir
                                ),
                                required=required)
                paths[method, seed, phase] = path
    return paths


def _stage_tables(stage, paths, input_dir, params):
    protocol = "paired_public_full"
    params = params["Dataset"]
    raw, meta = read_input(input_dir / f"{stage}_input.csv", params)
    if stage == "normalization":
        samples = analysis_sample_ids(raw.columns, meta[params["sample_type"]],
                                      params["sample_dict"]["QC sample"], params["sample_dict"]["Actual sample"])
        raw, meta = raw.loc[:, samples], meta.loc[samples]
    roles = meta[params["sample_type"]].to_numpy()
    runs, arrays, audits = {}, {}, {}
    manifest, timing, precision, quality = [], [], [], []
    for (method, seed, phase), path in paths.items():
        outputs = {}
        supports = []
        for backend in ("python", "r"):
            key = method, seed, backend, phase
            loc = path / backend
            record = json.loads((loc / "timing.json").read_text(encoding="utf-8"))
            audit = json.loads((loc / "audit.json").read_text(encoding="utf-8"))
            values = read_matrix(loc / "output.csv.gz", raw)
            outputs[backend] = values
            source = dict(protocol=protocol, method=method, seed=seed, backend=backend, phase=phase)
            entry = dict(**source, sample_scope="QC_and_study" if stage == "normalization" else "all_input_samples",
                         path=Path(os.path.relpath(loc / "output.csv.gz", SECTION)).as_posix(),
                         features=len(raw), samples=raw.shape[1])
            if phase == "recovery":
                entry["holdout_path"] = Path(os.path.relpath(loc / "holdouts.csv.gz", SECTION)).as_posix()
            manifest.append(entry)
            timing.append(dict(**source, seconds=record["seconds"], workers=record["workers"],
                               estimator_n_jobs=record.get("estimator_n_jobs"),
                               rf_n_jobs=record.get("rf_n_jobs"),
                               timing_scope=record["timing_scope"], measurement_origin=path.parent.name))
            if stage == "correction":
                supports.append(support_mask(audit, raw, meta, params))
            else:
                arrays[key], audits[key] = values, audit
                runs[key] = {"folder": loc, "mask_path": measured_mask(input_dir, seed)}
        if stage == "correction":
            rows, common = agreement_rows(method, seed, raw.to_numpy(), outputs, roles,
                                         support=supports[0] & supports[1], protocol=protocol)
            precision.extend(rows)
            quality.extend(quality_rows(method, seed, raw.to_numpy(), outputs, roles, common,
                                        meta[params["batch"]].astype(str).to_numpy(), protocol=protocol))
    if stage == "imputation":
        tables = imputation_tables(runs, arrays, audits, {stage: (raw,meta)}, params)
        tables.update(qrilc_rng_tables(arrays, {stage: (raw,meta)}, params))
        precision, quality = imputation_metrics(lambda name: tables[f"{name}.csv"])
    if stage == "normalization":
        tables = normalization_tables(runs, arrays, {stage: (raw,meta)}, params)
        precision, quality = normalization_metrics(lambda name: tables[f"{name}.csv"])
    if stage == "normalization":
        quality = pd.concat([pd.read_csv(path / backend / "current_quality.csv")
                             for path in paths.values() for backend in ("python", "r")], ignore_index=True)
    quality_frame = pd.DataFrame(quality)
    products = {"matrices": pd.DataFrame(manifest), "timing": pd.DataFrame(timing),
            "precision": pd.DataFrame(precision).assign(protocol=protocol),
            "quality": quality_frame.assign(protocol=protocol)}
    if stage == "correction" and not quality_frame.empty:
        from stage_comparison_metrics import interval

        summary_rows = []
        for (method, backend, scope), group in quality_frame.groupby(["method", "backend", "scope"], sort=False):
            for metric in ("qc_rsd_pct", "sample_rsd_pct", "d_ratio_pct"):
                values = group[metric].to_numpy(float)
                ci = interval(values)
                summary_rows.append(dict(
                    method=method, backend=backend, scope=scope, metric=metric,
                    median=float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan,
                    **ci,
                ))
        products["quality_summary"] = pd.DataFrame(summary_rows).assign(protocol=protocol)
    return products


def _export_tables(dest, stage, tables):
    dest.mkdir(parents=True, exist_ok=True)
    for kind, table in tables.items():
        table.to_csv(dest / f"{stage}_{kind}.csv", index=False)
    full_fit_times(tables["timing"]).to_csv(dest / f"{stage}_full_fit_timing_summary.csv", index=False)


def run_backend_comparison(run, *, source, annotations, n_jobs=8, smoke=False):
    """Materialize all three handoffs locally before fitting the paired benchmark."""
    from current_stage_inputs import STAGE_KEYS, stage_handoff, publish_current_inputs

    sections = {"correction": "SignalCorrector", "imputation": "MissingValueImputer",
                "normalization": "DataNormalizer"}
    selected_stages = ("imputation",) if smoke else tuple(STAGES)
    workers = resolve_workers(n_jobs)
    input_dir = run.folder / "inputs"
    evidence, params, inputs = stage_handoff(input_dir, source=source, annotations=annotations)
    publish_current_inputs(SEEDS, evidence, params, inputs, input_dir, original=source)
    imp = inputs["imputation"]
    roles = imp.sample_metadata[imp.schema.sample_type]
    values = imp.intensity.loc[:, roles.isin([imp.schema.roles.qc, imp.schema.roles.actual])]
    if int((~np.isfinite(values) | values.le(0)).sum().sum()) != 2322:
        raise ValueError("Expected 2322 original gaps among study samples and QCs.")
    sources = [SCRIPTS / "current_stage_inputs.py", Path(__file__), SCRIPTS / "recompute_backend_benchmark.py",
               SCRIPTS / "stage_fit_runtime.py", SECTION.parent / "study_runtime/serialization.py"]
    units = {}
    for stage in selected_stages:
        section = sections[stage]
        files = [input_dir / f"{stage}_input.csv", annotations / STAGE_KEYS[stage] / "manifest.json", *sources]
        settings = {"Dataset": params["Dataset"], section: params[section]}
        identity = task_identity(files, settings, core=stage)
        units[stage] = _paired_tasks(
            run, stage, _include_r_identity(identity), workers, inputs[stage], params, input_dir, smoke=smoke
        )
    if smoke:
        return units["imputation"]["QRILC", 123, "recovery"]
    if sum(len(pairs) for pairs in units.values()) != 95:
        raise ValueError("Expected 80 Full pairs and 15 recovery pairs.")
    reference = run_reference_comparison(run, workers) if "correction" in selected_stages else None
    files = [folder / "experiment_manifest.json" for pairs in units.values() for folder in pairs.values()]
    if reference is not None:
        files.append(reference / "experiment_manifest.json")
    files += [Path(__file__), SCRIPTS / "stage_comparison_metrics.py",
              SCRIPTS / "stage_comparison_view.py", SCRIPTS / "correction_stage_tables.py",
              SCRIPTS / "stage_imputation_normalization_tables.py"]
    files.append(input_dir / "input_manifest.json")
    products = ["correction_reference_agreement.csv"] if reference is not None else []
    products += [f"{stage}_{name}" for stage in selected_stages for name in (
        "matrices.csv", "precision.csv", "quality.csv", "timing.csv",
        "full_fit_timing_summary.csv",
    )]
    if "correction" in selected_stages:
        products += ["correction_quality_summary.csv"]
    def publish(folder):
        for stage, pairs in units.items():
            _export_tables(folder, stage, _stage_tables(stage, pairs, input_dir, params))
        if reference is not None:
            pd.read_csv(reference / "agreement.csv").to_csv(folder / "correction_reference_agreement.csv", index=False)
    return run.task(SECTION.name, "stage_backend_comparison", identity=task_identity(files, core=False),
                    produce=publish, required=products)


def run_reference_comparison(run, workers):
    """Fit the upstream kernels on screened three-batch and external two-batch inputs."""
    import sys
    flow = SECTION.parent / "06_workflow_comparison"
    for path in (flow / "scripts",):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from study_runtime.case_paths import prepared_cases_root
    from fit_pi_auto_workflow import ORIGINAL, configure, screen_training_input
    from correction_reference_methods import compare_correction_method
    from pimqc.io import load_pipeline_config

    cases = {case: Path(prepared_cases_root()) / case for case in ("pi-metaboqc", "notame")}
    files = [directory / name for directory in cases.values()
             for name in ("project_meta.csv", "project_intensity.csv")]
    files.extend((cases["notame"] / "pipeline_parameters.toml", Path(ORIGINAL) / "pipeline_parameters.toml"))
    files += [SCRIPTS / "correction_reference_methods.py", flow / "scripts/fit_pi_auto_workflow.py",
              flow / "environment/Shiny-SERRF-fb19f2a-app.R",
              flow / "environment/use_notame_library.R", SCRIPTS / "stage_fit_runtime.py", Path(__file__)]
    def fit(folder):
        _r_environment()
        rows = []
        for label, case in (("demo","pi-metaboqc"), ("notame","notame")):
            source = Path(cases[case])
            meta = pd.read_csv(source / "project_meta.csv")
            raw = pd.read_csv(source / "project_intensity.csv", index_col=0, float_precision="round_trip")
            if label == "demo":
                # Keep Blank injections in the shared correction input. Methods may
                # apply their own Blank policy, while endpoints remain QC/Sample scoped.
                meta = meta.sort_values("Inject Order", kind="stable")
                raw = raw.loc[:, meta["Sample Name"]]
            params = configure("pi_auto", "demo", workers) if label == "demo" else load_pipeline_config(source / "pipeline_parameters.toml")
            screened, _ = screen_training_input(raw, meta, params)
            for method in REFERENCE_METHODS:
                try:
                    result = {**compare_correction_method(method, screened, output_dir=folder / label, n_jobs=workers),
                              "status": "evaluated"}
                except ValueError as exc:
                    expected_unavailable = (
                        label == "notame"
                        and (
                            str(exc) == "Empty comparison support"
                            or (method == "QC-RSC" and "requires at least five QC samples in every Batch" in str(exc))
                        )
                    )
                    if not expected_unavailable:
                        raise
                    result = {"method": method, "status": "unavailable", "reason": str(exc)}
                rows.append(dict(**result, cohort=label))
        pd.DataFrame(rows).to_csv(folder / "agreement.csv", index=False)
    return run.task(SECTION.name, "upstream_kernel_agreement",
                    identity=_include_r_identity(
                        task_identity(files, {"methods": list(REFERENCE_METHODS), "workers": workers},
                                      core="correction")
                    ),
                    produce=fit, required=["agreement.csv"])
