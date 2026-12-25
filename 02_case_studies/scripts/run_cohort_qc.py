"""Export the standard pipeline for each selected cohort and summarize published files."""

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

SECTION = Path(__file__).resolve().parents[1]
REPOSITORY = SECTION.parent
sys.path.insert(0, str(REPOSITORY))
from case_study_qc import CASES, _source_digest
from study_runtime.case_paths import prepared_cases_root
from study_runtime.config_files import config_sha256, copy_study_parameters
from study_runtime.execution import _lock, task_identity
from study_runtime.file_identity import file_sha256

OUTPUTS = SECTION / "outputs"
DEFAULT_CASES = tuple(case for case in CASES if not case.startswith("ST002251_"))
def write_table(table, path, **kwargs):
    temp = path.with_name(path.name + ".tmp")
    table.to_csv(temp, compression="gzip" if path.suffix == ".gz" else None, **kwargs)
    temp.replace(path)


def export_fit(case, result, summary, folder):
    """Publish supplementary endpoints and portable inputs for downstream studies."""
    from cohort_endpoints import correction_delivery, measured_correction_pairs
    from pimqc.reporting.tables import auto_candidate_table

    base = result.data
    normalized = result.stage_results.get("normalization")
    names = []
    if case.startswith("ST002251_"):
        matrix_name = f"{case}_normalized.csv" if normalized else f"{case}_imputed.csv"
        write_table(base.intensity, folder / matrix_name, index_label="feature_id", float_format="%.17g")
        names.append(matrix_name)
        for stage, suffix in (("high_mv_feature_filtering", "mv_trace"),
                              ("low_quality_feature_filtering", "quality_trace")):
            name = f"{case}_{suffix}.csv"
            write_table(result.stage_results[stage].audit.feature_tracking, folder / name, na_rep="N/A")
            names.append(name)
    corr = result.stage_results["signal_correction"].audit.metrics["selection"]
    portable = {}
    if case.startswith("ST002251_"):
        portable["corrected_dataset"] = list(result.stage_results["signal_correction"].data.values())[-1]
    if case == "pi-metaboqc":
        portable = {name: result.stage_tables[name] for name in ("high_mv_filtered", "quality_filtered", "imputed")}
    for name, dataset in portable.items():
        from pimqc.serialization import validate_artifact, write_metabo_dataset
        artifact = folder / name
        if artifact.exists():
            validate_artifact(artifact)
        else:
            write_metabo_dataset(dataset, artifact)
        names.extend(p.relative_to(folder).as_posix() for p in artifact.rglob("*") if p.is_file())
    if case == "pi-metaboqc":
        from three_batch_evidence import stage_rankings_and_imputation_holdouts, rescued_qc_precision
        ranks, holdouts = stage_rankings_and_imputation_holdouts(result)
        for name, table in (("stage_candidate_rankings.csv", ranks),
                            ("imputation_holdout_predictions.csv.gz", holdouts),
                            ("rescue_feature_batch.csv", rescued_qc_precision(result))):
            write_table(table, folder / name, index=False)
            names.append(name)
    copied = copy_study_parameters(Path(prepared_cases_root()) / case / "pipeline_parameters.toml", folder)
    if config_sha256(copied[0]) != summary["parameters_sha256"]:
        raise ValueError(f"{case}: the configuration changed between fitting and export.")
    names.extend(path.relative_to(folder).as_posix() for path in copied)
    imp = result.stage_results["missing_value_imputation"].audit
    norm = normalized.audit.selection if normalized else {}
    routes = imp.route_entries
    route_cols = [c for c in ("origin", "role", "action", "method", "delivery_action", "delivery_method")
                  if c in routes]
    route_counts = (routes.groupby(route_cols, dropna=False).size().rename("cells").reset_index()
                    if len(routes) else pd.DataFrame(columns=[*route_cols, "cells"]))
    for action in ("primary", "fallback", "excluded_feature"):
        summary[f"imputation_{action}_cells"] = int(
            route_counts.loc[route_counts.delivery_action.eq(action), "cells"].sum()
        ) if "delivery_action" in route_counts else 0

    coverage = []
    for stage, ds in result.stage_tables.items():
        x = ds.intensity.to_numpy()
        coverage.append(dict(stage=stage, features=x.shape[0], injections=x.shape[1], cells=x.size,
                             nonfinite=int((~np.isfinite(x)).sum()), logged=ds.context.is_logged,
                             scaled=ds.context.is_scaled, finite_percent=100 * np.isfinite(x).mean()))
    pair_features, pair_batches, endpoints = measured_correction_pairs(case, result)
    delivery_summary, blocks = correction_delivery(result)
    summary.update(endpoints, **delivery_summary)
    summary["normalization_status"] = "completed" if normalized else "deferred"
    summary["normalization_skip_reason"] = result.pipeline_metrics["normalization"].get("reason")
    if summary["imputation"] == "Not required":
        summary["imputation_backend"] = None

    candidates = pd.DataFrame(norm.get("candidate_results") or [])
    if "method" in candidates:
        by_method = candidates.set_index("method")
        for tag, method in (("winner", summary["normalization"]), ("log_only", "ROBUST_LOG_ONLY")):
            if method in by_method.index:
                for metric in ("rle_alignment_change_score", "variance_stabilization_score",
                               "qc_structure_change_score", "sample_structure_rank_preservation"):
                    summary[f"normalization_{tag}_{metric}"] = by_method.at[method, metric]
    for name, table in (
        ("measured_correction_by_feature_batch.csv.gz", pair_features),
        ("measured_correction_by_batch.csv", pair_batches),
        ("correction_delivery_by_batch.csv", blocks), ("stage_coverage.csv", pd.DataFrame(coverage)),
        ("imputation_route_counts.csv", route_counts),
        ("correction_candidates.csv", auto_candidate_table(result.stage_results["signal_correction"]).reset_index()),
        ("imputation_candidates.csv", auto_candidate_table(result.stage_results["missing_value_imputation"]).reset_index()),
        ("normalization_candidates.csv", auto_candidate_table(normalized).reset_index() if normalized else pd.DataFrame()),
    ):
        write_table(table, folder / name, index=False)
        names.append(name)
    for status_key in ("skipped_candidates", "failed_candidates"):
        if corr.get(status_key):
            name = f"correction_{status_key}.csv"
            write_table(pd.DataFrame(corr[status_key]), folder / name, index=False)
            names.append(name)
    if case.startswith("ST002251_") and normalized:
        context = base.context
        summary.update(mode=case.split("_")[-1], features=base.intensity.shape[0], samples=base.intensity.shape[1],
                       is_logged=context.is_logged, is_scaled=context.is_scaled, log_base=context.log_base,
                       value_scale=context.extra_attrs.get("value_scale") or
                       ("log2" if context.is_logged and str(context.log_base) == "2" else "unknown"))
    write_table(pd.DataFrame([summary]), folder / "qc_summary.csv", index=False)
    return [*names, "qc_summary.csv"]



def evidence_root():
    return OUTPUTS / "summary" / "cases"


def selected_cases(cases):
    if isinstance(cases, str):
        raise ValueError("Pass a sequence of case names.")
    result = tuple(dict.fromkeys(DEFAULT_CASES if cases is None else cases))
    if not result or set(result).difference(CASES):
        raise ValueError(f"Select one or more cases from {CASES}.")
    return result


def _identity(case, prepared):
    from cohort_endpoints import acquisition_profile
    import pimqc
    meta, raw, params = prepared
    profile, batches = acquisition_profile(case, raw, meta, params)
    scripts = [Path(__file__), SECTION / "scripts/case_study_qc.py", SECTION / "scripts/cohort_endpoints.py"]
    if case == "pi-metaboqc":
        scripts.append(SECTION / "scripts/three_batch_evidence.py")
    identity = {key: profile[key] for key in ("case", "input_sha256", "metadata_sha256", "parameters_sha256")}
    identity.update(source_sha256=_source_digest(pimqc.__file__), exporter=task_identity(scripts, core=False),
                    core_version=pimqc.__version__, correction_jobs=params["SignalCorrector"]["n_jobs"],
                    normalization_jobs=params["DataNormalizer"]["n_jobs"])
    return identity, profile, batches


def _file_inventory(folder):
    return {p.relative_to(folder).as_posix(): file_sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def _verify_files(folder, registered, required=()):
    if not registered or not set(required).issubset(registered):
        raise FileNotFoundError(f"Required files are not registered under {folder}: {sorted(set(required)-set(registered))}")
    for name, checksum in registered.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or file_sha256(path) != checksum:
            raise ValueError(f"Missing or changed published file: {folder / name}")


def read_case(case, *, required_outputs=()):
    """Read registered numerical evidence independently of rendered reports."""
    selected_cases((case,))
    evidence = evidence_root() / case
    status_path = evidence / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"{case}: no published cohort manifest. Restore the registered study evidence first.")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("schema") != 1 or status.get("identity", {}).get("case") != case:
        raise ValueError(f"{case}: invalid cohort manifest.")
    state = status["state"]
    if state not in ("completed", "outside_qc_envelope"):
        raise ValueError(f"{case}: {state}. {status.get('reason', '')}")
    _verify_files(evidence, status["evidence_files"], required_outputs)
    return evidence, status


def ensure_case(case, *, required_outputs=()):
    """Downstream studies reuse the verified upstream handoff, independently of their fit mode."""
    evidence, status = read_case(case, required_outputs=required_outputs)
    if status["state"] != "completed":
        raise ValueError(f"{case}: {status['state']}. {status['reason']}")
    return evidence


def publish_st_handoff():
    """Build the dual-mode handoff from verified positive and negative publications."""
    import hashlib
    from pimqc.io import pipeline_config_paths
    sources = {}
    records = []
    for case in ("ST002251_Pos", "ST002251_Neg"):
        folder, status = read_case(case)
        if status["state"] != "completed":
            raise ValueError(f"{case}: {status['state']}")
        record = pd.read_csv(folder / "qc_summary.csv").iloc[0].to_dict()
        if record["normalization_status"] != "completed":
            raise ValueError(f"{case}: no normalized matrix.")
        records.append(record)
        for suffix in ("normalized", "mv_trace", "quality_trace"):
            name = f"{case}_{suffix}.csv"
            sources[name] = folder / name
        config = folder / "pipeline_parameters.toml"
        for source in pipeline_config_paths(config):
            sources[(Path(case) / source.relative_to(folder)).as_posix()] = source
    if len({item["source_sha256"] for item in records}) != 1:
        raise ValueError("The two modes used different versions of the core source.")
    digest = hashlib.sha256(json.dumps([file_sha256(path) for path in sources.values()] + records,
                                       sort_keys=True, default=str).encode()).hexdigest()[:16]
    dest = REPOSITORY / "04_st002251_reanalysis/outputs/qc_matrices" / f"cohort-{digest}"
    records = [dict(row, run_id=dest.name) for row in records]
    with _lock(dest.parent / ".active" / (dest.name + ".lock")):
        if dest.is_dir():
            registered = json.loads((dest / "files.json").read_text(encoding="utf-8"))
            _verify_files(dest, registered, ["normalized_metadata.csv", *sources])
            return dest
        with TemporaryDirectory(dir=dest.parent) as scratch:
            build = Path(scratch) / "handoff"
            build.mkdir()
            for name, source in sources.items():
                target = build / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            write_table(pd.DataFrame(records), build / "normalized_metadata.csv", index=False)
            (build / "files.json").write_text(json.dumps(_file_inventory(build), indent=2), encoding="utf-8")
            build.replace(dest)
    return dest
