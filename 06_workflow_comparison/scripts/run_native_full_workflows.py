"""Prepare shared inputs, run native workflows, and verify fitted artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from time import perf_counter

import numpy as np
import pandas as pd

SECTION = Path(__file__).resolve().parents[1]
ROOT = SECTION.parent
ARMS = ("pi_auto", "pmp", "notame", "pcpfm")
PI_CANDIDATE_TABLE = Path("workflows/demo/pi_auto/base/correction_candidates.csv")

HOLDOUT_PRODUCTS = (
    "pmp_holdout_oof_qc.csv.gz", "pmp_holdout_folds.csv", "pmp_holdout_anchors.csv",
    "pmp_holdout_gain_units.csv", "pmp_holdout_consistency_features.csv", "pmp_holdout_metrics.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _read_matrix(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    frame.index = frame.index.map(str)
    frame.columns = frame.columns.map(str)
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"Duplicate identifiers in {path}")
    return frame


def _shared_qc_folds(meta: pd.DataFrame, target: Path) -> dict:
    """Freeze the same within-batch QC split as the bundled AUTO run."""
    from fit_pi_auto_workflow import load_native_pi_profile
    from pimqc.processing.correction.qc_validation import (
        build_fold_manifest, resolve_correction_qc_options, resolve_qc_folds,
    )

    params, _ = load_native_pi_profile()
    config = params["SignalCorrector"]
    qc = meta["Sample Type"].eq("QC").to_numpy()
    batches = meta["Batch"].astype(str).to_numpy()
    order = meta["Inject Order"].to_numpy(float)
    minimum = min(int(qc[batches == batch].sum()) for batch in pd.unique(batches))
    policy, _ = resolve_correction_qc_options(config, minimum)
    seed = config.get("fold_seed")
    if seed is None:
        seed = params["Dataset"]["global_seed"]
    options = {
        "cv_folds": config["cv_folds"], "random_state": seed,
        "strategy": config["qc_validation_strategy"],
        "reserve_boundary_anchors": config["qc_reserve_boundary_anchors"],
        "min_heldout_qc": policy.min_qc_for_metric,
    }
    ids = resolve_qc_folds(batches, qc, order_array=order, support_policy=policy, **options)
    path = target / "qc_fold_assignments.csv"
    build_fold_manifest(meta["Sample Name"], batches, qc, order, ids).to_csv(path, index=False)
    return {"folds_sha256": _sha256(path), "qc_fold_options": options, "qc_support_policy": policy.as_dict()}


def _prepare_input(source: Path, output: Path) -> dict:
    source_matrix = source / "project_intensity.csv"
    source_meta = source / "project_meta.csv"
    matrix = _read_matrix(source_matrix)
    meta = pd.read_csv(source_meta, dtype={"Sample Name": str})
    roles = set(meta["Sample Type"].dropna().astype(str))
    if not roles.issubset({"Blank", "QC", "Sample"}):
        raise ValueError(f"Unexpected sample roles in the demo source: {sorted(roles)}")
    meta = meta.sort_values("Inject Order", kind="stable").reset_index(drop=True)
    sample_ids = meta["Sample Name"].astype(str)
    if sample_ids.duplicated().any() or set(sample_ids) != set(matrix.columns):
        raise ValueError("The shared intensity matrix and metadata have different sample identifiers.")
    meta["Sample Name"] = sample_ids
    matrix = matrix.loc[:, sample_ids].where(lambda values: np.isfinite(values) & values.gt(0))
    target = output / "prepared_inputs" / "demo"
    base = target / "base"
    base.mkdir(parents=True, exist_ok=True)
    meta.to_csv(target / "metadata.csv", index=False)
    matrix.to_csv(base / "intensity.csv", na_rep="")

    manifest = {
        "dataset": "demo", "scenario": "base", "analysis": "native full-data workflow comparison",
        "blank_samples_preserved_for_native_workflow_filtering": int(meta["Sample Type"].eq("Blank").sum()),
        "sample_type_counts": {str(role): int(count) for role, count in
                               meta["Sample Type"].value_counts(dropna=False).items()},
        "blank_handling": "Preserve Blank in shared input; each workflow applies its native blank feature filter.",
        "nonpositive_values_as_missing": True,
        "shape": list(matrix.shape), "features": len(matrix.index), "samples": len(matrix.columns),
        "qc_samples": int(meta["Sample Type"].eq("QC").sum()),
        "study_samples": int(meta["Sample Type"].eq("Sample").sum()),
        "blank_samples": int(meta["Sample Type"].eq("Blank").sum()),
        "matrix_sha256": _sha256(base / "intensity.csv"),
        **_shared_qc_folds(meta, target),
        "metadata_sha256": _sha256(target / "metadata.csv"),
        "source_matrix_sha256": _sha256(source_matrix), "source_metadata_sha256": _sha256(source_meta),
        "original_missing": int(matrix.isna().to_numpy().sum()),
        "batch_role_counts": meta.groupby(["Batch", "Sample Type"], sort=False).size().rename("n").reset_index().to_dict("records"),
    }
    _write_json(base / "manifest.json", manifest)
    return manifest


def _worker_status(output: Path, arm: str) -> dict:
    path = output / "workflows" / "demo" / arm / "base" / "status.json"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"status": "unavailable", "error": "No readable status.json was published."}


def _failed_status(output: Path, arm: str, exc: Exception, seconds: float) -> dict:
    status = {"status": "failed", "dataset": "demo", "arm": arm, "scenario": "base",
              "error": f"{type(exc).__name__}: {exc}",
              "traceback": traceback.format_exc(), "elapsed_seconds": seconds}
    _write_json(output / "workflows" / "demo" / arm / "base" / "status.json", status)
    return status


def _unavailable_status(output: Path, arm: str, reason: str) -> dict:
    status = {"status": "unavailable", "dataset": "demo", "arm": arm,
              "scenario": "base", "error": reason, "elapsed_seconds": 0.0}
    _write_json(output / "workflows" / "demo" / arm / "base" / "status.json", status)
    return status


def _deferred_status(output: Path, arm: str, reason: str) -> dict:
    status = {"status": "deferred", "dataset": "demo", "arm": arm,
              "scenario": "base", "error": reason, "elapsed_seconds": 0.0}
    _write_json(output / "workflows" / "demo" / arm / "base" / "status.json", status)
    return status


def _fit_methods(output: Path, workers: int, pcpfm_python: str | None,
                 allow_scipy_mismatch: bool, *, include_pcpfm: bool) -> tuple[dict, dict]:
    from study_runtime.execution import resolve_workers
    from workflow_r_environment import rscript

    input_root = output / "prepared_inputs"
    os.environ["PIMQC_WORKFLOW_OUTPUT"] = str(output)
    os.environ["PIMQC_WORKFLOW_INPUTS"] = str(input_root)
    os.environ["PIMQC_WORKFLOW_JOBS"] = str(resolve_workers(workers))
    os.environ["PIMQC_FIT_CACHE"] = str(output / ".checkpoints" / "fit_cache")
    from fit_pmp_workflow import check_pmp_environment, run as run_pmp
    from pimqc.processing.r_backend import RBackendUnavailable

    environment = {}
    try:
        environment["pmp"] = {"available": True, **check_pmp_environment()}
    except Exception as exc:
        environment["pmp"] = {"available": False, "reason": str(exc)}

    if include_pcpfm:
        environment["pcpfm"] = {"available": True, "python": pcpfm_python or sys.executable}
    else:
        environment["pcpfm"] = {"available": False, "reason": "Run separately from the Python 3.12 PCPFM notebook."}

    from fit_pi_auto_workflow import run_native_full_auto
    pi_started = perf_counter()
    try:
        pi_status = run_native_full_auto(output, workers=workers)
    except Exception as exc:
        pi_status = _failed_status(output, "pi_auto", exc, perf_counter() - pi_started)
    results = {"pi_auto": pi_status}
    tasks = {
        "pmp": lambda: run_pmp("demo", "base", input_root, output),
        "notame": lambda: subprocess.run(
            [rscript(), "--vanilla", str(SECTION / "scripts/fit_notame_workflow.R"), "demo", "base"],
            check=True, cwd=ROOT, env=dict(os.environ), text=True, encoding="utf-8"),
    }
    python = pcpfm_python or sys.executable
    pcpfm_args = [python, "-X", "utf8", "-B", str(SECTION / "scripts/fit_pcpfm_workflow.py"),
                  "demo", str(input_root), str(output), "--scenario", "base"]
    if allow_scipy_mismatch:
        pcpfm_args.append("--allow-scipy-mismatch")
    if include_pcpfm:
        tasks["pcpfm"] = lambda: subprocess.run(pcpfm_args, check=True, cwd=ROOT, text=True, encoding="utf-8")

    for arm in ("pmp", "notame", "pcpfm"):
        if arm == "pcpfm" and not include_pcpfm:
            results[arm] = _deferred_status(
                output, arm, "Run run_pcpfm_py312_workflow.ipynb after the shared primary workflow input is prepared."
            )
            continue
        if arm in {"pmp", "pcpfm"} and not environment[arm].get("available"):
            results[arm] = _unavailable_status(
                output, arm, environment[arm].get("reason", "Runtime unavailable.")
            )
            continue
        started = perf_counter()
        try:
            tasks[arm]()
        except Exception as exc:
            _failed_status(output, arm, exc, perf_counter() - started)
        results[arm] = _worker_status(output, arm)
    results["pi_auto"] = _worker_status(output, "pi_auto")
    return results, environment


def _verified_matrices(output: Path, results: dict, manifest: dict):
    raw = _read_matrix(output / "prepared_inputs/demo/base/intensity.csv")
    metadata = pd.read_csv(output / "prepared_inputs/demo/metadata.csv", dtype={"Sample Name": str}).set_index("Sample Name")
    matrices, final = {}, {}
    verification = []
    for arm in ARMS:
        status = results[arm]
        location = output / "workflows/demo" / arm / "base"
        verified, reason = status.get("status") == "ok", ""
        input_digest = None
        correction_path = location / "corrected.csv.gz"
        final_path = location / "final.csv.gz"
        final_linear_path = location / "final_linear.csv.gz"
        if verified:
            try:
                if (status.get("dataset"), status.get("arm"), status.get("scenario")) != ("demo", arm, "base"):
                    raise ValueError("Worker status belongs to a different dataset, workflow, or scenario.")
                current_manifest = status.get("input_manifest", status.get("manifest", {}))
                input_digest = current_manifest.get("matrix_sha256") if isinstance(current_manifest, dict) else None
                input_digest = input_digest or status.get("input_sha256")
                if input_digest != manifest["matrix_sha256"]:
                    raise ValueError("The worker did not use the frozen shared intensity matrix.")
                metadata_digest = current_manifest.get("metadata_sha256") if isinstance(current_manifest, dict) else None
                metadata_digest = metadata_digest or status.get("metadata_sha256")
                if metadata_digest != manifest["metadata_sha256"]:
                    raise ValueError("The worker did not use the frozen shared metadata.")
                output_hashes = status.get("output_sha256", {})
                if not {"corrected.csv.gz", "final.csv.gz", "final_linear.csv.gz"}.issubset(output_hashes):
                    raise ValueError("Worker status must hash the correction, delivered final, and linear final matrices.")
                for name, digest in output_hashes.items():
                    if _sha256(location / name) != digest:
                        raise ValueError(f"Output checksum mismatch for {name}.")
                if arm == "pi_auto" and (
                    not {"native_qc_eligibility.csv.gz", PI_CANDIDATE_TABLE.name}.issubset(output_hashes)
                    or not status.get("correction_auto_profile")
                    or not status.get("config_files_sha256")
                ):
                    raise ValueError("Rerun π-MetaboQC with the current correction AUTO profile.")
                corrected = _read_matrix(correction_path)
                delivered = _read_matrix(final_path)
                delivered_linear = _read_matrix(final_linear_path)
                expected_study = metadata.index[metadata["Sample Type"].eq("Sample")]
                for label, frame in (("correction", corrected), ("final", delivered),
                                     ("linear final", delivered_linear)):
                    if not frame.index.is_unique or len(frame.index.difference(raw.index)):
                        raise ValueError(f"{label} feature identifiers differ from the shared input.")
                    if len(frame.columns.difference(raw.columns)):
                        raise ValueError(f"{label} sample identifiers differ from the shared input.")
                    if frame.columns.empty:
                        raise ValueError(f"{label} matrix has no shared-input samples.")
                expected_fit_samples = (raw.columns if arm == "pi_auto" else
                                        metadata.index[metadata["Sample Type"].ne("Blank")])
                if not corrected.columns.equals(expected_fit_samples):
                    raise ValueError(
                        f"{arm} correction matrix sample identities differ from its documented Blank handling."
                    )
                if not delivered.columns.equals(expected_study):
                    raise ValueError("Final matrix must contain every Study sample in the shared input order.")
                if not delivered_linear.columns.equals(expected_study):
                    raise ValueError("Linear final matrix must contain every Study sample in the shared input order.")
                if not delivered_linear.index.equals(delivered.index):
                    raise ValueError("Linear final and delivered final feature identities must align exactly.")
                if status.get("final_linear_scale") != "linear":
                    raise ValueError("Worker must explicitly identify final_linear.csv.gz as linear scale.")
                if arm == "pi_auto":
                    support_path = location / "native_qc_eligibility.csv.gz"
                    support = _read_matrix(support_path)
                    if not support.index.equals(raw.index) or not support.columns.equals(raw.columns):
                        raise ValueError("π AUTO QC eligibility does not align to the shared input.")
                    if not np.isin(support.to_numpy(), (0, 1)).all():
                        raise ValueError("π AUTO QC eligibility must contain only 0/1 values.")
                # The output endpoint includes identity fallbacks. Eligibility is
                # audited above, not used as a mask for the delivered matrix.
                # Remove only all-empty alignment rows (notably π's reindex).
                nonblank = metadata.index[metadata["Sample Type"].isin(["QC", "Sample"])]
                valid = np.isfinite(corrected[nonblank]) & corrected[nonblank].gt(0)
                matrices[arm] = corrected.loc[valid.any(axis=1)]
                final[arm] = delivered_linear
            except Exception as exc:
                verified, reason = False, str(exc)
        verification.append({
            "dataset": "demo", "arm": arm, "run_status": status.get("status", "unavailable"),
            "verified": verified, "input_matrix_sha256": manifest["matrix_sha256"],
            "worker_input_matrix_sha256": input_digest if status.get("status") == "ok" else "",
            "input_features": len(raw), "input_qc_samples": int(metadata["Sample Type"].eq("QC").sum()),
            "input_study_samples": int(metadata["Sample Type"].eq("Sample").sum()),
            "selected_correction_method": status.get("selected_methods", {}).get("correction")
            or status.get("correction", {}).get("method", ""),
            "error": reason or status.get("error", ""),
        })
    return raw, metadata, matrices, final, pd.DataFrame(verification)


def _verified_pmp_holdout(output, input_manifest, status, pi_profile):
    """Check the supplementary fit independently of the native Full matrices."""

    result = {"status": status.get("holdout_status", "unavailable"),
              "reason": status.get("holdout_reason", "No pmp diagnostic published.")}
    if result["status"] != "ok":
        return result
    root = Path("workflows/demo/pmp/base")
    try:
        folds_hash = _sha256(output / "prepared_inputs/demo/qc_fold_assignments.csv")
        if (folds_hash != input_manifest.get("folds_sha256")
                or folds_hash != status["manifest"].get("folds_sha256")):
            raise ValueError("The pmp diagnostic used different QC folds.")
        if pi_profile is not None and (
                not pi_profile.get("shared_folds_match") or pi_profile.get("shared_folds_sha256") != folds_hash):
            raise ValueError("Could not confirm the same QC assignments in the π-MetaboQC run.")
        hashes = status.get("holdout_sha256", {})
        if set(hashes) != set(HOLDOUT_PRODUCTS):
            raise ValueError("Incomplete pmp diagnostic checksums.")
        for name, digest in hashes.items():
            if _sha256(output / root / name) != digest:
                raise ValueError(f"Incorrect pmp diagnostic checksum for {name}.")
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "unverified", "reason": str(exc)}
    return {"status": "verified", "metrics": (root / "pmp_holdout_metrics.csv").as_posix(),
            "pi_fold_match_verified": pi_profile is not None,
            "sha256": {(root / name).as_posix(): value for name, value in hashes.items()}}


def run_native_full_workflows(output: Path, *, source: Path, workers=-1,
                              pcpfm_python=None, allow_scipy_mismatch=False,
                              include_pcpfm=False) -> Path:
    """Recompute eligible workflows and publish verified, base-only endpoints."""
    output, source = Path(output).resolve(), Path(source).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty directory for a new fit: {output}")
    output.mkdir(parents=True, exist_ok=True)
    input_manifest = _prepare_input(source, output)
    results, environment = _fit_methods(
        output, workers, pcpfm_python, allow_scipy_mismatch, include_pcpfm=include_pcpfm
    )
    run_identity = {
        "analysis": "native full-data workflows", "scenario": "base",
        "python": sys.version, "pi_metaboqc": __import__("pimqc").__version__,
        "source_matrix_sha256": input_manifest["matrix_sha256"],
        "source_metadata_sha256": input_manifest["metadata_sha256"],
    }
    _write_json(output / "workflow_comparison_manifest.json", {
        "dataset": "demo", "input_manifest": input_manifest, "full_fit_status": results,
        "run_identity": run_identity, "workflow_environments": environment,
        "purpose": "Native workflow fits. Figure 4 publishes its own verified data and manifest.",
    })
    return output


def run_pcpfm_full_workflow(output: Path, *, python=None, allow_scipy_mismatch=False):
    """Run only PCPFM against the shared input prepared by the primary runner."""
    output = Path(output).resolve()
    manifest = output / "prepared_inputs" / "demo" / "base" / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run the primary workflow notebook first to prepare the shared Blank+QC+Study input.")
    interpreter = str(python or sys.executable)
    input_root = output / "prepared_inputs"
    environment = dict(os.environ)
    environment["PIMQC_WORKFLOW_OUTPUT"] = str(output)
    environment["PIMQC_WORKFLOW_INPUTS"] = str(input_root)
    arguments = [interpreter, "-X", "utf8", "-B", str(SECTION / "scripts/fit_pcpfm_workflow.py"),
                 "demo", str(input_root), str(output), "--scenario", "base"]
    if allow_scipy_mismatch:
        arguments.append("--allow-scipy-mismatch")
    subprocess.run(arguments, check=True, cwd=ROOT, env=environment, text=True, encoding="utf-8")
    status = _worker_status(output, "pcpfm")
    manifest_path = output / "workflow_comparison_manifest.json"
    if manifest_path.exists():
        info = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        # Leave historical manifests and published tables intact.
        if "published_table_sha256" not in info:
            info["full_fit_status"]["pcpfm"] = status
            _write_json(manifest_path, info)
    return status
