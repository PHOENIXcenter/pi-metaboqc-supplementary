"""Verify shared inputs and worker results with the same checks in both kernels."""
import json
from pathlib import Path

import pandas as pd

from run_native_full_workflows import (
    ARMS, SECTION, _sha256, _verified_matrices, _verified_pmp_holdout, _worker_status,
)

REFERENCE = SECTION / "outputs/current/full_workflow_comparison-demo"
RUNS = SECTION / "outputs/runs"


def select_run(name=None):
    """Use the read-only submission or the same named run in all three notebooks."""
    if name is None:
        return REFERENCE
    if not name or Path(name).name != name or (RUNS / name).resolve().parent != RUNS.resolve():
        raise ValueError("Choose a single new folder name under outputs/runs.")
    return RUNS / name


def portable_dir(run):
    return SECTION / "outputs/portable" if run.resolve() == REFERENCE.resolve() else run / "portable"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_run(run, *, pending_pcpfm=False):
    prep = run / "prepared_inputs/demo"
    info = read_json(prep / "base/manifest.json")
    sources = {}
    for name, key in (("base/intensity.csv", "matrix_sha256"), ("metadata.csv", "metadata_sha256"),
                      ("qc_fold_assignments.csv", "folds_sha256")):
        path = prep / name
        if _sha256(path) != info[key]:
            raise ValueError(f"Shared input checksum mismatch for {name}.")
        sources[key] = {"path": path.relative_to(run).as_posix(), "sha256": info[key]}
    status = {arm: _worker_status(run, arm) for arm in ARMS}
    if pending_pcpfm:
        saved = read_json(run / "workflow_comparison_manifest.json")
        if (run.resolve().parent != RUNS.resolve() or "published_table_sha256" in saved
                or saved["input_manifest"] != info or saved["full_fit_status"] != status
                or status["pcpfm"]["status"] != "deferred"):
            raise ValueError("PCPFM requires an unfinished run prepared by the primary notebook.")
    raw, meta, _, finals, checks = _verified_matrices(run, status, info)
    required = checks.loc[checks.arm.ne("pcpfm")] if pending_pcpfm else checks
    if not required.verified.all():
        raise ValueError("Workflow verification failed\n" + required.to_string(index=False))
    profile = status["pi_auto"]["correction_auto_profile"]
    diagnostic = _verified_pmp_holdout(run, info, status["pmp"], profile)
    if diagnostic["status"] != "verified" or not diagnostic["pi_fold_match_verified"]:
        raise ValueError(f"Shared held-out QC diagnostic is unavailable: {diagnostic}")
    folds = pd.read_csv(prep / "qc_fold_assignments.csv")
    checks["final_features"] = checks.arm.map({k: len(v) for k, v in finals.items()}).astype("Int64")
    return dict(raw=raw, meta=meta.loc[raw.columns], finals=finals, checks=checks, status=status,
                info=info, sources=sources, diagnostic=diagnostic, folds=folds)


def verify_portable(run, verified):
    folder = portable_dir(run)
    manifest = read_json(folder / "manifest.json")
    if manifest["inputs"] != verified["sources"] or manifest["pi_status_sha256"] != _sha256(
            run / "workflows/demo/pi_auto/base/status.json"):
        raise ValueError("The portable data belong to a different workflow run.")
    for name, digest in manifest["sha256"].items():
        if _sha256(folder / name) != digest:
            raise ValueError(f"Portable data checksum mismatch for {name}.")
    return folder, manifest
