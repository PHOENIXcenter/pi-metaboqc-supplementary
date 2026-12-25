"""Locate section 06 files and read its UTF-8 JSON records."""

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from importlib.metadata import version

from study_runtime.file_identity import file_sha256


ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
HISTORICAL_OUTPUTS = os.path.join(ROOT, "outputs")
OUTPUTS = os.environ.get("PIMQC_WORKFLOW_OUTPUT", HISTORICAL_OUTPUTS)
PREPARED_INPUTS = os.environ.get("PIMQC_WORKFLOW_INPUTS", os.path.join(HISTORICAL_OUTPUTS, "prepared_inputs"))
SEEDS = (37, 123, 307, 601, 911)
SCENARIOS = ("base",)
ARMS = ("pi_auto", "pmp", "notame", "pcpfm")


def read_json(path, *, encoding="utf-8"):
    with open(path, encoding=encoding) as stream:
        return json.load(stream)


def digest_record(record):
    encoded = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verified_fit_key(status, identity):
    """Accept original provenance or an explicitly audited numerical reuse proof."""
    original = status.get("fit_identity")
    key = status.get("fit_key")
    if not original or digest_record(original) != key:
        raise ValueError("Workflow fit identity does not match its original key.")
    if original == identity:
        return key
    bound = {name: status.get(name) for name in
             ("fit_identity", "fit_key", "config", "correction", "final_sha256")}
    for proof in status.get("reuse_verifications", []):
        if (proof.get("identity") == identity and proof.get("checks")
                and proof.get("source_digest") == digest_record(bound)):
            return key
    raise ValueError("Workflow requires a matching fit or a verified numerical reuse record.")


@contextmanager
def workflow_writer(directory):
    """Serialize publishers for one dataset/arm/scenario; the OS releases a crashed writer's lock."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, ".writer.lock"), "a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another writer is active in {directory}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another writer is active in {directory}") from exc
        yield


def pi_fit_identity(inputs, dataset, scenario, arm, config):
    """Identify the actual numerical implementation, scenario, training split and fit settings."""
    import pimqc

    from pimqc.runtime.checkpoints import stage_source_identity
    core_files = stage_source_identity(None)
    source = os.path.join(inputs, dataset)
    scenario_dir = os.path.join(source, scenario)
    manifest = read_json(os.path.join(scenario_dir, "manifest.json"))
    if (manifest["dataset"], manifest["scenario"]) != (dataset, scenario):
        raise ValueError(f"Input manifest belongs to a different scenario: {scenario_dir}")
    paths = {"matrix_sha256": os.path.join(scenario_dir, "intensity.csv"),
             "metadata_sha256": os.path.join(source, "metadata.csv"),
             "folds_sha256": os.path.join(source, "folds.csv")}
    if scenario != "base":
        paths["mask_sha256"] = os.path.join(scenario_dir, "mask.npz")
    for field, path in paths.items():
        if file_sha256(path) != manifest[field]:
            raise ValueError(f"Prepared input disagrees with its manifest: {path}")
    helpers = ("workflow_files.py", "fit_pi_auto_workflow.py")
    return {
        "dataset": dataset, "scenario": scenario, "arm": arm,
        "core_version": pimqc.__version__, "core_source_sha256": digest_record(core_files),
        "worker_sha256": {name: file_sha256(os.path.join(ROOT, "scripts", name)) for name in helpers},
        "python": sys.version, "dependencies": {name: version(name) for name in
            ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "joblib")},
        "config_sha256": digest_record(config), "input_manifest": manifest,
    }
