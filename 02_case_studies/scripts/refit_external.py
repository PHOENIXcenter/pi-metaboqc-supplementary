"""Explicit external refits. Always start from a checked prepared matrix and its TOMLs."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import pandas as pd

SECTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SECTION.parent))
from case_study_qc import load_case, run_case
from study_inputs import EXTERNAL, LABELS, checked_bundle, input_profile
from run_cohort_qc import _identity, _file_inventory, write_table, export_fit
from study_runtime.config_files import config_sha256
from study_runtime.execution import _lock
from case_report import new_folder, read_evidence


def check_source(case):
    if case not in EXTERNAL:
        raise ValueError("Only the four external example datasets enter this fit.")
    folder = checked_bundle(case)
    config = "pipeline_parameters.toml"
    if config_sha256(folder / config) != config_sha256(SECTION / "inputs/configs" / case / config):
        raise ValueError(f"Resolve the two configuration copies for {LABELS[case]} before fitting.")
    return input_profile(case)


def fit_one(run_id, case, jobs=None):
    run = new_folder(run_id)
    source = check_source(case)
    final = run / "cases" / case
    final.parent.mkdir(parents=True, exist_ok=True)
    with _lock(run / (case + ".lock")):
        if final.exists():
            raise FileExistsError(f"Already fitted. Use a different run ID or select pending cases: {final}")
        prepared = load_case(case, jobs=jobs)
        identity, profile, batches = _identity(case, prepared)
        if profile["input_features"] != source["source_rows"]:
            raise ValueError("The input row count changed.")
        print("Starting independent fit", LABELS[case], run_id, flush=True)
        with TemporaryDirectory(dir=final.parent, prefix=".working-") as tmp:
            folder = Path(tmp) / case
            folder.mkdir()
            write_table(pd.DataFrame([profile]), folder / "acquisition_summary.csv", index=False)
            write_table(batches, folder / "acquisition_batches.csv", index=False)
            result, summary = run_case(case, output_dir=None, prepared=prepared,
                                       source_sha256=identity["source_sha256"], resume=False,
                                       checkpoint_dir=str(Path(tmp) / "checkpoints"))
            export_fit(case, result, summary, folder)
            manifest = dict(schema=1, state="completed", run_id=run_id, origin="refit",
                            identity=identity, evidence_files=_file_inventory(folder))
            (folder / "status.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            read_evidence(case, folder, run_id=run_id)
            folder.replace(final)
    print("Verified", LABELS[case], final, flush=True)
    return final


def run_selected(run_id, cases, jobs=None):
    if isinstance(cases, str) or not cases or set(cases).difference(EXTERNAL) or len(cases) != len(set(cases)):
        raise ValueError("Select distinct external input keys.")
    order = tuple(k for k in EXTERNAL if k in cases)
    for key in order:
        check_source(key)
        if (new_folder(run_id) / "cases" / key).exists():
            raise FileExistsError(f"Select only pending inputs. Already computed {LABELS[key]}.")
    return [fit_one(run_id, key, jobs) for key in order]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("--case", choices=EXTERNAL, action="append", required=True)
    p.add_argument("--jobs", type=int)
    args = p.parse_args()
    run_selected(args.run_id, args.case, args.jobs)
