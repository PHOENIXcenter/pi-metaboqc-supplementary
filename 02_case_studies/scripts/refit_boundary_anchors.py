"""Reproduce SI Section S3 from the plasma input and the tutorial's three-fold control.

Run from 02_case_studies:
python scripts/refit_boundary_anchors.py --run-id anchors-01 --tutorial-root ../.runs/run-01/tutorial/tutorial_output
Omit --tutorial-root and specify --refit-control to fit both arms from the project tables.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pimqc
from pimqc.io import load_pipeline_config
from pimqc.processing.correction.qc_validation import build_fold_manifest, resolve_qc_folds
from pimqc.reporting.tables import export_auto_candidate_table

SECTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SECTION.parent))
from study_inputs import checked_bundle
from study_runtime.execution import StudyRun, _lock
from study_runtime.file_identity import file_sha256


# Frozen evidence identifies the two published designs. Normalize line endings for portability.
CONFIG_HASH = "55589246928589490842bd184c965d49749a2a05e0c2a7a79850de45dffdc9bf"
INPUT_HASH = "5704eab84a133226d0882ef23fa588cb655cc753d515e829a264b24c55e60d09"
FOLD_HASH = {
    "control": "300d927c1190192c1b49bafa870f865ba1088bb193f9488110ee41942da5abe5",
    "anchored": "c12b60b4db4700bc2e93d29c3d79b37084c0716441be4e23382fd7006036628a",
}
SUMMARY_HASH = {
    "control": "79ce5b0b04de75de3a3db06f7bf10ffdb56e262d2d07a252e37a71d66b7ede61",
    "anchored": "c63b9b486b880646b50c3cbfe8974f16be42fba6b0ef80fda17a4e2910d8faf3",
}
SUMMARY = "Correction_Auto_Summary.csv"
FOLDS = "Correction_Fold_Manifest.csv"


def text_digest(data):
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def verify_config(config):
    correction = config["SignalCorrector"]
    if (sha256(json.dumps(correction, sort_keys=True).encode()).hexdigest() != CONFIG_HASH
            or config["Dataset"]["global_seed"] != 123):
        raise ValueError("The correction parameters or seed differ from the three-batch protocol.")


def fold_plan(matrix, design):
    columns = matrix.columns
    batches = columns.get_level_values("Batch").to_numpy()
    qc = columns.get_level_values("Sample Type") == "QC"
    order = columns.get_level_values("Inject Order").to_numpy(dtype=float)
    ids = resolve_qc_folds(batches, qc, 3, 123, strategy="random", order_array=order,
                           reserve_boundary_anchors=(design == "anchored"))
    folds = build_fold_manifest(columns.get_level_values("Sample Name"), batches, qc, order, ids)
    if text_digest(folds.to_csv(index=False, lineterminator="\n").encode()) != FOLD_HASH[design]:
        raise ValueError(f"{design}: the sample-level fold design changed.")
    return folds


def read_control(tutorial):
    """Use the tutorial only after verifying input, settings, actual assignments and ranking."""
    source = tutorial / "02_MV_Filtered/Filtered_Data_MV_Features.csv"
    if text_digest(source.read_bytes()) != INPUT_HASH:
        raise ValueError("Different tutorial input. Check the source or use --refit-control.")
    matrix = pd.read_csv(source, header=list(range(6)), index_col=0)
    folds = fold_plan(matrix, "control")
    report = json.loads((tutorial / "07_Report_Summary/Report_Input.json").read_text(encoding="utf-8"))
    verify_config(report["resolved_config"])
    selection = report["pipeline_metrics"]["signal_correction"]["selection"]
    expected = folds.fold_id.tolist()
    execution = selection["native_diagnostics"]["execution"]
    if (selection["fold_seed"] != 123 or selection["model_seed"] != 123
            or execution["fold_assignments"] != expected or selection["selected_method"] != "TIGER"):
        raise ValueError("Unverified tutorial control. Inspect the run or use --refit-control.")
    for candidate in selection["candidate_results"]:
        actual = (candidate.get("execution_timing") or {}).get("fold_assignments")
        if actual is not None and actual != expected:
            raise ValueError(f"Unexpected fold assignments for {candidate['method']}.")
    ranking = tutorial / "03_Corrected_Data" / SUMMARY
    if text_digest(ranking.read_bytes()) != SUMMARY_HASH["control"]:
        raise ValueError("Control ranking differs from the submission. Use --refit-control to assess it.")
    return matrix, folds, ranking


def rebuild_input(bundle, config):
    dataset = pimqc.MetaboDatasetBuilder(
        pd.read_csv(bundle / "project_meta.csv"),
        pd.read_csv(bundle / "project_intensity.csv", index_col=0),
        pipeline_params=config,
    ).run_build().data
    filtered = pimqc.FilteringOrchestrator(dataset, pipeline_params=config).run_missingness().feature_result.data
    frame = filtered.annotated_frame()
    if frame.shape != (346, 466):
        raise ValueError(f"Correction input changed: {frame.shape}")
    return filtered, frame


def fit_arm(folder, design, data, config, folds):
    params = deepcopy(config)
    params["SignalCorrector"]["qc_reserve_boundary_anchors"] = design == "anchored"
    processor = pimqc.SignalCorrector(data, pipeline_params=params)
    result = processor.run_signal_correction(output_dir=None)
    observed = pd.DataFrame(processor.config["fold_manifest"])
    pd.testing.assert_frame_equal(observed, folds, check_dtype=False)
    export_auto_candidate_table(result, folder / SUMMARY)


def summarize(folder, design, folds, origin):
    rank = pd.read_csv(folder / SUMMARY)
    if (len(rank) != 12 or not rank.method.is_unique or not rank.status.eq("ok").all()
            or rank.selected.sum() != 1 or not rank["rank"].eq(1).equals(rank.selected)):
        raise ValueError(f"{design}: expected 12 successful candidates and one top-ranked selection.")
    winner = rank.loc[rank.selected].iloc[0]
    sizes = folds.loc[folds.is_qc & folds.fold_id.ge(0)].groupby("batch").size()
    return {"design": design, "origin": origin, "test_qc": int(sizes.sum()),
            **{f"test_qc_{k}": int(v) for k, v in sizes.items()},
            "training_only_qc": int((folds.is_qc & folds.fold_id.lt(0)).sum()),
            "selected": winner.method, "auto_score": float(winner.auto_score),
            "matches_submitted_ranking": text_digest((folder / SUMMARY).read_bytes()) == SUMMARY_HASH[design]}


def run(run_id, tutorial=None, check_only=False):
    run_id = StudyRun("recompute", run_id).run_id
    if run_id.lower() in {"current", "summary"}:
        raise ValueError("Use a separate run ID.")
    final = SECTION / "outputs" / "boundary_anchors" / run_id
    if final.exists():
        raise FileExistsError(final)
    bundle = checked_bundle("pi-metaboqc")
    config = load_pipeline_config(SECTION / "inputs/configs/pi-metaboqc/pipeline_parameters.toml")
    verify_config(config)
    control = read_control(tutorial) if tutorial else None
    if control:
        for design in FOLD_HASH:
            folds = fold_plan(control[0], design)
            print(design, "test QCs", int(folds.fold_id.ge(0).sum()), flush=True)
    if check_only:
        print("Control: " + ("verified tutorial" if control else "independent refit requested"))
        print("Preflight only. No fitting or file writes.")
        return
    pimqc.init(check_hardware=False, log_level="INFO", show_progress=False)
    final.parent.mkdir(parents=True, exist_ok=True)
    with _lock(final.with_suffix(".lock")), TemporaryDirectory(dir=final.parent) as tmp:
        if final.exists():
            raise FileExistsError(final)
        work = Path(tmp) / "result"
        rows = []
        for design in FOLD_HASH:
            folder = work / design
            folder.mkdir(parents=True)
            if design == "control" and control:
                reference, folds, ranking = control
                (folder / SUMMARY).write_bytes(ranking.read_bytes())
                origin = "verified tutorial"
            else:
                data, matrix = rebuild_input(bundle, deepcopy(config))
                if control:
                    if (matrix.index.tolist() != reference.index.tolist() or
                            [tuple(map(str, x)) for x in matrix.columns] != reference.columns.tolist()):
                        raise ValueError("Tutorial and rebuilt feature or sample identities disagree.")
                    np.testing.assert_allclose(matrix.to_numpy(float), reference.to_numpy(float),
                                               rtol=2e-13, atol=1e-12)
                folds = fold_plan(matrix, design)
                print("Fitting", design, flush=True)
                fit_arm(folder, design, data, config, folds)
                origin = "independent refit"
            folds.to_csv(folder / FOLDS, index=False)
            rows.append(summarize(folder, design, folds, origin))
        summary = pd.DataFrame(rows)
        summary.to_csv(work / "boundary_qc_comparison.csv", index=False)
        meta = {"version": pimqc.__version__, "run_id": run_id,
                "input_sha256": {p: file_sha256(bundle / p) for p in ("project_intensity.csv", "project_meta.csv")},
                "tutorial_control": bool(control), "fold_seed": 123,
                "control_config": config["SignalCorrector"], "anchored_override": {"qc_reserve_boundary_anchors": True},
                "outputs": {p.relative_to(work).as_posix(): file_sha256(p) for p in work.rglob("*.csv")}}
        (work / "Run_Provenance.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        work.replace(final)
    print(summary.to_string(index=False), final, sep="\n", flush=True)
    if summary.selected.tolist() != ["TIGER", "TIGER"] or summary.test_qc.tolist() != [44, 38]:
        raise RuntimeError("The result differs from SI Section S3. Review the saved comparison.")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tutorial-root", type=Path)
    mode.add_argument("--refit-control", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.run_id, args.tutorial_root, args.check_only)

