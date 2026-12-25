"""Verify four external dataset conversions in isolation, without running QC."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prepare_case_inputs import TABLES, prepare_cases, source_files
from study_inputs import EXTERNAL, LABELS, checked_bundle
from study_runtime.case_paths import prepared_cases_root
from study_runtime.execution import StudyRun
from study_runtime.file_identity import file_sha256

REVISION = "107f7a0bdd3566ca61dad13bb537adc4c904cb9d"
SOURCES = {
    "notame/toy_notame_set.rda": "0559c5fc00d1043492e61bedc2cfb1587db54842e8614ce44a7232a2d46ab204",
    "MetNormalizer/sample.info.csv": "61a4764cfac797756b4f044250aec6a1dbf42cfbf7d66cfe04836f61d912e0dd",
    "MetNormalizer/data.csv": "783581e8cd0748f5b663478b72b557411192b9f163648a3e18ecf89b387dca7d",
    "SERRF/SERRF example dataset.xlsx": "4e146c4c7af948cbfbfed2f5eddcd066bf506af0d1065720ae3fe2e0d6ca6ce7",
    "WaveICA/Amide_data.rda": "8ab2a36fb84e91253fd9a6e5b1b6e7833996b297c3b7708e2f0a8600bf20ced2",
}
RTOL = 1e-12


@contextmanager
def isolated_paths(raw, processed):
    paths = {"PIMQC_CASE_RAW": str(raw), "PIMQC_CASE_OUTPUT": str(processed)}
    old = {key: os.environ.get(key) for key in paths}
    os.environ.update(paths)
    try:
        if Path(prepared_cases_root()).resolve() != processed.resolve():
            raise RuntimeError("Prepared table directory is outside the conversion run.")
        files = [path.relative_to(raw).as_posix() for case in EXTERNAL for path in source_files(case)]
        if sorted(files) != sorted(SOURCES):
            raise ValueError("The input reader and the pinned data release require different source files.")
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def verify_sources(raw_dir, git_repo, destination=None):
    for name, expected in SOURCES.items():
        if raw_dir is not None:
            payload = (raw_dir / name).read_bytes()
        else:
            payload = subprocess.check_output(
                ["git", "-C", str(git_repo), "cat-file", "blob", f"{REVISION}:data/raw/{name}"]
            )
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Source bytes differ from the pinned release: {name}")
        if destination is not None:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)


def metadata(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    order = rows[0].index("Inject Order")
    for row in rows[1:]:
        row[order] = float(row[order])
    return rows


def values(row):
    return np.array([np.nan if x in ("", "N/A") else float(x) for x in row[1:]])


def compare(released, rebuilt):
    """Match rows in source order, including repeated SERRF identifiers."""
    meta = metadata(released / "project_meta.csv")
    if meta != metadata(rebuilt / "project_meta.csv"):
        raise ValueError(f"Injection metadata differ for {released.name}")
    ids = [row[meta[0].index("Sample Name")] for row in meta[1:]]
    if len(ids) != len(set(ids)) or not all(ids):
        raise ValueError(f"Nonunique or empty injection IDs for {released.name}")
    raw = released / "project_intensity.csv"
    new = rebuilt / raw.name
    missing = rows = 0
    max_abs = 0.0
    with raw.open(encoding="utf-8-sig", newline="") as left, new.open(encoding="utf-8-sig", newline="") as right:
        ref, obs = csv.reader(left), csv.reader(right)
        if next(ref) != ["Metabolite", *ids] or next(obs) != ["Metabolite", *ids]:
            raise ValueError(f"Intensity header or injection order differs for {released.name}")
        for rows, (a, b) in enumerate(zip_longest(ref, obs), 1):
            if not a or not b or len(a) != len(ids) + 1 or len(b) != len(a) or a[0] != b[0]:
                raise ValueError(f"Feature ID or dimensions differ at {released.name} row {rows}")
            x, y = values(a), values(b)
            na = np.isnan(x)
            if not np.array_equal(na, np.isnan(y)):
                raise ValueError(f"Missing positions differ at {released.name} row {rows}")
            missing += int(na.sum())
            x, y = x[~na], y[~na]
            if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(x, y, rtol=RTOL, atol=0):
                raise ValueError(f"Intensity mismatch at {released.name} row {rows} ({a[0]!r})")
            max_abs = max(max_abs, float(np.abs(x - y).max(initial=0)))
    return dict(features=rows, injections=len(ids), missing=missing, max_absolute_difference=max_abs,
                released={f: file_sha256(released / f) for f in TABLES},
                rebuilt={f: file_sha256(rebuilt / f) for f in TABLES})


def verify(run_id, raw_dir=None, git_repo=ROOT, *, check_only=False):
    if not check_only and (not run_id or run_id.lower() in {"current", "summary"}):
        raise ValueError("Use a new run ID for conversion.")
    name = StudyRun("recompute", run_id).run_id
    run = ROOT / ".runs" / name / "conversion"
    raw, processed = run / "source", run / "processed"
    # Ignore inherited output overrides when checking the fixed reference.
    with isolated_paths(raw, ROOT / "data/processed"):
        reference = {case: checked_bundle(case) for case in EXTERNAL}
    if check_only:
        verify_sources(raw_dir, git_repo)
        print("Verified 5 original files and 8 released tables. No conversion or fitting performed.")
        return
    run.mkdir(parents=True, exist_ok=False)
    state = dict(state="running", run_id=name, revision=REVISION, sources=SOURCES,
                 relative_tolerance=RTOL, absolute_tolerance=0, datasets={})

    def checkpoint():
        temp = run / "status.part"
        temp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(run / "status.json")

    checkpoint()
    try:
        verify_sources(raw_dir, git_repo, raw)
        with isolated_paths(raw, processed):
            rebuilt = prepare_cases(EXTERNAL, run_mode="recompute")
        for case in EXTERNAL:
            result = compare(reference[case], rebuilt[case])
            state["datasets"][case] = dict(dataset=LABELS[case], **result)
            checkpoint()
            print("Verified", LABELS[case], result["features"], "x", result["injections"], flush=True)
        state["state"] = "completed"
    except BaseException as error:
        state.update(state="failed", error=str(error))
        raise
    finally:
        checkpoint()
    print(run / "status.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs="?", help="New ID under .runs/<id>/conversion")
    parser.add_argument("--check-only", action="store_true", help="Check source and released hashes only")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--git-repo", type=Path, default=ROOT, help="Git checkout containing the pinned commit")
    source.add_argument("--raw-dir", type=Path, help="Directory containing the original dataset subdirectories")
    args = parser.parse_args()
    verify(args.run_id, args.raw_dir, args.git_repo, check_only=args.check_only)
