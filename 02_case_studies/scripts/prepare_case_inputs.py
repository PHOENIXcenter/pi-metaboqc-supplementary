"""Prepare a selected study from its released tables or the documented source export."""
import hashlib
import json
from importlib.resources import files
from pathlib import Path

from case_study_qc import CASES, select_core_checkout
from read_case_tables import (
    copy_demo_bundle, read_metnormalizer, read_notame, read_serrf,
    read_waveica, write_case_bundle,
)
from read_st002251_workbench import parse_workbench_pair
from study_runtime.case_paths import prepared_cases_root, source_case_directory
from study_runtime.config_files import copy_study_parameters
from study_runtime.file_identity import file_sha256

SECTION = Path(__file__).resolve().parents[1]
SOURCES = {
    "MetNormalizer": (read_metnormalizer, ("sample.info.csv", "data.csv")),
    "SERRF": (read_serrf, ("SERRF example dataset.xlsx",)),
    "WaveICA": (read_waveica, ("Amide_data.rda",)),
}
TABLES = ("project_meta.csv", "project_intensity.csv")


def source_files(case):
    if case == "pi-metaboqc":
        resource = files("pimqc") / "resources" / "demo"
        return [resource / name for name in TABLES]
    if case.startswith("ST002251_"):
        number = {"ST002251_Pos": "003677", "ST002251_Neg": "003678"}[case]
        base = Path(source_case_directory("ST002251"))
        return [base / f"ST002251_AN{number}{suffix}.txt" for suffix in ("", "_Results")]
    names = ("toy_notame_set.rda",) if case == "notame" else SOURCES[case][1]
    return [Path(source_case_directory(case)) / name for name in names]


def _convert(case, sources):
    if case == "pi-metaboqc":
        copy_demo_bundle()
        return
    if case.startswith("ST002251_"):
        parsed = parse_workbench_pair(*sources)
        write_case_bundle(case, parsed["core_intensity"].set_index("Metabolite"), parsed["core_metadata"])
        return
    if case == "notame":
        intensities, metadata = read_notame(str(sources[0].parent), sources[0].name)
        write_case_bundle(case, intensities, metadata, encoding="utf-8", na_rep="")
        return
    intensities, metadata = SOURCES[case][0](*sources)
    write_case_bundle(case, intensities, metadata)


def prepare_cases(cases=CASES, run_mode="prefer_saved", run_id=None):
    """Resolve the released input bundle. Recompute converts the original source files.

    Prepared inputs are shared across run IDs. The run records their actual hashes.
    """
    if run_mode not in ("prefer_saved", "recompute"):
        raise ValueError("Choose prefer_saved or recompute.")
    select_core_checkout()
    result = {}
    release = json.loads((SECTION / "inputs" / "prepared_tables.json").read_text(encoding="utf-8"))
    for case in dict.fromkeys(cases):
        if case not in CASES:
            raise ValueError(f"Unknown case: {case}")
        directory = Path(prepared_cases_root()) / case
        config = SECTION / "inputs" / "configs" / case / "pipeline_parameters.toml"
        cached = directory / "prepared_input_manifest.json"
        record = json.loads(cached.read_text(encoding="utf-8")) if cached.is_file() else {}
        expected = record.get("tables", release[case])
        matches = all((directory / name).is_file() and file_sha256(directory / name) == expected.get(name)
                      for name in TABLES)
        paths = source_files(case) if run_mode == "recompute" or not matches or record else []
        available = bool(paths) and all(path.is_file() for path in paths)
        source_hashes = ({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
                         if available else {})
        if run_mode == "recompute" or not matches or (available and source_hashes != record.get("sources")):
            if not available:
                absent = [str(path) for path in paths if not path.is_file()]
                raise FileNotFoundError(f"{case} source files required to regenerate the bundle: {absent}. "
                                        "See 02_case_studies/README.md and PIMQC_CASE_RAW.")
            _convert(case, paths)
            table_hashes = {name: file_sha256(directory / name) for name in TABLES}
            temp = cached.with_suffix(".tmp")
            temp.write_text(json.dumps({"tables": table_hashes, "sources": source_hashes}, indent=2), encoding="utf-8")
            temp.replace(cached)
        copy_study_parameters(config, directory)
        result[case] = directory
    return result
