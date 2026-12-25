"""Verify four published feature exports and prepare tables for the notebook."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from study_runtime.execution import MANIFEST, StudyRun, task_identity
from study_runtime.file_identity import file_sha256

SECTION = Path(__file__).resolve().parents[1]
INPUTS = SECTION / "inputs"
SOURCES = {
    "MS-DIAL": INPUTS / "msdial/gnps_american_gut",
    "MZmine 2": INPUTS / "mzmine/gnps_american_gut",
    "XCMS": INPUTS / "xcms/mtbls694",
    "TidyMass": INPUTS / "tidymass/massdataset_example",
}
SHAPES = {"MS-DIAL": (8689, 22), "MZmine 2": (3443, 22), "XCMS": (20733, 213), "TidyMass": (1000, 8)}
FIELDS = ["Sample Name", "Sample Type", "Batch", "Inject Order"]
PRODUCTS = ("import_summary.csv", "dataset_checks.csv", "sample_previews.csv", "intensity_previews.csv")
TASK = "upstream_import"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verified_inputs():
    """Limit provenance and checksum verification to the four retained source records."""
    paths = []
    for folder in SOURCES.values():
        record = folder / "source.json"
        paths.append(record)
        for entry in json.loads(record.read_text(encoding="utf-8"))["files"]:
            path = folder / entry["filename"]
            if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Source file differs from its recorded export: {path}")
            paths.append(path)
    return paths


def check_missing_row_id():
    """A one-row MZmine export must never acquire an inferred feature ID."""
    from pimqc.io import read_mzmine

    with TemporaryDirectory() as directory:
        path = Path(directory) / "no_row_id.csv"
        path.write_text("row m/z,run.mzML Peak area\n123.45,75\n", encoding="utf-8")
        try:
            read_mzmine(path)
        except ValueError as error:
            if "No 'row ID' feature identifier" not in str(error):
                raise
            return "Missing row ID rejected"
        raise AssertionError("MZmine accepted a feature without a stable row ID.")


def _gnps(source):
    from pimqc.io import read_msdial, read_mzmine

    if source == "MS-DIAL":
        reader = read_msdial
        filename = "MS-DIAL-GNPS_AG_test_featuretable.txt"
        registry_name = "metadata_GNPS_table_AMG_key_ones_cleaned_MS-DIAL.txt"
    else:
        reader = read_mzmine
        filename = "MZmine-GNPS_AG_test_featuretable.csv"
        registry_name = "metadata_GNPS_table_AMG_key_ones_cleaned.txt"
    folder = SOURCES[source]
    ids = reader(folder / filename).project_intensity.columns
    registry = pd.read_csv(folder / registry_name, sep="\t", dtype=str)
    manifest = registry.set_index("filename", verify_integrity=True).loc[ids].rename_axis("Sample Name").reset_index()
    manifest["Sample Type"] = manifest["ATTRIBUTE_SampleType"].map({"SAMPLE": "Sample"})
    _require(manifest["Sample Type"].notna().all(), f"{source}: unknown GNPS sample roles.")
    return reader(folder / filename, sample_metadata=manifest)


def _tidymass():
    from pimqc.io import UpstreamFeatureTable

    folder = SOURCES["TidyMass"]
    data = pd.read_csv(folder / "expression_data.csv", float_precision="round_trip")
    variables = pd.read_csv(folder / "variable_info.csv", dtype={"variable_id": str})
    samples = pd.read_csv(folder / "sample_info.csv", dtype={"sample_id": str})
    samples = samples.set_index("sample_id", verify_integrity=True)
    _require(data.columns.is_unique and set(data.columns) == set(samples.index),
             "The expression columns and sample_info must identify the same injections.")
    meta = samples.loc[data.columns].rename_axis("Sample Name").reset_index()
    meta = meta.rename(columns={"injection.order": "Inject Order", "group": "Bio Group"})
    meta["Sample Type"] = meta["class"].map({"Subject": "Sample", "QC": "QC", "Blank": "Blank"})
    meta["Batch"] = meta.get("batch", pd.NA)
    _require(meta["Sample Type"].value_counts().to_dict() == {"Sample": 4, "Blank": 2, "QC": 2}
             and meta["Inject Order"].tolist() == list(range(1, 9)), "TidyMass roles or order changed.")

    # The official expression export omits row names. Only the paired variable_info supplies them.
    data.index = pd.Index(variables["variable_id"], name="Metabolite")
    values = data.to_numpy(dtype="<f8")
    missing = np.isnan(values)
    _require(np.isfinite(values[~missing]).all(), "Unexpected non-finite TidyMass values.")
    original = json.loads((folder / "source.json").read_text(encoding="utf-8"))["r_object"]
    observed = {
        "shape": list(values.shape),
        "finite_entries": int((~missing).sum()),
        "missing_entries": int(missing.sum()),
        "zeros": int((values == 0).sum()),
        "feature_ids_lf_utf8_sha256": hashlib.sha256("\n".join(data.index).encode()).hexdigest(),
        "sample_ids_lf_utf8_sha256": hashlib.sha256("\n".join(data.columns).encode()).hexdigest(),
        "finite_values_row_major_le_float64_sha256": hashlib.sha256(values[~missing].tobytes()).hexdigest(),
        "missing_mask_row_major_uint8_sha256": hashlib.sha256(missing.astype("uint8").tobytes()).hexdigest(),
    }
    for field, value in observed.items():
        _require(value == original[field], f"TidyMass mismatch with the original R object in {field}.")
    return UpstreamFeatureTable(project_intensity=data, project_meta=meta)


def _xcms():
    from pimqc import MetaboDataset
    from pimqc.io import UpstreamFeatureTable, read_xcms

    folder = SOURCES["XCMS"]
    path = folder / "DEVSET U RPOS xcms.csv"
    sheet = pd.read_csv(folder / "DEVSET U RPOS Basic CSV.csv", dtype=str).rename(columns={
        "Sample File Name": "Sample Name", "Correction Batch": "Batch", "Run Order": "Inject Order",
    })
    annotations = {"Unnamed: 0", "mz", "mzmin", "mzmax", "rt", "rtmin", "rtmax", "npeaks", "mzML"}
    ids = [name for name in pd.read_csv(path, nrows=0).columns if name not in annotations]
    _require(sheet["Sample Name"].is_unique and set(ids) == set(sheet["Sample Name"]),
             "XCMS and the MTBLS694 acquisition sheet disagree on the injection IDs.")
    roles = {
        ("Study Sample", "Assay"): "Sample",
        ("Study Pool", "Precision Reference"): "QC",
        ("Procedural Blank", "Assay"): "Blank",
        ("Study Pool", "Linearity Reference"): "Dilution",
        ("External Reference", "Precision Reference"): "External",
    }
    labels = pd.Series([roles[pair] for pair in zip(sheet["SampleType"], sheet["AssayRole"])])
    counts = labels.value_counts().to_dict()
    _require(counts == {"Sample": 78, "QC": 23, "Blank": 12, "Dilution": 92, "External": 8},
             f"Unexpected MTBLS694 assay counts: {counts}")
    sheet["Sample Type"] = labels.where(labels.isin(["Sample", "QC", "Blank"]))
    full = read_xcms(path, feature_id_column="", sample_columns=ids, sample_metadata=sheet)

    # Keep all injections in the source. Build the native object only for the three supported roles.
    meta = full.project_meta.loc[full.project_meta["Sample Type"].notna()].copy()
    _require(len(meta) == 113 and meta["Batch"].nunique() == 1, "Unexpected MTBLS694 routine subset.")
    values = full.project_intensity.loc[:, meta["Sample Name"]]
    dataset = UpstreamFeatureTable(project_intensity=values, project_meta=meta).to_dataset()
    _require(isinstance(dataset, MetaboDataset), "Expected a native MetaboDataset.")
    pd.testing.assert_index_equal(dataset.feature_metadata.index, values.index)
    pd.testing.assert_frame_equal(dataset.sample_metadata, meta.set_index("Sample Name"),
                                  check_like=True, check_dtype=False)
    pd.testing.assert_frame_equal(dataset.intensity, values.mask(values.eq(0)).astype(float), check_exact=True)
    check = {
        "source": "XCMS", "features": len(values), "injections": len(meta),
        "study": counts["Sample"], "pooled_qc": counts["QC"], "blanks": counts["Blank"],
        "dilution": counts["Dilution"], "external": counts["External"],
        "missing_before": int(values.isna().sum().sum()), "zero_to_missing": int(values.eq(0).sum().sum()),
        "missing_after": int(dataset.intensity.isna().sum().sum()),
    }
    return full, check


def _check_metadata(source, tables):
    meta, data = tables.project_meta, tables.project_intensity
    _require(data.shape == SHAPES[source], f"{source}: unexpected matrix dimensions {data.shape}.")
    for ids in (data.index, data.columns):
        _require(ids.is_unique and not ids.hasnans and all(str(i).strip() for i in ids),
                 f"{source}: missing or duplicate identifiers.")
    _require(meta["Sample Name"].tolist() == data.columns.tolist(), f"{source}: misaligned injection IDs.")
    missing = meta[FIELDS].isna().sum().to_dict()
    expected = {"MS-DIAL": (0, 22, 0), "MZmine 2": (0, 22, 22), "XCMS": (100, 0, 0), "TidyMass": (0, 8, 0)}
    _require(tuple(missing[field] for field in FIELDS[1:]) == expected[source],
             f"{source}: unexpected acquisition metadata gaps {missing}.")
    try:
        tables.to_dataset()
    except ValueError as error:
        if "Complete the acquisition manifest" not in str(error):
            raise
    else:
        raise AssertionError(f"{source}: an incomplete acquisition sheet produced a dataset.")
    return {
        "source": source, "features": len(data), "injections": len(meta),
        "unmapped_core_role": missing["Sample Type"], "unregistered_batch": missing["Batch"],
        "unregistered_order": missing["Inject Order"], "nonmissing": int(data.count().sum()),
        "missing": int(data.isna().sum().sum()),
    }


def generate_inspection(out):
    """Run the imports once and write four portable tables without formatting notebook output."""
    raw = {"MS-DIAL": _gnps("MS-DIAL"), "MZmine 2": _gnps("MZmine 2")}
    _require(set(raw["MS-DIAL"].project_intensity.columns) ==
             {name.removesuffix(".mzXML") for name in raw["MZmine 2"].project_intensity.columns},
             "The American Gut exports cover different injections.")
    raw["XCMS"], dataset_check = _xcms()
    raw["TidyMass"] = _tidymass()
    rows, samples, intensities = [], [], []
    for source, tables in raw.items():
        row = _check_metadata(source, tables)
        if source == "MZmine 2":
            row["extra_check"] = check_missing_row_id()
        elif source == "TidyMass":
            row["extra_check"] = "R object matched"
        elif source == "XCMS":
            row["extra_check"] = "Routine subset verified"
        else:
            row["extra_check"] = "GNPS injection IDs matched"
        rows.append(row)
        fields = FIELDS + (["SampleType", "AssayRole"] if source == "XCMS" else [])
        samples.append(tables.project_meta[fields].head().astype("string").assign(source=source))
        preview = tables.project_intensity.iloc[:5, :4].rename_axis("feature").reset_index()
        intensities.append(preview.melt(id_vars="feature", var_name="injection",
                                        value_name="intensity").assign(source=source))
    pd.DataFrame(rows).to_csv(out / "import_summary.csv", index=False)
    pd.DataFrame([dataset_check]).to_csv(out / "dataset_checks.csv", index=False)
    pd.concat(samples, ignore_index=True).to_csv(out / "sample_previews.csv", index=False)
    pd.concat(intensities, ignore_index=True).to_csv(out / "intensity_previews.csv", index=False)


def inspect_exports(mode, run_id):
    """Use a checked read-only result by default. Reimport only on explicit request."""
    if mode not in {"read_saved", "recompute"}:
        raise ValueError("RUN_MODE must be 'read_saved' or 'recompute'.")
    # StudyRun validates the run ID. Only the explicit recompute branch can call its writer.
    run = StudyRun(mode="recompute", run_id=run_id)
    folder = SECTION / "outputs" / run.run_id / TASK
    if mode == "recompute":
        if run.run_id.lower() == "current" or folder.exists():
            raise FileExistsError(f"Choose a new RUN_ID for the source checks. Protected path: {folder}")
        from pimqc.io import upstream

        identity = task_identity([*_verified_inputs(), Path(__file__), Path(upstream.__file__)])
        return run.task(SECTION.name, TASK, identity=identity, produce=generate_inspection, required=PRODUCTS)

    marker = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    _require((marker["section"], marker["run_id"], marker["task"]) == (SECTION.name, run.run_id, TASK),
             f"Unexpected run metadata in {folder / MANIFEST}")
    for name in PRODUCTS:
        path = folder / name
        _require(file_sha256(path) == marker["files"][name], f"Saved table differs from its manifest: {path}")
    summary = pd.read_csv(folder / "import_summary.csv")
    _require(list(summary[["source", "features", "injections"]].itertuples(index=False, name=None)) ==
             [(source, *shape) for source, shape in SHAPES.items()], f"Unexpected source list in {folder}.")
    return folder
