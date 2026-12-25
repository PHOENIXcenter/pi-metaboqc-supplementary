"""Map public case-study source tables to feature rows and aligned sample metadata."""

import os

import numpy as np
import pandas as pd

from study_runtime.table_io import write_aligned_tables
from study_runtime.case_paths import REPOSITORY, prepared_cases_root
from study_runtime.config_files import copy_study_parameters


def copy_study_config(study, destination):
    source = os.path.join(REPOSITORY, "02_case_studies", "inputs", "configs", study, "pipeline_parameters.toml")
    return copy_study_parameters(source, destination)


def write_case_bundle(study, intensities, metadata, *, encoding="utf-8-sig", na_rep="N/A"):
    """Write the two aligned input tables and copy the study's configuration."""
    destination = os.path.join(prepared_cases_root(), study)
    write_aligned_tables(destination, intensities, metadata, encoding=encoding, na_rep=na_rep)
    copy_study_config(study, destination)
    return destination


def copy_demo_bundle(study="pi-metaboqc"):
    """Copy the two original package resources byte for byte and validate their IDs."""
    from pkgutil import get_data

    destination = os.path.join(prepared_cases_root(), study)
    os.makedirs(destination, exist_ok=True)
    for filename in ("project_meta.csv", "project_intensity.csv"):
        resource = os.path.join("resources", "demo", filename).replace(os.sep, "/")
        payload = get_data("pimqc", resource)
        if payload is None:
            raise FileNotFoundError(resource)
        with open(os.path.join(destination, filename), "wb") as stream:
            stream.write(payload)
    metadata = pd.read_csv(os.path.join(destination, "project_meta.csv"))
    intensities = pd.read_csv(os.path.join(destination, "project_intensity.csv"), index_col=0)
    if not pd.Index(metadata["Sample Name"]).equals(intensities.columns):
        raise ValueError("The core demo's sample IDs and intensity columns are misaligned.")
    copy_study_config(study, destination)
    return intensities, metadata, destination


def read_metnormalizer(meta_file, intensity_file):
    raw_meta = pd.read_csv(meta_file)
    names = {}
    for col in raw_meta:
        lower = col.lower()
        if lower == "batch":
            names[col] = "Batch"
        elif "order" in lower:
            names[col] = "Inject Order"
        elif lower == "class":
            names[col] = "Sample Type"
        elif "sample" in lower and "name" in lower:
            names[col] = "Sample Name"
    meta = raw_meta.rename(columns=names)
    if "Batch" in meta:
        meta["Batch"] = "Batch-" + meta["Batch"].astype(str).str.replace(r"Batch[-_\s]?", "", regex=True)
    else:
        meta["Batch"] = "Batch-1"
    roles = {"Subject": "Sample", "subject": "Sample", "qc": "QC", "blank": "Blank"}
    meta["Sample Type"] = meta["Sample Type"].replace(roles)
    meta = meta[["Batch", "Sample Type", "Inject Order", "Sample Name"]].copy()
    meta["Inject Order"] = pd.to_numeric(meta["Inject Order"], errors="coerce")
    meta = meta.sort_values(["Batch", "Inject Order"], ignore_index=True)

    intensities = pd.read_csv(intensity_file).drop(columns=["mz", "rt"], errors="ignore")
    intensities = intensities.set_index("name" if "name" in intensities else intensities.columns[0])
    intensities.index = pd.Index("Feature" + intensities.index.astype(str).str.zfill(3), name="Metabolite")
    meta = meta.loc[meta["Sample Name"].isin(intensities.columns)].reset_index(drop=True)
    return intensities.loc[:, meta["Sample Name"]], meta


def read_serrf(workbook):
    raw = pd.read_excel(workbook, sheet_name="Sheet1", header=[0, 1, 2, 3], index_col=[0, 1])
    raw = raw.loc[:, ~raw.columns.get_level_values("label").str.startswith("sample")]
    raw = raw.rename_axis(columns=["Batch", "Sample Type", "Inject Order", "Sample Name"],
                          index=["ID", "Metabolite"]).reset_index(level="ID", drop=True)
    meta = raw.columns.to_frame(index=False)
    meta["Sample Type"] = meta["Sample Type"].replace({"sample": "Sample", "qc": "QC"})
    controls = ~meta["Sample Type"].eq("Sample")
    meta.loc[controls, "Sample Name"] = (meta.loc[controls, "Batch"].astype(str) + "-" +
                                        meta.loc[controls, "Sample Name"].astype(str))
    meta["Batch"] = "Batch-" + meta["Batch"].astype(str)
    raw.columns = meta["Sample Name"]
    return raw, meta


def read_waveica(rda):
    import pyreadr

    frame = pyreadr.read_r(rda)["Amide_data"].replace(0, np.nan)
    fields = ["name", "injection.order", "class", "batch", "group"]
    intensities = frame.set_index(fields).T.rename_axis(index="Metabolite", columns=[
        "Sample Name", "Inject Order", "Sample Type", "Batch", "Bio Group",
    ])
    meta = intensities.columns.to_frame(index=False)
    intensities.columns = meta["Sample Name"]
    meta["Batch"] = "Batch-" + meta["Batch"].astype(str)
    meta["Sample Type"] = meta["Sample Type"].replace("Subject", "Sample")
    groups = meta["Bio Group"].astype(str)
    meta["Bio Group"] = groups.where(~groups.str.isdigit(), "Group-" + groups).replace("QC", "Invalid")
    meta = meta.sort_values("Inject Order").reset_index(drop=True)
    return intensities.loc[:, meta["Sample Name"]], meta


def read_notame(input_dir, filename):
    """Use the same R conversion as the standalone exporter, leaving file export to Python."""
    import rpy2.robjects as ro
    from rpy2.robjects import default_converter, pandas2ri

    helpers = ro.r["new.env"]()
    script = os.path.join(os.path.dirname(__file__), "export_notame_inputs.R")
    ro.r["source"](script, local=helpers)
    data = helpers["read_notame_tables"](input_dir, filename)
    raw_intensities, raw_metadata = data.rx2("intensity"), data.rx2("meta")
    with (default_converter + pandas2ri.converter).context():
        intensities = ro.conversion.get_conversion().rpy2py(raw_intensities)
        metadata = ro.conversion.get_conversion().rpy2py(raw_metadata)
    return intensities.set_index("Metabolite"), metadata
