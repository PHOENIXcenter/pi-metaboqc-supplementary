"""Read the paired Workbench study metadata and results for ST002251."""

import re
from io import StringIO

import pandas as pd

BIO_GROUP_COLUMN = "ThreeorMoreBursts"
BIO_GROUP_MAP = {"Yes": "Exacerbation-prone asthma", "No": "Non-exacerbation-prone asthma"}
INVALID_BIO_GROUP = "Invalid"
BATCH_RENAME_MAP = {"StartBatch": "Batch01"}


def normalize_empty(value: object) -> str:
    """Return a trimmed string while preserving explicit n/a values for audit columns."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_bio_group(value: object) -> str:
    """Map the ThreeorMoreBursts flag to the asthma phenotype used for analysis."""
    return BIO_GROUP_MAP.get(normalize_empty(value), INVALID_BIO_GROUP)


def read_lines(input_path: str) -> list[str]:
    """Read a Metabolomics Workbench text file as UTF-8 text."""
    with open(input_path, "r", encoding="utf-8-sig", errors="replace") as handle:
        return [line.rstrip("\n") for line in handle]


def parse_key_value_text(text: str, item_sep: str, key_sep: str) -> dict[str, str]:
    """Parse simple key-value text blocks such as factors or raw-file annotations."""
    values: dict[str, str] = {}
    text = normalize_empty(text)
    if not text:
        return values

    for item in text.split(item_sep):
        item = item.strip()
        if not item or key_sep not in item:
            continue
        key, value = item.split(key_sep, 1)
        key = normalize_empty(key)
        value = normalize_empty(value)
        if key:
            values[key] = value
    return values


def parse_factor_text(factor_text: str) -> dict[str, str]:
    """Parse the FACTORS field from SUBJECT_SAMPLE_FACTORS rows."""
    return parse_key_value_text(factor_text, item_sep="|", key_sep=":")


def parse_additional_text(additional_text: str) -> dict[str, str]:
    """Parse semicolon-delimited sample annotations such as Batch and RAW_FILE_NAME."""
    return parse_key_value_text(additional_text, item_sep=";", key_sep="=")


def parse_study_metadata(lines: list[str]) -> dict[str, str]:
    """Collect repeated ST/AN/MS/CH metadata fields into compact strings."""
    metadata: dict[str, list[str]] = {}
    for line in lines:
        if "\t" not in line:
            continue
        key, value = line.split("\t", 1)
        key = normalize_empty(key)
        value = normalize_empty(value)
        if not key or not re.match(r"^(ST|AN|MS|CH):", key):
            continue
        metadata.setdefault(key, []).append(value)
    return {key: " ".join(values) for key, values in metadata.items()}


def parse_sample_factor_lines(lines: list[str]) -> pd.DataFrame:
    """Parse SUBJECT_SAMPLE_FACTORS rows, including Batch and RAW_FILE_NAME annotations."""
    records: list[dict[str, object]] = []
    for original_index, line in enumerate(lines):
        if not line.startswith("SUBJECT_SAMPLE_FACTORS"):
            continue
        parts = line.split("\t")
        subject = normalize_empty(parts[1]) if len(parts) > 1 else ""
        sample_name = normalize_empty(parts[2]) if len(parts) > 2 else ""
        factor_text = normalize_empty(parts[3]) if len(parts) > 3 else ""
        additional_text = normalize_empty(parts[4]) if len(parts) > 4 else ""

        record: dict[str, object] = {
            "Subject": subject,
            "Sample Name": sample_name,
            "Factor Text": factor_text,
            "Additional Text": additional_text,
            "_Original Row": original_index,
        }
        record.update(parse_factor_text(factor_text))
        record.update(parse_additional_text(additional_text))
        records.append(record)

    return pd.DataFrame.from_records(records)


def parse_results_table(results_path: str) -> tuple[pd.DataFrame, str]:
    """Read a ST002251 Results matrix and normalize its feature-name column."""
    with open(results_path, "r", encoding="utf-8-sig", errors="replace") as handle:
        intensity_text = handle.read()
    intensity = pd.read_csv(StringIO(intensity_text), sep="\t", dtype=str)
    intensity.columns = [normalize_empty(column) for column in intensity.columns]
    if intensity.empty or len(intensity.columns) < 2:
        raise ValueError(f"No intensity matrix detected in {results_path}")

    feature_column = intensity.columns[0]
    intensity = intensity.rename(columns={feature_column: "Metabolite"})
    intensity["Metabolite"] = intensity["Metabolite"].map(normalize_empty)

    for column in intensity.columns[1:]:
        intensity[column] = pd.to_numeric(intensity[column].map(normalize_empty), errors="coerce")

    return intensity, feature_column


def extract_raw_anchor_order(raw_file: str) -> int | None:
    """Convert raw names like 20200715_003_sample.raw into a sortable audit anchor."""
    raw_file = normalize_empty(raw_file)
    match = re.search(r"(\d{8})_(\d{3})", raw_file)
    if not match:
        return None
    raw_date, sequence = match.groups()
    return int(raw_date) * 1000 + int(sequence)


def derive_sample_type(record: pd.Series) -> str:
    """Assign ST002251 samples to Sample/QC/Blank/Reference roles."""
    subject = normalize_empty(record.get("Subject"))
    sample_name = normalize_empty(record.get("Sample Name"))
    raw_file = normalize_empty(record.get("RAW_FILE_NAME"))
    evidence = " ".join([subject, sample_name, raw_file]).lower()

    if "srm1950" in evidence:
        return "Reference"
    if "ddms2" in evidence:
        return "Reference"
    if subject.lower() == "blank" or "blank" in evidence:
        return "Blank"
    if subject.lower() == "qc" or re.search(r"(?:^|[_-])qc(?:[_-]|$)", sample_name, flags=re.IGNORECASE):
        return "QC"
    return "Sample"


def derive_sample_subtype(sample_type: str, record: pd.Series) -> str:
    """Assign a more specific audit subtype."""
    evidence = " ".join(
        [
            normalize_empty(record.get("Subject")),
            normalize_empty(record.get("Sample Name")),
            normalize_empty(record.get("RAW_FILE_NAME")),
        ]
    ).lower()

    if sample_type == "Reference" and "srm1950" in evidence:
        return "SRM1950 reference"
    if sample_type == "Reference" and "ddms2" in evidence:
        return "QC-ddMS2 reference"
    if sample_type == "QC":
        return "Pooled QC"
    if sample_type == "Blank":
        return "Method blank"
    return "Biological sample"


def build_pimqc_metadata(sample_metadata: pd.DataFrame, result_sample_names: list[str]) -> pd.DataFrame:
    """Create mode-specific metadata in acquisition order using only Results columns."""
    if sample_metadata.empty:
        raise ValueError("No SUBJECT_SAMPLE_FACTORS rows were parsed.")

    result_sample_set = set(result_sample_names)
    metadata = sample_metadata[sample_metadata["Sample Name"].isin(result_sample_set)].copy()
    missing = [sample for sample in result_sample_names if sample not in set(metadata["Sample Name"])]
    if missing:
        raise ValueError(f"Results samples missing from metadata: {missing[:10]}")
    if metadata["Sample Name"].duplicated().any():
        duplicated = metadata.loc[metadata["Sample Name"].duplicated(), "Sample Name"].tolist()
        raise ValueError(f"Duplicated sample metadata rows: {duplicated[:10]}")

    metadata["Sample Type"] = metadata.apply(derive_sample_type, axis=1)
    metadata["Sample Subtype"] = metadata.apply(lambda row: derive_sample_subtype(row["Sample Type"], row), axis=1)
    metadata["Bio Group"] = INVALID_BIO_GROUP
    sample_mask = metadata["Sample Type"].eq("Sample")
    if BIO_GROUP_COLUMN in metadata.columns:
        metadata.loc[sample_mask, "Bio Group"] = metadata.loc[sample_mask, BIO_GROUP_COLUMN].map(normalize_bio_group)
    else:
        metadata.loc[sample_mask, "Bio Group"] = INVALID_BIO_GROUP

    metadata["Batch"] = metadata.get("Batch", pd.Series("Batch1", index=metadata.index)).replace("", "Batch1")
    metadata["Batch"] = metadata["Batch"].replace(BATCH_RENAME_MAP)
    metadata["File Name"] = metadata.get("RAW_FILE_NAME", pd.Series("", index=metadata.index)).map(normalize_empty)
    metadata["Raw Anchor Order"] = metadata["File Name"].map(extract_raw_anchor_order)

    metadata = metadata.sort_values("_Original Row", kind="mergesort").reset_index(drop=True)
    metadata.insert(4, "Inject Order", range(1, len(metadata) + 1))

    preferred_columns = [
        "Batch",
        "Sample Type",
        "Inject Order",
        "Sample Name",
        "File Name",
        "Bio Group",
        "Raw Anchor Order",
        "Subject",
        "Sample Subtype",
        "Factor Text",
        "Additional Text",
    ]
    extra_columns = [
        column
        for column in metadata.columns
        if column not in preferred_columns and not column.startswith("_") and column not in {"RAW_FILE_NAME"}
    ]
    ordered_columns = [column for column in preferred_columns if column in metadata.columns] + extra_columns
    return metadata[ordered_columns]


def parse_workbench_pair(metadata_path: str, results_path: str) -> dict[str, object]:
    """Parse one ST002251 metadata file and its paired Results matrix."""
    metadata_lines = read_lines(metadata_path)
    study_metadata = parse_study_metadata(metadata_lines)
    sample_metadata = parse_sample_factor_lines(metadata_lines)
    intensity, feature_column = parse_results_table(results_path)

    result_sample_names = [column for column in intensity.columns if column != "Metabolite"]
    metadata_with_reference = build_pimqc_metadata(sample_metadata, result_sample_names)
    core_metadata = metadata_with_reference[
        metadata_with_reference["Sample Type"].isin(["Sample", "QC", "Blank"])
    ].copy()
    core_metadata = core_metadata.reset_index(drop=True)
    core_metadata["Inject Order"] = range(1, len(core_metadata) + 1)

    core_sample_names = core_metadata["Sample Name"].tolist()
    core_intensity = intensity[["Metabolite"] + core_sample_names].copy()

    return {
        "study_metadata": study_metadata,
        "sample_metadata": sample_metadata,
        "metadata_with_reference": metadata_with_reference,
        "core_metadata": core_metadata,
        "intensity": intensity,
        "core_intensity": core_intensity,
        "results_feature_column": feature_column,
    }
