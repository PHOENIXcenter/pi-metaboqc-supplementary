"""Study inputs, independent of the methods run on them."""
from pathlib import Path
import json
import pandas as pd

from study_runtime.case_paths import prepared_cases_root
from study_runtime.file_identity import file_sha256

SECTION = Path(__file__).resolve().parents[1]
LABELS = {
    "pi-metaboqc": "Three-batch plasma dataset",
    "MetNormalizer": "MetNormalizer dataset",
    "SERRF": "SERRF dataset",
    "notame": "notame dataset",
    "ST002251_Pos": "ST002251 dataset (ESI+)",
    "ST002251_Neg": "ST002251 dataset (ESI−)",
    "WaveICA": "WaveICA dataset",
}
EXTERNAL = ("notame", "MetNormalizer", "SERRF", "WaveICA")
MODES = {"pi-metaboqc": "Positive", "MetNormalizer": "Unreported", "SERRF": "Negative",
         "notame": "Unreported", "WaveICA": "Positive", "ST002251_Pos": "Positive",
         "ST002251_Neg": "Negative"}


def labeled(frame):
    """Keep the stable case key for joins and expose a separate display label."""
    labels = frame["case"].map(LABELS)
    if labels.isna().any():
        raise ValueError(f"Unregistered study input: {frame.loc[labels.isna(), 'case'].unique()}")
    if "dataset" in frame and not frame["dataset"].eq(labels).all():
        raise ValueError("Study label and internal ID disagree")
    result = frame.drop(columns="dataset", errors="ignore").copy()
    result.insert(0, "dataset", labels)
    # Machine keys are available at the end of CSVs, never in the display column.
    result["case"] = result.pop("case")
    return result


def checked_bundle(case):
    expected = json.loads((SECTION / "inputs/prepared_tables.json").read_text(encoding="utf-8"))[case]
    folder = Path(prepared_cases_root()) / case
    for name in ("project_intensity.csv", "project_meta.csv"):
        if file_sha256(folder / name) != expected[name]:
            raise ValueError(f"Released table changed: {folder / name}")
    return folder


def input_profile(case):
    """Count source rows and effective identifiers independently of the QC filters."""
    folder = checked_bundle(case)
    raw = pd.read_csv(folder / "project_intensity.csv", index_col=0)
    meta = pd.read_csv(folder / "project_meta.csv")
    if list(raw.columns) != meta["Sample Name"].tolist() or not raw.columns.is_unique:
        raise ValueError(f"Injection ID mismatch in {LABELS[case]}")
    ids = raw.index.to_series().reset_index(drop=True).astype("string").fillna("").str.strip()
    empty = ids.eq("")
    if not raw.iloc[empty.to_numpy(dtype=bool)].isna().all(axis=None):
        raise ValueError(f"Unnamed row with measured values in {LABELS[case]}")
    distinct = ids[~empty].nunique()
    return dict(case=case, source_rows=len(raw), injections=len(meta),
                unnamed_empty_rows=int(empty.sum()), merged_duplicate_rows=int((~empty).sum()-distinct),
                effective_features=distinct)


def inventory(cases=tuple(LABELS)):
    return labeled(pd.DataFrame(input_profile(k) for k in cases))
