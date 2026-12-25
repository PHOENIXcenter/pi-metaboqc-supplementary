"""Write the registered feature and sample axes in CSV format."""
import os

import pandas as pd


def write_aligned_tables(destination, intensities, metadata, *, encoding="utf-8-sig", na_rep="N/A"):
    """Write feature rows and ordered injections in the released two-CSV format."""
    names = pd.Index(metadata["Sample Name"])
    if not names.is_unique or names.hasnans or not names.equals(intensities.columns):
        raise ValueError("Sample names must be unique and match the intensity columns in order.")
    os.makedirs(destination, exist_ok=True)
    intensities.to_csv(os.path.join(destination, "project_intensity.csv"), encoding=encoding, na_rep=na_rep)
    metadata.to_csv(os.path.join(destination, "project_meta.csv"), index=False, encoding=encoding)
