"""Serialize scientific audit records with their table axes and finite values."""

from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def json_value(value):
    """Preserve table axes and dataclass contents without non-JSON numbers."""
    if isinstance(value, pd.DataFrame):
        return {"type": "DataFrame", "index": json_value(value.index.tolist()),
                "columns": json_value(value.columns.tolist()), "data": json_value(value.to_numpy())}
    if isinstance(value, pd.Series):
        return {"type": "Series", "index": json_value(value.index.tolist()),
                "name": json_value(value.name), "data": json_value(value.to_numpy())}
    if isinstance(value, pd.Index):
        return json_value(value.tolist())
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value.resolve())
    if is_dataclass(value):
        return {field.name: json_value(getattr(value, field.name)) for field in fields(value)
                if field.name != "plot_payload"}
    if hasattr(value, "intensity") and hasattr(value, "sample_metadata"):
        return {"type": "MetaboDataset", "intensity": json_value(value.intensity),
                "sample_metadata": json_value(value.sample_metadata),
                "feature_metadata": json_value(value.feature_metadata)}
    return str(value)

