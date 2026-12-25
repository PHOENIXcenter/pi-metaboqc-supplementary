"""Summarize injection order and sample roles in a standardized study table."""
import pandas as pd


def summarize_batch_info(meta, batch_col="Batch", order_col="Inject Order", type_col="Sample Type"):
    """Return one row per batch, retaining QC, Blank and study sample counts."""
    rows = []
    for batch, group in meta.groupby(batch_col, sort=False):
        orders = pd.to_numeric(group[order_col], errors="coerce")
        roles = group[type_col].value_counts()
        rows.append({"Batch": batch, "Samples": roles.get("Sample", 0),
                     "QCs": roles.get("QC", 0), "Blanks": roles.get("Blank", 0),
                     "First Inject Order": orders.min(), "Last Inject Order": orders.max(),
                     "Total Injections": len(group)})
    return pd.DataFrame(rows)
