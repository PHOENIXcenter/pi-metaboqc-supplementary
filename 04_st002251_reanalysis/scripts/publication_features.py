"""ST002251 publication Table II, reviewed aliases, and feature identity matching."""

from __future__ import annotations

import re
from dataclasses import dataclass



import pandas as pd



@dataclass(frozen=True)
class PublishedMetabolite:
    metabolite: str
    mode_identified: str
    published_log2fc: float
    found_in_sensitivity_analysis: str
    cohort_independent: str
    metaboanalyst_name: str


PUBLISHED_METABOLITES: list[PublishedMetabolite] = [
    PublishedMetabolite("2-Deoxy-D-glucose", "Pos", 1.67, "Yes", "No", "NA"),
    PublishedMetabolite("2-Methylbutanal", "Pos", 0.27, "Yes", "No", "NA"),
    PublishedMetabolite("3-Hydroxybenzaldehyde", "Neg", 0.69, "No", "Yes", "-"),
    PublishedMetabolite(
        "3-Methyl-2-oxovalerate",
        "Neg",
        -0.23,
        "No",
        "Yes",
        "3-Methyl-2-oxovaleric acid",
    ),
    PublishedMetabolite(
        "4-(2-Aminoethyl) benzenesulfonyl fluoride",
        "Pos",
        1.53,
        "Yes",
        "No",
        "NA",
    ),
    PublishedMetabolite("4-Acetamidobutanoate", "Neg", -0.37, "No", "Yes", "4-Acetamidobutanoate"),
    PublishedMetabolite("5-Acetyl-2,4-dimethylthiazole", "Pos", 0.35, "No", "Yes", "-"),
    PublishedMetabolite("6-Carboxyhexanoate", "Neg", 0.54, "Yes", "Yes", "Pimelic acid"),
    PublishedMetabolite("Acetyl-b-methylcholine", "Pos", -0.29, "No", "Yes", "Methacholine"),
    PublishedMetabolite("Allantoin", "Pos/Neg", -0.32, "Yes", "Yes", "Allantoin"),
    PublishedMetabolite("Allose/galactose/gulose", "Neg", -0.77, "Yes", "No", "NA"),
    PublishedMetabolite("Asparagine", "Pos/Neg", -0.26, "Yes", "Yes", "L-Asparagine"),
    PublishedMetabolite("Citrulline", "Neg", -0.33, "Yes", "Yes", "Citrulline"),
    PublishedMetabolite(
        "3-Carboxy-4-methyl-5-propyl-2-furanpropionic acid (CMPF)",
        "Neg",
        1.11,
        "No",
        "Yes",
        "3-Carboxy-4-methyl-5-propyl-2-furanpropionic acid",
    ),
    PublishedMetabolite("D-Glucose", "Pos", -0.24, "No", "No", "NA"),
    PublishedMetabolite("Deoxycarnitine", "Pos", -0.25, "Yes", "Yes", "4-Trimethylamminiobutanoic acid"),
    PublishedMetabolite("Diacetyl", "Neg", 0.75, "No", "Yes", "Diacetyl"),
    PublishedMetabolite("Galactose/gulose", "Neg", -0.38, "Yes", "No", "NA"),
    PublishedMetabolite("Guanidinoacetate", "Neg", -0.31, "Yes", "Yes", "Guanidoacetic acid"),
    PublishedMetabolite("Hexitol", "Pos/Neg", 1.61, "Yes", "No", "NA"),
    PublishedMetabolite("Hippurate", "Pos/Neg", -0.64, "Yes", "Yes", "Hippuric acid"),
    PublishedMetabolite("Histidine", "Pos/Neg", -0.21, "Yes", "Yes", "L-Histidine"),
    PublishedMetabolite("Homoserine", "Pos/Neg", -0.20, "Yes", "Yes", "Homoserine"),
    PublishedMetabolite("Indoxyl sulfate", "Neg", -0.45, "Yes", "Yes", "Indoxyl sulfate"),
    PublishedMetabolite("Inosine", "Pos", -0.62, "No", "Yes", "Inosine"),
    PublishedMetabolite("Kynurenate", "Pos", -0.33, "Yes", "Yes", "Kynurenic acid"),
    PublishedMetabolite("L-Carnitine", "Pos", -0.13, "Yes", "Yes", "L-Carnitine"),
    PublishedMetabolite("Lysine", "Pos/Neg", -0.32, "Yes", "Yes", "L-Lysine"),
    PublishedMetabolite("Methionine", "Neg", -0.40, "Yes", "Yes", "L-Methionine"),
    PublishedMetabolite("Methionine sulfoxide", "Pos/Neg", -0.73, "Yes", "Yes", "Methionine sulfoxide"),
    PublishedMetabolite(
        "N-Acetyl-N-formyl-5-methoxykynurenamine (AFMK)",
        "Neg",
        -0.42,
        "No",
        "Yes",
        "Acetyl-N-formyl-5-methoxykynurenamine",
    ),
    PublishedMetabolite("N-Acetylasparagine", "Neg", -0.61, "Yes", "Yes", "N-Acetylasparagine"),
    PublishedMetabolite("N-Formyl-L-methionine", "Neg", -0.26, "No", "No", "NA"),
    PublishedMetabolite("N-Methylcaprolactam", "Pos", 0.31, "Yes", "Yes", "-"),
    PublishedMetabolite("O-Propanoylcarnitine", "Pos", -0.33, "Yes", "Yes", "Propionylcarnitine"),
    PublishedMetabolite("Ornithine", "Pos/Neg", -0.39, "Yes", "Yes", "Ornithine"),
    PublishedMetabolite("Serine", "Pos/Neg", -0.17, "Yes", "Yes", "L-Serine"),
    PublishedMetabolite("SDMA", "Pos", -0.17, "Yes", "Yes", "Symmetric dimethylarginine"),
    PublishedMetabolite("Tryptophan", "Neg", -0.28, "Yes", "Yes", "L-Tryptophan"),
    PublishedMetabolite("Valine", "Neg", -0.24, "Yes", "Yes", "L-Valine"),
]


def feature_base_name(text: str) -> str:
    """Remove a terminal retention-time suffix while preserving annotation text."""
    return re.sub(r"_[0-9]+(?:\.[0-9]+)?$", "", str(text)).strip()


def feature_class(feature_id: str) -> str:
    """Classify feature IDs to approximate named/high-confidence annotations."""
    base = feature_base_name(feature_id)
    if "__unnamed_row_" in str(feature_id) or str(feature_id).lower() in {"nan", "", "none"}:
        return "unannotated"
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", base):
        return "mz_only"
    if re.fullmatch(r"(?:[A-Z][a-z]?\d*\s*)+", base) and any(ch.isdigit() for ch in base):
        return "formula_like"
    return "named_proxy"


def modes_from_label(label: str) -> list[str]:
    if label == "Pos/Neg":
        return ["Pos", "Neg"]
    return [label]


def published_metabolites_by_mode() -> pd.DataFrame:
    rows = []
    for entry in PUBLISHED_METABOLITES:
        for mode in modes_from_label(entry.mode_identified):
            rows.append(
                {
                    "published_metabolite": entry.metabolite,
                    "mode": mode,
                    "mode_identified": entry.mode_identified,
                    "published_log2fc": entry.published_log2fc,
                    "found_in_sensitivity_analysis": entry.found_in_sensitivity_analysis,
                    "published_cohort_independent": entry.cohort_independent,
                    "metaboanalyst_name": entry.metaboanalyst_name,
                    "published_unique_metabolite_count_basis": 40,
                }
            )
    return pd.DataFrame(rows)
