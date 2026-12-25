"""Build the three observed inputs and summarize an imputation ablation using the core package."""

from hashlib import sha256
from io import BytesIO
import os
import re
from pathlib import Path
import pickle

from pimqc.runtime.checkpoints import (pipeline_checkpoints, _atomic_pickle, _dataset_identity,
                                       _digest, stage_source_identity)
from study_runtime.execution import task_identity
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from pimqc.core import MetaboDataset
from pimqc.processing.imputation import MissingValueImputer
from pimqc.processing.normalization.analysis import DataNormalizer

from imputation_evaluation import MODEL_SEED

ROOT = (
    "https://raw.githubusercontent.com/ddkrutkin/metabolomics_imputations/"
    "07b453ccef7626779dfb7473bf634192e6e2431f/"
    "Untargeted%20%28transformations%20on%20raw%20data%29/"
)
FILES = {
    "nist_data.csv": "a607aceeb5acfe02f4da14cd3c7be18a18b4c09a9f99152274ace507e6827cc6",
    "Publication Supplement.Rmd": "0aea0af4bafe90e6cf1aedb49777640abd1590d38005126376f4b23fc685b030",
}


def fetch(url, expected):
    cache = Path(__file__).resolve().parents[2] / ".codex/source_cache" / expected
    if cache.is_file() and sha256(cache.read_bytes()).hexdigest() == expected:
        return cache.read_bytes()
    request = Request(url, headers={"User-Agent": "pi-metaboqc-supplementary"})
    with urlopen(request, timeout=45) as response:
        payload = response.read()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Source checksum differs from the pinned input: {url}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(cache)
    return payload


def read_st001443():
    url = "https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN002413/untarg_data"
    payload = fetch(url, "28b8936358f466509dd405f8dc03073f62a79e3b606020ec22968877f2409bc8")
    table = pd.read_csv(BytesIO(payload), sep="\t", low_memory=False)
    if list(table.columns[:2]) != ["Samples", "group"] or len(table) != 1298:
        raise ValueError("Unexpected ST001443 data layout")
    raw = table.iloc[:, 2:].apply(pd.to_numeric, errors="raise")
    raw.index = table["Samples"].astype(str)
    metadata = pd.DataFrame(
        {
            "Sample Type": "Sample",
            "Bio Group": "all",
            "Batch": "Published_table",
            "Inject Order": np.arange(1, len(raw) + 1),
        },
        index=raw.index.rename("Sample Name"),
    )
    return MetaboDataset.from_tables(
        raw.where(np.isfinite(raw) & raw.gt(0)).T, metadata
    )


def read_krutkin():
    inputs = {}
    provenance = []
    for filename, expected in FILES.items():
        url = ROOT + quote(filename)
        payload = fetch(url, expected)
        checksum = sha256(payload).hexdigest()
        inputs[filename] = payload
        provenance.append({"source_url": url, "sha256": checksum})
    table = pd.read_csv(BytesIO(inputs["nist_data.csv"]))
    if table.shape != (54, 4247) or table["Sample"].duplicated().any():
        raise ValueError(
            "Unexpected dimensions or duplicate injection IDs in the author table."
        )
    rmd = inputs["Publication Supplement.Rmd"].decode("utf-8")
    diet_block = re.search(r"^Diet = c\((.*?)\)\n", rmd, re.MULTILINE | re.DOTALL)
    diets = re.findall(r'"([^"]+)"', diet_block.group(1)) if diet_block else []
    if len(diets) != len(table):
        raise ValueError("Could not recover the study labels in author table order.")
    measured = table.iloc[:, 3:].apply(pd.to_numeric, errors="raise")
    measured = measured.where(np.isfinite(measured) & measured.gt(0))
    measured.index = table["Sample"].astype(str)
    measured.columns.name = "Feature_ID"
    metadata = pd.DataFrame(
        {
            "Batch": "Published_table",
            "Sample Type": "Sample",
            "Bio Group": "all",
            "Inject Order": np.arange(1, len(table) + 1),
            "Study donor": table["Conditions"].to_numpy(),
            "Study diet": diets,
        },
        index=measured.index.rename("Sample Name"),
    )
    by_donor = metadata.groupby("Study donor")
    if len(by_donor) != 18 or not by_donor.size().eq(3).all():
        raise ValueError("Expected 18 triplicate donors.")
    if not by_donor["Study diet"].nunique().eq(1).all():
        raise ValueError("Published diet labels are inconsistent within donors.")
    return measured.T, metadata, pd.DataFrame(provenance)


def donor_contrast(matrix, metadata):
    """Compute diet contrasts with one log2 mean per donor for descriptive checks."""
    samples = metadata.loc[matrix.columns]
    donors = samples["Study donor"]
    means = np.log2(matrix).T.groupby(donors).mean()
    labels = samples.drop_duplicates("Study donor").set_index("Study donor")[
        "Study diet"
    ]
    groups = [means.loc[labels.eq(label)] for label in ("Omnivore", "Vegetarian")]
    eligible = groups[0].count(axis=0).ge(3) & groups[1].count(axis=0).ge(3)
    return (groups[0].mean(axis=0) - groups[1].mean(axis=0)).where(eligible)


def qc_rsd(values):
    eligible = (values.count(axis=1) >= 3) & (values.mean(axis=1) > 0)
    return (100 * values.std(axis=1) / values.mean(axis=1)).where(eligible)


def group_effect(values, group1, group2):
    log_values = np.log2(values)
    left = log_values.loc[:, group1]
    right = log_values.loc[:, group2]
    eligible = (left.count(axis=1) >= 3) & (right.count(axis=1) >= 3)
    return (left.median(axis=1) - right.median(axis=1)).where(eligible)


def complete_checks(result, observed, meta):
    delivery = result.data.intensity
    returned_types = meta.loc[delivery.columns, "Sample Type"]
    analytical = delivery.loc[:, returned_types.isin(["Sample", "QC"]).to_numpy()]
    old = observed.loc[delivery.index, delivery.columns]
    kept = old.notna().to_numpy()
    assert np.array_equal(old.to_numpy()[kept], delivery.to_numpy()[kept])
    assert (
        analytical.size
        and np.isfinite(analytical.to_numpy()).all()
        and analytical.gt(0).all().all()
    )
    audited = result.audit.route_entries
    original_gaps = int(
        observed.loc[:, meta["Sample Type"].isin(["Sample", "QC"])]
        .isna()
        .to_numpy()
        .sum()
    )
    assert len(audited) == original_gaps, (len(audited), original_gaps)
    return delivery, audited


def fit_real(study, data, output, params, *, resume=True):
    intensity = data.intensity.astype(float).replace(0, np.nan)
    meta = data.sample_metadata
    subject = meta.index[meta["Sample Type"].eq("Sample")]
    qc = meta.index[meta["Sample Type"].eq("QC")]
    types = meta["Sample Type"].isin(["Sample", "QC"])
    measured = intensity.loc[:, types]
    branch_sets = [("Before imputation", intensity, None)]
    for branch, strategy, method in (
        ("Fixed KNN", "random", "KNN"),
        ("AUTO, random", "random", "Auto"),
        ("AUTO, support-aware", "support_aware_random", "Auto"),
    ):
        processor = MissingValueImputer(
            data,
            pipeline_params=params,
            implementation="python",
            r_route_method=method,
            mask_strategy=strategy,
            completion_policy="complete",
            completion_min_observed=3,
            mask_sensitivity=False,
            global_seed=MODEL_SEED,
            mask_seed=MODEL_SEED,
        )
        checkpoint = Path(__file__).resolve().parents[2] / ".codex/checkpoints/observed" / study / branch.replace(", ", "_").replace(" ", "_")
        with pipeline_checkpoints(checkpoint, resume=resume):
            result = processor.run_imputation()
        if branch == "AUTO, support-aware":
            processor.config.update(
                mask_sensitivity_ratios=[0.05], mask_sensitivity_seeds=[37, 123],
                mask_sensitivity_scopes=["all_observed"],
                mask_sensitivity_strategies=["random", "support_aware_random"],
            )
            sweep_file = checkpoint / "mask.pkl"
            sweep_identity = _digest((_dataset_identity(data), processor.config,
                                      stage_source_identity("MissingValueImputer"),
                                      task_identity([Path(__file__)], core=False)))
            try:
                with sweep_file.open("rb") as stream:
                    cached = pickle.load(stream)
            except (OSError, ValueError, EOFError, pickle.UnpicklingError):
                cached = None
            if resume and isinstance(cached, dict) and cached.get("identity") == sweep_identity and "payload" in cached:
                result.mask_sensitivity = cached["payload"]
            else:
                processor.run_mask_sensitivity(result)
                _atomic_pickle(sweep_file, {"identity": sweep_identity, "payload": result.mask_sensitivity})
            for table in ("summary", "scenarios", "candidates"):
                result.mask_sensitivity[table].to_csv(
                    os.path.join(output, f"{study}_mask_{table}.csv"), index=False
                )
        completed, routes = complete_checks(result, intensity, meta)
        branch_sets.append((branch, completed, result))
        if branch == "AUTO, support-aware":
            routes.to_csv(
                os.path.join(output, f"{study}_cell_routes.csv.gz"), index=False
            )
            completed.to_csv(os.path.join(output, f"{study}_completed_matrix.csv.gz"))
        if len(qc) and branch == "AUTO, support-aware":
            pool = qc.intersection(completed.columns)
            nonblank = subject.append(qc).intersection(completed.columns)
            pqn = completed.copy()
            pqn.loc[:, nonblank] = DataNormalizer.calc_pqn_normalization(
                completed.loc[:, nonblank], pool
            )
            branch_sets.append(("AUTO, support-aware + PQN", pqn, result))
    group1 = meta.index[meta["Bio Group"].eq("SG-1")]
    group2 = meta.index[meta["Bio Group"].eq("SG-2")]
    baseline_group = (
        group_effect(intensity, group1, group2) if len(group1) and len(group2) else None
    )
    rows = []
    for branch, values, result in branch_sets:
        available_qc = qc.intersection(values.columns)
        observed_qc = values.loc[:, available_qc].where(
            intensity.loc[values.index, available_qc].notna()
        )
        remaining = values.loc[:, subject.append(qc).intersection(values.columns)]
        diff = pd.Series(dtype=float)
        if baseline_group is not None:
            effect = group_effect(
                values,
                group1.intersection(values.columns),
                group2.intersection(values.columns),
            )
            diff = (effect - baseline_group).dropna()
        if "Study donor" in meta.columns:
            diet = donor_contrast(values, meta)
            baseline = donor_contrast(intensity, meta)
            diff = (diet - baseline).dropna()
        if baseline_group is not None and branch == "AUTO, random":
            pd.concat(
                [
                    baseline_group.rename("before_log2_contrast"),
                    effect.rename("after_log2_contrast"),
                ],
                axis=1,
            ).to_csv(os.path.join(output, "tutorial_group_contrasts.csv"))
        diagnostics = (
            result.audit.route_entries if result is not None else pd.DataFrame()
        )
        actions = diagnostics.get(
            "delivery_action", pd.Series(dtype=object)
        ).value_counts()
        complete_groups = values.loc[
            :, group1.append(group2).intersection(values.columns)
        ]
        rows.append(
            {
                "study": study,
                "branch": branch,
                "selected_method": result.audit.selected_method
                if result is not None
                else "",
                "input_features": len(measured),
                "retained_features": len(values),
                "input_analytical_samples": measured.shape[1],
                "retained_analytical_samples": remaining.shape[1],
                "input_missing": int(measured.isna().to_numpy().sum()),
                "retained_missing": int(remaining.isna().to_numpy().sum()),
                "input_missing_fraction": float(measured.isna().to_numpy().mean()),
                "input_complete_subject_features": int(
                    intensity.loc[:, subject].notna().all(axis=1).sum()
                ),
                "common_observed_qc_rsd_pct": qc_rsd(observed_qc).median()
                if len(available_qc)
                else np.nan,
                "complete_features_both_groups": int(
                    complete_groups.notna().all(axis=1).sum()
                )
                if complete_groups.shape[1]
                else np.nan,
                "group_effect_change_median_abs": diff.abs().median(),
                "paired_group_effect_features": int(diff.size),
                "group_effect_change_p95_abs": diff.abs().quantile(0.95),
                "group_effect_change_max_abs": diff.abs().max(),
                "group_effect_change_above_0p25": int(diff.abs().gt(0.25).sum()),
                **{f"cells_{k}": int(v) for k, v in actions.items()},
            }
        )
    return rows
