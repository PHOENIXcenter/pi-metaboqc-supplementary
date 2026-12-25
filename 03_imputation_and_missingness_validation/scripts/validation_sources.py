"""Resolve the five validation experiments without fitting or replacing files."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import pandas as pd

from plasma_missingness_study import COMPLETE, SEEDS
from study_runtime.execution import StudyRun
from study_runtime.file_identity import file_sha256


RELEASE = ("verify-plasma-1225a", "verify-probes-1225a", "verify-observed-1225a")
# sha256 of sorted "filename sha256" lines (LF) for the 17 unmanifested parity tables.
PARITY_SHA256 = "09dfe9d2051e7bd0bd355255c6eabbe5c68b681acb5147b56516c5c0a96cda89"


def _verify(folder, names):
    """Check the files used by this notebook against their recorded SHA-256."""
    manifest = json.loads((folder / "experiment_manifest.json").read_text(encoding="utf-8"))
    if (manifest["run_id"], manifest["task"], manifest["section"]) != (
        folder.parent.name, folder.name, folder.parents[2].name
    ):
        raise ValueError(f"Wrong experiment manifest in {folder}")
    for name in names:
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            raise FileNotFoundError(path)
        if file_sha256(path) != manifest["files"].get(name):
            raise ValueError(f"Unregistered or altered result: {path}")


def validation_sources(outputs, run_ids=None):
    """Select the released set or three explicit run IDs in plasma, probes, observed order."""
    outputs = Path(outputs).resolve()
    if run_ids is None:
        plasma, probes, observed = RELEASE
    else:
        ids = [s.strip() for s in run_ids.split(",")]
        reserved = {"current", "plasma_matched_native", "python_metabimpute_parity"}
        if len(ids) != 3 or any(not s or s.casefold() in reserved for s in ids):
            raise ValueError("Specify three independent IDs in plasma, probes, observed order.")
        plasma, probes, observed = [StudyRun(run_id=s).run_id for s in ids]
        if (plasma, probes, observed) != RELEASE and any(
            name.casefold() in RELEASE for name in (plasma, probes, observed)
        ):
            raise ValueError("Use the complete deposited set or three new run IDs.")
    parity = outputs / plasma / "python_metabimpute_parity"
    folders = {
        "native": outputs / plasma / "native_plasma_missingness",
        "parity": parity,
        "probes": outputs / probes / "independent_mask_recovery",
        "dilution": outputs / probes / "mtbls694_dilution",
        "observed": outputs / observed / "observed_imputation_ablation",
    }
    for folder in folders.values():
        if folder.resolve() != folder or not folder.is_dir():
            raise FileNotFoundError(folder)

    scenarios = [f"seed_{s}_complete_{n}.csv" for s, n in product(SEEDS, COMPLETE)]
    _verify(folders["native"], [
        "confusion_pooled.csv", "paired_target_labels.csv", "background_label_sensitivity.csv",
        *(f"scenarios/{name}" for name in scenarios),
    ])
    _verify(folders["observed"], [
        "imputation_branch_summary.csv", "st001443_mask_summary.csv", "krutkin_mask_summary.csv",
    ])
    _verify(folders["dilution"], ["dilution_summary.csv"])

    from independent_probe_recovery import TRUTHS, MECHANISMS, BASELINES
    files = ["outer_recovery.csv", "selected_outer_recovery.csv"]
    for seed in TRUTHS:
        files.extend([f"datasets/s{seed}_truth.csv.gz", f"datasets/s{seed}_metadata.csv"])
        for mech in MECHANISMS:
            files.append(f"datasets/s{seed}_{mech}_probe.csv.gz")
            for rate in BASELINES:
                files.extend([f"datasets/s{seed}_{mech}_p{rate}.csv.gz",
                              f"predictions/s{seed}_{mech}_p{rate}.npz"])
    _verify(folders["probes"], files)

    if plasma == RELEASE[0]:
        names = sorted([*scenarios, "scenario_summary.csv", "summary.csv"])
        records = "".join(f"{name} {file_sha256(parity / name)}\n" for name in names)
        if sha256(records.encode("utf-8")).hexdigest() != PARITY_SHA256:
            raise ValueError("Deposited Python/R comparison files have changed.")
    # Link the R side of the Python/R comparison to all 15 native scenarios.
    for name in scenarios:
        source = pd.read_csv(folders["native"] / "scenarios" / name)
        paired = pd.read_csv(parity / name).rename(columns={"p_value_r": "p_value", "seed_r": "seed"})
        keys = ["feature", "gof_method"]
        pd.testing.assert_frame_equal(
            source.set_index(keys).sort_index(),
            paired[source.columns].set_index(keys).sort_index(),
            check_dtype=False, rtol=0, atol=1e-14,
        )
    by_scenario = pd.read_csv(parity / "scenario_summary.csv")
    keys = ["seed", "n_complete", "method", "scope"]
    expected = set(product(SEEDS, COMPLETE, ["KS", "Cucconi"], ["all_features", "targets"]))
    if set(by_scenario[keys].itertuples(index=False, name=None)) != expected or len(by_scenario) != len(expected):
        raise ValueError("Incomplete or duplicated diagnostic comparisons.")
    actual = by_scenario.drop(columns=keys[:2]).groupby(keys[2:]).sum().sort_index()
    summary = pd.read_csv(parity / "summary.csv").set_index(keys[2:]).sort_index()
    pd.testing.assert_frame_equal(actual, summary, check_dtype=False)
    return folders
