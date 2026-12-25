"""Compare the Python diagnostic labels with the archived native R results."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from pimqc.processing.filtering.missingness_diagnostics import (
    missingness_distribution_diagnostics,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plasma_missingness_study import COMPLETE, PROFILE, SECTION, SEEDS, _r_session


def _compare_scenario(native, r, r_environment, counts, seed, n_complete):
    """Recreate the same simulated input and match results by feature and GOF path."""
    simulated = r_environment["simulate_plasma_missingness"](
        r.IntVector(counts), seed, n_complete,
    )
    values = np.asarray(simulated.rx2("observed"), dtype=float).T
    features = list(simulated.rx2("truth").rx2("feature"))
    subjects = pd.MultiIndex.from_arrays(
        [["Sample"] * values.shape[1]], names=["Sample Type"],
    )
    frame = pd.DataFrame(values, index=features, columns=subjects)
    actual = missingness_distribution_diagnostics(
        frame, {"missingness_diagnostic_profile": "metabimpute_legacy",
                "global_seed": seed + 100_000}, {},
    )
    actual["gof_method"] = actual["test"].replace(
        {"truncated_KS": "kolmogorov", "Cucconi": "cucconi"},
    )
    both = native.merge(actual, how="outer", on=["feature", "gof_method"],
                        validate="one_to_one", suffixes=("_r", "_py"), indicator=True)
    if not both["_merge"].eq("both").all() or native.package_error.notna().any():
        raise ValueError(f"Native results unavailable or mismatched for {seed=} and {n_complete=}")
    if not np.array_equal(both["missing_count"].fillna(0), both["n_missing"]):
        raise ValueError(f"Simulation input counts changed for {seed=} and {n_complete=}")
    both["label_matches"] = both["predicted_label"].eq(both["package_label"])
    both["prescreen_matches"] = both["prescreen_passed"].eq(both["legacy_candidate"])
    both["coverage_matches"] = both["p_value_r"].notna().eq(both["p_value_py"].notna())
    for name, r_column, python_column in (
        ("p", "p_value_r", "p_value_py"),
        ("q", "p_bh", "q_bh"),
    ):
        both[f"{name}_matches"] = np.isclose(
            both[r_column], both[python_column], rtol=0, atol=1e-14, equal_nan=True,
        )
    return both.drop(columns="_merge")


def main():
    """Write a per-scenario CSV at each completed step and summarize the run."""
    native_default = SECTION / "outputs/plasma_matched_native/native_plasma_missingness/scenarios"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=native_default)
    parser.add_argument("--output", type=Path, default=SECTION / "outputs/python_metabimpute_parity")
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--complete", type=int, nargs="+", default=COMPLETE)
    args = parser.parse_args()
    if args.output.resolve() == args.native.resolve():
        parser.error("Set an output directory separate from the native R archive.")
    args.output.mkdir(parents=True, exist_ok=True)
    r, r_environment, _ = _r_session()
    counts = pd.read_csv(PROFILE)["n_missing"].astype(int).tolist()
    summaries = []
    for seed in args.seed:
        for n_complete in args.complete:
            filename = f"seed_{seed}_complete_{n_complete}.csv"
            native = pd.read_csv(args.native / filename)
            result = _compare_scenario(native, r, r_environment, counts, seed, n_complete)
            result.to_csv(args.output / filename, index=False)
            for scope, rows in (("all_features", result), ("targets", result.loc[result.is_target])):
                summary = rows.groupby("method", as_index=False).agg(
                    feature_instances=("feature", "size"),
                    labels_matching=("label_matches", "sum"),
                    prescreen_flags_matching=("prescreen_matches", "sum"),
                    coverage_flags_matching=("coverage_matches", "sum"),
                    native_p_values=("p_value_r", "count"),
                    python_p_values=("p_value_py", "count"),
                    raw_p_records_matching=("p_matches", "sum"),
                    adjusted_p_records_matching=("q_matches", "sum"),
                )
                summary = summary.assign(seed=seed, n_complete=n_complete, scope=scope)
                summaries.append(summary)
            print(f"Compared {filename}", flush=True)
    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(args.output / "scenario_summary.csv", index=False)
    aggregate = combined.drop(columns=["seed", "n_complete"]).groupby(
        ["scope", "method"], as_index=False,
    ).sum()
    aggregate.to_csv(args.output / "summary.csv", index=False)
    print(aggregate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
