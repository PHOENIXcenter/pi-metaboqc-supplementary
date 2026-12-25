"""Run the original R missingness classifiers on plasma-sized simulations."""
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from study_runtime.execution import task_identity

SCRIPTS = Path(__file__).resolve().parent
SECTION = SCRIPTS.parent
PROFILE = SECTION / "inputs" / "three_batch_subject_missing_counts.csv"
SEEDS = (1107, 2441, 3719, 5023, 6481)
COMPLETE = (276, 188, 75)
METHODS = {"kolmogorov": "KS", "cucconi": "Cucconi"}
TRUTH = ["MCAR", "MAR", "MNAR"]
LABELS = TRUTH + ["Rounded complete", "Excluded", "Unavailable"]
N_SUBJECT = 398
N_FEATURE = 376
# Includes the packages that generate masks, screen features, or run the tests.
R_PACKAGES = ("mice", "MetabImpute", "nonpar", "truncgof", "psych")


def _r_session():
    """Load the project's R endpoints in a private environment via rpy2."""
    import rpy2.robjects as ro

    local = SECTION / ".tmp" / "r_lib"
    configured = os.environ.get("PIMQC_METABIMPUTE_R_LIB")
    library = Path(configured).expanduser().resolve() if configured else local
    if configured and not library.is_dir():
        raise FileNotFoundError(library)
    if library.is_dir():
        paths = [str(library), *list(ro.r[".libPaths"]())]
        ro.r[".libPaths"](ro.StrVector(paths))
    env = ro.r["new.env"]()
    for script in ("simulate_plasma_missingness.R", "metabimpute_native.R"):
        ro.r["sys.source"](str(SCRIPTS / script), envir=env)
    hardware_independent = {
        "R": str(ro.r("as.character(getRversion())")[0]),
        "rpy2": version("rpy2"),
    }
    source_id = ro.r(
        'function(p) { d <- utils::packageDescription(p);'
        ' if (is.null(d$RemoteSha)) "" else d$RemoteSha }'
    )
    for package in R_PACKAGES:
        installed = str(ro.r("function(p) as.character(utils::packageVersion(p))")(package)[0])
        hardware_independent[package] = {"version": installed, "remote_sha": str(source_id(package)[0])}
    return ro, env, hardware_independent


def _frame(ro, r_df):
    # rpy2 leaves integer and text NA sentinels in vectors, so handle both here.
    return pd.DataFrame({
        str(name): [
            None if value is ro.NA_Character or value is ro.NA_Integer else value
            for value in r_df.rx2(name)
        ]
        for name in r_df.names
    })


def _csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _check(frame, seed, n_complete, counts):
    if len(frame) != 2 * N_FEATURE or not set(frame.method).issubset(METHODS.values()):
        raise ValueError("Unexpected number of native feature records or method names")
    for _, method in frame.groupby("method"):
        if len(method) != N_FEATURE or not method.feature.is_unique:
            raise ValueError("Native feature IDs do not match the simulated matrix")
        if method.package_error.fillna("").ne("").any():
            raise RuntimeError(f"MetabImpute failed in seed {seed}, n_complete={n_complete}: "
                               f"{method.package_error.drop_duplicates().tolist()}")
        if method.subject_missing_fraction.eq(0).sum() != n_complete:
            raise ValueError("Wrong number of complete columns")
        is_core = method.is_target
        if sorted(method.loc[is_core, "missing_count"].astype(int)) != sorted(counts):
            raise ValueError("Target feature missingness does not match the plasma entry profile")
        if not set(method.loc[is_core, "true_label"]) == set(TRUTH):
            raise ValueError("The simulated target matrix must contain all three mechanisms")
        tested = method.test_status.eq("gof_complete")
        if not np.isfinite(method.loc[tested, ["p_value", "p_bh"]].to_numpy(dtype=float)).all():
            raise ValueError("Completed tests require finite p-values")
        if not np.array_equal(method.loc[tested, "predicted_label"],
                              np.where(method.loc[tested, "p_bh"] <= 0.05, "MAR", "MNAR")):
            raise ValueError("Reported package labels differ from the native BH decisions")


def _summarize(records, output):
    core = records.loc[records.is_target].copy()
    core["report_label"] = core.predicted_label.replace({"EX": "Excluded", "NONE": "Rounded complete"})
    # A package result of MNAR without an evaluable test can still come from an
    # explicit threshold rule. Keep that distinct from a failed or unavailable test.
    core.loc[core.test_status.isin(["gof_unavailable", "package_error"]), "report_label"] = "Unavailable"
    core["report_label"] = core.report_label.where(core.report_label.isin(LABELS), "Unavailable")
    keys = ["n_complete", "seed", "method", "true_label"]
    confusion = (
        core.groupby([*keys, "report_label"]).size()
        .reindex(pd.MultiIndex.from_product(
            [sorted(core.n_complete.unique()), sorted(core.seed.unique()), list(METHODS.values()), TRUTH, LABELS],
            names=[*keys, "report_label"],
        ), fill_value=0).rename("features").reset_index()
    )
    confusion["truth_total"] = confusion.groupby(keys).features.transform("sum")
    confusion["fraction_of_truth"] = confusion.features / confusion.truth_total
    _csv(confusion, output / "confusion_by_seed.csv")
    pooled = confusion.groupby(["n_complete", "method", "true_label", "report_label"], as_index=False).features.sum()
    pooled["truth_total"] = pooled.groupby(["n_complete", "method", "true_label"]).features.transform("sum")
    pooled["fraction_of_truth"] = pooled.features / pooled.truth_total
    _csv(pooled, output / "confusion_pooled.csv")

    core["gof_complete"] = core.test_status.eq("gof_complete")
    core["rejected"] = core.gof_complete & core.p_bh.le(.05).fillna(False)
    core["correct"] = core.report_label.eq(core.true_label)
    coverage = core.groupby(["n_complete", "seed", "method", "true_label"], as_index=False).agg(
        targets=("feature", "size"), prescreened=("prescreen_passed", "sum"),
        gof_complete=("gof_complete", "sum"), rejected=("rejected", "sum"),
        labels_matching_truth=("correct", "sum"),
    )
    coverage["not_rejected"] = coverage.gof_complete - coverage.rejected
    _csv(coverage, output / "coverage_by_seed.csv")
    sources = core.groupby(
        ["n_complete", "seed", "method", "true_label", "test_status", "report_label"], as_index=False
    ).size().rename(columns={"size": "features"})
    _csv(sources, output / "label_sources_by_seed.csv")

    pair_keys = ["n_complete", "seed", "true_label", "feature"]
    wide = core.pivot(index=pair_keys, columns="method", values=["report_label", "gof_complete"])
    pairs = wide.index.to_frame(index=False).reset_index(drop=True)
    for method in METHODS.values():
        pairs[method] = wide["report_label", method].to_numpy()
    pairs["both_tested"] = (
        wide["gof_complete", "KS"].astype(bool) & wide["gof_complete", "Cucconi"].astype(bool)
    ).to_numpy()
    pairs["both_classified"] = pairs.KS.isin(TRUTH) & pairs.Cucconi.isin(TRUTH)
    pairs["different_labels"] = pairs.KS.ne(pairs.Cucconi)
    pairs["different_when_both_tested"] = pairs.different_labels & pairs.both_tested
    pairs["different_when_both_classified"] = pairs.different_labels & pairs.both_classified
    _csv(pairs, output / "paired_target_labels.csv")
    _csv(pairs.groupby(["n_complete", "seed", "true_label"], as_index=False).agg(
        target_features=("feature", "size"), both_tested=("both_tested", "sum"),
        different_when_both_tested=("different_when_both_tested", "sum"),
        both_classified=("both_classified", "sum"),
        different_when_both_classified=("different_when_both_classified", "sum"),
    ), output / "pair_agreement_by_seed.csv")
    _csv(pairs.groupby(["n_complete", "true_label", "KS", "Cucconi"], as_index=False).size()
         .rename(columns={"size": "features"}), output / "paired_label_crosstab.csv")

    sensitivity = core.loc[:, ["seed", "method", "feature", "true_label", "n_complete", "report_label"]].merge(
        core.loc[core.n_complete.eq(COMPLETE[0]), ["seed", "method", "feature", "report_label"]].rename(
            columns={"report_label": "plasma_label"}),
        on=["seed", "method", "feature"], validate="many_to_one",
    )
    sensitivity["label_changed"] = sensitivity.report_label.ne(sensitivity.plasma_label)
    _csv(sensitivity.groupby(["n_complete", "seed", "method", "true_label"], as_index=False).agg(
        target_features=("feature", "size"), labels_changed_vs_plasma=("label_changed", "sum")),
        output / "background_label_sensitivity.csv")
    return pooled, pairs


def _produce(output, ro, env, counts, seeds, levels, runtime):
    import time

    checkpoints = output / "scenarios"
    checkpoints.mkdir(exist_ok=True)
    results, design = [], []
    for seed in seeds:
        checkpoint_rows = []
        for n_complete in levels:
            path = checkpoints / f"seed_{seed}_complete_{n_complete}.csv"
            if path.exists():
                merged = pd.read_csv(path, keep_default_na=False, na_values=[""])
                _check(merged, seed, n_complete, counts)
            else:
                start = time.monotonic()
                simulated = env["simulate_plasma_missingness"](ro.IntVector(counts), seed, n_complete)
                observed = simulated.rx2("observed")
                if list(observed.dim) != [N_SUBJECT, N_FEATURE]:
                    raise ValueError("R simulation did not match the required dimensions")
                meta = _frame(ro, simulated.rx2("truth"))
                native = _frame(ro, env["native_metabimpute_classify"](observed, seed + 100000, True))
                native["method"] = native.gof_method.map(METHODS)
                merged = native.merge(meta, on="feature", validate="many_to_one")
                merged = merged.assign(seed=seed, test_seed=seed + 100000, n_complete=n_complete)
                _check(merged, seed, n_complete, counts)
                _csv(merged, path)
                print(f"Seed {seed}, {n_complete} complete features: {time.monotonic()-start:.1f} s",
                      flush=True)
            checkpoint_rows.append(merged)
            counts_by_feature = merged.loc[merged.method.eq("KS"), "missing_count"]
            design.append({"seed": seed, "n_subject": N_SUBJECT, "n_feature": N_FEATURE,
                           "n_complete": int(counts_by_feature.eq(0).sum()),
                           "n_missing_features": int(counts_by_feature.gt(0).sum()),
                           "n_missing_cells": int(counts_by_feature.sum()),
                           "matrix_missingness": counts_by_feature.sum() / (N_SUBJECT * N_FEATURE)})
        target_profile = ["feature", "true_label", "missing_count", "missing_rows", "mar_driver"]
        reference = checkpoint_rows[0].loc[lambda d: d.is_target & d.method.eq("KS"), target_profile]
        for item in checkpoint_rows[1:]:
            peer = item.loc[item.is_target & item.method.eq("KS"), target_profile]
            pd.testing.assert_frame_equal(reference.reset_index(drop=True), peer.reset_index(drop=True))
        results.extend(checkpoint_rows)
    records = pd.concat(results, ignore_index=True)
    _csv(records, output / "feature_classification.csv")
    _csv(pd.DataFrame(design), output / "simulation_design.csv")
    _summarize(records, output)
    (output / "provenance.json").write_text(json.dumps({
        "runtime": runtime, "batch_subject_sizes": [132, 133, 133], "seeds": list(seeds),
        "complete_feature_levels": list(levels), "primary_complete_feature_count": COMPLETE[0],
        "simulation_input_scale": "positive intensity",
        "amputation": {
            "target_counts": "empirical missing-cell counts used exactly once per matrix",
            "target_assignment": "MCAR, MAR and MNAR randomized within successive count triplets",
            "target_masks": "mice::ampute on log2 intensity, rejection sampled to match each count exactly",
            "MCAR": "intensity-independent", "MAR": "depends on one completely observed driver",
            "MNAR": "higher probability of masking lower values of the target itself",
            "background_masks": "uniform random rows, nested across conditions, counts sampled from input profile",
        },
        "classifier_input": "all 398 simulated study samples and all 376 simulated features",
        "correlation_screen": {"method": "pearson", "alpha": .05},
        "bh_alpha": .05,
        "corr_p_optimization": "vectorized confidence interval row names only",
        "labels": {"MCAR": "missing feature not selected by shared correlation prescreen",
                   "MAR": "BH-adjusted goodness-of-fit p <= 0.05",
                   "MNAR": "BH-adjusted p > 0.05 or native high-missingness rule",
                   "Excluded": "missing fraction rounded to two decimals is at least 0.8",
                   "Rounded complete": "positive missing fraction rounded to zero, with original NONE label",
                   "Unavailable": "no evaluable result"},
    }, indent=2), encoding="utf-8")


def run_plasma_diagnostics(run, *, seeds=SEEDS, levels=COMPLETE):
    """Run or replay the original R package on paired 398-by-376 simulations."""
    seeds = tuple(int(seed) for seed in seeds)
    levels = tuple(int(level) for level in levels)
    if not seeds or len(set(seeds)) != len(seeds) or len(set(levels)) != len(levels) or levels[:1] != COMPLETE[:1]:
        raise ValueError("Use distinct seeds and complete-feature counts, beginning with the matched profile")
    profile = pd.read_csv(PROFILE)
    counts = profile["n_missing"].astype(int).tolist()
    if len(counts) != 100 or not all(0 < count < N_SUBJECT for count in counts) or sum(counts) != 13655:
        raise ValueError("Plasma missingness input does not match the 100-feature diagnostic entry profile")
    ro, env, runtime = _r_session()
    paths = [Path(__file__), PROFILE, PROFILE.with_suffix(".json"), SCRIPTS / "simulate_plasma_missingness.R",
             SCRIPTS / "metabimpute_native.R"]
    identity = task_identity(paths, core=False, settings={
        "seeds": seeds, "complete_feature_levels": levels, "runtime": runtime})
    return run.task(
        SECTION.name, "native_plasma_missingness", identity=identity,
        produce=partial(_produce, ro=ro, env=env, counts=counts, seeds=seeds, levels=levels, runtime=runtime),
        required=("feature_classification.csv", "simulation_design.csv", "confusion_by_seed.csv",
                  "confusion_pooled.csv", "coverage_by_seed.csv", "label_sources_by_seed.csv",
                  "paired_target_labels.csv", "pair_agreement_by_seed.csv", "paired_label_crosstab.csv",
                  "background_label_sensitivity.csv", "provenance.json"),
    )
