"""Run or replay imputation and missingness validation studies."""
from functools import partial
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from study_runtime.execution import resolve_workers, task_identity

HERE = Path(__file__).resolve().parent
SECTION = HERE.parent
ROOT = SECTION.parent


def _identity(scripts, inputs=(), **settings):
    return task_identity([*(HERE / name for name in scripts), *inputs], settings=settings)


def _three_batch(*, required_outputs):
    scripts = ROOT / "02_case_studies/scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_cohort_qc import ensure_case
    return ensure_case("pi-metaboqc", required_outputs=required_outputs)


def run_probes(run, *, workers=None):
    from imputation_experiments import independent_probe
    workers = resolve_workers(workers)
    identity = _identity(("imputation_experiments.py", "imputation_evaluation.py", "probe_checks.py",
                          "independent_probe_recovery.py", "simulate_missingness.R", "simulate_independent_probes.R"),
                         outer_probe_fraction=0.05, workers=workers)
    return run.task(SECTION.name, "independent_mask_recovery", identity=identity,
                    produce=partial(independent_probe, workers=workers),
                    required=("inner_selection.csv", "outer_recovery.csv", "selected_outer_recovery.csv",
                              "provenance.json", "selection_frequencies.csv"))


def run_observed(run, *, workers=None):
    from observed_imputation_ablation import fit_real, read_krutkin, read_st001443
    from pimqc import MetaboDataset
    workers = resolve_workers(workers)
    case = _three_batch(required_outputs=("pipeline_parameters.toml",))
    inputs = [case / "pipeline_parameters.toml", case / "pipeline_parameters.advanced.toml"]
    def branches(output):
        intensity, metadata, sources = read_krutkin()
        sources.to_csv(output / "krutkin_source_checksums.csv", index=False)
        studies = {"st001443": read_st001443(),
                   "krutkin": MetaboDataset.from_tables(intensity, metadata)}
        from pimqc.io import load_pipeline_config
        params = load_pipeline_config(case / "pipeline_parameters.toml")
        with threadpool_limits(limits=workers):
            rows = [row for name, dataset in studies.items()
                    for row in fit_real(name, dataset, str(output), params, resume=run.mode == "prefer_saved")]
        pd.DataFrame(rows).to_csv(output / "imputation_branch_summary.csv", index=False)
    identity = _identity(("validation_studies.py", "observed_imputation_ablation.py", "imputation_evaluation.py"),
                         inputs, workers=workers)
    observed = run.task(SECTION.name, "observed_imputation_ablation", identity=identity, produce=branches,
                        required=("imputation_branch_summary.csv", "st001443_mask_summary.csv",
                                  "krutkin_mask_summary.csv"))
    return observed


def run_dilution(run):
    from imputation_experiments import dilution_detection
    inputs = ROOT / "07_upstream_compatibility/inputs/xcms/mtbls694"
    dilution = run.task(SECTION.name, "mtbls694_dilution",
                        identity=task_identity([HERE / "imputation_experiments.py", *inputs.glob("*.csv"),
                                                inputs / "source.json"], core=False),
                        produce=dilution_detection,
                        required=("dilution_summary.csv", "source_and_counts.json", "feature_dilution_detection.csv.gz", "injections.csv"))
    return dilution

