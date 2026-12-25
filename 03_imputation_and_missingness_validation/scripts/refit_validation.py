"""Recompute selected experiments from source data into a separate run."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

SECTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SECTION.parent))
from study_runtime.execution import StudyRun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id", help="Unique directory under outputs, never current")
    p.add_argument("tasks", nargs="+", choices=["native", "parity", "probes", "observed", "dilution"])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    run = StudyRun("recompute", a.run_id)
    target = SECTION / "outputs" / run.run_id
    if run.run_id.lower() in {"current", "plasma_matched_native", "python_metabimpute_parity"}:
        p.error("Choose a fresh verification run, separate from released results.")
    if len(a.tasks) != len(set(a.tasks)) or a.jobs < 1:
        p.error("Use distinct tasks and a positive worker count.")
    paths = {"native": "native_plasma_missingness", "parity": "python_metabimpute_parity",
             "probes": "independent_mask_recovery", "observed": "observed_imputation_ablation",
             "dilution": "mtbls694_dilution"}
    for t in a.tasks:
        if (target / paths[t]).exists():
            raise FileExistsError(f"{t} already exists in {target}. Choose a new run ID.")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SECTION.parent), os.getenv("PYTHONPATH"))))
    from validation_studies import run_probes, run_observed, run_dilution
    from plasma_missingness_study import run_plasma_diagnostics
    for task in a.tasks:
        if task == "native":
            run_plasma_diagnostics(run)
        elif task == "parity":
            source = target / paths["native"] / "scenarios"
            if len(list(source.glob("seed_*.csv"))) != 15:
                raise ValueError("Run all 15 native scenarios first.")
            subprocess.run([sys.executable, str(SECTION / "scripts/check_python_metabimpute_parity.py"),
                            "--native", str(source), "--output", str(target / paths["parity"])],
                           cwd=SECTION.parent, check=True)
        elif task == "probes":
            run_probes(run, workers=a.jobs)
        elif task == "observed":
            run_observed(run, workers=a.jobs)
        else:
            run_dilution(run)
        print("Completed", task, target / paths[task], flush=True)


if __name__ == "__main__":
    main()
