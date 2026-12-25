# pi-metaboqc-supplementary

Reproducible analyses and supporting results for [π-MetaboQC](https://github.com/PHOENIXcenter/pi-metaboqc). This repository contains the prepared intermediate data, provenance records, analysis scripts, and notebooks used to generate the figures and tables.

## Reproduce the deposited figures and tables

The quickest reproduction path uses the prepared intermediate data and fitted results distributed in this repository. It recalculates report statistics, rebuilds tables, and renders figures inline in the notebooks. It does not refit the underlying correction, imputation, or normalization models.

### 1. Prepare the Python environment

Use the `metaboqc` environment with the project core package and the dependencies listed here. The example assumes the supplementary and core repositories are adjacent. Install the core checkout used for this analysis, then register the notebook kernel.

```powershell
conda activate metaboqc
python -m pip install -e ../pi-metaboqc
python -m pip install -r requirements.txt
python -m ipykernel install --user --name metaboqc --display-name "Python (metaboqc)"
```

The notebooks in `06_workflow_comparison` also include a verification notebook for PCPFM. It uses the separate `pcpfm_py312` kernel and the environment files in [`06_workflow_comparison/environment/`](06_workflow_comparison/environment/). The summary notebook that draws Figure 4 uses `metaboqc` and the already prepared PCPFM result.

### 2. Run all reporting notebooks

From the repository root, run:

```powershell
python replay_supplementary.py --execute --status .runs/replay.json
```

This executes the 11 reporting notebooks in fresh kernels, recalculates reported summaries, and refreshes 36 inline figure panels. The notebook code cells are run in order. The saved notebooks contain the corresponding figures and tables as outputs. A progress record is written after each notebook to `.runs/replay.json`.

To run only notebooks that produce the primary figures and selected supporting figures, use:

```powershell
python replay_supplementary.py --execute --only P M B G --status .runs/figures.json
```

To check notebook structure and saved panel outputs without executing cells, use:

```powershell
python replay_supplementary.py --check-only --status .runs/check.json
```

### 3. What the reporting notebooks read and regenerate

Each case notebook reads its section's deposited intermediate data and rebuilds the corresponding summaries and inline plots. The intermediates include prepared feature tables, metadata, fitted matrices or predictions, evaluation masks, and feature-level evidence. They are documented with checksums or run manifests where applicable.

| Notebook | Deposited inputs it reads | Results it rebuilds |
|---|---|---|
| [`07_upstream_compatibility/inspect_upstream_exports.ipynb`](07_upstream_compatibility/inspect_upstream_exports.ipynb) | Four prepared exports and saved import-check records | Input identity and compatibility summaries |
| [`02_case_studies/reproduce_plasma_stages.ipynb`](02_case_studies/reproduce_plasma_stages.ipynb) | Tutorial stage records, fitted outputs, scorecards, weight-grid results, and masking records | Plasma workflow panels, AUTO score summaries, sensitivity plots, and quality-assessment panels |
| [`03_imputation_and_missingness_validation/validate_imputation.ipynb`](03_imputation_and_missingness_validation/validate_imputation.ipynb) | Simulation tables, masks, predictions, observed-data summaries, and dilution records | Missingness diagnostic, recovery, observed-data, and dilution panels |
| [`05_internal_standard_validation/validate_heldout_internal_standards.ipynb`](05_internal_standard_validation/validate_heldout_internal_standards.ipynb) | Deposited standard-specific correction and normalization records | Supporting tables for the internal-standard checks |
| [`01_python_r_comparison/compare_stage_backends.ipynb`](01_python_r_comparison/compare_stage_backends.ipynb) | Paired Python/R outputs, seed-pair distances, recovery predictions, and timing records | Figure 3 panels and implementation-comparison tables |
| [`06_workflow_comparison/summarize_workflow_comparison.ipynb`](06_workflow_comparison/summarize_workflow_comparison.ipynb) | Shared workflow matrices, QC folds, portable predictions, and evidence tables | Figure 4, Tables S7–S8, and pooled-batch sensitivity summaries |
| [`04_st002251_reanalysis/reanalyze_st002251_features.ipynb`](04_st002251_reanalysis/reanalyze_st002251_features.ipynb) | Deposited ST002251 ion-mode matrices, feature records, and publication mappings | Feature-level reanalysis figures and tables |
| [`02_case_studies/summarize_case_studies.ipynb`](02_case_studies/summarize_case_studies.ipynb) | The three-batch tutorial and four released external-run summaries plus two ST002251 modes | Table S9 summaries across seven inputs from six studies |

The reporting route is intended for readers who want to reproduce the manuscript-facing calculations and visualizations from the deposited analysis results. It is the recommended first route for reviewers because computationally expensive model fits are not required.

## Refit models from prepared inputs

The repository also contains scripts and notebooks for independent refits. Refitting is a separate, more computationally demanding route. It can require R and method-specific packages, additional kernels, and access to the core `pi-metaboqc` checkout. New results are written under new run IDs so the deposited results are retained.

### Three-batch tutorial

Run the isolated tutorial from the repository root. It requires the sibling `pi-metaboqc` checkout unless its location is supplied to the runner.

```powershell
python run_tutorial_isolated.py tutorial-01
```

The tutorial regenerates stage fits and outputs before downstream checks. After the tutorial completes, the optional boundary-anchor experiment can be run with:

```powershell
python 02_case_studies/scripts/refit_boundary_anchors.py --run-id anchors-01 --tutorial-root .runs/tutorial-01/tutorial/tutorial_output
```

### Stage implementation benchmark

The full Python/R comparison fits 95 paired tasks across methods, stages, and seeds. It requires the configured Python core, R, `rpy2`, and method packages. The run records timings and takes substantially longer than replaying the submitted results. Follow the detailed steps in [`01_python_r_comparison/README.md`](01_python_r_comparison/README.md).

### External case-study workflows

The seven inputs cover six studies. For four external datasets, prepared feature tables and metadata are supplied in [`data/processed/`](data/processed/), and the submitted fitted evidence is supplied under `02_case_studies/outputs/summary/cases/`. This lets the reporting notebook summarize all seven inputs without rerunning those fits.

If independently refitting those external workflows, use [`02_case_studies/scripts/refit_external.py`](02_case_studies/scripts/refit_external.py) with a new run ID. Fit the datasets one at a time and run WaveICA last. The WaveICA data contain 6,402 features across 729 injections, and its model fit is the most time-consuming case-study step. Allow a long run and avoid running it concurrently with other intensive benchmarks. The released WaveICA intermediate evidence is already available, so refitting it is unnecessary for regenerating Table S9 and its supporting summaries.

Conversion from original source formats is another separate step. It requires the source files and, for some cases, R packages. Follow the conversion and external-refit instructions in [`02_case_studies/README.md`](02_case_studies/README.md).

### Workflow comparison and other validation refits

Independent full-workflow fits in Section 06 require the `metaboqc` and `pcpfm_py312` kernels and R installations for pmp and notame. The submitted Figure 4 can be regenerated from the supplied portable matrices and fitted results without those refits. See [`06_workflow_comparison/README.md`](06_workflow_comparison/README.md) for the separate fresh-run sequence.

The imputation validation, internal-standard checks, ST002251 downstream analysis, and upstream import checks also have optional recomputation paths. Each section README specifies its inputs, dependencies, output location, and whether the recomputation refits a model or only rebuilds summaries.

## Repository layout

| Section | Purpose |
|---|---|
| `01_python_r_comparison/` | Cross-language implementation comparisons and seed variability |
| `02_case_studies/` | Tutorial-stage reporting and the seven-input case-study summary |
| `03_imputation_and_missingness_validation/` | Missingness diagnostics and imputation recovery experiments |
| `04_st002251_reanalysis/` | Feature-level reanalysis of the two ST002251 ion modes |
| `05_internal_standard_validation/` | Validation using five isotope-labelled internal standards |
| `06_workflow_comparison/` | Full-workflow comparison, Figure 4, and supporting tables |
| `07_upstream_compatibility/` | Import checks for upstream peak-table exports |
| `data/processed/` | Prepared source matrices and metadata for external case studies |
| `study_runtime/` | Shared input, run, and output verification utilities |

## Data sources and reuse

The section-specific READMEs document the source datasets, transformations, and checksums. Third-party datasets and software retain their original terms. Cite the source publication when reusing data or analyses. Repository code and documentation use the [MIT License](LICENSE).
