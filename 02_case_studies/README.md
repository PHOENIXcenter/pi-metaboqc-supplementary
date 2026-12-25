# Three-batch plasma and external case studies

This section reports stage-level results for the three-batch plasma example and summarizes seven inputs from six studies. The two ST002251 ion modes are two inputs from one study. For external case-study results, the submitted intermediate evidence is included so that the manuscript-facing summary can be regenerated without fitting each workflow again.

## Reproduce the deposited results

Use the `metaboqc` Jupyter kernel and run the reporting notebooks in order. The default settings read the checked intermediate data and do not refit the models.

| Notebook | Inputs | What it recalculates or displays |
|---|---|---|
| [Reproduce plasma stages](reproduce_plasma_stages.ipynb) | Tutorial stage tables, fitted matrices and predictions, AUTO scorecards, weight-grid results, and mask-ratio records under `outputs/pi-metaboqc/` and `outputs/tutorial_sensitivity/` | Recalculates score summaries and sensitivity measures; displays the missingness, correction, filtering, imputation, normalization, and across-stage quality panels inline. It does not refit the tutorial models. |
| [Check study inputs](run_case_studies.ipynb) | Prepared matrices and metadata in [`data/processed/`](../data/processed/) and paired configuration files in `inputs/configs/` | Checks file hashes, feature and injection identity, and configuration pairs. With default settings, it does not fit a model. |
| [Summarize case studies](summarize_case_studies.ipynb) | Case summaries and feature-by-batch records under `outputs/summary/`, including the deposited WaveICA evidence | Recalculates feature-level endpoints and builds Tables S9A–S9D. It does not refit the external workflows. |

The case-study summary uses the submitted tutorial result, released results for notame, MetNormalizer, SERRF and WaveICA, and the two deposited ST002251 ion-mode results. It reads the evidence under `outputs/summary/cases/` and the shared tables under `outputs/summary/`. The WaveICA fitted evidence is already supplied there. The reporting notebook therefore does not need to run WaveICA to reproduce Table S9.

To refresh all reporting notebooks from the repository root, including the plasma and case-study reports, use:

```powershell
python replay_supplementary.py --execute --only P E S --status .runs/case-reports.json
```

The letters select the plasma report (`P`), input check (`E`) and case-study summary (`S`). For the full report-reproduction path, see the [repository README](../README.md#reproduce-the-deposited-figures-and-tables).

## Refit the three-batch tutorial

To create a new tutorial result from the core package rather than use the deposited intermediate files, run from the repository root:

```powershell
python run_tutorial_isolated.py tutorial-01
```

The runner expects a sibling checkout of `pi-metaboqc` unless its location is provided as an option. It creates a separate run directory under `.runs/`. The plasma report continues to use the deposited submitted records unless you explicitly configure an independent analysis.

The optional boundary-QC experiment refits correction after reserving each batch's first and last QC injections for training:

```powershell
python 02_case_studies/scripts/refit_boundary_anchors.py --run-id anchors-01 --tutorial-root .runs/tutorial-01/tutorial/tutorial_output
```

For an independent tutorial run, plasma diagnostics can be extracted from its report input using [`scripts/extract_plasma_diagnostics.py`](scripts/extract_plasma_diagnostics.py). The extraction records the source report hash and checksums of the QC observations used for verification.

## Refit the four external datasets

Prepared feature tables and metadata for the external cases are distributed under `data/processed/`. The supplied fit settings are paired TOML files in `inputs/configs/` and `data/processed/<case>/`. The refit script first checks the prepared inputs and settings, then writes each new result beneath `outputs/refits/<run_id>/cases/<case>/`. It does not replace the deposited reporting evidence.

Conversion from original source formats is optional for reproducing the submitted summary. If independently repeating conversion, follow the instructions in [`scripts/verify_conversion.py`](scripts/verify_conversion.py) and the source map below. Some conversions require R and packages including `this.path`, `Biobase` and `SummarizedExperiment`.

Refit the external datasets one at a time. WaveICA is deliberately listed last because its input is the largest case here, with 6,402 features across 729 injections, and its full workflow fit is the most computationally expensive. Allow a long uninterrupted run and avoid concurrent intensive jobs. Review its run status and manifest after completion before using its outputs.

```powershell
python 02_case_studies/scripts/refit_external.py external-01 --case notame --jobs 8
python 02_case_studies/scripts/refit_external.py external-01 --case MetNormalizer --jobs 8
python 02_case_studies/scripts/refit_external.py external-01 --case SERRF --jobs 8
python 02_case_studies/scripts/refit_external.py external-01 --case WaveICA --jobs 8
```

Use the same new run ID for each selected case. After all four complete, set `RUN_ID = "external-01"` in `summarize_case_studies.ipynb` to build an independent summary. The script requires all four external results for that run and will not fill missing cases from the deposited summary. Use a new run ID for a retry after a failed or partial fit.

## Input datasets and prepared matrices

Rows and injections below refer to the released source data before π-MetaboQC filtering. See [`inputs/prepared_tables.json`](inputs/prepared_tables.json) for checksums and mappings.

| Input | Source and preparation | Features × injections |
|---|---|---:|
| Three-batch plasma | Coded in-house example distributed with π-MetaboQC. | 376 × 466 |
| notame | `notame/toy_notame_set.rda`; extracts assay and injection metadata. | 80 × 50 |
| MetNormalizer | `sample.info.csv` and `data.csv`; removes mz/rt columns and aligns injection roles and order. | 1,351 × 177 |
| SERRF | `SERRF example dataset.xlsx`; reads the multirow header. | 268 × 1,287 |
| WaveICA | `Amide_data.rda`; maps zeros to missing values. | 6,402 × 729 |
| ST002251 ESI+ | Workbench files `ST002251_AN003677.txt` and `ST002251_AN003677_Results.txt`; excludes SRM1950 and QC-ddMS2 references. | 2,562 × 261 |
| ST002251 ESI− | Workbench files `ST002251_AN003678.txt` and `ST002251_AN003678_Results.txt`; applies the same reference exclusions. | 2,184 × 261 |

## Reading Table S9

- **A · Acquisition and missingness.** Sample missingness uses every source row and every study injection. Explicit zeros are counted separately.
- **B · Selection and retention.** Retention uses unique, nonempty feature identifiers after trimming. The table distinguishes source-row counts from unique features and reports selected stage methods and delivery coverage.
- **C · Paired precision.** Correction endpoints use the same positive, finite observations before and after correction for each eligible feature and batch. QC-RSD requires at least three paired QCs. D-ratio also requires at least three paired study samples. These are full-fit endpoints.
- **D · Injection order and between-batch variation.** Absolute Spearman correlation requires at least four paired QCs and variation in both intensity and order. Batch span is the range of median log₂ QC intensities across at least two eligible batches. Coverage is the fraction of eligible measured cells that received correction.
