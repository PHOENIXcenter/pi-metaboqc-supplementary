# Internal-standard validation

This section tests whether correction and normalization preserve or improve measurements of five isotope-labelled internal standards. It is a targeted validation and complements the feature-wide QC assessment. The two experiments use distinct estimands and are reported separately.

## Inputs and estimands

The correction experiment uses three-batch plasma intensities, metadata and paired TOML configuration. Each target standard is corrected while the other four standards provide the RUV-III factor. A target-intensity mutation test checks whether study-sample values influence its correction. The cubic-spline comparator is calibrated with pooled QCs. Per-standard endpoints summarize study-sample dispersion, pooled-QC dispersion, batch offset and residual injection-order correlation.

The normalization experiment uses 250 quality-filtered features and 44 measured QC injections before imputation. Five folds distribute QCs within each batch. The five standards are excluded from scaling, leaving 245 donor features. Each held-out log₂ standard intensity is compared with its training-QC median. RMSE, absolute mean bias and median absolute error describe repeatability conditional on upstream correction and measured standards.

## Reading the results

The single-worker verification reproduced all nine analytical CSV files byte for byte. PQN lowered the standard-specific RMSE for four of five standards relative to log-only normalization. However, the median of the five RMSE values rose from 0.0512 to 0.0526 because Phenylalanine-d5 increased; the aggregate table therefore does not show an across-standard median RMSE improvement. This distinction preserves the standard-specific pattern without overstating a pooled advantage. Absolute standard concentrations are unavailable; these analyses evaluate repeatability and bias rather than recovery of a certified concentration.

## Reproduce the deposited tables

Open [`validate_heldout_internal_standards.ipynb`](validate_heldout_internal_standards.ipynb) with the `metaboqc` kernel and run all cells. The default `RUN_MODE = "read_only"` reads the checked records under `outputs/current/`, reconstructs the summary tables, and verifies the recorded hashes. It does not refit correction or normalization models.

To refresh this notebook through the repository-wide report runner, run from the repository root:

```powershell
python replay_supplementary.py --execute --only H --status .runs/internal-standard-report.json
```

## Optional recomputation

To recompute both the correction and normalization holdout experiments, change the notebook's `RUN_MODE` to `"recompute"`, set `RUN_ID` to a new unused name, and leave `N_JOBS = 1` for the recorded single-worker comparison. Run the notebook from top to bottom. The two experiments write into a new directory under `outputs/<run_id>/`, record their input and output hashes, settings, and elapsed time, and do not replace `outputs/current/`.

This path requires the project Python environment and the correction and normalization dependencies used by `scripts/internal_standard_study.py`. The correction experiment evaluates the five standards with leave-one-standard-out RUV-III controls and a cubic-spline comparator. The normalization experiment evaluates measured held-out QCs after upstream correction. It assesses repeatability and bias, not recovery of certified absolute concentrations.
