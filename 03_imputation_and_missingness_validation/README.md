# Missingness diagnostics and imputation validation

This section addresses two distinct questions. First, do the KS and Cucconi procedures produce reproducible diagnostic annotations under controlled MAR, MNAR and MCAR-like simulations? Second, does route-aware imputation selection recover independently masked values across missingness mechanisms and mask proportions? The diagnostic labels and recovery experiment are reported separately. A diagnostic label is evidence used for routing, not a ground-truth classification claim.

## Inputs and deposited evidence

The default notebook reads registered simulation tables, outer-mask coordinates, predictions, observed-data summaries and the MTBLS694 dilution table. It does not fit models or download data.

| Evidence group | Input and design | Main output |
|---|---|---|
| Native diagnostics | Three-batch plasma missing-count profile, 398 study samples and 376 features; 15 scenarios from three backgrounds and five seeds | KS and Cucconi labels, coverage and p-value parity |
| Outer-mask recovery | Two matrices × three mechanisms × three nominal baseline rates; separate 5% outer mask, eight inner mask ratios and five seeds | Selected-method frequencies, log₂(x + 1)-scale NRMSE and unresolved-cell counts |
| Observed-data checks | ST001443, Krutkin and MTBLS694 dilution data | Feature retention, unresolved cells and detection across dilution |

## What each experiment tests

| Task | Question | Interpretation |
|---|---|---|
| native | Do diagnostic paths respond reproducibly to controlled missingness scenarios? | Disagreement is diagnostic disagreement. It does not establish the true mechanism for measured features. |
| parity | Does Python reproduce the R annotations? | Matching labels, prescreen flags, coverage and p-values support implementation agreement. |
| probes | Does method selection remain stable while independently masked truth is known? | Outer truth evaluates recovery. Inner masks select a method. |
| observed | What happens to measured features and unresolved cells? | These are operational checks of retention and delivery, not proof that unobserved values are biologically correct. |
| dilution | How does detection vary across dilution levels? | The denominator is all feature–injection pairs at each dilution; zeros and missing values are counted separately. |

## Main deposited results

The matched simulation background contains 276 complete and 100 incomplete features. Five seeds contribute 500 target instances per diagnostic path. Among the 269 targets for which both tests returned labels, 54 decisions disagree. This supports treating KS and Cucconi outputs as routing annotations rather than an unquestioned classification target. Python reproduced R labels, prescreen flags, coverage and raw and adjusted p-values for all 5,640 feature instances per diagnostic path and all 1,500 target instances.

The independent outer-mask experiment summarizes 720 nonzero-mask selections. KNN is selected in 654 of 720 cases (90.8%) and is the modal method at each inner mask ratio. NRMSE is normalized by the range of frozen outer truth on the log₂(x + 1) scale. The 108 zero-mask baselines are excluded from selection counts because they contain no recovery challenge.

For ST001443, all deposited branches resolve 227,205 input missing cells without changing the 739-feature set. Krutkin begins with 32,675 missing cells across 4,244 features. The support-aware branch selects LLS in the two-seed check and retains 4,230 features, while fixed KNN retains 4,244. Feature exclusion and fallback delivery remain separately counted. The MTBLS694 summary covers 20,733 features and 92 dilution injections, with positive peak areas, zeros and missing values reported separately. The positive fraction is 94.7% at 1% dilution and 99.8% at 100% dilution.

## Reproduce the deposited report

Open [`validate_imputation.ipynb`](validate_imputation.ipynb) in the `metaboqc` kernel and run all cells. With `PIMQC_VALIDATION_RUNS` unset, it reads and verifies the deposited runs `verify-plasma-1225a`, `verify-probes-1225a`, and `verify-observed-1225a` under `outputs/`. It rebuilds the report tables and inline panels from those files. It does not fit models or download data.

To refresh this notebook along with the other manuscript-facing reports, run from the repository root:

```powershell
python replay_supplementary.py --execute --only M --status .runs/missingness-report.json
```

The input, mask, prediction, and result checksums are verified before the report is produced. The task-specific run folders and their experiment manifests provide the provenance for the deposited results. `outputs/current/` is not used in this section.

## Recompute selected experiments

Recomputation is optional and writes new outputs under `03_imputation_and_missingness_validation/outputs/<run_id>/`. It does not replace the deposited run folders. Run the commands below from the repository root, with unique run IDs:

```powershell
python 03_imputation_and_missingness_validation/scripts/refit_validation.py validation-plasma-01 native parity
python 03_imputation_and_missingness_validation/scripts/refit_validation.py validation-probes-01 probes dilution --jobs 4
python 03_imputation_and_missingness_validation/scripts/refit_validation.py validation-observed-01 observed --jobs 4
```

The `parity` task requires the `native` task to have completed under the same run ID. The notebook can read a new set of results by setting `PIMQC_VALIDATION_RUNS` to three comma-separated IDs in plasma, probes, and observed-data order. For example, use `validation-plasma-01,validation-probes-01,validation-observed-01` only after all three corresponding tasks have completed.

Source-level recomputation requires the project Python environment, R 4.5.2, `rpy2`, and the R packages used by the included MetabImpute scripts. The `native` and `parity` tasks compare the Python and R diagnostic paths. The `probes` task runs the independent masked-recovery experiment. The `observed` task recomputes the observed-data imputation checks, and `dilution` rebuilds the MTBLS694 dilution analysis. If a task fails, keep its run directory for diagnosis and use a fresh ID for a retry.

