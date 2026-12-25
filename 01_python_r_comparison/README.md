# Python/R implementation comparison

This section evaluates cross-language agreement, run-to-run variability, imputation recovery on deliberately hidden values, and runtime. It contains a report-only route using the deposited benchmark and a separate route that refits the methods.

## Reproduce Figure 3 and Table S5 from deposited results

Open [`compare_stage_backends.ipynb`](compare_stage_backends.ipynb) with the `metaboqc` kernel and run all cells. The first code cell sets `RUN_ID = "current"`, which reads the deposited paired Python/R outputs and timing records under [`outputs/current/`](outputs/current/) and rebuilds the figure panels and summary tables. This report-only path does not fit models or change the deposited timings.

The inputs and stage handoff are recorded in [`inputs/input_manifest.json`](inputs/input_manifest.json). Correction, imputation, and normalization use their documented stage-specific input tables. The report distinguishes agreement at original missing positions from recovery at values hidden for evaluation. Original missing values have no known truth and are not treated as prediction errors.

To refresh this report together with the other manuscript-facing notebooks, run from the repository root:

```powershell
python replay_supplementary.py --execute --only B --status .runs/python-r-report.json
```

The replay executes the report notebook in a fresh `metaboqc` kernel and updates its saved inline outputs. It uses the deposited fit results.

## Run a new benchmark

The benchmark script creates an isolated run beneath `outputs/<run_id>/`. Use a fresh ID for each attempt. From the repository root, first run the small smoke check:

```powershell
python 01_python_r_comparison/scripts/recompute_backend_benchmark.py --run-id check-qr-01 --smoke --jobs 1
```

This fits one QRILC recovery pair at seed 123. It checks the shared coordinates, held-out truths, predictions, and output hashes. It is a smoke check for one pair, not validation of the full benchmark.

The full command refits 95 Python/R pairs across correction, imputation, and normalization, performs seven upstream correction checks, and writes publication summaries:

```powershell
python 01_python_r_comparison/scripts/recompute_backend_benchmark.py --run-id benchmark-01 --full --jobs 8
```

Run the full benchmark on a machine with the project Python environment, R, `rpy2`, the R packages listed in `scripts/stage_fit_runtime.py` and `scripts/stage_backend_comparison.py`, and an installed `statTarget` release that provides `REGfit`. Set `PIMQC_R_LIBS` when the required packages are in a non-default R library. Eight workers are requested by the example. The runner records the effective worker budget, package versions, methods, seeds, and timings. Avoid concurrent intensive fits when comparing runtime.

The full run includes five paired seeds in the order 123, 37, 307, 601, and 911. A failed run preserves its status and partial outputs. Use a new run ID after resolving a failure. The fitting command does not create figures or formatted workbooks. Reopen the report notebook with the new run's publication outputs only after confirming the run completed successfully.

## Inputs, support, and interpretation

The benchmark runner validates the three tutorial-stage tables and configurations against the handoff manifest, copies them into the new run, and generates five recovery masks locally. It does not alter the deposited source tables or masks. Optional `--inputs` and `--annotations` arguments select another registered stage handoff and its matching serialized datasets.

Correction comparisons use common positive, measured study and QC positions for each method. Coverage therefore varies by method. For imputation, agreement at original gaps and accuracy on deliberately masked observations answer different questions. Recovery NRMSE is calculated on the log₂(1 + x) scale and normalized by the range of hidden truth. Runtime summaries use paired Python/R timings and include a 95% interval across the paired log ratios.

A completed full run contains `stage_backend_comparison/`, `upstream_kernel_agreement/`, and `publication/`. To render its results, edit `RUN_ID` in the first code cell of `compare_stage_backends.ipynb` to the exact run ID, such as `benchmark-01`, then run all cells. The default remains `current`. The notebook checks that the selected directory contains the publication summary before loading it. A smoke run cannot be selected for the report because it does not produce publication summaries.
