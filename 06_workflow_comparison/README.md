# Four-workflow comparison

## Reproduce Figure 4 and Tables S7–S8

Open [the report](summarize_workflow_comparison.ipynb) in the `metaboqc` kernel and run all cells to regenerate Figure 4, Tables S7–S8, and the sensitivity checks in Supporting Information, Section S9. The report computes the summaries from supplied matrices and fitted results, then renders the figure panels inline. It does not fit the four workflows.

All four workflows started from 376 features, 44 pooled QC injections, 398 study samples and 24 blanks across three batches. **Figure 4A** compares the end products. π-MetaboQC and pmp had the two lowest median QC-RSDs (3.94% and 4.69%, respectively). pmp had the lower median D-ratio (5.19% compared with 6.36%).

**Figure 4B** tests the correction models on QC injections withheld from fitting. Relative to the raw data, median QC-RSD fell in every batch for π-MetaboQC with TIGER and rose in every batch for pmp with QC-RSC. Both workflows improved pooled QC-RSD. The pooled statistic also captures differences in batch means, so a reduction in those differences can mask increased variation within batches.

**Figure 4C** tests whether this pattern persists when all methods use the same features and QC positions within π-MetaboQC. Full fits lowered median QC-RSD for all three methods in every batch. Only TIGER and SERRF retained that improvement in every batch on held-out QCs. The [summary table](outputs/current/full_workflow_comparison-demo/figure4/Fig4_Summary.csv) gives each distribution’s median and quartiles. The [matched positions](outputs/current/full_workflow_comparison-demo/figure4/Fig4_QC_Support.csv.gz) identify which observations entered panels B and C.

To refresh this report from the repository root, run:

```powershell
python replay_supplementary.py --execute --only G --status .runs/workflow-report.json
```

The report's default `RUN_NAME = None` selects the deposited run under `outputs/current/full_workflow_comparison-demo/`. It verifies the shared matrices, QC folds, portable predictions, and fit evidence before calculating the figure and table endpoints. The saved [`outputs/portable/`](outputs/portable/) files include the linear normalized π-MetaboQC matrix, full and out-of-fold predictions, evaluation masks, and per-feature evidence. The report-only path does not require R, PCPFM, or local model checkpoints.

## Verify the deposited workflow products

Leave `RUN_NAME = None` in all three notebooks. The report reads the shared intensities, metadata, QC folds and fitted workflow products under `outputs/current/full_workflow_comparison-demo/`. Additional π-MetaboQC data are stored in [outputs/portable](outputs/portable), including the linear normalized matrix with QC injections, full and out-of-fold (OOF) predictions, evaluation masks and per-feature evidence. File checksums tie these tables to the prepared inputs and the original worker status. The report requires neither R nor local model checkpoints.

The [primary notebook](run_metaboqc_notame_pmp_workflows.ipynb) verifies the saved matrices and displays sample counts, shared folds, and selected methods. The [PCPFM notebook](run_pcpfm_py312_workflow.ipynb) verifies its Python 3.12 environment and the same deposited workflow products. Both notebooks have `RUN_NAME = None` by default and therefore check existing results without fitting.

## Dependencies for independent fits

Use `Rscript` with `this.path` installed to run [install_notame.R](environment/install_notame.R) and [install_pmp.R](environment/install_pmp.R) from this section. Set `PIMQC_R_LIBS` to the installed R library if it is outside the default search path. Local package libraries and model checkpoints are excluded from the reporting files.

## Fit a separate run

Choose an unused folder name such as `plasma-01`. The full run fits the workflows in the first two notebooks and then summarizes them. It requires registered `metaboqc` and `pcpfm_py312` kernels, the π-MetaboQC checkout, R with `pmp` 1.26.0 and `notame` 1.4.0, and PCPFM 1.1.3 with SciPy 1.13.1. Install the R dependencies using the scripts in [`environment/`](environment/) and set `PIMQC_R_LIBS` if needed. Outputs are written under `outputs/runs/plasma-01/`.

1. Run [π-MetaboQC, pmp and notame](run_metaboqc_notame_pmp_workflows.ipynb) in the metaboqc kernel with π-MetaboQC and the R environments for pmp 1.26.0 and notame 1.4.0. This prepares the shared data, fits the primary workflows and exports portable tables from the trusted checkpoints it just created. It refuses to overwrite a nonempty folder.
2. Run [PCPFM](run_pcpfm_py312_workflow.ipynb) in the pcpfm_py312 kernel with PCPFM 1.1.3 and SciPy 1.13.1. It accepts only a prepared run where the other three workflows passed verification and PCPFM is still deferred. See [environment](environment/) for setup files.
3. Run [the report](summarize_workflow_comparison.ipynb) in the metaboqc kernel. For the numeric tables and paired feature-bootstrap intervals, the optional command `python scripts/build_fig4.py outputs/runs/plasma-01 outputs/runs/plasma-01/tables` writes to a new directory.

### Run all three notebooks from the command line

From `06_workflow_comparison/`, use Python with `nbformat`, `nbclient`, and both Jupyter kernels registered. Choose a name that has never been used under `outputs/runs/`.

```shell
python scripts/run_independent_workflows.py --run-name plasma-01 --dry-run
python scripts/run_independent_workflows.py --run-name plasma-01 --execute
```

The dry run checks input paths, kernel registrations, notebook syntax, and `RUN_NAME` assignments without starting kernels or creating a run. Only `--execute` starts fitting. It runs in-memory notebook copies in sequence, each in a fresh kernel. Completed notebooks and any partial notebook from a failed step are saved under `outputs/runs/plasma-01/notebooks/`. The submitted notebooks keep their deposited report outputs. An error stops the sequence. Preserve the partial run for diagnosis and use a different name for a retry.

## Endpoints and denominators

- **Figure 4A · Workflow endpoints.** Each workflow contributes the same retained features to its raw and endpoint distributions (250 for π-MetaboQC, 294 for pmp, 206 for notame and 271 for PCPFM). QC-RSD and D-ratio use the last linear matrix containing QC and study observations. This is after PQN normalization for π-MetaboQC, after PQN and KNN imputation for pmp, before study-only imputation for notame, and after ComBat for PCPFM. Sample-RSD uses the final linear study matrix. The D-ratio (%) is 100 × SD(QC) / √[SD(QC)² + SD(Study)²]. Only positive, finite observations contribute. Distributions summarize each workflow's retained features and are not matched feature-by-feature across tools.
- **Figure 4B · Held-out correction QC.** Raw and OOF QC-RSD are calculated at matching QC positions within a workflow. At least three matched QC observations per batch were available for 247 of the 250 retained π-MetaboQC features and 287 of the 294 retained pmp features. The OOF table includes full-fit values for context. The external evaluation script repeats pmp filtering and QC-RSC fitting within each fold.
- **Figure 4C · Common-support correction methods.** TIGER, SERRF and QC-RSC are compared on 338 common features and 14,765 matched feature–QC positions. It shows a raw reference plus full-fit and OOF results. In panels B and C, the pooled result concatenates eligible QC injections across batches before calculating each feature's QC-RSD. A pooled value can change when batch means differ, even if the within-batch distribution moves in the opposite direction.
- **Table S7 · Documented capabilities.** [Sixteen items](inputs/Table_S7.csv) describe the software versions reviewed. The external pmp holdout in Figure 4B is not counted as a pmp built-in capability.
- **Table S8 · Study-sample structure and batch association.** [The saved result table](outputs/portable/Table_S8.csv) is derived from the four final linear study matrices. It pairs rank-distance correlation against raw samples with a separate batch-association analysis. The ρ interval uses a ten-block feature jackknife (seed 82000). Batch R² intervals use 2,000 feature resamples. The pseudo-F test uses 999 label permutations, with seeds 83000–83003 in workflow order.
- **SI Section S9 · Between-batch sensitivity.** One diagnostic reports the between-batch share of QC variance across the Figure 4C common support. A second checks TIGER full-fit/OOF agreement with and without batch centers on TIGER's informative features. These checks describe interpretation of pooled QC results and do not change AUTO scores.

π-MetaboQC retains blanks through correction for its native post-correction feature filter. pmp and notame filter blanks before drift correction. PCPFM performs its native blank filter, removes blank injections and then runs linear-scale preprocessing and ComBat.
