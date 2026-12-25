# ST002251 feature-level reanalysis

## Purpose and scope

This analysis examines whether the feature-level processing decisions used for ST002251 preserve the published signal while improving pooled-QC precision. The positive and negative ion-mode matrices are treated as two inputs from one study. The analysis is downstream-only: it uses the delivered QC tables and corrected matrices, and does not refit the upstream QC models or perform enrichment analysis.

The notebook reproduces Figure S9 and Tables S10–S11. It reports which named peaks pass the blank-to-QC and QC-RSD filters in each ion mode, how the deposited significant annotations overlap with the π-MetaboQC output, whether published effect sizes and cohort conclusions are preserved, and which original features were removed, retained, or newly supported.

## Inputs and verification

Twenty released input and stage files are checked against the SHA-256 manifests in inputs/. The notebook uses the source feature annotations, published Table II and Table E4 mappings, deposited filtering records, stage records, and the delivered normalized matrices. Each ion mode contains 36 pooled QC injections and 214 participants, including 41 and 173 participants in the two reported groups. The high-dose inhaled corticosteroid subgroup contains 91 participants, split 36 and 55 across the groups.

Filtering is evaluated on 533 named peak records. The blank-to-QC criterion removes 23 records and the subsequent QC-RSD criterion removes 5 more, leaving 505 retained named records. Summaries distinguish peak records from annotation names because several peaks can map to one name.

## Reproduce the deposited analysis

Open [`reanalyze_st002251_features.ipynb`](reanalyze_st002251_features.ipynb) in the `metaboqc` kernel and run all cells. The notebook loads the checked records, rebuilds summary tables, and generates Figure S9 panels inline. The report-only path does not refit correction, imputation, or normalization models. It verifies that the reconstructed outputs agree with the deposited summaries under `outputs/current/`.

To refresh this notebook through the repository-wide report runner, run from the repository root:

```powershell
python replay_supplementary.py --execute --only F --status .runs/st002251-report.json
```

The report combines deposited feature filtering and stage records with the delivered normalized matrices and the supplied publication mappings. It does not perform enrichment analysis. The positive and negative ion modes are handled as two inputs from one study.

## Optional downstream refit

The separate `scripts/study.py` route reruns preparation and downstream statistical analysis from the supplied ST002251 source inputs, then writes a new result under `outputs/runs/<run_id>/`. It requires R and the packages called by `scripts/fit.R`. It does not overwrite `outputs/current/`.

From the repository root, select a new run ID:

```powershell
python 04_st002251_reanalysis/scripts/study.py st002251-check-01
```

This optional route fits the downstream analysis used for the feature-level comparison. It is separate from the default report notebook and does not refit the upstream π-MetaboQC QC models. If it fails, preserve the run folder for inspection and use another ID for a retry.

## Interpretation

For named peak records, the positive and negative modes have deposited median QC-RSD values of 14.04% and 22.15%, compared with 3.95% and 14.64% in the π-MetaboQC-normalized matrices. The overlap analysis counts an annotation name once when any retained peak is significant in either mode. In the main analysis, the deposited input contains 96 significant names and the π-MetaboQC output contains 99, with 37 names shared with Table II and 62 additional final names outside Table II. The published 40-name effect-size comparison remains highly concordant: Spearman ρ is 0.9996 for the deposited input and 0.9819 after processing, and all 40 names retain the published effect direction.

Table S11 separates feature records into four interpretable groups: published names retained by the final analysis, additional names already significant before processing, additional names significant only after processing, and published names absent from the final set. It reports corrected QC-RSD and sample-RSD for each retained record. These results document feature-level traceability and do not claim that every downstream annotation is biologically validated by QC.
