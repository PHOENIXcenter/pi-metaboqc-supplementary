# ST002251 preprocessing and biological reanalysis

Run these notebooks in order:

1. `ST002251_Pos_pipeline.ipynb` — positive-mode preprocessing.
2. `ST002251_Neg_pipeline.ipynb` — negative-mode preprocessing.
3. `ST002251_case_study_feature_pathway_summary.ipynb` — published-metabolite recurrence, fresh differential statistics and enrichment, biological interpretation, and the final SI Figure S3.

Saved outputs make all three notebooks readable without rerunning them. Run the two mode-specific preprocessing notebooks first; they recompute the matrices from the supplied inputs and write the handoff consumed by the biological notebook. The latter then recomputes MetaboAnalystR enrichment; it requires the [root R setup](../README.md#optional-r-dependencies), including R, MetaboAnalystR and their reference libraries, and never substitutes previously computed enrichment results. Preprocessing uses an installed `pi-metaboqc` package by default; an explicit source checkout can be selected with `PIMQC_SOURCE_ROOT` (see the root README), so a sibling source repository is not required.

## Required inputs

The preprocessing notebooks use the shared `../data/processed/ST002251_Pos/` and `../data/processed/ST002251_Neg/` prepared matrices, metadata and parameters. Their normalized handoff in `inputs/` contains the two full-precision intensity CSVs, `normalized_metadata.csv`, and two filtering-trace CSVs per mode. Both modes must finish before regenerating the biological analysis. Biological statistics require finite, unscaled log2 intensities with preserved feature/sample identities.

Three editable CSVs hold the targeted manual literature assessment completed on 5 October 2026:

- `ST002251_literature_evidence.csv`: 38 metabolite and 24 pathway assessments, plus three default interpretation templates. The `kind`, `target` and `library` fields identify each record; evidence tiers, findings, direction, limitations, PMIDs and source URLs retain the reviewed wording. Multiple PMIDs or URLs use `; ` as the separator.
- `ST002251_literature_references.csv`: 27 bibliography records, including DOI/URL, study context, findings and caveats.
- `ST002251_literature_categories.csv`: 13 rules mapping literature tiers to the figure's categories, with the required statistical class.

The notebook reads these CSVs directly. They contain curation, not cached numerical results. Numerical execution does not update the manual evidence review. The previous, unused evidence CSVs and enrichment workbook are no longer runtime inputs.

## Final results

The notebook retains the published-metabolite table, current representative/literature table, original reported-pathway correspondence, full numerical ORA results, background comparisons, mapping denominators, integrity checks and exact hit-member audit. Statistical selection and biological support remain separate: annotation plausibility is not identity confirmation or independent validation.

The final plot is the SI Figure S3 composite, saved inline and exported to `figures/Figure5_ST002251_reanalysis.pdf`; the filename retains its earlier figure number. It contains 40 published names, 48 current representatives and 11 current shared non-cohort-proxy matches, followed by the complete 24-entry standard-library nominal pathway union. The distinct common-measured analysis remains in the numerical tables and member audit. Both backgrounds, nominal P values and FDR keep their original definitions.

The original proportional bars, paired P-value markers and framed legends are retained. Redundant standalone plots and repeated intermediate displays are omitted. The public archive has 214 biological samples, versus 215 reported in the source article; the notebook preserves this discrepancy and the distinction between the current cohort proxy and the original study's classification.
