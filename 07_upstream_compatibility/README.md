# Import checks for four upstream feature exports

This section tests the interface between upstream peak-processing tools and π-MetaboQC. It asks whether exported feature tables enter the workflow without silent changes to feature identifiers, injection order, measured values, missing positions or acquisition roles. It does not benchmark peak-picking algorithms or perform peak extraction.

## Inputs and checks

The notebook reads four pinned exports and their source records.

| Export | Features × injections | Check | Result |
|---|---:|---|---|
| MS-DIAL, American Gut | 8,689 × 22 | Peak heights, alignment IDs, sample roles and order | 22 injections matched |
| MZmine 2, American Gut | 3,443 × 22 | Peak areas and stable row IDs | Missing row ID rejected by the negative test |
| XCMS, MTBLS694 | 20,733 × 213 | R feature IDs, file-name joins and acquisition roles | Routine and reference roles recovered |
| TidyMass, massdataset 0.99.3 | 1,000 × 8 | Feature/sample IDs, measured values and missing positions against the R object | 4,171 measured and 3,829 missing positions matched |

Import preserves source order and leaves unreported batch or order fields empty. Explicit zeros are retained during import checks and converted to missing only where required by the native MTBLS694 object.

## Why the checks matter

Downstream QC is interpretable only when rows, columns and acquisition roles have the intended identity. The checks compare identifiers and values before QC methods are applied. Passing means that a released export can enter the workflow with documented identity. It does not mean that the tools used equivalent peak-detection or alignment criteria.

## MTBLS694 role handling

The XCMS routine subset contains 78 study samples, 23 pooled QC injections and 12 procedural blanks. The remaining 92 dilution references and eight external references retain their source roles but receive no three-role label in the native object. The 38,339 explicit zeros in the routine subset are converted to missing for the native dataset builder and counted separately in the import report.

## Reproduce the deposited checks

Open [`inspect_upstream_exports.ipynb`](inspect_upstream_exports.ipynb) with the `metaboqc` kernel and run all cells. Its default settings, `RUN_MODE = "read_saved"` and `RUN_ID = "verify-import-1225b"`, load the deposited four-table import report and verify its manifest. This path does not rerun the imports.

To refresh the notebook through the repository-wide report runner, run from the repository root:

```powershell
python replay_supplementary.py --execute --only I --status .runs/upstream-import-report.json
```

## Recompute the import checks

To re-read the supplied exports and regenerate the check tables, change the notebook settings to `RUN_MODE = "recompute"` and set `RUN_ID` to a new unused name. Then run all cells. The importer verifies the four source records and their 11 listed files, checks the identifiers, injection order, roles, measured values, and missing positions, and writes a new isolated task directory under `outputs/<run_id>/upstream_import/`. The deposited `verify-import-1225b` result is left unchanged.

This recomputation uses the CSV/TXT exports and provenance records supplied in this repository. It does not require `massdataset` or an R export step. It requires the project Python environment and the current `pi-metaboqc` checkout for the upstream table readers.
