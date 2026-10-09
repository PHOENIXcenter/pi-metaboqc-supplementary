# pi-metaboqc-supplementary

Notebook-first supporting analyses for [pi-metaboqc](https://github.com/PHOENIXcenter/pi-metaboqc). Each notebook contains its analysis code and saved tables and figures, readable in VS Code or Jupyter. This public repository contains reproducible analyses, not author-only manuscript assembly scripts.

## Analyses

| Order | Entry point | Scope |
|---|---|---|
| 01 | [Python–R comparison](01_python_r_comparison/01_python_r_comparison.ipynb) | Figure 5 and Table S3: agreement, fixed-seed QRILC distributional comparison, QC-adapted/original RUV comparison, and measured execution time |
| 02 | [Default-workflow case studies](02_case_studies/README.md) | Eight prepared datasets, with one complete-workflow notebook per dataset |
| 03 | [Weight sensitivity](03_ablation_sensitivity/01_weight_sensitivity.ipynb) | Figure 6, Figure S2, and Table S2: normalized weight scans, selection regions, transition intervals, and exact ties |
| 04 | [ST002251 reanalysis](04_st002251_reanalysis/README.md) | Figure S3 and Tables S5–S7: positive/negative preprocessing, metabolite recurrence, pathway correspondence, and literature context |

Sections 01 and 03 each have one notebook. Section 03 retains its directory name for path compatibility; stage ablation and component-removal experiments are no longer included. Shared matrices, metadata, and scientific configuration are in `data/processed/`. Section-specific inputs and tables are retained where needed to execute an analysis or reproduce the reported evidence.

All current analysis configurations use seed `123`, including the core tutorial and the eight case-study datasets. The synchronized three-batch workflow selects RUV-III, LLS, and PQN. Section 01 uses one run per implementation at this workflow seed. The R SERRF adapter also applies the configured seed to its per-forest calls at runtime, without changing the verified upstream source file. The QRILC point is not a repeated-seed variability estimate.

## Installation

Use Python 3.10+ in the notebook kernel's environment:

```bash
python -m pip install -r requirements.txt
```

If the evaluated release is unavailable from PyPI, install the matching local core source before the supplementary dependencies:

```bash
python -m pip install -e ../pi-metaboqc
python -m pip install -r requirements.txt
```

The section 04 preprocessing notebooks work with the installed core package; a sibling source repository is not required. A local source checkout can also be selected with `PIMQC_SOURCE_ROOT`. See the [section 04 setup](04_st002251_reanalysis/README.md).

### Optional R dependencies

Reading saved outputs and redrawing retained comparison tables do not require R. Recomputing Python–R comparisons and fresh pathway enrichment do:

```bash
python -m pip install "rpy2>=3.6,<3.7"
```

Install R separately and expose it through `PATH` or `R_HOME`. Algorithm packages are documented in the [core R backend guide](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/r_backend.md). Section 01 automatically prepares the checksum-pinned original SERRF source in a per-user cache, with an optional offline path override. This notebook setup does not install R packages, launch Shiny, or relicense third-party source. Missing dependencies must not become successful timings or silent Python substitutions.

Fresh section 04 enrichment needs MetaboAnalystR and its compound and KEGG/SMPDB reference libraries. Package installation is not performed automatically.

## Running and reading results

1. Read the opening cells and select the installed environment as the notebook kernel.
2. Run cells in order, or use **Run All** from a fresh kernel.
3. Save the notebook to retain outputs in VS Code. Saving a notebook does not save live Python variables.

Section 01 defaults to `RECOMPUTE=True` and refits the Python–R comparisons from the five bundled matrices. With Python and R dependencies installed, use **Run All** without editing a source path. The notebook downloads the pinned Shiny-SERRF `app.R` on first use, verifies its SHA-256, and stores it in the operating system's per-user cache outside this repository. Subsequent runs reuse only that verified source, not prior scientific results. The R adapter parses the `serrfR` function and never launches Shiny or evaluates the application. For offline use, optionally set `SERRF_SOURCE` or `PIMQC_SERRF_R_SOURCE` to a verified local file; `DOWNLOAD_SERRF_SOURCE=False` prohibits downloads. Consult upstream terms before reuse or redistribution; the downloaded source is not covered by this repository's licence. Missing R dependencies, network failures, or invalid source checksums stop before fitting with a specific message. Set `RECOMPUTE=False` only for a publication-evidence replay. Fresh results go to `generated/`, without overwriting published evidence. Runtime depends on timer boundaries and environment; a fresh measurement need not reproduce an old elapsed time exactly.

Section 03 executes a fresh three-stage run on the bundled tutorial matrix, then changes weights that sum to one while holding the freshly fitted candidate component scores fixed. These are preference-sensitivity analyses, not pipeline-stage ablations or resampling uncertainty estimates. Keep exact ties and alternative winners when reading the intervals.

Section 02 executes the full configured workflow. Run dataset notebooks sequentially without reducing samples, candidates, trees, seeds, or folds. These cases establish runnability under documented conditions, not superiority over other tools. Names beginning with `#` are excluded from the case-study evidence.

Section 04 separates computed enrichment from manually curated literature context. References and category assignments are editable tabular inputs loaded by the analysis notebook; they are not algorithmically inferred biological validation. Nominal pathway P values and adjusted results retain their distinct interpretations. This is reanalysis of the same pediatric-asthma study, not an independent validation cohort.

OOF QC evaluation and descriptive full-model diagnostics remain distinct throughout. Historical scientific outputs are identified as such; notebook consolidation and plot-only refreshes are not new model fits. Manuscript and SI figures are displayed inline and can be exported without screenshots.

## Data sources

Prepared-input and retained-output dimensions are reported in the corresponding notebooks.

| Dataset | Source |
|---|---|
| Three-batch tutorial | Coded in-house example distributed with [pi-metaboqc](https://github.com/PHOENIXcenter/pi-metaboqc) |
| MetNormalizer | Shen et al., *Metabolomics* (2016), [doi:10.1007/s11306-016-1026-5](https://doi.org/10.1007/s11306-016-1026-5); [software](https://github.com/jaspershen/MetNormalizer) |
| SERRF | Fan et al., *Analytical Chemistry* (2019), [doi:10.1021/acs.analchem.8b05592](https://doi.org/10.1021/acs.analchem.8b05592); [data/tool](https://slfan2013.github.io/SERRF-online/) |
| notame | Klavus et al., *Metabolites* (2020), [doi:10.3390/metabo10040135](https://doi.org/10.3390/metabo10040135); [software](https://github.com/hanhineva-lab/notame) |
| WaveICA 2.0 | Deng et al., *Metabolomics* (2021), [doi:10.1007/s11306-021-01839-7](https://doi.org/10.1007/s11306-021-01839-7); [software/data](https://github.com/dengkuistat/WaveICA_2.0) |
| hRUV BioHEART | Molania et al., *Nature Communications* (2021), [doi:10.1038/s41467-021-25210-5](https://doi.org/10.1038/s41467-021-25210-5); [data](https://github.com/SydneyBioX/BioHEART_metabolomics) |
| ST002251 positive/negative | Cottrill et al., *JACI* (2023), [doi:10.1016/j.jaci.2022.07.027](https://doi.org/10.1016/j.jaci.2022.07.027); [Metabolomics Workbench](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST002251) |

## License

Repository code and documentation use the [MIT License](LICENSE). Third-party datasets and software retain their original terms. Cite their source publications in addition to this repository when reusing the analyses.
