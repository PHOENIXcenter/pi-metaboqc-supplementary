# pi-metaboqc-casestudy

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![pi-metaboqc 1.1.5](https://img.shields.io/badge/pi--metaboqc-1.1.5-2b7bba.svg)](https://github.com/PHOENIXcenter/pi-metaboqc)

Reproducible validation datasets, preparation notebooks, pipeline runs, and a
published pediatric-asthma reanalysis for
[pi-metaboqc](https://github.com/PHOENIXcenter/pi-metaboqc).

This repository complements the core package. It does not introduce a second
implementation of the workflow: the notebooks call the released
`pi-metaboqc` package and preserve the dataset-specific inputs, parameters, and
outputs used for validation.

## Scope

The active datasets serve two related purposes:

- **Technical and compatibility validation:** the pi-metaboqc tutorial,
  MetNormalizer, SERRF, notame, WaveICA 2.0, and hRUV/BioHEART datasets cover
  single- and multi-batch studies, QC-anchored and global correction settings,
  nonlinear drift, and matrix-format compatibility.
- **Biological recurrence case study:** Metabolomics Workbench study
  **ST002251** is processed independently in positive and negative ion modes,
  then reanalyzed to audit metabolite- and pathway-level recurrence in a
  published pediatric-asthma study.

Directories and files whose names begin with `#` are abandoned experiments or
superseded data and are intentionally excluded from the active project and
from Git.

## Active Project Layout

```text
pi-metaboqc-casestudy/
|── README.md
|── requirements.txt
|── data/
|   |── raw/                       # Source matrices and metadata
|   └── processed/                 # pi-metaboqc-ready inputs
|       |── pi-metaboqc/
|       |── MetNormalizer/
|       |── SERRF/
|       |── notame/
|       |── WaveICA/
|       |── hRUV_BioHeart/
|       |── ST002251_Pos/
|       └── ST002251_Neg/
|── scripts/
|   |── data_preparation/          # Raw-to-standardized input notebooks
|   |── evaluation/                # Dataset-specific pi-metaboqc runs
|   └── case_study/
|       |── ST002251_case_study_feature_pathway_summary.ipynb
|       └── supporting_tables/     # Evidence annotations and QC trace inputs
└── results/                       # Generated locally; ignored by Git
```

Each processed dataset directory contains an intensity matrix, sample
metadata, and a dataset-specific `pipeline_parameters.toml` file. The
ST002251 positive- and negative-mode directories are kept separate because
their feature spaces and selected preprocessing strategies can differ.

## Installation

Python 3.10 or later is required. A fresh virtual environment is recommended.

```bash
git clone https://github.com/KaikunXu/pi-metaboqc-casestudy.git
cd pi-metaboqc-casestudy

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Python dependencies are installed with `pip`. The R packages used through
`rpy2` must be installed in the external R library that `R_HOME` points to;
they should not be installed as Conda `r-*` packages.

Validated development runs used R 4.5.x. The active R-dependent workflows
require:

- `Biobase`, `SummarizedExperiment`, and `tibble` for the notame data bridge;
- `MetaboAnalystR` for the ST002251 pathway-enrichment analysis.

The pathway section of the ST002251 notebook reuses the cached
`Pathway_enrichment` sheet in its final workbook when that result is already
available, avoiding an unnecessary repeat of the R analysis.

## Reproduction Workflow

### 1. Use the prepared inputs

Ready-to-run inputs are stored in `data/processed/<dataset>/`. This is the
shortest route for reproducing the validation runs.

### 2. Optionally reproduce data preparation

Run the corresponding notebook in `scripts/data_preparation/` to reconstruct
the standardized intensity matrix and metadata from `data/raw/`.

### 3. Run pi-metaboqc

Open the matching notebook in `scripts/evaluation/`. The ST002251 study has
separate notebooks for positive and negative ion modes:

- `scripts/evaluation/ST002251_Pos_pipeline.ipynb`
- `scripts/evaluation/ST002251_Neg_pipeline.ipynb`

Generated stage directories, dashboards, and reports are written below
`results/`.

### 4. Reproduce the pediatric-asthma case study

After both ion-mode pipelines have completed, run:

`scripts/case_study/ST002251_case_study_feature_pathway_summary.ipynb`

The notebook is self-contained apart from the tracked files in
`scripts/case_study/supporting_tables/`. It:

1. recomputes differential-metabolite statistics from the study data;
2. applies mode-aware representative-feature selection after QC;
3. distinguishes FDR, cohort-dependence, annotation, and filtering outcomes;
4. performs KEGG and SMPDB enrichment through `MetaboAnalystR` or reuses a
   cached enrichment sheet;
5. exports the metabolite/pathway evidence workbook and the Figure 5A/5B
   panels used in the manuscript.

The current output directory name,
`results/case_study_comparsion_ST002251/`, is retained for compatibility with
the notebook and existing manuscript assets.

## Validation Datasets

Counts below describe the standardized inputs used by this repository. QC
means pooled quality-control injection.

| Dataset | Source | Features | Injections | Batches | QC | Blank | Biological samples | Validation role |
|---|---|---:|---:|---:|---:|---:|---:|---|
| pi-metaboqc tutorial | In-house tutorial data distributed with the core package | 376 | 466 | 3 | 44 | 24 | 398 | End-to-end workflow and reporting demonstration |
| MetNormalizer | Shen et al., *Metabolomics* (2016) | 1,351 | 177 | 1 | 23 | 0 | 154 | Single-batch normalization and drift benchmark |
| SERRF | Fan et al., *Analytical Chemistry* (2019) | 268 | 1,299 | 4 | 125 | 0 | 1,174 | Large-scale QC-based correction benchmark |
| notame toy data | Klavus et al., *Metabolites* (2020) | 80 | 50 | 2 | 10 | 0 | 40 | Cross-workflow input and compatibility check |
| WaveICA 2.0 | Deng et al., *Metabolomics* (2021) | 6,402 | 729 | 4 | 85 | 0 | 644 | Nonlinear drift and global-correction benchmark |
| hRUV BioHEART | Molania et al., *Nature Communications* (2021) | 100 | 1,166 | 15 | 162 | 0 | 1,004 | Many-batch scalability and unwanted-variation benchmark |
| ST002251 ESI+ | Pediatric-asthma study / Metabolomics Workbench ST002251 | 2,558 reported source features | 261 | 11 | 36 | 11 | 214 | Biological recurrence case study |
| ST002251 ESI- | Pediatric-asthma study / Metabolomics Workbench ST002251 | 2,180 reported source features | 261 | 11 | 36 | 11 | 214 | Biological recurrence case study |

The prepared ST002251 CSV matrices contain 2,562 positive-mode and 2,184
negative-mode rows because the standardized files retain their exported table
structure. The source-study feature counts above follow the manuscript
validation table.

### Dataset Sources

- **pi-metaboqc tutorial:** [core package repository](https://github.com/PHOENIXcenter/pi-metaboqc).
- **MetNormalizer:** Shen et al., "Normalization and integration of
  large-scale metabolomics data using support vector regression,"
  *Metabolomics* 12, 89 (2016),
  [doi:10.1007/s11306-016-1026-5](https://doi.org/10.1007/s11306-016-1026-5);
  [software](https://github.com/jaspershen/MetNormalizer).
- **SERRF:** Fan et al., "Systematic Error Removal Using Random Forest for
  Normalizing Large-Scale Untargeted Lipidomics Data," *Analytical Chemistry*
  (2019), [doi:10.1021/acs.analchem.8b05592](https://doi.org/10.1021/acs.analchem.8b05592);
  [data/tool](https://slfan2013.github.io/SERRF-online/).
- **notame:** Klavus et al., "'Notame': Workflow for Non-Targeted LC-MS
  Metabolic Profiling," *Metabolites* 10, 135 (2020),
  [doi:10.3390/metabo10040135](https://doi.org/10.3390/metabo10040135);
  [software](https://github.com/hanhineva-lab/notame).
- **WaveICA 2.0:** Deng et al., "WaveICA 2.0: a novel batch effect removal
  method for untargeted metabolomics data without using batch information,"
  *Metabolomics* (2021),
  [doi:10.1007/s11306-021-01839-7](https://doi.org/10.1007/s11306-021-01839-7);
  [software/data](https://github.com/dengkuistat/WaveICA_2.0).
- **hRUV BioHEART:** Molania et al., "A hierarchical approach to removal of
  unwanted variation for large-scale metabolomics data," *Nature
  Communications* (2021),
  [doi:10.1038/s41467-021-25210-5](https://doi.org/10.1038/s41467-021-25210-5);
  [hRUV documentation](https://sydneybiox.github.io/hRUV/) and
  [BioHEART data](https://github.com/SydneyBioX/BioHEART_metabolomics).
- **ST002251:** Kelly et al., "Exacerbation-prone pediatric asthma is
  associated with arginine, lysine, and methionine pathway alterations,"
  *Journal of Allergy and Clinical Immunology* 151, 118-127.e10 (2023),
  [doi:10.1016/j.jaci.2022.07.027](https://doi.org/10.1016/j.jaci.2022.07.027);
  [Metabolomics Workbench study ST002251](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST002251).

## ST002251 Pediatric-Asthma Reanalysis

ST002251 contains the same 214 biological samples in each ion mode: 173 from
children with non-exacerbation-prone asthma and 41 from children with
exacerbation-prone asthma. Each mode also contains 36 pooled-QC and 11 blank
injections distributed across 11 analytical batches. Study/cohort metadata
include SARP3, Dietary SAA, SteroidR01, and Genetic R01.

The reanalysis is designed as a recurrence and evidence audit, not as an
independent discovery cohort. Positive and negative ion data are quality
controlled independently. Statistical evidence is then recomputed, duplicate
mode-level metabolite representatives are consolidated only after QC, and
cohort dependence is evaluated before metabolite and pathway recurrence are
summarized. This makes clear which published findings are supported by the
quality-qualified feature set and how pathway enrichment changes when its
metabolite input list changes.

The final case-study workbook records:

- published differential-metabolite recurrence and mode-aware QC traces;
- pi-metaboqc-derived metabolite representatives and evidence classes;
- KEGG/SMPDB pathway enrichment and recurrence;
- external literature evidence used for contextual annotation.

## Generated Outputs

The repository intentionally ignores `results/` because the pipeline creates
many high-resolution SVG/PDF dashboards, CSV matrices, and Markdown/PDF
reports. A complete run produces:

- stage-specific corrected, filtered, imputed, and normalized matrices;
- tracking tables for feature retention and method selection;
- candidate and selected-method diagnostic dashboards;
- brief and comprehensive QA reports;
- ST002251 Figure 5A/5B panels and manuscript-ready supporting tables.

## Data and Citation Notes

The included public benchmark data remain subject to their original source
terms and citation requirements. Reuse should cite both this repository and
the corresponding source publication. In-house tutorial data are provided for
software demonstration and reproducibility.

## License

Repository code and documentation are released under the [MIT License](LICENSE).
Third-party datasets retain the terms of their original providers.
