# 02 — Default-workflow case studies

Open one of the eight final notebooks and read its saved figures, logs and summary
tables. To compute again, select the pi-metaboqc 1.5.0 kernel, use Run All in a fresh
kernel, and save. Run datasets sequentially; some large cases take substantial time.

| Notebook | Prepared input directory |
|---|---|
| [pi-metaboqc](pi-metaboqc_pipeline.ipynb) | `../data/processed/pi-metaboqc/` |
| [notame](notame_pipeline.ipynb) | `../data/processed/notame/` |
| [MetNormalizer](MetNormalizer_pipeline.ipynb) | `../data/processed/MetNormalizer/` |
| [SERRF](SERRF_pipeline.ipynb) | `../data/processed/SERRF/` |
| [ST002251 ESI−](ST002251_Neg_pipeline.ipynb) | `../data/processed/ST002251_Neg/` |
| [ST002251 ESI+](ST002251_Pos_pipeline.ipynb) | `../data/processed/ST002251_Pos/` |
| [WaveICA](WaveICA_pipeline.ipynb) | `../data/processed/WaveICA/` |
| [hRUV BioHEART](hRUV_BioHeart_pipeline.ipynb) | `../data/processed/hRUV_BioHeart/` |

Each input directory needs only `project_intensity.csv`, `project_meta.csv` and
`pipeline_parameters.toml`. No local analysis scripts, execution manifests or
standalone reports are required. The complete datasets and scientific settings
are unchanged. Notebook reruns use all available workers and threads; the
saved outputs were produced under the earlier resource cap.

The public stage APIs return data and typed Audits in memory. Their plotting/export
scratch files are temporary and are removed after the final cross-stage dashboards;
no repository result tree is created. Figures and compact selection/coverage tables
are saved inside each notebook. Save any downstream matrix explicitly when needed;
a saved notebook is not a serialized Python session.

Existing successful full-run outputs were retained during simplification. Revised
input-loading and summary-display cells were actually executed. The smallest case,
notame, additionally checks the entire simplified workflow; see its notebook for
execution status. No cases beginning with `#` are included.

These cases show default-workflow **runnability**, not scientific superiority. Read
candidate failures/coverage and distinguish held-out QC statistics from full-model
descriptive diagnostics. Ablation and sensitivity belong only to section 03.
