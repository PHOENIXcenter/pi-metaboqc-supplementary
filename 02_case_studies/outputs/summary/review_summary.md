# Quality control across study datasets

The tables summarize 7 inputs. Each ST002251 ionization mode has its own row, and both modes come from the same study.

## Study design and feature retention

| Dataset | Source | Batches | Study / QC / blank injections | QCs per batch | Missing study values (%) | Source rows → unique features → retained features | Retention (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Three-batch plasma dataset | Tutorial | 3 | 398 / 44 / 24 | 14–16 | 9.12 | 376 → 376 → 250 | 66.49 |
| MetNormalizer dataset | Released analysis | 1 | 154 / 23 / 0 | 23 | 0.00 | 1351 → 1351 → 1314 | 97.26 |
| SERRF dataset | Released analysis | 4 | 1162 / 125 / 0 | 28–33 | 0.00 | 268 → 259 → 258 | 99.61 |
| notame dataset | Released analysis | 2 | 40 / 10 / 0 | 5 | 7.12 | 80 → 80 → 79 | 98.75 |
| ST002251 dataset (ESI+) | Archived QC run | 11 | 214 / 36 / 11 | 3–6 | 2.42 | 2562 → 2500 → 2230 | 89.20 |
| ST002251 dataset (ESI−) | Archived QC run | 11 | 214 / 36 / 11 | 3–6 | 0.00 | 2184 → 2184 → 2101 | 96.20 |
| WaveICA dataset | Released analysis | 4 | 644 / 85 / 0 | 11–25 | 2.00 | 6402 → 6402 → 5883 | 91.89 |

## Selected methods and paired measurements before → after correction

| Dataset | Correction / imputation / normalization | QC-RSD (%) | D-ratio (%) | Absolute Spearman ρ with QC injection order | Between-batch QC span (log₂) | Correction coverage (%) |
|---|---|---:|---:|---:|---:|---:|
| Three-batch plasma dataset | TIGER / KNN / PQN | 11.17 → 4.65 | 25.31 → 11.03 | 0.36 → 0.26 | 0.66 → 0.02 | 100.00 |
| MetNormalizer dataset | SERRF / Not required / MDFC | 22.59 → 6.80 | 73.48 → 51.72 | 0.52 → 0.14 | — | 100.00 |
| SERRF dataset | TIGER / Not required / PQN | 14.32 → 5.31 | 34.01 → 16.24 | 0.64 → 0.17 | 0.85 → 0.02 | 100.00 |
| notame dataset | TIGER / KNN / TIC | 11.71 → 5.60 | 44.07 → 20.83 | 0.70 → 0.60 | 0.59 → 0.04 | 100.00 |
| ST002251 dataset (ESI+) | QC-SVR / LLS / PQN | 12.78 → 1.55 | 26.93 → 3.44 | 0.31 → 0.14 | 0.37 → 0.07 | 99.99 |
| ST002251 dataset (ESI−) | QC-SVR / LLS / PQN | 14.45 → 1.81 | 27.20 → 3.64 | 0.31 → 0.14 | 0.46 → 0.40 | 99.98 |
| WaveICA dataset | TIGER / KNN / PQN | 22.72 → 10.40 | 50.79 → 27.70 | 0.56 → 0.20 | 1.64 → 0.07 | 100.00 |

## Evidence for correction method selection

| Dataset | Scoring mode | Selected method | AUTO score | QC performance | Held-out QC gain | Full-fit/OOF consistency | Sample structure preservation | QC-RSC rank or status | Selected score − QC-RSC score |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| Three-batch plasma dataset | OOF | TIGER | 0.6456 | 0.7149 | 0.2107 | 0.6695 | 0.9179 | 4 | 0.0514 |
| MetNormalizer dataset | OOF | SERRF | 0.5708 | 0.4897 | 0.3437 | 0.7166 | 0.8145 | 4 | 0.0735 |
| SERRF dataset | OOF | TIGER | 0.6698 | 0.7082 | 0.3885 | 0.7999 | 0.7444 | 4 | 0.0546 |
| notame dataset | Full-fit fallback | TIGER | 0.7111 | 0.6658 | — | — | 0.8017 | 6 | 0.2122 |
| ST002251 dataset (ESI+) | Full-fit fallback | QC-SVR | 0.7448 | 0.6654 | — | — | 0.9034 | Skipped | — |
| ST002251 dataset (ESI−) | Full-fit fallback | QC-SVR | 0.6342 | 0.5083 | — | — | 0.8862 | Skipped | — |
| WaveICA dataset | OOF | TIGER | 0.6144 | 0.6298 | 0.2427 | 0.7397 | 0.8302 | 2 | 0.0263 |

## How to read the tables

- Retention uses unique feature IDs after removal of unnamed, entirely empty rows and averaging of duplicate IDs. ST002251 ESI+ retained 2,230 of 2,500 features after removal of 62 empty rows from 2,562 source rows. Trimming whitespace and averaging duplicate IDs reduced the SERRF dataset from 268 rows to 259 features.
- Missingness counts NA entries in the original study samples and divides by the number of source rows times the number of study injections. Zeros are counted separately. Artificial masks do not enter this calculation.
- QC-RSD and D-ratio use the same measured positions before and after correction. The tables report medians across eligible feature–batch pairs. These full-fit estimates do not measure performance on held-out QCs.
- Absolute Spearman ρ measures the within-batch association between QC intensity and injection order. For each feature, the QC span is the range of batch medians of log₂ QC intensity. The table reports the median span across features. A single batch has no between-batch span.
- Correction coverage is the percentage of eligible measured cells that received correction. The [detailed summary](review_summary.csv) gives the denominators and eligible counts for each endpoint.
- Out-of-fold (OOF) scoring weights QC performance, held-out QC gain, full-fit/OOF consistency and sample structure preservation in the ratio 4∶2∶2∶2. Full-fit fallback uses only QC performance and sample structure preservation at 4∶2. A dash in the held-out columns indicates an unavailable score. Compare AUTO scores within the same scoring mode. The score difference is available only when QC-RSC received a rank.
- The median of paired changes can differ from the difference between the before and after medians.
- In both archived ST002251 runs, the smallest batch had three QCs. QC-RSC required eight QCs per batch in those runs. The current minimum for a full fit is five.

[Study results](study_results.csv) · [Correction candidates](correction_candidates.csv) · [Measurements by batch](measured_correction_by_batch.csv) · [Coverage by batch](correction_delivery_by_batch.csv)
