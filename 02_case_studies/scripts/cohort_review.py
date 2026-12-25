"""Publish review tables from registered outputs, without fitting a model."""
import pandas as pd
from study_inputs import inventory, labeled


def check(valid, why):
    if not valid:
        raise ValueError(why)


def review_frame(study, candidates, delivery, coverage):
    """Retain raw denominators, paired changes and evidence modes in the reviewer table."""
    selected = candidates.loc[candidates.selected.eq(True)].set_index("case", verify_integrity=True)
    rsc = candidates.loc[candidates.method.eq("QC-RSC")].set_index("case", verify_integrity=True)
    base = study.set_index("case", verify_integrity=True)
    check(set(base.index) == set(selected.index) == set(rsc.index), "Incomplete candidate records")
    check((base.correction == selected.loc[base.index, "method"]).all(), "Correction winner mismatch")
    fields = ["method_mode_from_toml", "batches", "injections", "source_samples", "source_qc", "source_blanks",
              "source_min_qc_per_batch", "source_max_qc_per_batch", "sample_cells", "sample_source_na",
              "sample_source_zero", "sample_positive_observation_pct", "qc_cells", "qc_source_na",
              "qc_source_zero", "qc_positive_observation_pct", "input_features", "output_features",
              "output_injections", "correction", "imputation", "normalization", "correction_selection_mode"]
    fields.extend(k for k in ("ion_mode","max_qc_rank_gap","eligible_candidates") if k in base)
    out = base[fields].copy()
    check((out.injections == out.source_samples + out.source_qc + out.source_blanks).all(),
          "Incomplete injection role counts")
    for role, count in (("sample", out.source_samples), ("qc", out.source_qc)):
        cells = out[role + "_cells"]
        check((cells == count * out.input_features).all(), f"Invalid {role} cell denominator")
        out[role + "_source_na_pct"] = 100 * out[role + "_source_na"] / cells.replace(0, float("nan"))
    raw = coverage.loc[coverage.stage.eq("raw")].set_index("case", verify_integrity=True)
    check(set(raw.index) == set(base.index), "Incomplete dataset construction records")
    out.insert(out.columns.get_loc("output_features"), "raw_features", raw.features)
    check((out.raw_features > 0).all() and (out.input_features >= out.raw_features).all()
          and (out.raw_features >= out.output_features).all(), "Invalid feature counts")
    inputs = inventory(tuple(base.index)).set_index("case")
    check(inputs.source_rows.eq(out.input_features).all() and inputs.injections.eq(out.injections).all(),
          "Source inventory differs from the archived acquisition records")
    for key in ("effective_features", "unnamed_empty_rows", "merged_duplicate_rows"):
        out[key] = inputs[key]
    check(out.output_features.le(out.effective_features).all(), "More output features than source IDs")
    out["retained_features_pct"] = 100 * out.output_features / out.effective_features
    for name in ("auto_score", "qc_performance", "heldout_qc_gain", "oof_consistency", "sample_structure"):
        out["winner_" + name] = selected.reindex(columns=[name])[name]
    for name in ("status", "rank", "auto_score", "qc_performance", "heldout_qc_gain",
                 "oof_consistency", "sample_structure", "reason"):
        out["qc_rsc_" + name] = rsc.reindex(columns=[name])[name]
    oof = out.correction_selection_mode.eq("oof_scored")
    fallback = out.correction_selection_mode.eq("full_fallback")
    oof_fields = ["winner_heldout_qc_gain", "winner_oof_consistency"]
    check((oof | fallback).all() and out.loc[oof, oof_fields].notna().all().all()
          and out.loc[fallback, oof_fields].isna().all().all(), "Invalid OOF evidence for selection mode")
    out["winner_minus_qc_rsc"] = (out.winner_auto_score - out.qc_rsc_auto_score).where(
        out.qc_rsc_rank.notna()).round(4)
    for name in ("qc_rsd_pct", "d_ratio_pct", "abs_qc_order_rho"):
        for suffix in ("paired_blocks", "before_median", "after_median", "change_median"):
            out[name + "_" + suffix] = base[name + "_" + suffix]
    for name in ("qc_batch_span_paired_features", "qc_batch_span_before_median_log2",
                 "qc_batch_span_after_median_log2", "qc_batch_span_change_median_log2",
                 "correction_applied_observed_cells", "correction_eligible_observed_cells",
                 "correction_applied_blocks", "correction_eligible_blocks", "feature_batch_blocks",
                 "remaining_nonfinite"):
        out[name] = base[name]
    out["applied_batches"] = delivery.applied_blocks.gt(0).groupby(delivery["case"]).sum()
    check(delivery.groupby("case").size().reindex(out.index).eq(out.batches).all(),
          "Incomplete correction delivery records")
    for key in ("applied_observed_cells", "eligible_observed_cells", "applied_blocks", "eligible_blocks"):
        check(delivery.groupby("case")[key].sum().reindex(out.index).eq(out["correction_" + key]).all(),
              "Batch delivery counts disagree for " + key)
    out["applied_eligible_cells_pct"] = (100 * out.correction_applied_observed_cells
                                         / out.correction_eligible_observed_cells.replace(0, float("nan")))
    return labeled(out.reset_index())


def review_text(frame):
    def num(x, digits=2):
        return f"{x:.{digits}f}" if pd.notna(x) else "—"
    def pair(row, name):
        return f"{num(row[name+'_before_median'])} → {num(row[name+'_after_median'])}"
    origins = {"tutorial": "Tutorial", "archive": "Archived QC run", "rerun": "Independent refit",
               "released": "Released analysis"}
    rows = ["# Quality control across study datasets", "",
            f"The tables summarize {len(frame)} inputs. Each ST002251 ionization mode has its own row, "
            "and both modes come from the same study.", "",
            "## Study design and feature retention", "",
            "| Dataset | Source | Batches | Study / QC / blank injections | QCs per batch | Missing study values (%) | Source rows → unique features → retained features | Retention (%) |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in frame.iterrows():
        low, high = r.source_min_qc_per_batch, r.source_max_qc_per_batch
        qcs = str(low) if low == high else f"{low}–{high}"
        rows.append(f"| {r['dataset']} | {origins.get(r.get('origin'), '—')} | {r.batches} | "
                    f"{r.source_samples} / {r.source_qc} / {r.source_blanks} | {qcs} | "
                    f"{num(r.sample_source_na_pct)} | {r.input_features} → {r.effective_features} → {r.output_features} | "
                    f"{num(r.retained_features_pct)} |")
    rows += ["", "## Selected methods and paired measurements before → after correction", "",
             "| Dataset | Correction / imputation / normalization | QC-RSD (%) | D-ratio (%) | Absolute Spearman ρ with QC injection order | Between-batch QC span (log₂) | Correction coverage (%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in frame.iterrows():
        triple = " / ".join(str(r[k]) if pd.notna(r[k]) else "—" for k in ("correction","imputation","normalization"))
        span = (f"{num(r.qc_batch_span_before_median_log2)} → {num(r.qc_batch_span_after_median_log2)}"
                if r.qc_batch_span_paired_features else "—")
        rows.append(f"| {r['dataset']} | {triple} | "
                    f"{pair(r,'qc_rsd_pct')} | {pair(r,'d_ratio_pct')} | {pair(r,'abs_qc_order_rho')} | "
                    f"{span} | {num(r.applied_eligible_cells_pct)} |")
    rows += ["", "## Evidence for correction method selection", "",
             "| Dataset | Scoring mode | Selected method | AUTO score | QC performance | Held-out QC gain | Full-fit/OOF consistency | Sample structure preservation | QC-RSC rank or status | Selected score − QC-RSC score |",
             "|---|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for _, r in frame.iterrows():
        mode = "Full-fit fallback" if r.correction_selection_mode == "full_fallback" else "OOF"
        rank = str(int(r.qc_rsc_rank)) if pd.notna(r.qc_rsc_rank) else {
            "skipped": "Skipped", "failed": "Failed", "ineligible": "Ineligible"}.get(r.qc_rsc_status, r.qc_rsc_status)
        rows.append(f"| {r['dataset']} | {mode} | {r.correction} | {num(r.winner_auto_score,4)} | "
                    f"{num(r.winner_qc_performance,4)} | "
                    f"{num(r.winner_heldout_qc_gain,4)} | {num(r.winner_oof_consistency,4)} | "
                    f"{num(r.winner_sample_structure,4)} | {rank} | {num(r.winner_minus_qc_rsc,4)} |")
    rows += ["", "## How to read the tables", "",
             "- Retention uses unique feature IDs after removal of unnamed, entirely empty rows and averaging of duplicate IDs. "
             "ST002251 ESI+ retained 2,230 of 2,500 features after removal of 62 empty rows from 2,562 source rows. "
             "Trimming whitespace and averaging duplicate IDs reduced the SERRF dataset from 268 rows to 259 features.",
             "- Missingness counts NA entries in the original study samples and divides by the number of source rows times "
             "the number of study injections. Zeros are counted separately. Artificial masks do not enter this calculation.",
             "- QC-RSD and D-ratio use the same measured positions before and after correction. The tables report medians "
             "across eligible feature–batch pairs. These full-fit estimates do not measure performance on held-out QCs.",
             "- Absolute Spearman ρ measures the within-batch association between QC intensity and injection order. "
             "For each feature, the QC span is the range of batch medians of log₂ QC intensity. The table reports the median "
             "span across features. A single batch has no between-batch span.",
             "- Correction coverage is the percentage of eligible measured cells that received correction. "
             "The [detailed summary](review_summary.csv) gives the denominators and eligible counts for each endpoint.",
             "- Out-of-fold (OOF) scoring weights QC performance, held-out QC gain, full-fit/OOF consistency and sample "
             "structure preservation in the ratio 4∶2∶2∶2. Full-fit fallback uses only QC performance and sample structure "
             "preservation at 4∶2. A dash in the held-out columns indicates an unavailable score. Compare AUTO scores "
             "within the same scoring mode. The score difference is available only when QC-RSC received a rank.",
             "- The median of paired changes can differ from the difference between the before and after medians.",
             "- In both archived ST002251 runs, the smallest batch had three QCs. QC-RSC required eight QCs per batch "
             "in those runs. The current minimum for a full fit is five.",
             "", "[Study results](study_results.csv) · [Correction candidates](correction_candidates.csv) · "
             "[Measurements by batch](measured_correction_by_batch.csv) · [Coverage by batch](correction_delivery_by_batch.csv)", ""]
    return "\n".join(rows)


def write_review(folder, cases, *, origins=None):
    study = pd.read_csv(folder / "study_results.csv")
    check(study["case"].tolist() == list(cases) and study.fit_status.eq("completed").all()
          and study.get("evidence_available", study.get("report_available")).eq(True).all(), "Missing verified cohort results")
    frame = review_frame(study, pd.read_csv(folder / "correction_candidates.csv"),
                         pd.read_csv(folder / "correction_delivery_by_batch.csv"),
                         pd.read_csv(folder / "stage_coverage.csv"))
    if origins is not None:
        check(set(origins) == set(cases), "Missing or extra cohort origins")
        frame.insert(1, "origin", frame["case"].map(origins))
    for name, data in (("review_summary.csv", frame.to_csv(index=False, lineterminator="\n")),
                       ("review_summary.md", review_text(frame))):
        p = folder / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(data, encoding="utf-8-sig" if name.endswith("csv") else "utf-8")
        tmp.replace(p)
    return frame
