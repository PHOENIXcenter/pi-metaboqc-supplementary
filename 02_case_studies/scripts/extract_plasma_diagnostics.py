"""Extract the submitted QA and TIGER checks from a completed tutorial report.

Usage: python scripts/extract_plasma_diagnostics.py path/to/Report_Input.json path/to/Plasma_Diagnostics.json
"""
import argparse
import hashlib
import json
from pathlib import Path


def records_digest(rows):
    """Hash normalized records independently of row order, column order and CSV line endings."""
    records = sorted(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":"))
                     for row in rows)
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def take(obj, *fields):
    return {name: obj[name] for name in fields}


def stage_metrics(item, final):
    roles = ("qc", "actual")
    result = {
        "rsd_distribution": {role: take(item["rsd_distribution"][role], "0-10%", "10-20%",
                                       "20-30%", ">30%") for role in roles},
        "rsd_evaluation": {role: take(item["rsd_evaluation"][role], "valid_feature_count")
                           for role in roles},
        "correlation": {"sample_level": take(item["correlation"]["sample_level"],
                                              "inner_batch_median", "cross_batch_median")},
    }
    if final:
        result["rsd_evaluation"]["qc"]["evaluation_scale"] = item["rsd_evaluation"]["qc"]["evaluation_scale"]
        result["pca"] = take(item["pca"], "relative_dispersion", "batch_silhouette",
                             "pc1_variance", "pc2_variance")
    return result


def correction_metrics(selection):
    chosen, = [row for row in selection["candidate_results"] if row["selected"]]
    if chosen["method"] != "TIGER" or selection["selected_method"] != "TIGER":
        raise ValueError("The plasma diagnostic panels require a TIGER selection.")
    result = take(chosen, "method", "median_qc_rsd_improvement_score",
                  "featurewise_qc_rsd_improvement_score", "technical_precision_score",
                  "d_ratio_baseline_median", "d_ratio_current_full_median", "final_rsd_full",
                  "d_ratio_preservation_score", "qc_performance_score", "heldout_qc_gain_score",
                  "oof_consistency_score")
    v = chosen["validation"]
    support = v["metric_feature_batch_support"]
    pairs = {(x["feature_id"], x["batch"]) for x in support}
    if (not pairs or len(support) != len(pairs)
            or any(x["qc_eligible"] != x["d_ratio_eligible"] for x in support)
            or v["degenerate_projection_features"]):
        raise ValueError("TIGER requires unique feature-batch rows and common QC-RSD and D-ratio support.")
    # Store only excluded pairs. Check the entire support against the input matrix at replay.
    result["validation"] = dict(
        take(v, "effective_folds_by_batch", "qc_support_policy", "score_feature_support_count",
             "d_ratio_support_count"),
        support_sha256=records_digest(pairs),
        excluded_pairs=[[x["feature_id"], x["batch"]] for x in support if not x["qc_eligible"]],
    )
    for key, count in (("heldout_qc_gain", "expected_unit_count"), ("oof_constraint", "expected_feature_count")):
        # The numerical observations are already in the corresponding correction CSVs.
        evidence = chosen[key]
        if len(evidence["feature_evidence"]) != evidence[count]:
            raise ValueError(f"Incomplete TIGER evidence for {key}")
        result[key] = {count: evidence[count], "records_sha256": records_digest(evidence["feature_evidence"])}
    return result


def extract(source):
    raw = source.read_bytes()
    report = json.loads(raw)
    cfg = report["resolved_config"]
    stages = ("raw_dataset", "high_mv_feature_filtering", "global_correction",
              "low_quality_feature_filtering", "missing_value_imputation", "normalization")
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "resolved_config": {
            "FeatureFilter": take(cfg["FeatureFilter"], "mv_group_tol", "mnar_group_mv_tol", "mnar_qc_mv_tol",
                                  "blank_qc_ratio_tol", "qc_rsd_tol", "mnar_intensity_pct"),
            "QualityAssessor": take(cfg["QualityAssessor"], "corr_method", "scaling_method"),
        },
        "qa_metrics": {key: stage_metrics(report["qa_metrics"][key], key == "normalization") for key in stages},
        "correction": correction_metrics(report["pipeline_metrics"]["signal_correction"]["selection"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Use a separate output path for the extract.")
    payload = json.dumps(extract(args.source), indent=2, allow_nan=False) + "\n"
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(payload, encoding="utf-8", newline="\n")
