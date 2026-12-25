"""Audited endpoints from the completed three-batch QC workflow."""


import numpy as np
import pandas as pd
from pimqc.processing.filtering.runner import feature_filtering_decisions
from pimqc.statistics.sensitivity import reweight_scorecard

def stage_rankings_and_imputation_holdouts(case):
    stages = [('Correction', 'signal_correction'), ('Imputation', 'missing_value_imputation'),
              ('Normalization', 'normalization')]
    candidates = []
    for label, key in stages:
        selection = case.pipeline_metrics.get(key, {}).get('selection', {})
        if not selection.get('scorecard'):
            candidates.append({'stage': label, 'method': selection.get('selected_method'),
                               'rank': None, 'score': None, 'eligible': False, 'selected': False,
                               'status': 'no_candidate_scorecard'})
            continue
        scored = reweight_scorecard(selection['scorecard'])
        if scored['winner'] is not None and scored['winner'] != selection['selected_method']:
            raise ValueError(f'{label}: ranked and delivered methods disagree.')
        for item in scored['candidates']:
            candidates.append({'stage': label, 'method': item['method'], 'rank': item['rank'],
                               'score': item['score'], 'eligible': item['eligible'],
                               'selected': item['selected'], 'status': scored['status']})
    columns = ['feature', 'sample', 'batch', 'role', 'method', 'truth_log2p1',
               'predicted_log2p1', 'prediction_available', 'evaluation_status']
    result = case.stage_results.get('missing_value_imputation')
    if result is None or result.audit.skipped:
        return pd.DataFrame(candidates), pd.DataFrame(columns=columns)
    audit = result.audit
    method = audit.selected_method
    selection = case.pipeline_metrics["missing_value_imputation"].get("selection", {})
    if selection.get("scorecard") and reweight_scorecard(selection["scorecard"])["winner"] is None:
        return pd.DataFrame(candidates), pd.DataFrame(columns=columns)
    if method not in audit.candidate_results and audit.mask_entries.empty and not audit.is_auto:
        return pd.DataFrame(candidates), pd.DataFrame(columns=columns)
    if method not in audit.candidate_results:
        raise ValueError(f'{method}: selected-method holdout evidence is missing.')
    metrics, truth, predicted = audit.candidate_results[method]
    if audit.mask_entries.empty:
        if np.asarray(truth).size or np.asarray(predicted).size:
            raise ValueError(f'{method}: holdout predictions have no registered coordinates.')
        return pd.DataFrame(candidates), pd.DataFrame(columns=columns)
    coords = audit.mask_entries.loc[audit.mask_entries.status.eq('held_out'),
                                    ['feature', 'sample', 'batch', 'role']].copy()
    truth, predicted = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if (coords.duplicated(['feature', 'sample']).any()
            or len(truth) != len(coords) or len(predicted) != len(coords)
            or not np.isfinite(truth).all()):
        raise ValueError(f'{method}: holdout coordinates and predictions must align.')
    data = case.stage_tables['quality_filtered']
    frame = data.intensity
    fi, si = frame.index.get_indexer(coords.feature), frame.columns.get_indexer(coords['sample'])
    if (fi < 0).any() or (si < 0).any() or data.context.is_logged:
        raise ValueError('Validation cells must map to the linear quality-filtered tutorial matrix.')
    if not np.allclose(truth, np.log2(1 + frame.to_numpy()[fi, si]), rtol=0, atol=1e-10):
        raise ValueError('Holdout truth differs from the quality-filtered input.')
    return pd.DataFrame(candidates), coords.assign(method=method, truth_log2p1=truth,
                                                    predicted_log2p1=predicted,
                                                    prediction_available=np.isfinite(predicted),
                                                    evaluation_status=metrics.get('status', 'unknown'))



def rescued_qc_precision(case):
    """Compare dispersion on the same acquired QC observations before and after normalization."""
    tables = case.stage_tables
    decisions = feature_filtering_decisions(
        case.stage_results["high_mv_feature_filtering"].audit.feature_tracking,
        case.stage_results["low_quality_feature_filtering"].audit.feature_tracking,
    )
    rescued = decisions.loc[decisions.QC_Rescue_Flag | decisions.Group_Rescue_Flag]
    raw, quality, pre = (tables[k].intensity for k in ("raw", "quality_filtered", "imputed"))
    result = tables.get("normalized")
    meta = tables["quality_filtered"].sample_metadata
    schema = tables["quality_filtered"].schema
    qc = meta.loc[meta[schema.sample_type].eq(schema.roles.qc)]
    routes = case.stage_results["missing_value_imputation"].audit.route_entries
    post = None
    if result is not None and not result.context.is_scaled:
        if result.context.is_logged and str(result.context.log_base) == "2":
            post = np.exp2(result.intensity.loc[:, qc.index])
        elif not result.context.is_logged:
            post = result.intensity.loc[:, qc.index]
    def rsd(series):
        return 100 * series.std(ddof=1) / series.mean() if len(series) >= 3 and series.mean() > 0 else np.nan

    rows = []
    for feature, decision in rescued.iterrows():
        for batch, block in qc.groupby(schema.batch, sort=False):
            ids = block.index
            values = raw.loc[feature, ids]
            acquired = np.isfinite(values) & values.gt(0)
            row = dict(feature=feature, batch=batch, decision=decision.final_decision,
                       qc_rescue=bool(decision.QC_Rescue_Flag), group_rescue=bool(decision.Group_Rescue_Flag),
                       acquired_qc=len(ids), measured_raw_qc=int(acquired.sum()),
                       ratio_check=decision.Ratio_Check, rsd_check=decision.RSD_Check,
                       paired_rsd_status="excluded_before_imputation", primary=np.nan, fallback=np.nan,
                       other_actions=np.nan, measured_paired_qc=np.nan, rsd_pre_measured_pct=np.nan,
                       rsd_post_measured_pct=np.nan, rsd_pre_completed_pct=np.nan, rsd_post_completed_pct=np.nan)
            if feature in pre.index:
                entering = quality.loc[feature, ids]
                observed = entering.gt(0) & np.isfinite(entering)
                observed_ids = ids[acquired & observed]
                routed = routes.loc[routes.feature.eq(feature) & routes["sample"].isin(ids)]
                if set(routed["sample"]) != set(ids[~observed]) or routed["sample"].duplicated().any():
                    raise ValueError(f"QC routes disagree with the stage input for {feature} in {batch}.")
                status = "fewer_than_three_paired_QCs" if len(observed_ids) < 3 else "evaluable"
                row.update(measured_paired_qc=len(observed_ids), paired_rsd_status=status,
                           primary=int(routed.delivery_action.eq("primary").sum()),
                           fallback=int(routed.delivery_action.eq("fallback").sum()),
                           other_actions=int((~routed.delivery_action.isin(["primary", "fallback"])).sum()),
                           rsd_pre_measured_pct=rsd(pre.loc[feature, observed_ids]),
                           rsd_pre_completed_pct=rsd(pre.loc[feature, ids]))
                if post is None or feature not in post.index:
                    row["paired_rsd_status"] = "normalized_linear_values_unavailable"
                else:
                    row.update(rsd_post_measured_pct=rsd(post.loc[feature, observed_ids]),
                               rsd_post_completed_pct=rsd(post.loc[feature, ids]))
            row["delta_rsd_pp"] = row["rsd_post_measured_pct"] - row["rsd_pre_measured_pct"]
            rows.append(row)
    columns = ("feature", "batch", "decision", "qc_rescue", "group_rescue", "acquired_qc", "measured_raw_qc",
               "ratio_check", "rsd_check", "paired_rsd_status", "measured_paired_qc", "primary", "fallback",
               "other_actions", "rsd_pre_measured_pct", "rsd_post_measured_pct", "rsd_pre_completed_pct",
               "rsd_post_completed_pct", "delta_rsd_pp")
    return pd.DataFrame(rows, columns=columns)
