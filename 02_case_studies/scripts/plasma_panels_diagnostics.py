"""Reconstruct the ten AUTO diagnostics from aligned matrices and native holdout records."""
from plasma_panels import TUTORIAL
from extract_plasma_diagnostics import records_digest
from plasma_panels_style import RULE
import json
from scipy.spatial.distance import squareform, jensenshannon
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from statsmodels.stats.multitest import multipletests

blue, gray, ink = "#1f77b4", "#686868", "#262626"
raw, full = "#e2e2e2", "#acd4ec"
def matrix(path):
    frame = pd.read_csv(path, header=list(range(6)), index_col=0)
    meta = frame.columns.to_frame(index=False).set_index("Sample Name")
    assert meta.index.is_unique and frame.index.is_unique
    frame.columns = meta.index
    meta = meta.loc[meta["Sample Type"].ne("Blank")].copy()
    meta["Inject Order"] = pd.to_numeric(meta["Inject Order"])
    return frame.loc[:, meta.index], meta


def neighbors(geom, samples):
    k = int(geom["n_neighbors"])
    reference, candidate = map(squareform, (geom["raw_dist"], geom["norm_dist"]))
    assert len(samples) == len(reference) == len(candidate)
    for arr in (reference, candidate):
        np.fill_diagonal(arr, np.inf)
    ref_rank, pqn_rank = [
        np.argsort(np.argsort(a, axis=1, kind="stable"), axis=1, kind="stable") + 1
        for a in (reference, candidate)
    ]
    rows, cols = np.where((ref_rank <= k) | (pqn_rank <= k))
    records = pd.DataFrame(dict(
        sample=samples[rows], neighbor=samples[cols],
        reference_rank=ref_rank[rows, cols], pqn_rank=pqn_rank[rows, cols],
        reference_distance=reference[rows, cols], pqn_distance=candidate[rows, cols],
    ))
    penalty = np.where(pqn_rank <= k, np.maximum(ref_rank - k, 0), 0).sum(axis=1)
    local = 1 - 2 * penalty / (k * (2 * len(samples) - 3 * k - 1))
    np.testing.assert_allclose(local, geom["sample_neighborhood_trustworthiness"].loc[samples])
    per_sample = pd.DataFrame(dict(
        sample=samples, common_neighbors=((ref_rank <= k) & (pqn_rank <= k)).sum(axis=1),
        local_trust=local, median_log2_ratio=geom["sample_log2_distance_ratio"].loc[samples].to_numpy(),
        distance_rank_rho=geom["sample_distance_rank_rho"].loc[samples].to_numpy(),
    ))
    return records.sort_values(["sample", "reference_rank"]), per_sample


def kde(values, grid):
    # Match the shared-grid Gaussian KDE used in pimqc.statistics.metrics.
    h = max(1.06 * np.std(values) * len(values)**(-0.2), (grid[-1]-grid[0]) / (len(grid)-1))
    z = (grid[:, None] - values[None, :]) / h
    return np.exp(-0.5 * z**2).mean(axis=1) / (h * np.sqrt(2*np.pi))


def metrics(t, p):
    grid = np.linspace(min(t.min(), p.min()), max(t.max(), p.max()), 200)
    a, b = kde(t, grid), kde(p, grid)
    wd = wasserstein_distance(t, p)
    return {
        'nrmse': float(np.sqrt(np.mean((t-p)**2)) / np.ptp(t)),
        'jsd': float(jensenshannon(a, b)),
        'normalized_wasserstein': float(wd / np.ptp(np.percentile(t, [25, 75]))),
    }, pd.DataFrame(dict(log2p1=grid, observed_density=a, predicted_density=b))



def correction_data(base):
    from pimqc.processing.correction.analysis import SignalCorrector as SC
    corr = base / "03_Corrected_Data"
    inputs = [
        base / "Plasma_Diagnostics.json",
        base / "02_MV_Filtered/Filtered_Data_MV_Features.csv",
        corr / "TIGER.csv",
        corr / "Correction_Heldout_QC_Gain_FeatureBatchFold.csv",
        corr / "Correction_OOF_Features.csv",
    ]
    report = json.loads(inputs[0].read_text(encoding="utf-8-sig"))
    tiger = report["correction"]
    assert tiger["method"] == "TIGER"
    v = tiger["validation"]
    assert v["effective_folds_by_batch"] == [3, 3, 3]
    raw, full = [pd.read_csv(f, header=list(range(6)), index_col=0, float_precision="round_trip")
                 for f in inputs[1:3]]
    assert raw.index.equals(full.index) and raw.columns.equals(full.columns)
    assert raw.index.is_unique and raw.shape == (346, 466)
    batches = raw.columns.get_level_values("Batch")
    blocks = pd.DataFrame(True, index=raw.index, columns=batches.unique())
    if records_digest((f, b) for f in blocks.index for b in blocks.columns) != v["support_sha256"]:
        raise ValueError("TIGER validation support differs from the plasma matrix.")
    for feature, batch in v["excluded_pairs"]:
        if not blocks.at[feature, batch]:
            raise ValueError("Duplicate exclusion in TIGER validation support.")
        blocks.at[feature, batch] = False
    mask = blocks.loc[:, batches]
    mask.columns = raw.columns
    full.attrs.update(evaluation_support_mask=mask, qc_support_policy=v["qc_support_policy"])
    rsd = SC.calculate_featurewise_qc_rsd_improvement(raw, full)
    d = SC.calculate_featurewise_d_ratio(raw, full)
    technical = SC._technical_precision_score(rsd["median_score"], rsd["score"], (True, True))
    performance = SC._qc_performance_score(technical, d["score"], qc_rsd_supported=True, d_ratio_supported=True)
    a1 = pd.DataFrame({
        "raw_qc_rsd_pct": 100 * SC.extract_qc_rsd_series(raw.where(mask)),
        "full_qc_rsd_pct": 100 * SC.extract_qc_rsd_series(full),
        "raw_d_ratio_pct": d["baseline"],
        "full_d_ratio_pct": d["current"],
    }).dropna(how="all").rename_axis("feature_id").reset_index()
    assert a1.notna().all().all() and len(a1) == v["score_feature_support_count"] == v["d_ratio_support_count"]

    def evidence(path, key, index):
        csv = pd.read_csv(path, float_precision="round_trip").query("method == 'TIGER'").drop(columns="method")
        actual = csv.set_index(index, verify_integrity=True).sort_index()
        if records_digest(csv.to_dict("records")) != tiger[key]["records_sha256"]:
            raise ValueError(f"TIGER {key} evidence differs from the plasma report.")
        return actual.reset_index()

    a2 = evidence(inputs[3], "heldout_qc_gain", ["feature_id", "batch", "fold_id"])
    assert a2.complete_prediction.all() and len(a2) == tiger["heldout_qc_gain"]["expected_unit_count"]
    np.testing.assert_allclose(a2.gain_score, (1 - a2.heldout_qc_rsd/a2.raw_qc_rsd).clip(0, 1), atol=1e-12)
    gain = a2.groupby(["feature_id", "batch"]).gain_score.mean().groupby(level=0).mean().mean()
    a3 = evidence(inputs[4], "oof_constraint", ["feature_id"])
    assert a3.paired.all() and len(a3) == tiger["oof_constraint"]["expected_feature_count"]
    assert set(a1.feature_id) == set(a2.feature_id) == set(a3.feature_id)
    agreements = []
    for metric in ("qc_rsd", "d_ratio"):
        x, y = a3["full_" + metric], a3["oof_" + metric]
        agreements.append(1 - abs(x - y)/(x + y))
    np.testing.assert_allclose(a3.agreement, np.mean(agreements, axis=0), atol=1e-12)
    for frame in (a2, a3):
        for col in frame.columns.copy():
            if col in ("raw_qc_rsd", "heldout_qc_rsd", "full_qc_rsd", "oof_qc_rsd"):
                frame[col + "_pct"] = frame.pop(col) * 100
            if col in ("full_d_ratio", "oof_d_ratio"):
                frame[col + "_pct"] = frame.pop(col)

    checks = {
        "median_qc_rsd_improvement_score": rsd["median_score"],
        "featurewise_qc_rsd_improvement_score": rsd["score"],
        "technical_precision_score": technical,
        "d_ratio_baseline_median": a1.raw_d_ratio_pct.median(),
        "d_ratio_current_full_median": a1.full_d_ratio_pct.median(),
        "final_rsd_full": a1.full_qc_rsd_pct.median()/100,
        "d_ratio_preservation_score": d["score"],
        "qc_performance_score": performance,
        "heldout_qc_gain_score": gain,
        "oof_consistency_score": a3.agreement.mean(),
    }
    for k, value in checks.items():
        np.testing.assert_allclose(value, tiger[k], rtol=1e-12, atol=1e-12, err_msg=k)

    return a1,a2,a3,checks

def imputation_data(tutorial):
    stage = tutorial/'05_Imputation'
    paths = {
        'pred': stage/'Imputation_Holdout_Predictions.csv.gz',
        'mask': stage/'Imputation_Mask_Cells.csv',
        'support': stage/'Imputation_Mask_Support.csv',
        'scores': stage/'Weight_Sensitivity'/'Imputation_Weight_Sensitivity_Scorecard.json',
        'summary': stage/'Imputation_Auto_Summary.csv',
        'before': tutorial/'04_Quality_Filtered'/'Filtered_Data_Low-quality_Features.csv',
    }
    pred = pd.read_csv(paths['pred'], float_precision='round_trip').query("method == 'KNN'").copy()
    mask = pd.read_csv(paths['mask']).query("status == 'held_out'")
    support = pd.read_csv(paths['support'])
    summary = pd.read_csv(paths['summary'])
    card = json.loads(paths['scores'].read_text(encoding='utf-8-sig'))
    chosen = next(row for row in card['candidates'] if row['method'] == 'KNN')
    assert summary.loc[summary.selected, 'method'].tolist() == ['KNN'] and chosen['eligible']
    assert support.strategy.eq('random').all() and support.requested_fraction.eq(.05).all()
    assert support.seed.eq(123).all() and support.model_seed.eq(123).all()
    assert pred.source.eq('native').all() and not pred.duplicated(['feature', 'sample']).any()
    keys = ['feature', 'sample', 'batch', 'role']
    matched = mask.merge(pred, on=keys, how='outer', validate='one_to_one', indicator=True)
    assert matched._merge.eq('both').all() and len(pred) == support.masked.sum()
    np.testing.assert_array_equal(
        pred.groupby(['batch','role']).size().sort_index(),
        support.set_index(['batch','role']).masked.sort_index())
    # Check each withheld value against the pre-imputation matrix and reconstruct the reference.
    before = pd.read_csv(paths['before'], index_col=0, header=list(range(6)), float_precision='round_trip')
    before = before.loc[:, before.columns.get_level_values('Sample Type') != 'Blank']
    before.columns = before.columns.get_level_values('Sample Name')
    rows, cols = before.index.get_indexer(pred.feature), before.columns.get_indexer(pred['sample'])
    assert min(rows.min(), cols.min()) >= 0
    training = before.to_numpy(dtype=float, copy=True)
    assert np.isfinite(training).sum() == support.observed.sum()
    truth, prediction = pred.truth_log2p1.to_numpy(), pred.predicted_log2p1.to_numpy()
    assert np.isfinite(truth).all() and np.isfinite(prediction).all()
    np.testing.assert_allclose(np.log2(1 + training[rows, cols]), truth, rtol=0, atol=1e-12)
    training[rows, cols] = np.nan
    half_min = np.min(training[training > 0]) / 2
    values, densities = metrics(truth, prediction)
    reference, _ = metrics(truth, np.full_like(truth, np.log2(1+half_min)))
    gains = {k: float(np.clip(1 - values[k]/reference[k], 0, 1)) for k in values}
    reconstruction = gains['nrmse']
    distribution = (gains['jsd'] + gains['normalized_wasserstein']) / 2
    np.testing.assert_allclose(
        [values['nrmse'], reconstruction, distribution],
        [chosen['tie_break_values']['nrmse_total'], chosen['components']['reconstruction'],
         chosen['components']['distribution']], rtol=0, atol=1e-12)

    return pred.rename(columns={"truth_log2p1":"observed_log2","predicted_log2p1":"predicted_log2"}), densities, values

def normalization_data(tutorial):
    from pimqc.processing.normalization.analysis import DataNormalizer as Norm
    from pimqc.statistics.metrics import robust_feature_zscore, robust_log2_transform
    from pimqc.statistics.sample_structure import (
        SCALE_LOG_RATIO_TOLERANCE, SCALE_RELATIVE_DELTA_TOLERANCE,
        _summarize_sample_structure, calc_sample_structure_arrays,
    )

    norm = tutorial / "06_Normalized_Data"
    paths = [tutorial / "05_Imputation/Imputed_Data_KNN.csv", norm / "Normalized_Data_PQN_Log2.csv",
             norm / "Normalization_Candidate_Diagnostics.csv", norm / "Normalization_Auto_Summary.csv"]
    x, meta = matrix(paths[0])
    pqn, metadata = matrix(paths[1])
    pd.testing.assert_frame_equal(metadata.loc[meta.index], meta)
    assert set(x.index) == set(pqn.index)
    reference, pqn = robust_log2_transform(x), pqn.loc[x.index, x.columns]
    for frame in (reference, pqn):
        frame.attrs["is_logged"] = True
        assert np.isfinite(frame.to_numpy()).all()
    diagnostics = pd.read_csv(paths[2], index_col="method")
    auto = pd.read_csv(paths[3], index_col="method")
    assert auto.loc["PQN", "selected"]
    qcs = meta.loc[meta["Sample Type"].eq("QC")].sort_values(["Batch", "Inject Order"], kind="stable").index
    samples = meta.loc[meta["Sample Type"].eq("Sample")].index
    assert (len(qcs), len(samples), len(x)) == (44, 398, 250)
    assert (diagnostics.loc["PQN", ["rle_reference_qc_count", "rle_reference_folds",
                                    "qc_reference_pool_count"]].to_numpy() == [44, 5, 1]).all()
    folds = pd.Series(np.arange(len(qcs)) % 5 + 1, index=qcs)
    checks, tables = {}, {}

    def save(key, frame):
        tables.setdefault(key, []).append(frame)

    for method, frame in (("ROBUST_LOG_ONLY", reference), ("PQN", pqn)):
        # Folds hold injections out of the feature reference median, not out of a fitted model.
        residuals = Norm._heldout_qc_residuals(frame, [qcs]).loc[:, qcs]
        summary = pd.DataFrame(dict(method=method, qc_id=qcs, fold=folds.to_numpy(),
                                    median_rle=residuals.median().to_numpy(),
                                    abs_median_rle=residuals.median().abs().to_numpy(),
                                    iqr=(residuals.quantile(.75) - residuals.quantile(.25)).to_numpy()))
        save("rle_summary", summary)
        save("rle", pd.DataFrame(dict(
            method=method, qc_id=np.repeat(qcs.to_numpy(), len(x)), fold=np.repeat(folds.to_numpy(), len(x)),
            feature=np.tile(x.index.to_numpy(), len(qcs)), rle=residuals.to_numpy().T.ravel(),
        )))
        variance = Norm._calc_qc_variance_stabilization_values(frame, qcs, pools=[qcs])
        save("dispersion", variance["feature_stats"].rename_axis("feature").reset_index().assign(method=method))
        save("trend", variance["trend"].assign(method=method))
        compact = Norm._calc_qc_structure_values(frame, qcs, reference_frame=reference, pools=[qcs])
        rows, cols = np.triu_indices(len(qcs), k=1)
        save("qc_pairs", pd.DataFrame(dict(method=method, qc_a=qcs[rows], qc_b=qcs[cols],
                                           distance=compact["qc_pairwise_distance"].to_numpy())))
        save("qc_centers", pd.DataFrame(dict(method=method, qc_id=qcs,
                                             distance=compact["qc_centroid_distance"].loc[qcs].to_numpy())))
        geom = calc_sample_structure_arrays(reference, frame, sample_cols=samples)["geometry"]
        metrics = _summarize_sample_structure(geom, SCALE_LOG_RATIO_TOLERANCE, SCALE_RELATIVE_DELTA_TOLERANCE)
        checks[method] = values = dict(
            heldout_qc_rle_center_offset_after=summary.abs_median_rle.median(),
            heldout_qc_rle_spread_after=summary.iqr.median(),
            qc_dispersion_median_after=variance["qc_dispersion_median"],
            mean_variance_abs_rho_after=variance["mean_variance_abs_rho"],
            qc_structure_distance_after=compact["qc_centroid_distance_median"],
            qc_pairwise_distance_after=compact["qc_pairwise_distance_median"],
            **{f"sample_structure_{key}": metrics[f"sample_structure_{key}"]
               for key in ("trustworthiness", "rank_preservation", "scale_preservation")},
        )
        for column, computed in values.items():
            np.testing.assert_allclose(computed, diagnostics.loc[method, column], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(metrics["sample_structure_composite_preservation"],
                                   auto.loc[method, "Study-sample structure (0.2)"], atol=5.01e-5, rtol=0)
        if method == "PQN":
            rows, cols = np.triu_indices(len(samples), k=1)
            pairs = pd.DataFrame(dict(sample_a=samples[rows], sample_b=samples[cols],
                                      reference_distance=geom["raw_dist"], pqn_distance=geom["norm_dist"]))
            save("study_pairs", pairs)
            neighbor_table, sample_table = neighbors(geom, samples)
            save("neighbors", neighbor_table)
            save("study_samples", sample_table)

    return {k:pd.concat(v,ignore_index=True) for k,v in tables.items()},checks,metrics["sample_structure_composite_preservation"]

def diagnostics():
    df,gain,pair,corr=correction_data(TUTORIAL)
    obs,kde,imp=imputation_data(TUTORIAL)
    tables,checks,structure=normalization_data(TUTORIAL)
    rle,centers,trend,dispersion,qc,neighbors,study,pairs=[tables[key] for key in
        ("rle_summary","qc_centers","trend","dispersion","qc_pairs","neighbors","study_samples","study_pairs")]
    assert tuple(map(len,[df,gain,pair,obs,neighbors,study,pairs]))==(345,3079,345,5408,2412,398,79003)
    scores={"sample_structure_score":structure}
    def note(ax, text, x=.04, y=.95, ha="left", va="top"):
        return ax.text(x, y, text, transform=ax.transAxes, fontsize=7.5, va=va, ha=ha,
                       linespacing=1.12, zorder=6)


    def swatch(fc, label):
        return Patch(facecolor=fc, edgecolor="black", label=label)


    def box(ax, y, x, fc, width=.31, fliers=True):
        ax.boxplot(y, positions=[x], widths=width, whis=1.5, showfliers=fliers,
                   manage_ticks=False, patch_artist=True,
                   boxprops=dict(facecolor=fc, edgecolor="black", linewidth=RULE),
                   whiskerprops=dict(color="black", lw=RULE), capprops=dict(color="black", lw=RULE),
                   medianprops=dict(color="black", lw=RULE),
                   flierprops=dict(marker="o", mfc="none", mec=gray, ms=2, mew=.35, alpha=.72))


    def ticks(axis, vals):
        axis.set_major_locator(FixedLocator(vals))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.set_minor_locator(NullLocator())


    def paired(ax, x, y, lo, hi, vals, gridsize, *, log=False):
        assert min(x.min(), y.min()) >= lo and max(x.max(), y.max()) <= hi
        extent = np.array((lo, hi, lo, hi))
        # Matplotlib expects log10 limits for the hexagon grid on logarithmic axes.
        scale = "log" if log else "linear"
        cells = ax.hexbin(x, y, xscale=scale, yscale=scale, gridsize=gridsize,
                          extent=np.log10(extent) if log else extent,
                          mincnt=1, bins="log", linewidths=0, zorder=2,
                          cmap=ListedColormap(plt.cm.Blues(np.linspace(.14, 1, 256))))
        assert cells.get_array().sum() == len(x)
        ax.set(xlim=(lo, hi), ylim=(lo, hi))
        ticks(ax.xaxis, vals)
        ticks(ax.yaxis, vals)
        ax.plot([lo, hi], [lo, hi], color="black", ls=(0, (4, 2.8)), lw=.65, zorder=4)


    def groups(ax, labels):
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-.52, 1.52)
        ax.tick_params(axis="x", length=0, pad=3.5)


    def sign_tests(full_data, agreement_data, rle_data, center_data):
        """Exploratory paired sign tests. Never count pairwise distances as replicates."""
        rows = []

        def test(panel_id, endpoint, unit, reference, candidate, x, y):
            assert x.index.equals(y.index) and x.index.is_unique
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert len(x) == (345 if unit == "feature" else 44)
            above, below = int((y > x).sum()), int((y < x).sum())
            result = binomtest(above, above + below, p=.5, alternative="two-sided")
            rows.append(dict(
                panel=panel_id, endpoint=endpoint, unit=unit, reference=reference,
                candidate=candidate, total_pairs=len(x), decreased=below, increased=above,
                tied=len(x) - above - below, reference_median=x.median(), candidate_median=y.median(),
                median_paired_change=(y - x).median(), p_exact=result.pvalue,
            ))

        for panel_id, frame, x, y in [
            ("A1", full_data, "raw", "full"), ("A3", agreement_data, "full", "oof")
        ]:
            frame = frame.set_index("feature_id", verify_integrity=True)
            for metric, endpoint in [("qc_rsd", "QC-RSD (%)"), ("d_ratio", "D-ratio (%)")]:
                test(panel_id, endpoint, "feature", x, y, frame[f"{x}_{metric}_pct"], frame[f"{y}_{metric}_pct"])
        for panel_id, frame, field, endpoint in [
            ("C1", rle_data, "abs_median_rle", "Absolute median RLE"),
            ("C1", rle_data, "iqr", "Interquartile range of RLE"),
            ("C3", center_data, "distance", "Distance to QC median center"),
        ]:
            paired_data = frame.pivot(index="qc_id", columns="method", values=field)
            test(panel_id, endpoint, "QC injection", "Robust log2", "PQN",
                 paired_data["ROBUST_LOG_ONLY"], paired_data["PQN"])
        tests = pd.DataFrame(rows)
        assert len(tests) == 7
        tests["p_holm"] = multipletests(tests["p_exact"].to_numpy(), method="holm")[1]
        return tests


    def significance(ax, row_id, x, bracket=True):
        """A3 tests each OOF/full ratio against one, without joining unlike endpoints."""
        p = tests.loc[row_id, "p_holm"]
        label = "$P$ < 0.001" if p < .001 else f"$P$ = {p:.3f}"
        coords = ax.get_xaxis_transform()
        if bracket:
            ax.plot([x - .18, x - .18, x + .18, x + .18], [.854, .886, .886, .854],
                    lw=RULE, color="black", transform=coords, zorder=6)
        ax.text(x, .945, label, ha="center", va="center", fontsize=7.5, transform=coords,
                zorder=7)



    tests=sign_tests(df,pair,rle,centers)
    def render(letter):
        W,H=504,169
        offset={"A":0,"B":155,"C":316,"D":471}[letter]
        fig=plt.figure(figsize=(W/72,H/72),dpi=155)
        def row(y, label, name):
            fig.text(4 / W, 1 - (y-offset) / H, label, fontsize=11.5, weight="bold", va="center")
            fig.text(21 / W, 1 - (y-offset) / H, name, fontsize=10.2, weight="bold", va="center")


        def panel(x, r, top, bottom, title, grid="y"):
            ax = fig.add_axes([x / W, (H - bottom + offset) / H, (r - x) / W, (bottom - top) / H])
            ax.set_title(title, pad=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis=grid, linewidth=RULE, color="#e5e5e5")
            return ax


        def header_key(y, handles, x=497):
            return fig.legend(handles=handles, ncol=len(handles), loc="center right",
                              bbox_to_anchor=(x / W, 1 - (y-offset) / H), handlelength=1.35,
                              handletextpad=.45, borderpad=.35, columnspacing=1,
                              borderaxespad=0)


        if letter=="A":
            assert gain.complete_prediction.all() and pair.paired.all()
            assert set(df.feature_id) == set(gain.feature_id) == set(pair.feature_id)
            row(10, "A", "Signal correction (TIGER)")
            header_key(10, [swatch(raw, "Before correction"), swatch(full, "Full-model correction")])
            a1 = panel(42, 160, 37, 133, "A1  Full-model QC performance")
            a2 = panel(211, 325, 37, 133, "A2  Correction of held-out QCs", "both")
            a3 = panel(375, 493, 37, 133, "A3  Full–OOF model agreement")
            for i, metric in enumerate(["qc_rsd", "d_ratio"]):
                for offset, k, fc in [(-.18, "raw", raw), (.18, "full", full)]:
                    box(a1, df[f"{k}_{metric}_pct"], i + offset, fc, fliers=False)
            groups(a1, ["QC-RSD", "D-ratio"])
            a1.set(ylim=(0, 124), yticks=[0, 25, 50, 75, 100], ylabel="QC-RSD or D-ratio (%)")
            for i in range(2):
                significance(a1, i, i)

            folds = gain.groupby(["feature_id", "batch"]).gain_score.transform("size")
            batches = gain.groupby("feature_id").batch.transform("nunique")
            weights = 1 / (folds * batches * gain.feature_id.nunique())
            improvement = 1 - gain.heldout_qc_rsd_pct / gain.raw_qc_rsd_pct
            np.testing.assert_allclose(improvement.clip(0, 1), gain.gain_score, atol=1e-12)
            np.testing.assert_allclose(weights.sum(), 1)
            np.testing.assert_allclose(weights @ gain.gain_score, corr["heldout_qc_gain_score"])
            improved = weights[improvement > 0].sum()
            paired(a2, gain.raw_qc_rsd_pct, gain.heldout_qc_rsd_pct, .4, 350, [1, 5, 20, 100], 33, log=True)
            a2.set(xlabel="QC-RSD before correction (%)", ylabel="QC-RSD after out-of-fold\ncorrection (%)")
            note(a2, f"Weighted proportion\nimproved = {improved:.1%}")

            agreement = []
            ratios = []
            for i, (m, fc) in enumerate([("qc_rsd", full), ("d_ratio", full)]):
                ratio = pair[f"oof_{m}_pct"] / pair[f"full_{m}_pct"]
                assert (ratio > 0).all() and ratio.max() < 8
                agreement.append(1 - np.abs(1 - ratio) / (1 + ratio))
                ratios.append(ratio.median())
                box(a3, ratio, i, fc, width=.37)
                significance(a3, 2 + i, i, bracket=False)
            np.testing.assert_allclose(np.mean(agreement, axis=0), pair.agreement)
            np.testing.assert_allclose(np.mean(agreement), corr["oof_consistency_score"])
            groups(a3, [f"QC-RSD\nMedian {ratios[0]:.2f}×", f"D-ratio\nMedian {ratios[1]:.2f}×"])
            a3.set(yscale="log", ylim=(.8, 10.5), ylabel="Out-of-fold / full-model ratio")
            ticks(a3.yaxis, [1, 2, 4, 8])
            a3.axhline(1, ls="--", lw=.65, color="black", zorder=1)


        if letter=="B":
            assert obs.method.eq("KNN").all() and obs.source.eq("native").all()
            row(165, "B", "Imputation (KNN)")
            b1 = panel(55, 215, 190, 294, "B1  Reconstruction of masked values", "both")
            b2 = panel(299, 463, 190, 294, "B2  Preservation of the intensity distribution")
            paired(b1, obs.observed_log2, obs.predicted_log2, 3, 28, [5, 10, 15, 20, 25], 42)
            note(b1, f"NRMSE = {imp['nrmse']:.3f}", x=.03, y=.98)
            b1.set(xlabel="Observed log₂(1 + intensity)", ylabel="Predicted log₂(1 + intensity)")
            b2.fill_between(kde.log2p1, 0, kde.predicted_density, color=blue, alpha=.10, lw=0)
            b2.plot(kde.log2p1, kde.predicted_density, color=blue, lw=1.3, label="Predicted")
            b2.plot(kde.log2p1, kde.observed_density, color=ink, lw=1.05, ls=(0, (4, 2)), label="Observed")
            b2.set(xlim=(3, 28), xticks=[5, 10, 15, 20, 25], ylim=(0, .15), yticks=[0, .04, .08, .12],
                   ylabel="Probability density", xlabel="log₂(1 + intensity)")
            header_key(165, b2.lines[::-1])
            note(b2, f"Jensen–Shannon distance = {imp['jsd']:.3f}\n"
                     f"Normalized Wasserstein distance = {imp['normalized_wasserstein']:.3f}", x=.026, y=.973)


        if letter=="C":
            row(326, "C", "Normalization (PQN)")
            header_key(326, [swatch(raw, "Robust log₂"), swatch(blue, "PQN")])
            c1 = panel(42, 160, 351, 449, "C1  Alignment of held-out QCs")
            c2 = panel(211, 325, 351, 449, "C2  QC repeatability by intensity")
            c3 = panel(375, 493, 351, 449, "C3  Compactness of QC profiles")
            for offset, method, fc, line, mark in [
                (-.18, "ROBUST_LOG_ONLY", raw, gray, "s"), (.18, "PQN", blue, blue, "o")
            ]:
                r = rle.loc[rle.method.eq(method)]
                t = trend.loc[trend.method.eq(method)]
                f = dispersion.loc[dispersion.method.eq(method)]
                box(c1, r.abs_median_rle, offset, fc)
                box(c1, r.iqr, 1 + offset, fc)
                c2.fill_between(t.mean_intensity, t.dispersion_q25, t.dispersion_q75,
                                color=line, alpha=.16, lw=0)
                c2.plot(t.mean_intensity, t.dispersion_median, marker=mark, ms=3.5 if offset < 0 else 3,
                        color=line, ls="--" if offset < 0 else "-", lw=1, markerfacecolor=fc,
                        markeredgecolor=line, markeredgewidth=.45)
                rho = abs(spearmanr(f.mean_intensity, f.qc_dispersion).statistic)
                np.testing.assert_allclose(rho, checks[method]["mean_variance_abs_rho_after"])
                np.testing.assert_allclose(f.qc_dispersion.median(), checks[method]["qc_dispersion_median_after"])
                box(c3, centers.loc[centers.method.eq(method), "distance"], offset, fc)
                box(c3, qc.loc[qc.method.eq(method), "distance"], 1 + offset, fc)
            groups(c1, ["Absolute\nmedian RLE", "Interquartile\nrange of RLE"])
            c1.set(yscale="log", ylim=(.000018, .68), ylabel="Relative log expression")
            ticks(c1.yaxis, [.0001, .001, .01, .1])
            for i in range(2):
                significance(c1, 4 + i, i)
            c2.set(xlim=(10, 23), xticks=[10, 14, 18, 22], ylim=(0, .195), yticks=[0, .05, .10, .15],
                   xlabel="Mean QC intensity (log₂)", ylabel="Scaled MAD of QC intensity")
            note(c2, "Robust log₂ → PQN\n" + "\n".join(
                f"{label}\n{checks['ROBUST_LOG_ONLY'][key]:.3f} → {checks['PQN'][key]:.3f}"
                for label, key in [("Median MAD", "qc_dispersion_median_after"),
                                   ("Intensity–MAD |ρ|", "mean_variance_abs_rho_after")]),
                x=.99, ha="right")
            groups(c3, ["Distance to QC\nmedian center", "Pairwise QC\ndistance"])
            c3.set(yscale="log", ylim=(.105, 5.3), ylabel="Standardized distance")
            ticks(c3.yaxis, [.15, .3, .6, 1.2, 2.4])
            significance(c3, 6, 0)


        if letter=="D":
            diag = checks["PQN"]
            n, k = len(study), 5
            new = neighbors.loc[neighbors.pqn_rank <= k]
            assert not new.duplicated(["sample", "pqn_rank"]).any() and len(new) == n * k
            categories = pd.cut(new.reference_rank, bins=[0, 5, 10, 20, n], labels=["1–5", "6–10", "11–20", ">20"])
            counts = pd.crosstab(new.pqn_rank, categories)
            np.testing.assert_equal(counts.sum(axis=1).to_numpy(), np.full(k, n))
            assert counts["1–5"].sum() == study.common_neighbors.sum()
            trust = 1 - 2 * (new.reference_rank - k).clip(lower=0).sum() / (n * k * (2 * n - 3 * k - 1))
            np.testing.assert_allclose(trust, diag["sample_structure_trustworthiness"])
            row(481, "D", "Study-sample structure preservation (PQN)")
            d1 = panel(55, 215, 506, 600, "D1  Preservation of local sample neighborhoods")
            d2 = panel(299, 463, 506, 600, "D2  Preservation of pairwise sample distances", "both")
            colors = [blue, "#82badf", "#d4e8f5", "#989898"]
            bottom = np.zeros(k)
            for label, fc in zip(counts, colors):
                values = counts[label].to_numpy() * 100 / n
                d1.bar(counts.index, values, bottom=bottom, width=.69, edgecolor="black",
                       linewidth=RULE, color=fc, zorder=3, label=label)
                bottom += values
            np.testing.assert_allclose(bottom, 100)
            d1.set(xticks=np.arange(1, k + 1), yticks=[0, 25, 50, 75, 100], ylim=(0, 100),
                   ylabel="Study samples (%)", xlabel="Neighbor rank after PQN normalization")
            d1.tick_params(axis="x", length=0, pad=3)
            handles = [swatch(c, label) for c, label in zip(colors, counts.columns)]
            header_key(481, handles)
            fig.text(345 / W, 1 - (481-offset) / H, "Rank under Robust log₂", ha="right", va="center", fontsize=7.5)

            assert len(pairs) == n * (n - 1) // 2
            x, y = pairs.reference_distance, pairs.pqn_distance
            paired(d2, x, y, .5, 6.7, [1, 2, 3, 4, 5, 6], 47)
            rank_r = spearmanr(x, y).statistic
            shift = study.median_log2_ratio.median()
            delta = (y / x - 1).abs().median()
            scale = .5 * (np.exp(-abs(shift) / .25) + np.exp(-delta / .35))
            np.testing.assert_allclose(rank_r, diag["sample_structure_rank_preservation"])
            np.testing.assert_allclose(scale, diag["sample_structure_scale_preservation"])
            np.testing.assert_allclose(.5 * trust + .25 * (rank_r + scale), scores["sample_structure_score"])
            note(d2, f"Spearman ρ = {rank_r:.3f}\nMedian distance shift = {(2 ** shift - 1):.2%}".replace("-", "−"))
            note(d2, f"Median absolute\nrelative change = {delta:.2%}", x=.98, y=.04, ha="right", va="bottom")
            d2.set(xlabel="Pairwise distance after Robust log₂ transformation", ylabel="Pairwise distance\nafter PQN normalization")


        return fig
    return render,tests
