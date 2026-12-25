"""Rebuild individual Figure 3 panels from the paired benchmark tables."""
from pathlib import Path
import hashlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

RULE = .5
BLUE, GRAY = "#1f77b4", "#7f7f7f"
STYLES = (("python", "Python", BLUE), ("r", "R", GRAY))
DISTANCE_GROUPS = (
    ("Python/Python", "Python runs", BLUE),
    ("R/R", "R runs", GRAY),
    ("Python/R", "Python–R, same seed", "#a6cee3"),
)
SEEDS = {37, 123, 307, 601, 911}
CORRECTION_RANDOM = ("QC-RFSC", "SERRF", "TIGER")
FONT_STACK = ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]



STAGES = ("Correction", "Imputation", "Normalization")
STAGE_COLOR = dict(zip(STAGES, ("#1f77b4", "#a6cee3", "#b2b2b2")))
STAGE_TINT = dict(zip(STAGES, ("#e8f1f8", "#ecf5f9", "#f1f1f1")))
LABELS = {"Cubic spline correction": "Cubic spline", "RF": "missForest"}
METHODS = (*CORRECTION_RANDOM, "RF", "QRILC")
FAMILIES = {
    "Feature-wise regression": ("QC-RLSC", "MetaNorm-rLOESS", "QC-RSC", "Cubic spline correction", "MetaNorm-rGAM", "MetaNorm-tGAM", "QC-SVR"),
    "Latent factors and signal decomposition": ("RUV-III", "WaveICA 2.0"),
    "Random forest methods": CORRECTION_RANDOM,
}
CORR_ORDER = tuple(m for family in FAMILIES.values() for m in family)
DISPLAY_ORDER = (*CORR_ORDER, "BPCA", "RF", "QRILC", "VSN")



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_font():
    for family in FONT_STACK:
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    raise RuntimeError("No supported sans-serif font available")


def mean_ci(values, *, geometric=False):
    values = np.asarray(values, dtype=float)
    assert len(values) == 5 and np.isfinite(values).all()
    if geometric:
        assert min(values) > 0
        values = np.log(values)
    center = values.mean()
    if not geometric and np.ptp(values) == 0:
        return float(values[0]), float(values[0]), float(values[0])
    margin = t.ppf(.975, 4) * values.std(ddof=1) / np.sqrt(5)
    estimates = np.array([center, center - margin, center + margin])
    return tuple(np.exp(estimates) if geometric else estimates)


def correlation_ci(values):
    values = np.asarray(values, dtype=float)
    assert len(values) == 5 and np.isfinite(values).all()
    if np.ptp(values) == 0 and abs(values[0]) == 1:
        return float(values[0]), float(values[0]), float(values[0])
    z = np.arctanh(np.clip(values, -1 + 1e-12, 1 - 1e-12))
    center, low, high = mean_ci(z)
    return float(np.tanh(center)), float(np.tanh(low)), float(np.tanh(high))


def load_agreement(root):
    pub = root / "publication"
    stage = root / "stage_backend_comparison"
    sources = pd.read_csv(pub / "benchmark_sources.csv")
    assert tuple(sources.stage) == STAGES
    assert sources.run_id.nunique() == 1
    assert sources.result_manifest_sha256.iloc[0] == sha(stage / "experiment_manifest.json")
    inputs = root.parents[1] / "inputs" if root.name == "current" else root / "inputs"
    assert sources.input_manifest_sha256.iloc[0] == sha(inputs / "input_manifest.json")

    runtime = pd.read_csv(pub / "full_fit_runtime.csv")
    corr = pd.read_csv(stage / "correction_precision.csv").query(
        "population == 'Study + QC' and protocol == 'paired_public_full'"
    )
    imp = pd.read_csv(pub / "imputation_output_agreement_summary.csv").query(
        "position_set == 'native_full' and fit_phase == 'full'"
    )
    norm = pd.read_csv(stage / "normalization_precision.csv").query(
        "phase == 'full' and backend == 'python vs r' and protocol == 'paired_public_full'"
    )
    records = []
    for stage_name, precision in (("Correction", corr), ("Normalization", norm)):
        for method, group in precision.groupby("method", sort=False):
            rmse = mean_ci(group.rmse.to_numpy(float))
            rho = correlation_ci(group.spearman_pooled.to_numpy(float))
            records.append(dict(stage=stage_name, method=method,
                                error_metric="paired output RMSE",
                                error_scale=group.scale.unique().item(),
                                error_mean=rmse[0], error_ci95_lower=rmse[1],
                                error_ci95_upper=rmse[2], error_identical=bool(np.ptp(group.rmse) == 0),
                                spearman_rho_mean=rho[0], spearman_rho_ci95_lower=rho[1],
                                spearman_rho_ci95_upper=rho[2], spearman_rho_identical=bool(np.ptp(group.spearman_pooled) == 0),
                                paired_repeats=len(group)))
    for row in imp.itertuples(index=False):
        records.append(dict(stage="Imputation", method=row.method,
                            error_metric="paired output RMSE at original missing positions",
                            error_scale="log2(1+x)", error_mean=row.rmse_mean,
                            error_ci95_lower=row.rmse_ci95_low, error_ci95_upper=row.rmse_ci95_high,
                            error_identical=row.rmse_ci_status in {"identical", "fixed_zero"},
                            error_ci_status=row.rmse_ci_status,
                            spearman_rho_mean=row.spearman_mean,
                            spearman_rho_ci95_lower=row.spearman_ci95_low,
                            spearman_rho_ci95_upper=row.spearman_ci95_high,
                            spearman_rho_identical=row.spearman_ci_status == "identical",
                            paired_repeats=int(row.seed_count),
                            imputation_position_set=row.position_set,
                            imputation_fit_phase=row.fit_phase,
                            imputation_paired_cells_min=int(row.paired_cells_min),
                            imputation_paired_cells_max=int(row.paired_cells_max)))

    a = pd.DataFrame(records)
    a = a.set_index("method", drop=False).loc[list(DISPLAY_ORDER)].reset_index(drop=True)
    timing_rows = []
    for row in runtime.itertuples(index=False):
        timing_rows.append((row.stage, row.method, row.timing_scope,
                            row.geometric_python_over_r, row.python_over_r_ci95_lower,
                            row.python_over_r_ci95_upper, row.workers,
                            row.python_mean_seconds, row.r_mean_seconds))
    timing_lookup = {(s, m): (scope, ratio, low, high, workers, py_seconds, r_seconds)
                     for s, m, scope, ratio, low, high, workers, py_seconds, r_seconds in timing_rows}
    for index, row in a.iterrows():
        scope, ratio, low, high, workers, py_seconds, r_seconds = timing_lookup[row.stage, row.method]
        a.loc[index, ["timing_scope", "python_over_r", "ratio_ci95_lower",
                      "ratio_ci95_upper", "workers", "python_geomean_s", "r_geomean_s"]] = [
                          scope, ratio, low, high, workers, py_seconds, r_seconds]
    assert a.groupby("stage").size().reindex(STAGES).tolist() == [12, 3, 1]
    return a


def load(root):
    a = load_agreement(root)
    pairs = pd.read_csv(root / "publication/seed_pair_distances.csv")
    plotted_methods = ("QC-RFSC", "SERRF", "TIGER", "RF", "QRILC")
    b = pairs[pairs.method.isin(plotted_methods) &
              pairs.comparison.isin(["Python/Python", "R/R", "Python/R"])].copy()
    assert len(b) == 125 and set(b.method) == set(plotted_methods)
    assert "BPCA" not in set(b.method), "Deterministic BPCA should not appear in the seed-variability panel."
    assert set(b.metric) == {"RMSE"} and b.scale.eq("log2(1+x)").all()
    for method in plotted_methods:
        group = b[b.method.eq(method)]
        assert np.ptp(group.distance.to_numpy(float)) > 0, f"{method} has no seed-pair variability."
        assert group.groupby("comparison").size().to_dict() == {
            "Python/R": 5, "Python/Python": 10, "R/R": 10
        }
    stats = []
    for (method, comparison), group in b.groupby(["method", "comparison"], sort=False):
        vals = group.distance.to_numpy(float)
        q1, median, q3 = np.percentile(vals, [25, 50, 75])
        low, high = q1 - 1.5 * (q3-q1), q3 + 1.5 * (q3-q1)
        stats.append(dict(method=method, figure_label=LABELS.get(method, method), comparison=comparison,
                          metric="RMSE", scale=group.scale.unique().item(), seed_fits=5,
                          dependent_pair_count=len(vals), minimum=vals.min(), q1=q1,
                          median=median, q3=q3, maximum=vals.max(),
                          lower_whisker=vals[vals >= low].min(), upper_whisker=vals[vals <= high].max(),
                          hidden_fliers=int(((vals < low) | (vals > high)).sum()),
                          cells=group.cells.unique().item()))
    return a, b, pd.DataFrame(stats)


def supplement(root):
    raw = pd.read_csv(root / "stage_backend_comparison/imputation_precision.csv")
    recovery = raw.query("phase == 'recovery'").copy()
    assert len(recovery) == 30
    rows = []
    for (method, backend), group in recovery.groupby(["method", "backend"], sort=False):
        assert set(group.seed) == SEEDS
        assert group.heldout_cells.eq(5408).all() and group.predicted_cells.eq(5408).all()
        center, low, high = mean_ci(group.NRMSE_Total)
        rows.append(dict(method=method, backend=backend, mean_nrmse=center,
                         ci95_lower=low, ci95_upper=high, masks=5,
                         heldout_cells_per_mask=5408))
    return recovery, pd.DataFrame(rows)

def error_text(row):
    if getattr(row, "error_ci_status", None) == "fixed_zero":
        return "0.000"
    if row.error_identical:
        return "<0.001" if row.error_mean < .001 else f"{row.error_mean:.3f}"
    if row.error_mean < .001 and row.error_ci95_upper < .001:
        return "<0.001"
    if np.isfinite(row.error_ci95_lower):
        if row.error_identical:
            return "<0.001" if row.error_mean < .001 else f"{row.error_mean:.3f}"
        return f"{row.error_mean:.3f} [{row.error_ci95_lower:.3f}, {row.error_ci95_upper:.3f}]"
    if row.error_mean < .001:
        return f"<0.001 (zero-width CI)"
    return f"{row.error_mean:.3f}"


def rho_text(value):
    if not np.isfinite(value):
        return "—"
    if value == 1:
        return "1.000"
    if value > .999:
        return ">0.999"
    return f"{value:.3f}"


def boxplot(ax, frame, method):
    """Horizontal dashboard-style boxes with an independent x scale per method."""
    comparisons = (("Python/Python", BLUE), ("R/R", GRAY), ("Python/R", "#a6cee3"))
    arrays, colors = [], []
    for comparison, color in comparisons:
        vals = frame.query("method == @method and comparison == @comparison").distance.to_numpy()
        expected = 5 if comparison == "Python/R" else 10
        assert len(vals) == expected and np.isfinite(vals).all(), (method, comparison, len(vals))
        arrays.append(vals)
        colors.append(color)
    boxes = ax.boxplot(arrays, positions=(1, 2, 3), widths=.48, patch_artist=True,
                       orientation="horizontal", showfliers=False, whis=1.5,
                       manage_ticks=False,
                       boxprops={"edgecolor": "black", "linewidth": RULE},
                       medianprops={"color": "black", "linewidth": RULE},
                       whiskerprops={"color": "black", "linewidth": RULE},
                       capprops={"color": "black", "linewidth": RULE})
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_ylim(.55, 3.45)
    ax.set_yticks((1, 2, 3), ("Py/Py", "R/R", "Py/R"))
    ax.tick_params(axis="y", labelsize=5.5, pad=1.0, length=0)
    all_values = np.concatenate(arrays)
    data_low, data_high = float(all_values.min()), float(all_values.max())
    span = data_high - data_low
    padding = .12 * span if span > 0 else max(abs(data_high) * .08, 1e-6)
    low = max(0.0, data_low - padding)
    high = data_high + padding
    ax.set_xlim(low, high)
    ax.set_xticks(np.linspace(low, high, 3))
    decimals = 3 if high < .1 else 2
    ax.xaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    ax.tick_params(axis="x", labelsize=5.3, pad=1.3)
    ax.grid(axis="x", color="#d9dfe3", linewidth=.35, zorder=0)
    ax.set_axisbelow(True)



def agreement_panel(values, stage):
    data = values.loc[values.stage.eq(stage)]
    if data.empty or data.ratio_ci95_lower.min() < 1/128 or data.ratio_ci95_upper.max() > 8:
        raise ValueError("Check stage, estimates and runtime limits before drawing.")
    y = 0
    positions, headers = [], []
    for method in data.method:
        if stage == "Correction":
            for family, names in FAMILIES.items():
                if method == names[0]:
                    headers.append((y, family))
                    y += 1
        positions.append(y)
        y += 1
    with plt.rc_context({"font.family": runtime_font(), "font.size": 9, "axes.linewidth": RULE}):
        fig = plt.figure(figsize=(10.4, 1.15 + .26 * y))
        h = fig.get_figheight()
        top = 1 - .78 / h
        bottom = .18 / h
        left = fig.add_axes([.01, bottom, .60, top-bottom])
        right = fig.add_axes([.625, bottom, .355, top-bottom])
        left.set_axis_off()
        left.set_xlim(0,1)
        for ax in (left, right):
            ax.set_ylim(y-.45, -.6)
        right.set_xscale("log", base=2)
        right.set_xlim(1/128, 8)
        ticks = [2.**k for k in range(-7,4)]
        right.set_xticks(ticks, [f"1/{int(1/t)}" if t < 1 else str(int(t)) for t in ticks])
        right.xaxis.set_minor_locator(NullLocator())
        right.xaxis.tick_top()
        right.tick_params(axis="x", labelsize=8, pad=2, length=3)
        right.spines[["left","right","bottom"]].set_visible(False)
        right.set_yticks([])
        right.axvline(1,color=GRAY, linestyle="--", linewidth=.7)
        title = "Signal correction" if stage == "Correction" else stage
        units = "signed glog$_2$" if stage == "Normalization" else "log$_2$(1 + x)"
        color = STAGE_COLOR[stage]
        fig.text(.01, 1-.17/h, title + "  ·  Python and R output agreement", weight="bold", fontsize=11)
        for x, text in ((.01,"Method"),(.23,"RMSE on " + units),(.494,"Spearman ρ"),(.625,"Runtime ratio (Python / R)")):
            fig.text(x,1-.41/h,text,weight="bold")
        fig.text(.23,1-.60/h,"Mean [95% CI]",fontsize=8)
        fig.text(.494,1-.60/h,"Five seeds",fontsize=8)
        for pos, family in headers:
            left.axhspan(pos-.47,pos+.47,color=STAGE_TINT[stage],lw=0)
            left.text(.004,pos,family,weight="bold",va="center",color="#285576")
        for pos, row in zip(positions, data.itertuples()):
            left.text(.01,pos,LABELS.get(row.method,row.method),va="center")
            left.text(.367,pos,error_text(row),va="center")
            left.text(.81,pos,rho_text(row.spearman_rho_mean),va="center")
            right.errorbar(row.python_over_r,pos,
                           xerr=[[row.python_over_r-row.ratio_ci95_lower],[row.ratio_ci95_upper-row.python_over_r]],
                           fmt="s",color=color,mec="black",mew=.65,ms=4,elinewidth=.85,capsize=2)
        return fig


def seed_panel(pairs, stage):
    methods = {"Correction": CORRECTION_RANDOM, "Imputation": ("RF","QRILC")}[stage]
    with plt.rc_context({"font.family": runtime_font(),"font.size":9,"axes.linewidth":RULE}):
        fig, axes = plt.subplots(1,len(methods),figsize=(3.3*len(methods),2.16),layout="constrained")
        for ax, method in zip(axes,methods):
            boxplot(ax,pairs,method)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_yticks([1,2,3],["Python/Python","R/R","Python/R"])
            ax.tick_params(axis="both",labelsize=8,pad=3)
            ax.set_title(LABELS.get(method,method),fontsize=10,weight="bold")
            ax.set_xlabel("RMSE on log$_2$(1 + x)")
        return fig
