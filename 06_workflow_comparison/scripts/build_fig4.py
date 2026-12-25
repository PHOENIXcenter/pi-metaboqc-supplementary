"""Draw each Figure 4 panel in memory and optionally publish the numeric tables."""

from pathlib import Path
import argparse
import json
import sys
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fig4_metrics import METHODS, STATES, WORKFLOWS, prepare_figure_data, record

RULE = .5
RAW, BLUE = "tab:gray", "tab:blue"
TOOLS = (BLUE, "tab:gray")
METHOD_COLORS = {
    "TIGER": "#1f77b4",
    "SERRF": "#127b75",
    "QC-RSC": "#7f7f7f",
}
FONT_STACK = ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]


def axis_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=RULE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(RULE)
    ax.tick_params(axis="both", width=RULE, length=2, pad=3)
    ax.set_ylim(bottom=0)


def boxplot(ax, data, positions, colors, *, width, edgecolors=None, linestyles=None,
            linecolors=None):
    props = {"color": "black", "linewidth": RULE}
    boxes = ax.boxplot(data, positions=positions, widths=width, manage_ticks=False, whis=1.5,
                       patch_artist=True, showfliers=False, whiskerprops=props, capprops=props,
                       boxprops={"edgecolor": "black", "linewidth": RULE},
                       medianprops={"color": "black", "linewidth": RULE})
    for i, (box, color) in enumerate(zip(boxes["boxes"], colors)):
        box.set_facecolor(color)
        if edgecolors is not None:
            box.set_edgecolor(edgecolors[i])
        if linestyles is not None:
            box.set_linestyle(linestyles[i])
            line_color = linecolors[i] if linecolors is not None else "black"
            for line in (*boxes["whiskers"][2 * i:2 * i + 2], *boxes["caps"][2 * i:2 * i + 2]):
                line.set_color(line_color)
                line.set_linestyle(linestyles[i])
    return boxes


def legend(ax, *, handles=None, ncol=2, anchor=(0, 1.08), loc="lower left"):
    kwargs = {"handles": handles} if handles is not None else {}
    leg = ax.legend(**kwargs, loc=loc, bbox_to_anchor=anchor, ncol=ncol,
                    fontsize=6.7, borderaxespad=0, borderpad=.30, columnspacing=.9,
                    handletextpad=.42, handlelength=1.45, frameon=True, fancybox=False,
                    framealpha=1, edgecolor="black")
    leg.get_frame().set_linewidth(RULE)


def swatch(color, label):
    return Patch(facecolor=color, edgecolor="black", linewidth=RULE, label=label)


def tint(color, amount=.72):
    """Blend a method color toward white for the Full-fit box fill."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    return to_hex(rgb * (1 - amount) + amount)


def runtime_font():
    for family in FONT_STACK:
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    raise RuntimeError("No supported sans-serif font available")


def section_heading(fig, panel, title, y, handles, ncol):
    fig.text(.082, y, panel, fontsize=10, fontweight="bold", va="center")
    fig.text(.108, y, title, fontsize=8.5, fontweight="bold", va="center")
    leg = fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.985, y), ncol=ncol,
                     fontsize=6.7, borderaxespad=0, borderpad=.27, columnspacing=.8,
                     handletextpad=.38, handlelength=1.15, frameon=True, fancybox=False,
                     framealpha=1, edgecolor="black")
    leg.get_frame().set_linewidth(RULE)


def display_scope(scope):
    return {"B1": "Batch 1", "B2": "Batch 2", "B3": "Batch 3", "Pooled": "Pooled"}[scope]


def box_upper_fence(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    q1, q3 = np.quantile(values, [.25, .75])
    return min(values.max(), q3 + 1.5 * (q3 - q1))


def _style():
    return mpl.rc_context({"font.family": [runtime_font()], "font.size": 7.5,
                           "axes.labelsize": 7.5, "axes.titlesize": 7.2,
                           "xtick.labelsize": 6.6, "ytick.labelsize": 6.7,
                           "figure.dpi": 150})


def panel_a(a):
    with _style():
        fig = plt.figure(figsize=(8.5, 2.7), layout=None)
        fig.text(.082, .926, "A", fontsize=10, fontweight="bold", va="center")
        fig.text(.108, .926, "Four-workflow comparison", fontsize=8.5,
                 fontweight="bold", va="center")
        top = fig.add_gridspec(1, 3, left=.082, right=.985, top=.78, bottom=.185, wspace=.32)
        axes = [fig.add_subplot(top[0, i]) for i in range(3)]
        native = a.loc[a.support.eq("available")]
        for metric, ax in zip(("QC-RSD", "D-ratio", "Sample-RSD"), axes):
            groups, positions, ticks = [], [], []
            for index, (arm, label) in enumerate(WORKFLOWS.items()):
                rows = native.loc[native.arm.eq(arm) & native.metric.eq(metric)]
                groups.extend([rows.loc[rows.state.eq(st), "value_pct"].dropna()
                               for st in ("Raw", "Workflow endpoint")])
                positions.extend((index-.155, index+.155))
                ticks.append(f"{label}\n({rows.feature_id.nunique()})")
            boxplot(ax, groups, positions, [RAW, BLUE] * len(WORKFLOWS), width=.265)
            ax.set_xticks(range(len(ticks)), ticks, fontsize=6.5)
            ax.set_xlim(-.5, len(ticks)-.5)
            ax.set_ylabel(f"{metric} (%)")
            axis_style(ax)
        legend(axes[2], handles=[swatch(RAW, "Raw"), swatch(BLUE, "Workflow endpoint")],
               anchor=(1, 1.08), loc="lower right")

        return fig


def panel_b(b):
    with _style():
        fig = plt.figure(figsize=(8.5, 2.7), layout=None)
        def tool(arm):
            rows = b.loc[b.arm.eq(arm)]
            method = rows.method.unique().item()
            return f"{WORKFLOWS[arm]} ({method}, n={rows.feature_id.nunique()})"

        section_heading(fig, "B", "Held-out QC precision", .926, [
            swatch(TOOLS[0], tool("pi_auto")),
            swatch(TOOLS[1], tool("pmp")),
            swatch("white", "Raw QC (open)"),
            swatch("black", "OOF QC (filled)"),
        ], ncol=4)
        b_grid = fig.add_gridspec(1, 4, left=.082, right=.985, top=.765, bottom=.13,
                                  wspace=.24)
        b_axes = []
        scopes = ["B1", "B2", "B3", "Pooled"]
        workflow_positions = {"pi_auto": 0, "pmp": 1}
        tool_colors = dict(zip(("pi_auto", "pmp"), TOOLS))
        b_whisker_max = 0
        for i, scope in enumerate(scopes):
            ax = fig.add_subplot(b_grid[0, i], sharey=b_axes[0] if b_axes else None)
            b_axes.append(ax)
            groups, positions, colors = [], [], []
            for arm, center in workflow_positions.items():
                color = tool_colors[arm]
                values = b.loc[b.scope.eq(scope) & b.arm.eq(arm)]
                for state, offset in (("Raw", -.14), ("Held-out", .14)):
                    distribution = values.loc[values.state.eq(state), "value_pct"].dropna()
                    groups.append(distribution)
                    positions.append(center + offset)
                    colors.append("white" if state == "Raw" else color)
                    b_whisker_max = max(b_whisker_max, box_upper_fence(distribution))
            boxplot(ax, groups, positions, colors, width=.24)
            ax.set_title(display_scope(scope), loc="left", pad=2.5, fontweight="bold")
            ax.set_xticks([0, 1], ["π-MetaboQC", "pmp"], fontsize=6.5)
            ax.set_xlim(-.42, 1.42)
            ax.set_ylabel("QC-RSD (%)" if i == 0 else "")
            axis_style(ax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if i:
                ax.tick_params(axis="y", labelleft=False, left=False)
        b_axes[0].set_ylim(0, b_whisker_max * 1.09)

        return fig


def panel_c(c):
    with _style():
        fig = plt.figure(figsize=(8.5, 2.7), layout=None)
        scopes = ["B1", "B2", "B3", "Pooled"]
        section_heading(fig, "C", "Internal correction-method comparison", .926, [
            swatch(METHOD_COLORS["TIGER"], "TIGER"),
            swatch(METHOD_COLORS["SERRF"], "SERRF"),
            swatch(METHOD_COLORS["QC-RSC"], "QC-RSC"),
            Patch(facecolor="white", edgecolor="black", linewidth=RULE,
                  label="Raw reference"),
            Patch(facecolor="#d9d9d9", edgecolor="black", linewidth=RULE,
                  linestyle="--", label="Full fit"),
            Patch(facecolor="#7f7f7f", edgecolor="black", linewidth=RULE,
                  linestyle="-", label="OOF QC"),
        ], ncol=6)
        c_grid = fig.add_gridspec(1, 4, left=.082, right=.985, top=.765, bottom=.13,
                                  wspace=.24)
        c_axes = []
        c_whisker_max = 0
        for i, scope in enumerate(scopes):
            ax = fig.add_subplot(c_grid[0, i], sharey=c_axes[0] if c_axes else None)
            c_axes.append(ax)
            values = c.loc[c.scope.eq(scope)]
            raw_values = values.loc[
                values.method.eq(METHODS[0]) & values.state.eq("Raw"), "value_pct"
            ].dropna()
            groups = [raw_values]
            positions = [0.0]
            colors = ["white"]
            edgecolors = ["black"]
            linestyles = ["-"]
            linecolors = ["black"]
            c_whisker_max = max(c_whisker_max, box_upper_fence(raw_values))

            # Group candidate boxes by evaluation state. Method hue is held constant
            # across Full-fit and OOF boxes, while the Full-fit box border is dashed.
            for state, state_positions in (
                ("Full fit", (1.35, 2.15, 2.95)),
                ("Held-out", (4.05, 4.85, 5.65)),
            ):
                for method, position in zip(METHODS, state_positions):
                    distribution = values.loc[
                        values.method.eq(method) & values.state.eq(state), "value_pct"
                    ].dropna()
                    color = METHOD_COLORS[method]
                    groups.append(distribution)
                    positions.append(position)
                    colors.append(tint(color, amount=.72) if state == "Full fit" else color)
                    edgecolors.append("black")
                    linestyles.append("--" if state == "Full fit" else "-")
                    linecolors.append("black")
                    c_whisker_max = max(c_whisker_max, box_upper_fence(distribution))
            boxplot(ax, groups, positions, colors, width=.48, edgecolors=edgecolors,
                    linestyles=linestyles, linecolors=linecolors)
            ax.set_title(display_scope(scope), loc="left", pad=2.5, fontweight="bold")
            ax.set_xticks([0.0, 2.15, 4.85], ["Raw", "Full fit", "OOF QC"], fontsize=6.5)
            ax.set_xlim(-.58, 6.20)
            ax.set_ylabel("QC-RSD (%)" if i == 0 else "")
            axis_style(ax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if i:
                ax.tick_params(axis="y", labelleft=False, left=False)
        c_axes[0].set_ylim(0, c_whisker_max * 1.09)

        return fig


def summary(rows, keys, panel):
    return (rows.groupby(keys, sort=False, dropna=False)["value_pct"]
            .agg(n="count", median_pct="median", q1_pct=lambda x: x.quantile(.25),
                 q3_pct=lambda x: x.quantile(.75)).reset_index().assign(panel=panel))


def paired_summary(rows, keys, baseline, endpoints, panel):
    out = []
    rng = np.random.default_rng(44000)
    for group_key, g in rows.groupby(keys, sort=False):
        same_feature = g.pivot(index="feature_id", columns="state", values="value_pct")
        for end in endpoints:
            x = (same_feature[end] - same_feature[baseline]).dropna().to_numpy()
            lo, hi = np.quantile(np.median(rng.choice(x, (3000, len(x)), replace=True), axis=1), [.025, .975])
            out.append(dict(zip(keys, group_key), panel=panel, baseline=baseline, endpoint=end,
                            n=len(x), median_change_pp=np.median(x), ci95_low_pp=lo, ci95_high_pp=hi,
                            n_decreased=int(np.sum(x < 0))))
    return pd.DataFrame(out)


def caption(a, b, c, details):
    n = a.loc[a.metric.eq("QC-RSD") & a.state.eq("Raw") & a.support.eq("available")].groupby(
        "workflow", sort=False).feature_id.nunique()
    held_n = b.groupby("workflow", sort=False).feature_id.nunique()
    return f"""# Figure 4. Workflow performance and QC-RSD distributions in the three-batch plasma data set

**(A)** QC-RSD and D-ratio were calculated for each retained feature by pooling QC injections and study samples by role across batches. Intensities were on the linear scale. The last matrix containing QC and study samples was taken {details['workflows']['pi_auto']['qc_endpoint'].replace('After ', 'after ', 1)} for π-MetaboQC, after PQN and KNN imputation for pmp, before QC removal for notame, and after ComBat for PCPFM. Sample-RSD was calculated from the raw and final study-sample matrices. Only positive finite intensities contributed to the calculations. Workflows retained {', '.join(f'{count} features for {name}' for name,count in n.items())}. D-ratio is 100 times the sample standard deviation of QC intensities divided by the square root of the sum of the QC and study-sample variances.

**(B)** Feature-level raw QC-RSD (open boxes) and out-of-fold (OOF) QC-RSD (filled boxes) at the correction stage for π-MetaboQC using {details['pi_selected_method']} and pmp using QC-RSC. Each panel shows one batch or the pooled QC injections. Values were computed on matching QC positions within each workflow. The analysis included {', '.join(f'{count} eligible retained features for {name}' for name,count in held_n.items())}. The pooled panel combines eligible QC injections across all three batches.

**(C)** Feature-level QC-RSD distributions for TIGER, SERRF, and QC-RSC across {details['matched_candidate_features']} common features and {details['matched_candidate_qc_cells']:,} matched feature–QC injection observations. Each panel groups one raw reference box, three Full-fit boxes, and three OOF QC boxes. Color identifies the correction method; Full-fit box-and-whisker marks use light fills and dashed lines, whereas OOF QC marks use saturated fills and solid lines. Each panel shows one batch or all QC injections pooled across batches. The pooled QC-RSD can also reflect between-batch baseline differences.

For panels A–C, center lines denote medians, boxes the interquartile range, and whiskers extend to the most extreme observations within 1.5 times the interquartile range. Individual outliers are omitted.
"""


def build_fig4(run_dir, destination):
    run_dir, destination = Path(run_dir).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Export numeric tables to a new directory.")
    a, b, c, support, details = prepare_figure_data(run_dir)
    destination.mkdir(parents=True, exist_ok=True)
    native = a.loc[a.support.eq("available")]
    with TemporaryDirectory(prefix=".fig4-", dir=destination) as tmp:
        tmp = Path(tmp)
        a.to_csv(tmp / "Fig4A_By_Feature.csv", index=False)
        b.to_csv(tmp / "Fig4B_Held_Out_By_Feature.csv", index=False)
        c.to_csv(tmp / "Fig4C_Internal_By_Feature.csv", index=False)
        support.to_csv(tmp / "Fig4_QC_Support.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0})
        pd.concat([
            summary(native, ["workflow", "metric", "state"], "A"),
            summary(b, ["workflow", "scope", "state"], "B"),
            summary(c, ["method", "scope", "state"], "C"),
        ], ignore_index=True).to_csv(tmp / "Fig4_Summary.csv", index=False)
        pd.concat([
            paired_summary(a.loc[a.support.eq("matched")], ["workflow", "metric"], "Raw",
                           ["Workflow endpoint"], "A"),
            paired_summary(b, ["workflow", "scope"], "Raw", ["Full fit", "Held-out"], "B"),
            paired_summary(c, ["method", "scope"], "Raw", ["Full fit", "Held-out"], "C"),
        ], ignore_index=True).to_csv(tmp / "Fig4_Paired_Changes.csv", index=False)
        (tmp / "Fig4_Caption.md").write_text(caption(a, b, c, details), encoding="utf-8")
        details["data_support"] = (
            "A uses each tool's retained features and all available positive observations in "
            "each state. The paired companion table uses common observations. B matches raw and "
            f"held-out QC positions within each workflow. C uses {details['matched_candidate_features']} "
            f"common features and {details['matched_candidate_qc_cells']:,} "
            "matched feature-QC injection observations across raw, full-fit, and held-out states, "
            "with batch-specific and pooled summaries."
        )
        details["source_code_sha256"] = {
            name: record(Path(__file__).parent, Path(__file__).with_name(name))["sha256"]
            for name in ("build_fig4.py", "fig4_metrics.py")
        }
        details["output_sha256"] = {p.name: record(tmp, p)["sha256"] for p in sorted(tmp.iterdir())}
        (tmp / "Fig4_Sources.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
        for path in sorted(tmp.iterdir(), key=lambda p: (p.name == "Fig4_Sources.json", p.name)):
            path.replace(destination / path.name)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(build_fig4(args.run_dir, args.destination))
