import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRUTH = ["MCAR", "MAR", "MNAR"]
LABELS = TRUTH + ["Rounded complete", "Excluded", "Unavailable"]


def matrices(run):
    pooled = pd.read_csv(run / "confusion_pooled.csv")
    primary = pooled.loc[pooled.n_complete.eq(276)]
    pairs = pd.read_csv(run / "paired_target_labels.csv")
    both = pairs.loc[pairs.n_complete.eq(276) & pairs.both_tested]
    if both.empty or not both[["KS", "Cucconi"]].isin(["MAR", "MNAR"]).all().all():
        raise ValueError("The dual-test comparison requires a native decision from each test.")
    counts = [
        primary.loc[primary.method.eq(method)]
        .pivot(index="true_label", columns="report_label", values="features")
        .reindex(index=TRUTH, columns=LABELS)
        for method in ("KS", "Cucconi")
    ]
    if any(d["Unavailable"].sum() for d in counts):
        labels = LABELS
    else:
        labels = LABELS[:-1]
    cross = pd.crosstab(both.KS, both.Cucconi).reindex(
        index=["MAR", "MNAR"], columns=["MAR", "MNAR"], fill_value=0
    )
    return [d[labels] for d in counts], cross


def draw(tables, paired=False):
    matrices = [tables] if paired else tables

    with plt.rc_context({"font.size": 8, "axes.linewidth": .8, "font.family": "Arial",
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            1, len(matrices), figsize=((3.75, 2.7) if paired else (7.6, 2.85)), layout="constrained"
        )
        fig.get_layout_engine().set(w_pad=.065, h_pad=.05, wspace=.065)
        titles = ["A  KS path", "B  Cucconi path", "C  Paired test decisions"]
        axes = np.atleast_1d(axes)
        for i, (ax, d) in enumerate(zip(axes, matrices)):
            if paired:
                i = 2
            title = titles[i]
            n = d.sum(axis=1)
            rate = d.div(n.replace(0, np.nan), axis=0).fillna(0)
            image = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="none")
            xlabels = ["Rounded\ncomplete" if x == "Rounded complete" else x for x in d.columns]
            ax.set_xticks(range(len(xlabels)), xlabels, rotation=38 if i < 2 else 0,
                          ha="right" if i < 2 else "center", fontsize=7.25)
            ax.set_yticks(range(len(d)), [f"{label} ({n.loc[label]})" for label in d.index],
                          fontsize=7.25)
            ax.set_xticks(np.arange(.5, d.shape[1] - .5), minor=True)
            ax.set_yticks(np.arange(.5, len(d) - .5), minor=True)
            ax.grid(which="minor", linewidth=.6, color="#B9C4CE")
            ax.tick_params(which="minor", bottom=False, left=False)
            for y, x in np.ndindex(d.shape):
                ax.text(x, y, f"{d.iat[y, x]:d}", ha="center", va="center", fontsize=8,
                        color="white" if rate.iat[y, x] > .55 else "#172A3D")
            ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
            ax.set_xlabel("Package label" if i < 2 else "Cucconi label")
            if i != 1:
                ax.set_ylabel("Simulated truth (n)" if i == 0 else "KS label (n)")
        cb = fig.colorbar(image, ax=axes, shrink=.82, pad=.025, ticks=[0, .5, 1])
        cb.ax.set_yticklabels(["0", "50", "100"])
        cb.set_label("Row percentage")
        return fig
