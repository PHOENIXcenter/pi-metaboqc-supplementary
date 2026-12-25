"""Apply the dashboard's print rules to a finished Matplotlib figure, in points.

Keep each panel's geometry, hidden spines, method colors and data encodings.
The sizes mirror pimqc.plotting.plot_utils and do not alter global rcParams.
"""
from matplotlib.legend import Legend
from matplotlib.container import ErrorbarContainer
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RULE = 0.5
MARKER = 0.3
GUIDE = 0.6

def dashboard_style(fig):
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(RULE)
        ax.tick_params(axis="both", which="both", width=RULE, color="black")
        for axis in (ax.xaxis, ax.yaxis):
            if any(t.tick1line.get_markersize() > 0 for t in axis.get_major_ticks()):
                axis.set_tick_params(which="major", length=2)
        for grid in [*ax.get_xgridlines(), *ax.get_ygridlines()]:
            grid.set_linewidth(RULE)
        for patch in ax.patches:
            if patch.get_linewidth() > 0:
                patch.set_linewidth(RULE)
        for line in ax.lines:
            if line.get_marker() not in (None, "None", "", " ") and line.get_markeredgewidth():
                line.set_markeredgewidth(MARKER)
            if line.get_linestyle() in ("--", ":") and line.get_linewidth() <= 1.1:
                line.set_linewidth(GUIDE)
        # Caps are markers in Matplotlib. They need the same width as their interval.
        for container in ax.containers:
            if isinstance(container, ErrorbarContainer):
                _, caps, segments = container.lines
                for cap in caps:
                    cap.set_markeredgewidth(RULE)
                for segment in segments:
                    segment.set_linewidth(RULE)
    for legend in fig.findobj(Legend):
        for label in legend.get_texts():
            label.set_fontsize(7.5 if label.get_fontsize() >= 7.5 else 7)
        legend.set_frame_on(True)
        frame = legend.get_frame()
        frame.set_boxstyle("square", pad=0)
        frame.set_facecolor("white")
        frame.set_edgecolor("black")
        frame.set_linewidth(RULE)
        frame.set_alpha(1)
        for h in legend.legend_handles:
            if isinstance(h, Patch):
                h.set_linewidth(RULE)
                if h.get_edgecolor()[-1] == 0:
                    h.set_edgecolor("black")
            elif isinstance(h, Line2D):
                # Wide strips convey the area colors of the ternary diagrams.
                swatch = h.get_linewidth() >= 3
                h.set_linewidth(5.5 if swatch else RULE)
                if h.get_markeredgewidth():
                    h.set_markeredgewidth(0.6 if h.get_marker() == "*" else 0.45 if swatch else MARKER)
    return fig

