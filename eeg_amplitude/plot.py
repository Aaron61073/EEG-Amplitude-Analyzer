"""Optional Matplotlib view of the pooled histogram and exact clipping errors."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def draw(summary, *, demo=False):
    rows = summary["thresholds"]
    ink, teal, orange = "#122F46", "#007C78", "#C75327"
    fig = Figure(figsize=(10, max(3.9, 2 + len(rows) * 0.38)), facecolor="#F8FAFB")
    fig.subplots_adjust(left=.09, right=.95, bottom=.2, top=.74, wspace=.48)
    left, right = fig.subplots(1, 2)
    fig.text(.055, .875, "EEG amplitude analysis", fontsize=19, weight="bold", color=ink)
    label = "Simulated EEG   /   " if demo else ""
    n = summary["finite_count"]
    fig.text(.95, .89, f"{label}{n:,} finite samples", ha="right", color=ink)
    for ax in (left, right):
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
    left.set_title("Samples at or above amplitude", loc="left", color=teal, weight="bold", pad=12)
    right.set_title("Relative squared clipping error", loc="left", color=orange, weight="bold", pad=12)
    if n:
        hist = summary["histogram"]
        edges = np.array(hist["edges"][:-1])
        tail = np.cumsum(hist["counts"][::-1])[::-1] / n
        keep = tail > 0
        left.step(edges[keep], tail[keep], where="post", color=teal, lw=2)
        left.scatter(edges[keep][-1], tail[keep][-1], color=teal, s=14)
        if keep.sum() == 1:
            left.set(xlim=(0, .5), ylim=(0, 1.05))
        elif tail[keep][-1] < .1:
            left.set_yscale("log")
        else:
            left.set_ylim(0, 1.05)
        left.yaxis.set_major_formatter(lambda y, _: f"{100*y:g}%")
        left.grid(axis="y", color="#DCE4EB")
        left.set_xlabel("Absolute amplitude (µV)  ·  histogram bin edges", color=ink, labelpad=10)
    else:
        left.text(.5, .5, "No finite samples", ha="center", transform=left.transAxes)
        left.set_axis_off()
    if summary["sum_sq"]:
        errors = [c["residual_energy_fraction"] for c in rows.values()]
        right.barh([f"±{t} µV" for t in rows], errors, height=.48, color=orange)
        right.invert_yaxis()
        right.set_xlim(0, max(errors) * 1.4 or 1)
        right.xaxis.set_major_formatter(PercentFormatter(1))
        right.grid(axis="x", color="#DCE4EB")
        right.set_xlabel("Squared residuals / signal energy", color=ink, labelpad=10)
        for i, error in enumerate(errors):
            right.annotate(f"{100*error:.3g}%", (error, i), (6, 0),
                           textcoords="offset points", va="center", color=ink, fontsize=9)
    else:
        right.text(.5, .5, "No signal energy", ha="center", transform=right.transAxes)
        right.set_axis_off()
    return fig
