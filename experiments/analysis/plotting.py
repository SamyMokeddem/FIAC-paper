"""Matplotlib figure: one learning-curve panel per env variant in a single row, one shared
legend. Color = algorithm (same color in every panel), linestyle = rank within the algorithm.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

from labels import algo_label, metric_label, variant_title
from selection import iqm, variant_mask

# Okabe-Ito derived categorical palette (CVD-safe), fixed order across all figures
PALETTE = ["#0072b2", "#e69f00", "#009e73", "#cc79a7",
           "#56b4e9", "#d55e00", "#f0e442", "#000000"]
LINESTYLES = ["-", "--", ":", "-."]
# space kept on each side of the shared legend when the figure is widened to fit it (inches, total)
LEGEND_MARGIN_IN = 0.5


def clean(s):
    return re.sub(r"[^\w]+", "_", s)


def save_table(df, out_path_csv):
    """Write `df` to CSV, serializing the run_ids list column as ';'-joined."""
    table = df.copy()
    table["run_ids"] = table["run_ids"].apply(lambda ids: ";".join(ids))
    table.to_csv(out_path_csv, index=False)


def align_on_grid(hist, x, y, grid):
    """Interpolate one run's (x, y) series onto a shared x-grid."""
    h = hist[[x, y]].dropna().sort_values(x)
    return np.interp(grid, h[x], h[y])


def seed_band(histories, run_ids, x, y, smooth_window=None, n_resamples=2000, ci=0.80):
    """IQM line + stratified-bootstrap CI band across seeds, on a common 200-point x-grid.
    `smooth_window` is a centered rolling mean width in x-axis units.
    """
    grid = np.linspace(
        min(histories[rid][x].min() for rid in run_ids),
        max(histories[rid][x].max() for rid in run_ids),
        200,
    )
    aligned = np.stack([align_on_grid(histories[rid], x, y, grid) for rid in run_ids])
    if smooth_window:
        window = max(1, round(smooth_window / (grid[1] - grid[0])))
        aligned = pd.DataFrame(aligned.T).rolling(window, center=True, min_periods=1).mean().to_numpy().T

    iqm_line = iqm(aligned, axis=0)
    if aligned.shape[0] < 2:
        return grid, iqm_line, None, None
    res = scipy.stats.bootstrap(
        (aligned,), iqm, axis=0, method="percentile",
        confidence_level=ci, n_resamples=n_resamples, random_state=0,
    )
    return grid, iqm_line, res.confidence_interval.low, res.confidence_interval.high


def plot_variants(selected, histories, metric, variant_fields, keys, out_path,
                  x="_step", x_label="update step", smooth_window=None):
    """One panel per variant in `keys`, each drawing an IQM curve + 80% CI band for every
    selected combo of that variant. Returns the number of curves drawn.
    """
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 5), squeeze=False)
    axes = axes[0]
    algos = sorted(selected["algorithm"].unique())
    color_map = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(algos)}
    show_rank = selected["rank"].max() > 1

    legend_entries = {}  # label -> handle, first one wins
    n_curves = 0
    for ax, key in zip(axes, keys):
        panel = selected[variant_mask(selected, variant_fields, key)]
        for _, row in panel.sort_values(["algorithm", "rank"]).iterrows():
            # eval metrics are absent from runs launched without an eval sampler
            run_ids = [rid for rid in row["run_ids"] if metric in histories[rid]]
            if not run_ids:
                continue
            grid, iqm_line, low, high = seed_band(histories, run_ids, x, metric, smooth_window)
            color = color_map[row["algorithm"]]
            label = algo_label(row["algorithm"]) + (f" #{row['rank']}" if show_rank else "")
            line, = ax.plot(grid, iqm_line, color=color, linewidth=2.5,
                            linestyle=LINESTYLES[(row["rank"] - 1) % len(LINESTYLES)], label=label)
            if low is not None:
                ax.fill_between(grid, low, high, color=color, alpha=0.15)
            legend_entries.setdefault(label, line)
            n_curves += 1

        ax.set_title(variant_title(variant_fields, key), fontsize=16)
        ax.set_xlabel(x_label, fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=1)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(metric_label(metric), fontsize=14)

    if legend_entries:
        # cap columns so a long legend wraps onto extra rows instead of clipping
        ncol = min(len(legend_entries), len(keys) + 1)
        nrows = -(-len(legend_entries) // ncol)
        legend = fig.legend(legend_entries.values(), legend_entries.keys(), loc="lower center",
                            ncol=ncol, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.01))
        # long labels (e.g. the FIAC $z_t=(...)$ label with " #1") can make the legend wider than the
        # panels: widen the figure to the legend's measured width so it is never clipped
        fig.canvas.draw()
        legend_width = legend.get_window_extent().width / fig.dpi + LEGEND_MARGIN_IN
        if legend_width > fig.get_figwidth():
            fig.set_figwidth(legend_width)
        fig.tight_layout(rect=[0, 0.08 + 0.05 * nrows, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return n_curves
