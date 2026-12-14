#!/usr/bin/env python
"""Figures of the decoder outputs; one palette and one layout for every task and subject.

    plot_timeseries   probability of each category over time (one panel per classifier),
                      with the ground-truth periods of face / landscape / sport / room
                      shaded when the scan has labels   -> encoding, questions, localiser,
                      memoryT, memoryP
    plot_heatmaps     category x time heatmap, one panel per scan -> resting state
                      (no ground truth)

Both take the tables written to ``decoding/`` (columns ``TR``, ``time``, one probability
column per category and, when known, ``true_label``). The x-axis is time in seconds, with
the volume index (TR) on a secondary axis.

Colours: map, face, landscape, sport, room and no-task each keep the same colour in every
figure. Ground-truth shading is drawn for face / landscape / sport / room only.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

NO_TASK = "no-task"
CATEGORY_ORDER = ("map", "face", "landscape", "sport", "room", NO_TASK)
CATEGORY_COLORS = {
    "map": "#8c564b",
    "face": "#d62728",
    "landscape": "#2ca02c",
    "sport": "#1f77b4",
    "room": "#ff7f0e",
    NO_TASK: "#7f7f7f",
}
TRUTH_CATEGORIES = ("face", "landscape", "sport", "room")  # ground truth is only drawn for these
DISPLAY_NAMES = {NO_TASK: "No-task"}
PERIOD_NAMES = {"pre": "Pre", "post": "Post", "post_second": "Post second"}
# Row order of the heatmaps follows the video clip the participant saw.
SEQUENCE_BY_GROUP = {
    "Zoom-in": ["map", "landscape", "sport", "face", "room"],
    "Zoom-out": ["room", "face", "sport", "landscape", "map"],
}
HEATMAP_CMAP = "magma"
DPI = 200


def display_category(category):
    return DISPLAY_NAMES.get(str(category), str(category).capitalize())


def color_of(category):
    return CATEGORY_COLORS.get(str(category), "#333333")


def heatmap_order(categories, zoom_group=None):
    categories = [str(category) for category in categories]
    sequence = [c for c in SEQUENCE_BY_GROUP.get(zoom_group, CATEGORY_ORDER) if c in categories]
    return sequence + [c for c in categories if c not in sequence]


def _series_on_grid(df, column, tr):
    """(time, values) on the regular TR grid; TRs without a decoded value are NaN, so lines break there."""
    trs = df["TR"].to_numpy(dtype=int)
    n = int(trs.max()) + 1
    values = np.full(n, np.nan)
    values[trs] = df[column].to_numpy(dtype=float)
    return np.arange(n) * float(tr), values


def true_spans(df, tr):
    """Contiguous runs of one ground-truth category: [(start_s, stop_s, category)]."""
    if "true_label" not in df.columns or df.empty:
        return []
    frame = df[["TR", "true_label"]].copy()
    frame["true_label"] = frame["true_label"].fillna("").astype(str).str.lower()
    frame = frame[frame["true_label"].isin(TRUTH_CATEGORIES)].sort_values("TR")
    spans, start, last, label = [], None, None, None
    for tr_index, category in zip(frame["TR"].to_numpy(dtype=int), frame["true_label"]):
        if start is not None and category == label and tr_index == last + 1:
            last = tr_index
            continue
        if start is not None:
            spans.append((start * tr, (last + 1) * tr, label))
        start, last, label = tr_index, tr_index, category
    if start is not None:
        spans.append((start * tr, (last + 1) * tr, label))
    return spans


def _tr_axis(ax, tr):
    secondary = ax.secondary_xaxis("top", functions=(lambda t: t / tr, lambda v: v * tr))
    secondary.set_xlabel("Volume (TR)", fontsize=9)
    secondary.tick_params(labelsize=8)
    return secondary


def plot_timeseries(df, targets, tr, title=None, xlabel="Time [s]", subtitle=None):
    """One panel per category classifier: P(category) over time, ground truth shaded behind it."""
    targets = [t for t in CATEGORY_ORDER if t in targets] + [t for t in targets if t not in CATEGORY_ORDER]
    spans = true_spans(df, tr)
    has_truth = bool(spans)
    n_rows = len(targets) + (1 if has_truth else 0)
    heights = ([0.55] if has_truth else []) + [1.0] * len(targets)
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(16, 1.9 * len(targets) + (0.9 if has_truth else 0.2) + 1.0),
        sharex=True, gridspec_kw={"height_ratios": heights},
    )
    axes = np.atleast_1d(axes)
    t_max = (int(df["TR"].max()) + 1) * tr if len(df) else tr
    panel = axes
    if has_truth:
        strip, panel = axes[0], axes[1:]
        for start, stop, category in spans:
            strip.axvspan(start, stop, color=color_of(category), alpha=0.85, linewidth=0)
        strip.set_yticks([])
        strip.set_ylabel("Ground\ntruth", rotation=0, ha="right", va="center", fontsize=10, fontweight="bold")
        for side in ("top", "right", "left"):
            strip.spines[side].set_visible(False)
    for ax, category in zip(panel, targets):
        if category in df.columns:
            times, values = _series_on_grid(df, category, tr)
            ax.plot(times, values, color=color_of(category), linewidth=1.3)
        for start, stop, label in spans:
            if label == category:
                ax.axvspan(start, stop, color=color_of(category), alpha=0.22, linewidth=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel(display_category(category), rotation=0, ha="right", va="center", fontsize=11,
                      fontweight="bold", color=color_of(category))
        ax.grid(axis="y", alpha=0.15)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlim(0, t_max)
    axes[-1].set_xlabel(xlabel, fontsize=11)
    _tr_axis(axes[0], tr)
    handles = [Patch(color=color_of(c), label=display_category(c)) for c in CATEGORY_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.supylabel("Decoder probability  P(category)", fontsize=11, x=0.005)
    heading = title if not subtitle else f"{title}\n{subtitle}"
    if heading:
        fig.suptitle(heading, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.02, 0.05, 1, 0.95])
    return fig


def _heatmap_matrix(df, categories, tr):
    trs = df["TR"].to_numpy(dtype=int)
    n = int(trs.max()) + 1
    matrix = np.full((len(categories), n), np.nan)
    for i, category in enumerate(categories):
        if category in df.columns:
            matrix[i, trs] = df[category].to_numpy(dtype=float)
    return matrix, n * float(tr)


def plot_heatmaps(frames, targets, tr, title=None, zoom_group=None, names=None):
    """Category x time heatmaps, one panel per scan (``frames``: {name: probability table}), shared colour scale."""
    names = [n for n in (names or list(frames)) if n in frames and len(frames[n])]
    if not names:
        raise ValueError("No probability table to plot")
    categories = heatmap_order(targets, zoom_group)
    cmap = plt.get_cmap(HEATMAP_CMAP).copy()
    cmap.set_bad(color="#f2f2f2")
    fig, axes = plt.subplots(len(names), 1, figsize=(16, 2.0 * len(categories) * len(names) / 2 + 1.2),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    image, t_max = None, 0.0
    for ax, name in zip(axes, names):
        matrix, duration = _heatmap_matrix(frames[name], categories, tr)
        t_max = max(t_max, duration)
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap,
                          extent=[0, duration, len(categories), 0])
        ax.set_yticks(np.arange(len(categories)) + 0.5)
        ax.set_yticklabels([display_category(c) for c in categories], fontsize=10)
        for label, category in zip(ax.get_yticklabels(), categories):
            label.set_color(color_of(category))
            label.set_fontweight("bold")
        ax.set_title(PERIOD_NAMES.get(name, name), loc="left", fontsize=12, fontweight="bold")
    axes[-1].set_xlim(0, t_max)
    axes[-1].set_xlabel("Time [s]", fontsize=11)
    _tr_axis(axes[0], tr)
    colorbar = fig.colorbar(image, ax=list(axes), fraction=0.025, pad=0.02)
    colorbar.set_label("P(category)")
    colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path
