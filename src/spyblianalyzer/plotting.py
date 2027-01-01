"""Plot sensor traces, loading comparisons and kinetic fits.

Grouped figures share a colour map based on the complete sensor order.
The final figure pairs the traces with a table of supported fit parameters.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

from . import loading, loading_ranking, sweep
from .analysis import (
    VERDICT_FIT_QUALITY_UNKNOWN,
    VERDICT_ORDER_OF_MAGNITUDE,
    VERDICT_USABLE,
    ConcentrationSeriesFit,
)
from .phases import PhaseSeries

__all__ = [
    "PALETTE",
    "VERDICT_COLUMN",
    "WITHHELD_MARK",
    "colors_for",
    "plot_overview",
    "plot_phase_series",
    "plot_fit",
    "plot_loading",
    "plot_loading_agreement",
    "plot_loading_legacy_scatter",
    "plot_final_figure",
]

# Adapted from Okabe-Ito. Larger panels also use tab20 and tab20b.
PALETTE = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#8C564B",  # brown
    "#666666",  # grey
)

_GRID = {"color": "#D9D9D9", "linewidth": 0.6}
_PHASE_RULE = {"color": "#BFBFBF", "linewidth": 0.7, "linestyle": ":"}
_INK = "#1A1A1A"
_MUTED = "#595959"


def colors_for(names: Sequence[str]) -> dict[str, str]:
    """Assign colours in input order. Reuse the mapping when plotting subsets."""
    palette = PALETTE
    if len(names) > len(palette):
        palette += plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
    return {name: palette[i % len(palette)] for i, name in enumerate(names)}


GROUP_SIZE = 8


def binder_groups(names, references=()):
    """Yield the full view, then numbered slices in the same order."""
    names = list(names)
    binders = [name for name in names if name not in references]
    yield "", names
    if len(binders) <= GROUP_SIZE:
        return
    width = max(2, len(str(len(binders))))
    for start in range(0, len(binders), GROUP_SIZE):
        group = binders[start:start + GROUP_SIZE]
        suffix = f"_binders_{start + 1:0{width}d}-{start + len(group):0{width}d}"
        yield suffix, group


def _fits_shared_scale(limits, shared):
    """Keep a common scale when the trace still uses at least half the height."""
    return limits[1] - limits[0] >= 0.5 * (shared[1] - shared[0])


def match_loading_axes(figures):
    """Compare before/after within each binder group, not across the whole plate."""
    pairs = {}
    for name, fig in figures.items():
        pairs.setdefault(binder_span(name), []).append(fig.axes[0])
    axes = [fig.axes[0] for fig in figures.values()]
    xlim = min(ax.get_xlim()[0] for ax in axes), max(ax.get_xlim()[1] for ax in axes)
    for pair in pairs.values():
        shared = min(ax.get_ylim()[0] for ax in pair), max(ax.get_ylim()[1] for ax in pair)
        match = all(_fits_shared_scale(ax.get_ylim(), shared) for ax in pair)
        for ax in pair:
            ax.set(xlim=xlim, xlabel="Time from binder entry (s)")
            if match:
                ax.set_ylim(shared)


def grouped(stem, data, labels, references, draw, reference_map=None):
    """Keep the overview time axis and colours. Let smaller responses fill their panel."""
    colors = colors_for(list(data))
    binders = [key for key in data if key not in references]
    labels = dict(labels)
    if len(binders) > GROUP_SIZE:
        width = max(2, len(str(len(binders))))
        for number, key in enumerate(binders, 1):
            labels[key] = f"{number:0{width}d}  {labels.get(key, key)}"
    figures = {}
    for suffix, keys in binder_groups(data, references):
        if suffix and reference_map:
            controls = {reference_map.get(key) for key in keys}
            keys += [key for key in data if key in controls and key in references]
        fig = draw({key: data[key] for key in keys}, labels, colors)
        if fig is None:
            continue
        ax = fig.axes[0]
        if not suffix:
            limits = ax.get_xlim(), ax.get_ylim()
        else:
            ax.set_xlim(limits[0])
            if _fits_shared_scale(ax.get_ylim(), limits[1]):
                ax.set_ylim(limits[1])
        figures[f"{stem}{suffix}.png"] = fig
    return figures


def binder_span(filename):
    match = re.search(r"_binders_(\d+-\d+)\.png$", filename)
    return match[1] if match else None


def binder_slice(filename):
    """Convert a one-based group range to rows in the original binder order."""
    span = binder_span(filename)
    if span is None:
        return slice(None)
    first, last = map(int, span.split("-"))
    return slice(first - 1, last)


def save_figures(config, figures, dpi=200, *, close=False):
    for filename, fig in figures.items():
        fig.savefig(config.output_file(filename), dpi=dpi, bbox_inches="tight")
        if close or binder_span(filename):
            plt.close(fig)


def _outside_legend(ax, min_columns=1):
    """Keep names outside the axes, wrapping long labels before adding columns."""
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return
    longest = max(map(len, labels))
    width = int(ax.figure.get_figwidth() * 11)
    capacity = max(1, width // (min(42, longest) + 6))
    columns = min(capacity, max(min_columns, (len(labels) + 2) // 3))
    labels = [textwrap.fill(label, 42) if len(label) > 42 else label for label in labels]
    if columns == 1 and len(labels) <= 8 and min_columns == 1:
        loc, anchor = "center left", (1.01, 0.5)
    else:
        loc, anchor = "upper center", (0.5, -0.19)
    legend = ax.legend(handles, labels, loc=loc, bbox_to_anchor=anchor,
                       frameon=False, fontsize=9, ncol=columns)
    if loc == "upper center":
        # Add space below the traces rather than shrinking the data area.
        fig = ax.figure
        height = legend.get_window_extent().height / fig.dpi + .35
        if height > .8:
            old = fig.get_figheight()
            fig.set_figheight(old + height)
            fig.subplots_adjust(bottom=(old * fig.subplotpars.bottom + height) / (old + height))
    for handle in legend.get_lines():
        handle.set(alpha=1, linewidth=2)


def _style_axes(ax, xlabel="Time (s)", ylabel="Binding (nm)", title=None):
    ax.set_xlabel(xlabel, color=_INK)
    ax.set_ylabel(ylabel, color=_INK)
    if title:
        ax.set_title(title, color=_INK)
    ax.grid(True, axis="y", **_GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return ax


def _plot_trace(ax, t, y, *, label=None, **style):
    """Use the analysis values directly, leaving dropped timestamps open."""
    t, y = np.asarray(t), np.asarray(y)
    dt = np.diff(t)
    gaps = np.flatnonzero(dt > 1.5 * np.median(dt)) + 1 if dt.size else []
    for segment in np.split(np.arange(len(t)), gaps):
        ax.plot(t[segment], y[segment], label=label, **style)
        label = None


def screen_title(analyte, *parts):
    return " · ".join((f"Analyte {analyte or 'unspecified'}", *parts))


def binder_count(n):
    return f"{n} binder" if n == 1 else f"{n} binders"


def _ranges(items):
    """Join consecutive labels, starting a new range at each gap or column."""
    ranges = []
    start = next_position = None
    for key, position, label in items:
        if (key, position) == next_position:
            ranges[-1] = f"{start}–{label}"
        else:
            start = label
            ranges.append(label)
        next_position = key, position + 1
    return ", ".join(ranges)


def well_span(wells):
    def positions():
        for well in wells:
            match = re.fullmatch(r"(.*/)?([A-Za-z])([0-9]+)", well)
            if match:
                plate, row, column = match.groups()
                yield (plate, column), ord(row.upper()), well
            else:
                yield well, 0, well

    return _ranges(positions())


def title_binder_figures(figures, analyte, subject, binders, *, paired=None):
    """Keep the original numbers when a binder has no paired NTC."""
    for name, fig in figures.items():
        span = binder_span(name)
        if span:
            first, last = span.split("-")
            width = len(first)
            numbers = [i for i in range(int(first), int(last) + 1)
                       if paired is None or binders[i - 1] in paired]
            labels = _ranges((None, i, f"{i:0{width}d}") for i in numbers)
            scope = ("Binder " if len(numbers) == 1 else "Binders ") + labels
        else:
            scope = binder_count(len(binders if paired is None else paired))
        fig.axes[0].title.set_text(screen_title(analyte, subject, scope))


def step_alignment(mode):
    return "Step alignment (full)" if mode == "full" else "Step alignment off"


def processing_footer(fig, text):
    """Place a single line below the legend, table and any existing fit notes."""
    fig.draw_without_rendering()
    bounds = fig.get_tightbbox()
    fig.text((bounds.x0 + bounds.width / 2) / fig.get_figwidth(),
             (bounds.y0 - .14) / fig.get_figheight(), text, ha="center", va="top",
             fontsize=9, color=_MUTED, gid="processing")


def _kinetic_title(title, analyte):
    return " · ".join(filter(None, (title, analyte or "Analyte unspecified")))


def _dose_labels(ax, intervals, doses, *, compact=False):
    """Place labels in their own strip, above the data but below the title."""
    for (start, end), dose in zip(intervals, doses, strict=False):
        ax.axvspan(start, end, color="#edf3f7", lw=0, zorder=0)
        label = f"{dose:g}" if compact else f"{dose:g} nM"
        ax.text((start + end) / 2, 1.015, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8 if compact else 9, color="#315467")


def label_associations(ax, fit, *, compact=False):
    """Use phase times, not equally spaced dose labels or fitted concentrations."""
    ends = fit.phase_breaks
    starts = [fit.times[0], *ends[1::2]]
    intervals = zip(starts, ends[::2], strict=False)
    _dose_labels(ax, intervals, fit.nominal_nM or fit.concentrations_nM, compact=compact)


def plot_overview(
    raw_data: pd.DataFrame,
    assay_steps: pd.DataFrame,
    sensor_names: Mapping[str, str] | None = None,
    smoothed: pd.DataFrame | None = None,
    figsize=(14, 6),
    y_range=None,
    step_frames: Sequence[pd.DataFrame] | None = None,
    additional_runs=(),
    colors=None, analyte=None, step_doses=None,
) -> Figure:
    """The whole run with its assay steps marked.

    This is the figure you read the step indices off: the baseline before the
    first association, and the loading step. Each step is labelled with its
    index, which is what ``build_phase_series`` and ``build_loading_series``
    take. Check the step assignment here before going further -- everything
    downstream depends on it. Full correction displays the prepared values without shifting them again.
    """
    sensor_names = sensor_names or {}
    fig, ax = plt.subplots(figsize=figsize)
    datasets = [(raw_data, sensor_names, step_frames), *additional_runs]
    columns = [c for frame, _, _ in datasets for c in frame if not c.startswith("Smoothed ")]
    colors = colors or colors_for(columns)
    styles = {name: ("-", "--", "-.")[(i // len(PALETTE)) % 3] if additional_runs else "-"
              for i, name in enumerate(columns)}

    for frame, names, steps in datasets:
        for column in (c for c in frame if c in colors):
            label = names.get(column, column)
            for block in (frame,) if steps is None else steps:
                _plot_trace(ax, block.index, block[column],
                        color=colors[column], linestyle=styles[column],
                        linewidth=0.8, alpha=0.55, zorder=2)
            smooth_column = "Smoothed " + column
            source = smoothed if smoothed is not None else frame
            if smooth_column in source.columns:
                ax.plot(source.index.to_numpy(dtype=float),
                        source[smooth_column].to_numpy(dtype=float),
                        color=colors[column], linewidth=1.4, label=label, zorder=3)
            else:
                ax.plot([], [], color=colors[column], linestyle=styles[column],
                        linewidth=1.4, label=label)

    steps_to_label = []
    for index, row in assay_steps.iterrows():
        ax.axvline(row["Step Begins"], zorder=1, **_PHASE_RULE)
        midpoint = (row["Step Begins"] + row["Step Ends"]) / 2.0
        step = row["Step Name"]
        if step_doses and index in step_doses:
            step = f"Assoc · {step_doses[index]:g} nM"
        steps_to_label.append((midpoint, f"{index} · {step}"))

    if y_range is not None:
        ax.set_ylim(*y_range)
    _style_axes(ax, title=None)
    if step_doses:
        fig.suptitle(_kinetic_title(None, analyte), y=.985, fontsize=13)
    fig.subplots_adjust(top=0.70 if step_doses else 0.78, bottom=0.29)
    _outside_legend(ax, min_columns=2)
    _label_steps(ax, steps_to_label)
    return fig


def _label_steps(ax, steps):
    """Align the labels along one baseline and spread only crowded steps."""
    if not steps:
        return
    fig = ax.figure
    points = 72 / fig.dpi
    labels = [
        ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=_MUTED,
                    rotation=90, annotation_clip=False)
        for x, label in steps
    ]
    boxes = [label.get_window_extent() for label in labels]
    centers = np.array([(box.x0 + box.x1) / 2 for box in boxes]) * points
    spacing = max(box.width for box in boxes) * points + 1
    if np.any(np.diff(centers) < spacing):
        # Average left and right passes so a crowded group stays centred.
        right = centers.copy()
        left = centers.copy()
        for i in range(1, len(centers)):
            right[i] = max(right[i], right[i - 1] + spacing)
            left[-i - 1] = min(left[-i - 1], left[-i] - spacing)
        for label, offset in zip(labels, (right + left) / 2 - centers, strict=True):
            label.set_position((offset, 3))

    # Grow the header if necessary, preserving the trace and legend heights.
    height = fig.get_figheight()
    needed = (max(box.height for box in boxes) * points + 7) / 72 + .45
    extra = needed - height * (1 - fig.subplotpars.top)
    if extra > 0:
        fig.set_figheight(height + extra)
        scale = height / (height + extra)
        fig.subplots_adjust(top=fig.subplotpars.top * scale, bottom=fig.subplotpars.bottom * scale)


def plot_phase_series(
    series_by_sensor: Mapping[str, PhaseSeries],
    smoothed_by_sensor: Mapping[str, PhaseSeries] | None = None,
    title: str | None = None,
    figsize=(12, 7),
    y_range=None,
    ncol: int = 2,
    raw_alpha: float = 0.4,
    labels=None, colors=None, *, analyte=None, concentrations_nM=None,
) -> Figure:
    """Corrected traces for every sensor, to check a correction did what you want.

    The raw trace is drawn faint under the smoothed one in the same colour;
    a smoothed line that departs from its raw trace means the smoothing
    window is too wide for that phase.
    """
    names = list(series_by_sensor)
    colors = colors or colors_for(names)
    fig, ax = plt.subplots(figsize=figsize)

    for name in names:
        color = colors[name]
        first = True
        for t, y in series_by_sensor[name].values():
            _plot_trace(ax, t, y, color=color, linewidth=1.0, alpha=raw_alpha,
                    zorder=2, label=(labels or {}).get(name, name) if first else None)
            first = False
        if smoothed_by_sensor and name in smoothed_by_sensor:
            for t, y in smoothed_by_sensor[name].values():
                _plot_trace(ax, t, y, color=color, linewidth=1.5, zorder=3)

    ax.axhline(0, color=_MUTED, linewidth=0.8, zorder=1)
    if y_range is not None:
        ax.set_ylim(*y_range)
    _style_axes(ax, ylabel="Binding (nm)",
                title=title)
    if concentrations_nM is not None and names:
        intervals = [(t[0], t[-1]) for phase, (t, _) in series_by_sensor[names[0]].items()
                     if phase.startswith("association")]
        _dose_labels(ax, intervals, concentrations_nM)
        ax.set_title(_kinetic_title(title, analyte), pad=19)
    fig.tight_layout()
    if len(names) > 1 or labels:
        _outside_legend(ax, ncol)
    return fig


def _draw_fit(ax, fit: ConcentrationSeriesFit, color: str, label: str | None,
              raw_alpha: float, show_phase_rules: bool, linestyle: str = "-"):
    _plot_trace(ax, fit.times, fit.signal, color=color, linewidth=1.4, alpha=raw_alpha, zorder=2)
    if fit.fit_times is not None:
        _plot_trace(ax, fit.fit_times, fit.fit_signal, color=color, linewidth=2.0,
                    linestyle=linestyle, zorder=3, label=label)
    elif label:
        ax.plot([], [], color=color, linewidth=2.0, label=label)
    if show_phase_rules:
        for boundary in fit.phase_breaks:
            ax.axvline(boundary, zorder=1, **_PHASE_RULE)


def plot_fit(
    fits: ConcentrationSeriesFit | Sequence[ConcentrationSeriesFit],
    title: str | None = None,
    figsize=(10, 7),
    y_range=None,
    ncol: int = 1,
    raw_alpha: float = 0.4,
    show_phase_rules: bool = True,
    labels: Mapping[str, str] | None = None,
) -> Figure:
    """Measured trace with the fitted curve on top, for one or more sensors.

    A good fit tracks the data through both association and dissociation at
    every concentration. A fit that follows the associations but misses the
    dissociations usually means the analyte is not fully coming off, which is
    what the partial-dissociation models are for.
    """
    if isinstance(fits, ConcentrationSeriesFit):
        fits = [fits]
    labels = labels or {}
    names = [f.label for f in fits]
    colors = colors_for(names)

    fig, ax = plt.subplots(figsize=figsize)
    for fit in fits:
        label = labels.get(fit.label, fit.label)
        _draw_fit(ax, fit, colors[fit.label],
                  None if fit.result is None else label,
                  raw_alpha, show_phase_rules)
        if fit.result is None:
            # Not fitted (for example a non-binder shown for comparison);
            # label the trace itself so it still appears in the legend.
            ax.plot([], [], color=colors[fit.label], linewidth=1.4,
                    alpha=raw_alpha, label=label)

    ax.axhline(0, color=_MUTED, linewidth=0.8, zorder=1)
    if y_range is not None:
        ax.set_ylim(*y_range)
    _style_axes(ax, ylabel="Binding (nm)",
                title=title)
    if fits:
        label_associations(ax, fits[0])
        ax.set_title(_kinetic_title(title, fits[0].analyte), pad=27)

    if len(fits) > 1 or any(f.result is not None for f in fits):
        _outside_legend(ax, ncol)
    fig.tight_layout()
    return fig


def plot_loading(
    aligned: Mapping[str, PhaseSeries],
    fits: Mapping[str, object] | None = None,
    sample_names: Mapping[str, str] | None = None,
    title: str = "Loading",
    figsize=(9, 6),
    y_range=None,
    ncol: int = 1,
    raw_alpha: float = 0.4,
    window=None,
    marks: Mapping[str, tuple[float, float | None]] | None = None,
    onset_curves: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    references: Sequence[str] = (),
    colors=None,
) -> Figure:
    """Loading curves, optionally with their fits.

    Read this for how evenly the sensors loaded: curves of very different
    height mean the ligand capacity differs between sensors, which makes the
    concentration proxies hard to compare.

    With ``fits``, each sensor's legend entry carries its loading verdict
    (:meth:`spyblianalyzer.loading.LoadingFit.verdict`), so a proxy that is
    not a result is not read off the figure as one.

    ``window``, a ``(start, end)`` in s, is shaded: the span a slope was
    measured over, so the reader sees which part of each curve it describes.

    ``marks``, sensor -> ``(level, time)``, draws each sensor's half capacity
    as a dotted line in its colour, up to the time it was crossed (a point)
    or across the whole step when it was not (``time`` None).

    ``onset_curves`` supplies diagnostic model lines in the measured coordinates.
    Reference traces in ``references`` are shown as solid dark lines.
    """
    sample_names = sample_names or {}
    names = list(aligned)
    colors = colors or colors_for(names)
    fig, ax = plt.subplots(figsize=(figsize[0] + (4 if len(names) > 1 else 0),
                                    max(figsize[1], len(names) * 0.21)))

    positions = {name: i for i, name in enumerate(colors)}
    controls = dict(zip(references, plt.get_cmap("Dark2").colors, strict=False))
    for name in names:
        color = colors[name]
        # Supplement colour with a different line and marker for each group of eight.
        cycle = positions[name] // len(PALETTE)
        style, marker = ("-", "--", "-.")[cycle % 3], ("o", "s", "^")[cycle % 3]
        label = sample_names.get(name, name)
        if onset_curves is not None:
            style, marker = "-", "o"
        trace_style = dict(color=color, linewidth=1.2, alpha=raw_alpha, zorder=2, linestyle=style)
        if name in references:
            shade = _INK if len(references) == 1 else np.array(controls.get(name, (0, 0, 0))) * .58
            trace_style.update(color=shade, linewidth=1.45, alpha=0.95, zorder=2.25, linestyle="-")
        if fits and name in fits:
            label = "%s: %s" % (label, fits[name].verdict())
        for i, (t, y) in enumerate(aligned[name].values()):
            _plot_trace(ax, t, y, label=label if i == 0 else None, **trace_style)
        if fits and name in fits:
            fit = fits[name]
            _plot_trace(ax, fit.fit_times, fit.fit_signal, color=color, linewidth=1.8,
                        linestyle=":", zorder=3)
        if onset_curves and name in onset_curves:
            _plot_trace(ax, *onset_curves[name], color=color,
                        linewidth=1.45, alpha=0.95, linestyle="--", zorder=2.5)
        if marks and name in marks:
            level, when = marks[name]
            times = np.asarray(aligned[name]["association"][0], dtype=float)
            end = when if when is not None else float(np.nanmax(times))
            ax.plot([float(np.nanmin(times)), end], [level, level], color=color,
                    linewidth=1.0, linestyle=":", alpha=.58, zorder=3)
            if when is not None:
                ax.plot([when], [level], marker=marker, markersize=5, color=color, zorder=4)

    ax.axhline(0, color=_MUTED, linewidth=0.8, zorder=1)
    _style_axes(ax, ylabel="Binding (nm)", title=title)
    if onset_curves is not None:
        guide = "Solid: measured   /   Dashed: exponential fit"
        if references:
            guide += "   /   Dark: NTC"
        if marks:
            guide += "   /   Dotted: estimated C/2   /   Dot: crossing"
        ax.text(.5, 1.02, guide, transform=ax.transAxes, ha="center", fontsize=9, color=_MUTED)
        ax.set_title(title, pad=28)
    if window is not None:
        ax.axvspan(*window, color=_MUTED, alpha=0.15, linewidth=0, zorder=0)
    if y_range is not None:
        ax.set_ylim(*y_range)
    paired = onset_curves is not None
    fig.subplots_adjust(right=.72 if len(names) <= 3 and not paired else .97, bottom=.21)
    if len(names) > 1 or sample_names:
        _outside_legend(ax, 2 if paired else ncol)
    return fig


def _decimal_tick(value, _position):
    whole, dot, fraction = np.format_float_positional(
        value, precision=6, fractional=False, trim="-").partition(".")
    return f"{int(whole):,}{dot}{fraction}"


def _loading_scatter_axes(n_rows):
    height = max(6.5, 2.5 + 0.33 * n_rows)
    fig, (ax, values_ax) = plt.subplots(
        1, 2, figsize=(10.9, height), width_ratios=(1.5, 1), layout="constrained")
    values_ax.set_axis_off()
    ax.set(xscale="log", yscale="log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(_decimal_tick))
        axis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5, 7)))
        axis.set_minor_formatter(FuncFormatter(_decimal_tick))
    return fig, ax, values_ax


def _loading_value_table(ax, labels, rows, widths):
    height = min(0.92, 0.34 * (len(rows) + 1) / ax.figure.get_figheight())
    table = ax.table(cellText=rows, colLabels=labels, colWidths=widths,
                     cellLoc="right", colLoc="right", bbox=(0.01, 0.94 - height, 0.98, height))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.07
        cell.set_edgecolor("#D9DEE5")
        cell.set_linewidth(0.45)
        cell.set_facecolor("#E8EEF5" if row == 0 else ("#F4F6F9" if row % 2 else "white"))
        cell.get_text().set_color(_INK)
        if row == 0:
            cell.get_text().set_weight("bold")
        if col == 0 or labels[col] == "Fit QC":
            cell.get_text().set_ha("left")


def _loading_value(value):
    return f"{value:,.1f}" if value >= 1 else _decimal_tick(value, None)


def plot_loading_legacy_scatter(table: pd.DataFrame, inter_step_correction: str = "off") -> Figure:
    """Show two readouts of the published, unsubtracted whole-step fit."""
    samples = table.loc[table["state"] != loading_ranking.STATE_REFERENCE]
    x = samples["published_proxy_nM"]
    y = samples["published_slope5_nm_per_s"] * 1000.0
    usable = np.isfinite(x) & x.gt(0) & np.isfinite(y) & y.gt(0)
    plotted = samples.loc[usable]
    fig, ax, values_ax = _loading_scatter_axes(len(plotted))
    fig.suptitle("Legacy loading readouts", fontsize=15, fontweight="bold")
    ax.set_title(f"Step correction: {inter_step_correction} | Unsubtracted loading",
                 fontsize=10, color=_MUTED, pad=12)
    if plotted.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No samples with two finite positive fit readouts",
                transform=ax.transAxes, ha="center", color=_MUTED)
        return fig

    rows = []
    color = PALETTE[0]
    left_labels = set(x[usable].sort_values(kind="stable").index[::2])
    for index, row in plotted.iterrows():
        label = row.well or row["sample"]
        verdict = row.published_verdict
        ax.scatter(x[index], y[index], marker="o", s=52, linewidths=1.3, zorder=3,
                   edgecolor=color, facecolor=color if verdict == VERDICT_USABLE else "none")
        left = index in left_labels
        ax.annotate(label, (x[index], y[index]), xytext=(-5, 5) if left else (5, -5),
                    textcoords="offset points", ha="right" if left else "left",
                    va="bottom" if left else "top", fontsize=8, color=_INK)
        slope = np.format_float_positional(y[index], precision=3, fractional=False, trim="-")
        qc = "Magnitude only" if verdict == VERDICT_ORDER_OF_MAGNITUDE else verdict.split(":", 1)[0]
        rows.append((label, _loading_value(x[index]), slope, qc))

    rmax = plotted.loc[plotted["published_verdict"] == VERDICT_USABLE, "published_Rmax_nm"]
    rmax = rmax[np.isfinite(rmax) & rmax.gt(0)]
    note = "Open markers: fit QC flag."
    if not rmax.empty:
        plateau = float(rmax.median())
        xx = np.array([x[usable].min() / 1.12, x[usable].max() * 1.12])
        guide = xx * 1e-9 * loading.SPYCATCHER003_SPYTAG003_KASS * plateau * 1000.0
        ax.plot(xx, guide, "--", color="#929292", lw=1, zorder=1,
                label=f"Fixed-plateau guide (Rmax {plateau:.3g} nm)")
        ax.legend(loc="lower right", fontsize=8)
        note += " Guide uses the initial slope k × Rmax."
    else:
        note += " Fixed-plateau guide unavailable: no usable Rmax."
    _style_axes(ax, xlabel="Whole-step concentration proxy (nM)",
                ylabel="Fitted first 5 s slope (pm/s)")
    ax.margins(x=0.10, y=0.12)
    ax.grid(True, axis="both", **_GRID)
    ax.text(0, -0.17, f"{note}\n{len(plotted)} plotted · {len(samples) - len(plotted)} sample wells omitted.",
            transform=ax.transAxes, fontsize=8, color=_MUTED, va="top")
    _loading_value_table(values_ax, ("Well", "Proxy (nM)", "Slope (pm/s)", "Fit QC"),
                         rows, (0.15, 0.21, 0.24, 0.40))
    return fig


def plot_loading_agreement(table: pd.DataFrame, inter_step_correction: str = "off") -> Figure:
    """Compare the shared-plateau fit and k_half on the same loading trace."""
    samples = table.loc[table["state"] != loading_ranking.STATE_REFERENCE]
    rates = samples["original_all_k_per_s"]
    kinds = samples["k_half_kind"]
    half = samples["k_half_per_s"].where(kinds == "point", samples["k_half_bound_per_s"])
    has_fit = samples["original_all_valid"] & np.isfinite(rates) & rates.gt(0)
    has_half = kinds.isin(("point", "lower", "upper")) & np.isfinite(half) & half.gt(0)
    usable = has_fit & has_half
    scale = 1e9 / loading.SPYCATCHER003_SPYTAG003_KASS
    x, y = rates[usable] * scale, half[usable] * scale

    fig, ax, values_ax = _loading_scatter_axes(len(x))
    fig.suptitle("Loading method agreement", fontsize=15, fontweight="bold")
    ax.set_title(f"Step correction: {inter_step_correction} | NTC subtracted where available",
                 fontsize=10, color=_MUTED, pad=12)
    if x.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.53, "No wells with two comparable estimates", transform=ax.transAxes,
                ha="center", fontsize=13)
        ax.text(0.5, 0.43,
                f"{len(samples)} sample wells · {(~has_fit).sum()} without a valid whole-step fit\n"
                f"{(~has_half).sum()} without a k_half point or bound · See loading.csv for reasons",
                transform=ax.transAxes, ha="center", color=_MUTED, linespacing=1.6)
        return fig

    lo = min(x.min(), y.min()) / 1.30
    hi = max(x.max(), y.max()) * 1.35
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.set_aspect("equal", adjustable="box")
    equality, = ax.plot([lo, hi], [lo, hi], "--", color="#929292", lw=1,
                        label="Equal estimates", zorder=1)
    _style_axes(ax, xlabel="Whole-step exponential fit proxy (nM)",
                ylabel="Half-capacity crossing proxy (nM)")
    ax.grid(True, axis="both", **_GRID)
    markers = {"point": ("o", "Point estimate"), "lower": ("^", "Lower bound"),
               "upper": ("v", "Upper bound")}
    bounds = {"lower": "≥", "upper": "≤"}
    rows = []
    plotted = samples.loc[usable]
    for index, row in plotted.iterrows():
        marker = markers[row.k_half_kind][0]
        plateau_sensitive = not row.original_excluding_occupancy_above_2_valid
        flagged = (row.state != loading_ranking.STATE_RANKABLE or row.needs_review
                   or bool(row.amount_flags) or plateau_sensitive)
        color = PALETTE[0]
        ax.scatter(x[index], y[index], marker=marker, s=52, linewidths=1.3, zorder=3,
                   edgecolor=color, facecolor="none" if flagged else color)
        label = f"{row.well or row['sample']}{'*' if plateau_sensitive else ''}"
        ax.annotate(label, (x[index], y[index]), xytext=(4, 5), textcoords="offset points",
                    fontsize=8, color=_INK)
        rows.append((label, _loading_value(x[index]),
                     bounds.get(row.k_half_kind, "") + _loading_value(y[index])))

    handles = [equality]
    handles.extend(
        Line2D([], [], linestyle="none", marker=marker, color=PALETTE[0],
               markerfacecolor="none", label=label)
        for kind, (marker, label) in markers.items() if kind in plotted["k_half_kind"].values
    )
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8)
    missing = len(samples) - len(plotted)
    ax.text(0, -0.17,
            "Open markers: QC or review flag.  * Fit fails the alternate plateau check.\n"
            f"{len(plotted)} plotted · {missing} sample wells omitted (see loading.csv).",
            transform=ax.transAxes, fontsize=8, color=_MUTED, va="top")
    _loading_value_table(values_ax, ("Well", "Whole-step fit (nM)", "k_half (nM)"),
                         rows, (0.21, 0.43, 0.36))
    return fig


#: A pseudo-column for :func:`plot_final_figure`. It cannot be an ordinary
#: column because table cells are looked up in
#: :meth:`ConcentrationSeriesFit.parameters`, whose key set is pinned by the
#: regression tests and so cannot gain entries; the verdict is read from the
#: fit instead.
VERDICT_COLUMN = "verdict"


def _format_pair(value, error) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if error is None or (isinstance(error, float) and np.isnan(error)):
        return "%.3g" % value
    return "%.3g ± %.2g" % (value, error)


#: Marks a table row whose constants were withheld, and keys the footnote that
#: says why. A dagger rather than a colour, so the reason survives printing in
#: greyscale and reading by anyone who cannot separate the hues.
WITHHELD_MARK = "†"

#: How many parameter names the footnote lists before summarising the rest.
#: ``localRmax`` on six concentrations has eight parameters and can have all
#: eight flagged, which would run off the page.
_MAX_NAMES_IN_NOTE = 4


def _name_list(names: Sequence[str]) -> str:
    if len(names) <= _MAX_NAMES_IN_NOTE:
        return ", ".join(names)
    return "%s and %d more" % (", ".join(names[:_MAX_NAMES_IN_NOTE]),
                               len(names) - _MAX_NAMES_IN_NOTE)


def _condition_note(fit: ConcentrationSeriesFit) -> str:
    """The condition number, with the caveat that makes it readable.

    Reported next to every withheld row because a degenerate fit can fall just
    under the ``error >= value`` line on one noise realisation: scanning seeds
    on a known-degenerate fit moved the relative error on ``kass`` between 0.4
    and 5e3 while this number stayed above 1e21. It has no absolute cut-off --
    parameter scaling alone puts a good three-parameter fit at ~1e15 -- so the
    caveat travels with the number rather than being left to the caption.
    """
    condition = None if fit.result is None else fit.result.condition_number
    if condition is None:
        return ""
    return (" Covariance condition number %.1e; comparable between fits of one "
            "model, not against any absolute cut-off." % condition)


def _withheld(fit: ConcentrationSeriesFit, label: str, R2_threshold: float):
    """``(cell_text, footnote)`` when the constants must not be printed.

    Return ``None`` for a reportable result. Use the same decision as
    :meth:`ConcentrationSeriesFit.not_a_result`. A high R2 alone does
    not establish that individual parameters were determined.

    A series with no fit at all (``model: "None"``, a non-binder or a reference
    trace shown for comparison) is not a withheld result: nothing was computed,
    so it reads ``n/a`` with no footnote, exactly as before.
    """
    if fit.result is None:
        return ("n/a", None)
    if not fit.result.converged:
        return ("not determined",
                "%s: the solver did not converge -- it reported no convergence "
                "criterion, or returned the initial guess unchanged.%s"
                % (label, _condition_note(fit)))
    undetermined = fit.result.unidentifiable()
    if undetermined:
        if not fit.result.covariance_available:
            return ("not determined",
                    "%s: the covariance came back singular, so none of the %d "
                    "parameters was determined. The standard errors are "
                    "reported as 0.0 there, which is an absence of information "
                    "and not a measurement of zero."
                    % (label, len(fit.result.parameters)))
        return ("not determined",
                "%s: the data did not determine %s -- each standard error is at "
                "least as large as the parameter itself, so the data are "
                "consistent with anything from about zero to about twice the "
                "fitted value.%s"
                % (label, _name_list(undetermined), _condition_note(fit)))
    if fit.verdict_code() == VERDICT_FIT_QUALITY_UNKNOWN:
        # Asked before the KD branch below, which would otherwise claim the
        # row was withheld for KD's propagated error -- untrue, and in the one
        # figure most likely to be read without the tables beside it.
        return ("not determined",
                "%s: R2 could not be computed (R2 = %s), so how closely the "
                "curve follows the data was never measured and its constants "
                "are not quoted. A gap in the measured trace, or a trace with no "
                "variation at all, is the usual cause.%s"
                % (label, fit.result.R2, _condition_note(fit)))
    if fit.not_a_result():
        # Every fitted parameter is determined, so what is left is KD: its
        # error is propagated from both rates and reaches KD itself. Named
        # here rather than left to the R2 floor below, which has nothing to
        # say about it -- these fits follow the data closely.
        relative = fit.KD_relative_error
        return ("not determined",
                "%s: kass and kdiss are each determined, but the error "
                "propagated onto KD = kdiss/kass %s, so KD -- the number this "
                "row is quoted for -- was not determined. The rate constants "
                "and their errors are in the results table.%s"
                % (label,
                   ("could not be evaluated"
                    if relative is None or not np.isfinite(relative)
                    else "reaches %.0f%% of KD itself" % (100.0 * relative)),
                   _condition_note(fit)))
    if fit.result.R2 < R2_threshold:
        return ("n/a",
                "%s: R2 = %.4f is below the %.2f floor, so the curve does not "
                "describe the data well enough to quote constants from."
                % (label, fit.result.R2, R2_threshold))
    return None


def plot_final_figure(
    fits: Sequence[ConcentrationSeriesFit],
    labels: Mapping[str, str] | None = None,
    columns: Sequence[str] = ("KD (M)", "kass (1/Ms)", "kdiss (1/s)", "RMSE/range (%)"),
    R2_threshold: float = sweep.POOR_FIT_R2,
    figsize=(10, 7),
    table_row_height: float = 0.32,
    y_range=None,
    title: str | None = None,
    *, colors=None, verdicts=None, color_key=False,
) -> Figure:
    """Plot constants only when supported. A screen can supply its own precision labels.

    The verdict is a display column, separate from the fitted parameters.
    Keep the reasons for withholding constants even if the column is hidden.
    """
    labels = labels or {}
    names = [f.label for f in fits]
    colors = colors or colors_for(names)

    n_rows = len(fits) + 1
    table_height = max(0.9, table_row_height * n_rows)
    fig = plt.figure(figsize=(figsize[0], figsize[1] + table_height))
    grid = fig.add_gridspec(2, 1, height_ratios=[figsize[1], table_height],
                            left=0.09, right=0.98, top=0.94, bottom=0.04, hspace=0.16)
    ax = fig.add_subplot(grid[0, 0])
    ax_table = fig.add_subplot(grid[1, 0])
    ax_table.axis("off")

    for fit in fits:
        _draw_fit(ax, fit, colors[fit.label], None, 0.4, show_phase_rules=False)

    ax.axhline(0, color=_MUTED, linewidth=0.8, zorder=1)
    if y_range is not None:
        ax.set_ylim(*y_range)
    _style_axes(ax, ylabel="Binding (nm)",
                title=title)
    if fits:
        label_associations(ax, fits[0])
        ax.set_title(_kinetic_title(title, fits[0].analyte), pad=27)


    header = ["Binder"] + list(columns)
    rows = []
    notes = []
    withheld_rows = set()
    for index, fit in enumerate(fits):
        label = labels.get(fit.label, fit.label)
        outcome = _withheld(fit, label, R2_threshold)
        if outcome is not None:
            cell, note = outcome
            if note is not None:
                withheld_rows.add(index)
                notes.append(note)
                label += " " + WITHHELD_MARK
        row = [("●  " if color_key else "") + label]
        parameters = {} if outcome else fit.parameters()
        for column in columns:
            if column == VERDICT_COLUMN:
                row.append(verdicts[fit.label] if verdicts is not None else fit.verdict())
            elif outcome:
                row.append(cell)
            else:
                row.append(_format_pair(*parameters.get(column, (None, None))))
        rows.append(row)

    # Grow wide tables instead of shrinking the text or clipping long names.
    lengths = [max(map(len, column)) + 4 for column in zip(header, *rows, strict=True)]
    fig.set_figwidth(max(figsize[0], sum(lengths) * .116))
    widths = [length / sum(lengths) for length in lengths]

    table = ax_table.table(cellText=rows, colLabels=header, loc="center",
                           cellLoc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)
    for (row_index, col_index), cell in table.get_celld().items():
        cell.set_edgecolor("#D9D9D9")
        if row_index == 0:
            cell.set_text_props(weight="bold", color=_INK)
            cell.set_facecolor("#F2F2F2")
            continue
        withheld = (row_index - 1) in withheld_rows
        if withheld:
            cell.set_facecolor("#FAFAFA")
        if col_index == 0:
            # The binder keeps its own colour even when withheld, so the row
            # still reads against the trace it belongs to.
            cell.set_text_props(color=colors[fits[row_index - 1].label], weight="bold")
        else:
            cell.set_text_props(color=_MUTED if withheld else _INK,
                                style="italic" if withheld else "normal")

    if notes:
        # Below the table, not in it: the footnote is prose of a length no
        # column can hold, and the table's cells are looked up by parameter
        # name. It starts under the table's own bottom edge and grows downward,
        # so it can never overlap a row; the ``bbox_inches="tight"`` that
        # `workflow.finalise` saves with keeps it in the written figure.
        fig.text(0.09, 0.015,
                 "\n".join("%s %s" % (WITHHELD_MARK, note) for note in notes),
                 ha="left", va="top", fontsize=8, color=_MUTED, wrap=True)
    return fig
