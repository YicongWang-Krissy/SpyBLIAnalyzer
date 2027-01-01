"""Split sensor traces into steps and prepare them for kinetic fitting.

A :class:`PhaseSeries` maps each phase name to ``(times, signal)`` in order.
In ``full`` mode, align the first point of each eligible step to the mean of
the previous three readings before smoothing. ``off`` preserves step jumps.
Workflow fits disable further step merging in both modes.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise

import numpy as np
import pandas as pd
import scipy.signal

__all__ = [
    "PhaseSeries",
    "smooth",
    "too_few_to_smooth",
    "separate_into_phases",
    "build_phase_series",
    "align",
    "subtract_reference",
    "reference_coverage",
    "assign_references",
    "choose_reference",
    "looks_like_reference",
    "REFERENCE_KEYWORDS",
    "plot_range",
]

SMOOTHED_PREFIX = "Smoothed "

# Match the window used for loading amounts in loading.window_mean().
_PROTECTED_BASELINE_WINDOW_S = 30.0


def _correct_boundaries(frames, assay_steps, sensors, offsets):
    """Align each measured step once, independently for every sensor in this run."""
    shifted = frames.copy()
    cumulative = {}
    for (prev_key, prev), (key, step) in pairwise(assay_steps.iterrows()):
        previous, current = frames.get(prev_key), frames.get(key)
        end, start = float(prev["Step Ends"]), float(step["Step Begins"])
        reason = "measured"
        if previous is None or current is None:
            reason = "missing step"
        elif abs(start - end) > 0.02:
            reason = "non-adjacent step times"
        elif len(previous) < 3:
            reason = "fewer than three previous points"
        else:
            times = previous.index.to_numpy(dtype=float)
            dt = np.median(np.diff(times))
            gaps = np.diff(np.r_[times[-3:], current.index[0]])
            if np.any(gaps <= 0) or np.any(gaps > 1.5 * dt):
                reason = "gap at boundary"

        for sensor in sensors:
            row = dict(sensor=sensor, previous_step=prev_key, step=key,
                       previous_end_s=end, step_start_s=start, reason=reason,
                       status="skipped", offset_nm=0.0, cumulative_offset_nm=0.0,
                       jump_before_nm=None, residual_jump_nm=None)
            offsets.append(row)
            if reason == "measured":
                tail = previous[sensor].to_numpy(dtype=float)[-3:]
                first = float(current[sensor].iloc[0])
                if not (np.isfinite(tail).all() and np.isfinite(first)):
                    row["reason"] = "missing boundary samples"
            if row["reason"] != "measured":
                cumulative.pop(sensor, None)
                continue

            # Average only the old side. The new step may rise or fall rapidly.
            # Both endpoints here are unshifted, so add the prior offset once.
            delta = float(tail.mean() - first)
            total = cumulative.get(sensor, 0.0) + delta
            cumulative[sensor] = total
            row.update(status="corrected", offset_nm=delta, cumulative_offset_nm=total,
                       previous_point_s=float(times[-1]), next_point_s=float(current.index[0]),
                       jump_before_nm=first - tail[-1], residual_jump_nm=tail.mean() - tail[-1])
            if shifted[key] is current:
                shifted[key] = current.copy()
            shifted[key][sensor] = current[sensor] + total
    return shifted


def _correction_window(times, signal, start, end, protected, reference=None):
    """Find the measured window and the sample bracketing its end."""
    first, stop = np.searchsorted(times, [start, end])
    gaps = np.diff(times)
    if (stop >= len(times) or stop <= first or np.any(gaps <= 0)
            or np.any(gaps[first:stop] > 1.5 * np.median(gaps))
            or not np.isfinite(signal[first:stop + 1]).all()
            or reference is not None and not np.isfinite(reference[first:stop + 1]).all()):
        return first, stop, "incomplete window"
    if protected:
        last_measured = times[np.flatnonzero(np.isfinite(signal))[-1]]
        if end > last_measured - _PROTECTED_BASELINE_WINDOW_S:
            return first, stop, "protected baseline window"
    return first, stop, None


def _correct_exchange_transients(frames, windows, references, offsets, protected_steps):
    """Subtract a matched blank's departure from its window-end chord."""
    corrected = frames.copy()
    for row in offsets:
        step, sensor = row["step"], row["sensor"]
        if step not in windows:
            continue
        duration = windows[step]
        reference = references.get(sensor)
        row.update(transient_reference=reference, transient_window_s=duration)
        if reference == sensor:
            row["transient_status"] = "reference retained"
            continue
        if reference is None:
            row["transient_status"] = "no matched reference in this run"
            continue
        if row["reason"] != "measured":
            row["transient_status"] = "boundary unavailable"
            continue
        frame = frames[step]
        times = frame.index.to_numpy(dtype=float)
        start = row["next_point_s"]
        end = start + duration
        ref = frame[reference].to_numpy(dtype=float)
        y = frame[sensor].to_numpy(dtype=float)
        i, j, reason = _correction_window(times, y, start, end, step in protected_steps, ref)
        if reason is not None:
            row["transient_status"] = reason
            continue
        if corrected[step] is frame:
            corrected[step] = frame.copy()
        local = times[i + 1:j] - start
        end_value = np.interp(end, times[i:j + 1], ref[i:j + 1])
        chord = ref[i] + (end_value - ref[i]) * local / duration
        y = y.copy()
        y[i + 1:j] -= ref[i + 1:j] - chord
        corrected[step][sensor] = y
        row["transient_status"] = "corrected"
    return corrected


class PhaseSeries(OrderedDict):
    """Ordered mapping of phase name to ``[times, signal]`` arrays.

    Phase names follow the convention the analysis relies on: one
    ``baseline``, then ``association``, ``dissociation0``, ``association1``,
    ``dissociation1``, ... Alignment looks for the first name starting with
    ``association``, and the fit pairs each association with the analyte
    concentration at the same position.
    """

    def copy_arrays(self) -> PhaseSeries:
        """Deep copy, so corrections never write through to the caller's arrays."""
        out = PhaseSeries()
        for name, (t, y) in self.items():
            out[name] = [np.asarray(t).copy(), np.asarray(y).copy()]
        return out

    @property
    def phase_names(self) -> list[str]:
        return list(self.keys())

    def concatenated(self, skip_baseline: bool = True):
        """All phases end to end as ``(times, signal, phase_end_times)``.

        The phase end times become the ``Tbreak`` list the models key off.
        The baseline is normally skipped: it carries no binding information
        and the models start at the first association.
        """
        times, signal, breaks = None, None, []
        for name, (t, y) in self.items():
            if skip_baseline and name == "baseline":
                continue
            breaks.append(t[-1])
            times = t if times is None else np.hstack((times, t))
            signal = y if signal is None else np.hstack((signal, y))
        return times, signal, breaks


def smooth(profile, window_length: int, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing, with NaNs removed first and put back after.

    ``savgol_filter`` propagates NaN across the whole window, so gaps are
    dropped before filtering and reinserted at their original positions.
    """
    profile = np.array([np.nan if p == "" else p for p in profile], dtype=float)
    nan_positions = np.where(np.isnan(profile))[0]
    if len(nan_positions) > 0:
        profile = profile[~np.isnan(profile)]
    smoothed = scipy.signal.savgol_filter(
        profile, window_length=window_length, polyorder=polyorder,
        deriv=0, delta=1.0, axis=-1, mode="interp", cval=0.0)
    if len(nan_positions) > 0:
        smoothed = list(smoothed)
        for position in nan_positions:
            smoothed[position:position] = [np.nan]
        smoothed = np.array(smoothed)
    return np.asarray(smoothed)


def _window_for(n_points: int, window_length: int, phase, sensor=None,
                polyorder: int = 2, emit=print) -> int:
    """Shrink the smoothing window when a phase is too short for it.

    ``window_length`` is the ``smoothing_window_length`` setting and
    ``n_points`` the number of points actually measured in the phase -- the
    ones ``savgol_filter`` sees, gaps excluded. A Savitzky-Golay filter in
    ``mode="interp"`` needs a window no longer than the data, so a short phase
    is filtered with a shorter window instead, about half its length and odd.

    Preparation and optional fit smoothing share this rule. Report a shorter
    window via ``emit`` and raise if no window fits the polynomial order.
    """
    if n_points >= window_length * 2:
        return window_length
    reduced = 2 * int(n_points / 4) + 1
    where = "" if sensor is None else " [sensor %s]" % (sensor,)
    if too_few_to_smooth(n_points, window_length, polyorder):
        raise ValueError(
            "phase %s has %d measured data point%s, too few to smooth: the "
            "window can shrink no further than %d here and a Savitzky-Golay "
            "window has to be longer than smoothing_polyorder=%d. "
            "smoothing_window_length is %d. Lower smoothing_polyorder, or "
            "leave this phase out of the analysis.%s"
            % (phase, n_points, "" if n_points == 1 else "s", reduced,
               polyorder, window_length, where))
    emit("Potential WARNING phase %s has %d data points but "
         "smoothing_window_length is %d --> using window_length=%d%s\n"
         % (phase, n_points, window_length, reduced, where))
    return reduced


def too_few_to_smooth(n_points: int, window_length: int, polyorder: int = 2) -> bool:
    """Whether ``n_points`` measured points are too few for any smoothing window.

    The one definition of "too short to smooth": :func:`_window_for` raises on
    exactly these, :func:`separate_into_phases` leaves such a phase's smoothed
    column empty, and :func:`spyblianalyzer.workflow.prepare` leaves out the
    sample it belongs to. Zero points is too few as well, but those two check
    for an empty phase first and report it as one.
    """
    return n_points < window_length * 2 and 2 * int(n_points / 4) + 1 <= polyorder


def _is_derived_column(name: str, columns) -> bool:
    """Whether ``name`` is a smoothed copy of another column in ``columns``.

    A smoothed column inherits its source's gaps exactly, so reporting both
    would report every gap twice and name half of them after a column the
    instrument never wrote.
    """
    return (name.startswith(SMOOTHED_PREFIX)
            and name[len(SMOOTHED_PREFIX):] in set(columns))


def separate_into_phases(
    raw_data: pd.DataFrame,
    assay_steps: pd.DataFrame,
    add_smoothed: bool = True,
    window_length: int = 11,
    polyorder: int = 2,
    save: str | None = None,
    verbose: bool = True,
    inter_step_offsets: list[dict] | None = None,
    transient_windows_s: Mapping[int, float] | None = None,
    transient_references: Mapping[str, str] | None = None,
    boundary_by_sensor: dict | None = None,
    instrument_by_sensor: dict | None = None,
    protected_baseline_steps: Iterable[int] = (),
):
    """Cut the continuous trace into one block per assay step.

    Returns ``(by_phase, by_phase_by_sensor)``. The first maps step index to a
    DataFrame slice; the second maps step index to a dict of plain arrays
    (``"Times"`` plus one entry per sensor), which is what the corrections and
    fits consume.

    Times are compared rounded to 2 decimals. The instrument writes times with
    more precision than the tabulated step boundaries, and without rounding a
    point can land in the wrong phase.

    Pass an empty ``inter_step_offsets`` list to align adjacent steps before smoothing.
    A confirmed blank window acts on the shifted
    traces. Whole-reference subtraction uses the copy before that window,
    so it never subtracts the same blank twice.

    A missing measurement stays missing where it is. Blank cells in the raw
    file become NaN -- :func:`spyblianalyzer.io.read_time_interpolated_data`
    supports that deliberately, because a sensor can stop early and leave a
    short column -- and every array of a phase keeps the length of that phase's
    ``Times``, with NaN at the samples that were not measured. Two things used
    to happen instead, on a supported input: each sensor's gaps were closed up,
    which paired every later value with an earlier time, and the *shared*
    ``Times`` was then cropped to whichever sensor was shortest, so a sensor
    with nothing missing lost valid points and the message named that sensor
    rather than the one with the gap. Anything reported here now names the
    sensor the gap is in, and where in the phase it is.
    """
    by_phase: OrderedDict[int, pd.DataFrame] = OrderedDict()
    times = raw_data.index.to_numpy(dtype=float)
    rounded = np.round(times, 2)

    recorded = []
    for index, row in assay_steps.iterrows():
        begins, ends = round(row["Step Begins"], 2), round(row["Step Ends"], 2)
        mask = (rounded >= begins) & (rounded < ends)
        recorded.append((index, row.get("Step Name", ""), bool(mask.any())))
        if not mask.any():
            continue
        by_phase[index] = raw_data.loc[times[mask]]
        if verbose:
            print("step %s begins at %g s , tabulated %lf s"
                  % (index, times[mask][0], row["Step Begins"]))

    # A step with no row at all, between steps that have rows, would vanish,
    # and the phases after it would be named one step early -- a dissociation
    # fitted as an association, with nothing said. Steps missing at the start
    # or the end (an export cut short) shift nothing.
    has_rows = [has for _, _, has in recorded]
    holes = ["step %s (%s)" % (index, name)
             for k, (index, name, has) in enumerate(recorded)
             if not has and any(has_rows[:k]) and any(has_rows[k + 1:])]
    if holes:
        raise ValueError(
            "%s %s no data point in the time-interpolated data, but steps before "
            "and after %s do: every later phase would be taken for the one before it. "
            "Export the data again from the instrument rather than trimming or merging "
            "files by hand." % (", ".join(holes), "has" if len(holes) == 1 else "have",
                                "it" if len(holes) == 1 else "them"))

    matched = []
    if inter_step_offsets is not None:
        # Loading increments compare stable windows in the original instrument coordinates.
        if instrument_by_sensor is not None:
            instrument_by_sensor.update(_step_arrays(by_phase, report_gaps=False))
        by_phase = _correct_boundaries(by_phase, assay_steps, raw_data.columns, inter_step_offsets)
        if transient_windows_s:
            blank_frames = _correct_exchange_transients(
                by_phase, transient_windows_s, transient_references or {},
                inter_step_offsets, set(protected_baseline_steps))
            matched = [row for row in inter_step_offsets if row.get("transient_status") == "corrected"]

    if add_smoothed:
        by_phase = _smooth_step_frames(by_phase, window_length, polyorder)
    if matched:
        if boundary_by_sensor is not None:
            boundary_by_sensor.update(_step_arrays(by_phase, report_gaps=False))
        if add_smoothed:
            changed = {r["step"]: blank_frames[r["step"]] for r in matched}
            blank_frames = _smooth_step_frames(changed, window_length, polyorder, report=False)
        for row in matched:
            step, sensor = row["step"], row["sensor"]
            cols = [sensor]
            if add_smoothed:
                start = row["next_point_s"]
                _limit_smoothed_transient(blank_frames[step], by_phase[step], sensor,
                                          start, start + row["transient_window_s"], window_length)
                cols.append(SMOOTHED_PREFIX + sensor)
            by_phase[step] = by_phase[step].assign(**{c: blank_frames[step][c] for c in cols})

    by_phase_by_sensor = _step_arrays(by_phase)

    if save is not None:
        _save_phase_csv(by_phase_by_sensor, assay_steps, save)
    return by_phase, by_phase_by_sensor


def _limit_smoothed_transient(corrected, original, sensor, start, end, window_length):
    """Keep smoothing-induced differences inside the correction window."""
    column = SMOOTHED_PREFIX + sensor
    before = original[column].to_numpy()
    after = corrected[column].to_numpy(copy=True)
    first, stop = corrected.index.searchsorted([start, end])
    width = min(window_length // 2, (stop - first) // 2)
    tail = slice(stop - width, stop)
    weights = np.arange(width, 0, -1) / (width + 1)
    after[tail] = before[tail] + weights * (after[tail] - before[tail])
    after[:first] = before[:first]
    after[stop:] = before[stop:]
    corrected[column] = after


def _smooth_step_frames(frames, window_length, polyorder, report=True):
    by_phase = OrderedDict()
    for phase, block in frames.items():
        smoothed_columns = {}
        for column in block.columns:
            values = block[column].to_numpy(dtype=float)
            n_measured = int(np.count_nonzero(~np.isnan(values)))
            if n_measured == 0:
                # Nothing was measured on this sensor for this step. The
                # phase stays, and the column stays empty: dropping the
                # phase took it from every sensor of the run, and each
                # later phase was then named one step early -- a
                # dissociation fitted as an association -- on sensors that
                # had measured it. prepare() leaves the empty sample out.
                if report:
                    sys.stderr.write("\n**WARNING** phase %s: sensor %s has no data points\n\n"
                                     % (phase, column))
                smoothed_columns[SMOOTHED_PREFIX + column] = values.copy()
                continue
            if too_few_to_smooth(n_measured, window_length, polyorder):
                # Too few points for any window. Treated like an empty
                # column, and for the same reason: raising here stopped
                # every sensor of the run for one sensor's short phase.
                # The smoothed column stays empty, and prepare() leaves the
                # sample out, naming the phase.
                if report:
                    sys.stderr.write(
                        "\n**WARNING** phase %s: sensor %s has only %d measured data "
                        "point%s, too few to smooth (smoothing_window_length %d, "
                        "smoothing_polyorder %d); its smoothed column is left empty\n\n"
                        % (phase, column, n_measured, "" if n_measured == 1 else "s",
                           window_length, polyorder))
                smoothed_columns[SMOOTHED_PREFIX + column] = np.full_like(values, np.nan)
                continue
            # The window is chosen from the points that exist, since those
            # are the ones the filter sees, but the gaps are handed to
            # smooth() rather than removed here. smooth() takes them out,
            # filters, and puts them back at the indices they came from, so
            # a smoothed column stays sample for sample beside its raw one.
            # Removing them here compacted the column instead: every value
            # after a gap moved one place earlier, and the NaN appended
            # afterwards to restore the length landed at the end of the
            # phase rather than where the measurement is missing.
            wl = _window_for(n_measured, window_length, phase, column,
                             polyorder=polyorder, emit=print if report else lambda _message: None)
            smoothed_columns[SMOOTHED_PREFIX + column] = smooth(values, wl, polyorder)
        # No padding: smooth() reinserts the gaps it removed, so a smoothed
        # column is exactly as long as the block it came from. The padding
        # that used to sit here existed only to undo the compaction above,
        # and it undid it in the wrong place.
        by_phase[phase] = block.assign(**smoothed_columns)

    return by_phase


def _step_arrays(by_phase, report_gaps=True):
    by_phase_by_sensor: OrderedDict[int, OrderedDict[str, np.ndarray]] = OrderedDict()
    for phase, block in by_phase.items():
        entry: OrderedDict[str, np.ndarray] = OrderedDict()
        phase_times = block.index.to_numpy(dtype=float)
        # One mask for the whole phase: a row with no timestamp is no sample at
        # all and goes from every column at once, which is what keeps sample j
        # of every sensor on Times[j].
        timed = ~np.isnan(phase_times)
        entry["Times"] = phase_times[timed]
        for sensor in block.columns:
            values = block[sensor].to_numpy(dtype=float)[timed]
            gaps = np.flatnonzero(np.isnan(values))
            if report_gaps and gaps.size and not _is_derived_column(sensor, block.columns):
                sys.stderr.write(
                    "**potential issue** phase %s: sensor %s is missing %d of "
                    "%d measurements, the first at index %d (t = %g s). They "
                    "are kept as NaN where they are missing; the shared time "
                    "axis and the other sensors are untouched.\n"
                    % (phase, sensor, gaps.size, len(values), gaps[0],
                       entry["Times"][gaps[0]]))
            entry[sensor] = values
        by_phase_by_sensor[phase] = entry

    return by_phase_by_sensor


def _save_phase_csv(by_phase_by_sensor, assay_steps, save: str) -> None:
    """Write the split trace out, one row per sensor per phase."""
    if not save.endswith(".csv"):
        save += ".csv"
    directory = os.path.dirname(save)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(save, "w") as out:
        for phase, entry in by_phase_by_sensor.items():
            name = ""
            if phase in assay_steps.index:
                name = str(assay_steps.loc[phase, "Step Name"])
            out.write("%s,%s" % (phase, name))
            for key, values in entry.items():
                if key != "Times":
                    out.write(",")
                out.write(",%s,%s\n" % (key, ",".join(map(str, values))))


def build_phase_series(
    by_phase_by_sensor: Mapping,
    sensor: str,
    baseline_index: int,
    n_phases: int | None = None,
) -> PhaseSeries:
    """Assemble the phases a single-cycle fit needs, starting at the baseline.

    Everything after ``baseline_index`` is taken to alternate association and
    dissociation, which is how a kinetic titration series runs. The names are
    ``baseline``, ``association``, ``dissociation0``, ``association1``, ...
    """
    phase_keys = list(by_phase_by_sensor.keys())
    if baseline_index not in by_phase_by_sensor:
        raise KeyError("baseline index %r is not among the phases %s"
                       % (baseline_index, phase_keys))

    series = PhaseSeries()
    series["baseline"] = [by_phase_by_sensor[baseline_index]["Times"],
                          by_phase_by_sensor[baseline_index][sensor]]

    position = phase_keys.index(baseline_index)
    remaining = len(phase_keys) - position - 1
    if n_phases is not None:
        remaining = min(remaining, n_phases)

    for j in range(remaining):
        key = phase_keys[position + 1 + j]
        suffix = "" if j == 0 else "%d" % (j // 2)
        name = ("association" if j % 2 == 0 else "dissociation") + suffix
        series[name] = [by_phase_by_sensor[key]["Times"], by_phase_by_sensor[key][sensor]]
    return series


def _first_measured(values):
    """The first value of a phase, skipping a gap at the very start.

    The offsets :func:`align` reads are single points and single short means, so
    one missing sample there does not shift a trace, it turns the whole trace
    into NaN. A gap has to stay where it is (see :func:`separate_into_phases`)
    without contaminating the samples that were measured, which is the same
    rule applied to a reduction instead of to an array.

    Identical to ``values[0]`` whenever nothing is missing -- the guard runs
    first, so the arithmetic on a complete trace is untouched.
    """
    values = np.asarray(values)
    if len(values) == 0 or not np.isnan(values[0]):
        return values[0]
    measured = np.flatnonzero(~np.isnan(values))
    return values[0] if measured.size == 0 else values[measured[0]]


def _mean_measured(values):
    """Mean over the values that were measured, gaps excluded.

    Identical to ``np.mean(values)`` when there are none; see
    :func:`_first_measured` for why this matters here. NaN, without a warning,
    when every value in the window is a gap: there is nothing to average, and
    the offset is then genuinely unknown.
    """
    values = np.asarray(values)
    gaps = np.isnan(values)
    if not gaps.any():
        return np.mean(values)
    measured = values[~gaps]
    return np.mean(measured) if measured.size else np.float64("nan")


def _end_of_phase(values, n: int = 1):
    """Mean of the last ``n`` values of a phase, reaching past a gap at its end.

    The window is the last ``n`` samples, exactly as before, whenever any of
    them was measured. Only when all of them are gaps -- a phase whose tail a
    shorter reference could not cover (:func:`subtract_reference`) -- is it
    moved back to the last ``n`` measured samples, where the previous rule
    returned NaN and turned the whole merged trace into NaN with it.
    """
    values = np.asarray(values)
    tail = values[-n:]
    if n == 1 and not np.isnan(tail[0]):
        return values[-1]
    if not np.isnan(tail).all():
        return _mean_measured(tail)
    measured = values[~np.isnan(values)]
    return _mean_measured(measured[-n:]) if measured.size else np.float64("nan")


def align(
    phases: PhaseSeries,
    smoothed_phases: PhaseSeries | None = None,
    all_merged: bool = True,
    association_begins_at_zero: bool = True,
    association_start_time_to_zero: bool = False,
    align_to_begin_of_phase: str | None = None,
    align_to_phase: str = "baseline",
    verbose: bool = False,
) -> PhaseSeries:
    """Shift the response baseline and optionally the time origin.

    By default, zero the first measured point of the first association.
    When ``association_begins_at_zero=False``, use the last third of the baseline
    unless ``align_to_begin_of_phase`` selects another origin. Set
    ``association_start_time_to_zero`` to start the time axis at association.

    This low-level function defaults to ``all_merged=True``. It joins each step
    to the previous step's last three readings (mean) or last smoothed point.
    When supplied, ``smoothed_phases`` determines the offsets for the raw trace.
    """
    association_names = [name for name in phases if name.lower().startswith("association")]
    if association_begins_at_zero or association_start_time_to_zero:
        if not association_names:
            sys.stderr.write(
                "**ERROR** align(): no association phase found, returning input unchanged\n")
            return phases
        association = association_names[0]

    if (align_to_begin_of_phase is not None and association_begins_at_zero
            and align_to_begin_of_phase != association):
        sys.stderr.write(
            "**WARNING** align(): align_to_begin_of_phase=%s conflicts with "
            "association_begins_at_zero=True; ignoring the latter\n" % (align_to_begin_of_phase,))
        association_begins_at_zero = False
    if association_begins_at_zero:
        align_to_begin_of_phase = association

    subtract_time = phases[association][0][0] if association_start_time_to_zero else 0.0

    aligned = PhaseSeries()
    aligned_smoothed = PhaseSeries()
    offset_from_previous = 0.0
    last_point = None

    for j, name in enumerate(phases):
        if j > 0 and all_merged:
            source = smoothed_phases if smoothed_phases is not None else phases
            # Always the first point of the phase: it can be very steep here,
            # so an average would land off the curve.
            offset_from_previous = last_point - _first_measured(source[name][1])

        aligned[name] = [
            np.asarray(phases[name][0]).copy() - subtract_time,
            np.asarray(phases[name][1]).copy() + offset_from_previous,
        ]
        if smoothed_phases is not None:
            aligned_smoothed[name] = [
                np.asarray(smoothed_phases[name][0]).copy() - subtract_time,
                np.asarray(smoothed_phases[name][1]).copy() + offset_from_previous,
            ]
            last_point = _end_of_phase(aligned_smoothed[name][1])
        else:
            # Mean of the last three points, to damp noise on a single sample.
            last_point = _end_of_phase(aligned[name][1], 3)

    if all_merged and verbose:
        print(" align(): all_merged=True, last offset %g [used smoothed=%s]"
              % (offset_from_previous, smoothed_phases is not None))

    source = aligned_smoothed if smoothed_phases is not None else aligned
    if align_to_begin_of_phase is not None:
        offset = _first_measured(source[align_to_begin_of_phase][1])
        if verbose:
            print(" align(): zeroing at the start of %s, offset %g [used smoothed=%s]"
                  % (align_to_begin_of_phase, offset, smoothed_phases is not None))
    else:
        n = len(aligned[align_to_phase][1])
        offset = _mean_measured(source[align_to_phase][1][2 * n // 3:])
        if verbose:
            print(" align(): zeroing to the mean of the last third of %s "
                  "(%d points), offset %g [used smoothed=%s]"
                  % (align_to_phase, n - 2 * n // 3, offset, smoothed_phases is not None))

    for name in aligned:
        aligned[name][1] -= offset
    return aligned


def _same_instant(times) -> float:
    """Half a sampling interval: time stamps closer than this are one instant.

    The ``.frd`` stamps are the real acquisition times and jitter by a few ms,
    so two phases of equal length can end a few ms apart; that is not a
    longer phase.
    """
    steps = np.diff(np.asarray(times, dtype=float))
    return 0.5 * float(np.median(steps)) if steps.size else 0.0


def _phase_duration(times) -> float:
    times = np.asarray(times, dtype=float)
    return float(times[-1] - times[0]) if times.size else 0.0


def reference_coverage(phases: PhaseSeries, reference: PhaseSeries) -> list[tuple]:
    """The phases a reference cannot cover: ``(name, sample_s, reference_s)``.

    A phase is covered when the reference has it and its duration reaches the
    sample's to within half a sampling interval; see
    :func:`subtract_reference` for what happens to one that is not.
    """
    short = []
    for name, (times, _) in phases.items():
        if name not in reference:
            short.append((name, _phase_duration(times), None))
            continue
        ref_times = reference[name][0]
        if np.array_equal(np.asarray(ref_times), np.asarray(times)):
            continue
        if _phase_duration(times) > _phase_duration(ref_times) + _same_instant(ref_times):
            short.append((name, _phase_duration(times), _phase_duration(ref_times)))
    return short


def _reference_on(times, reference: PhaseSeries, name: str):
    """The reference's values for phase ``name``, on the sample's ``times``.

    Where the two phases have the same time stamps -- always, for sensors of
    one run and so for the CSV input -- this is the reference's own array, and
    the subtraction is element by element exactly as it always was.

    Otherwise the reference comes from another run, whose phases can be a
    different length. The reference is interpolated linearly onto the
    sample's times *relative to the start of the phase*, over the part of the
    phase both cover. It is never extrapolated: where the reference phase is
    shorter, the sample's samples beyond its end get NaN -- a gap, which the
    alignment and the fit already step over -- and a warning says so. The gap
    keeps the phase's time stamps, so the phase boundaries the model keys off
    stay where the instrument put them; cutting the samples off instead would
    move a boundary earlier and have the next association modelled as starting
    before it did.
    """
    if name not in reference:
        raise ValueError(
            "reference subtraction: the reference has no phase %r (it has %s), so "
            "there is nothing to subtract from that phase. The reference and the "
            "sample must run the same sequence of steps."
            % (name, list(reference)))
    ref_times, ref_values = (np.asarray(a, dtype=float) for a in reference[name])
    times = np.asarray(times, dtype=float)
    if np.array_equal(ref_times, times):
        return reference[name][1]
    if len(ref_times) == 0 or len(times) == 0:
        return np.full(len(times), np.nan)
    relative = times - times[0]
    ref_relative = ref_times - ref_times[0]
    values = np.interp(relative, ref_relative, ref_values)
    uncovered = relative > ref_relative[-1] + _same_instant(ref_times)
    if uncovered.any():
        values[uncovered] = np.nan
        warnings.warn(
            "reference subtraction, phase %s: the reference's phase lasts %.1f s and "
            "the sample's %.1f s. The reference is not extrapolated, so the last %d "
            "sample%s of the sample's phase (%.1f s) are left out as a gap; the phase "
            "keeps its time stamps." % (
                name, ref_relative[-1], relative[-1], int(uncovered.sum()),
                "" if uncovered.sum() == 1 else "s",
                relative[-1] - relative[~uncovered][-1] if (~uncovered).any()
                else relative[-1]),
            stacklevel=3)
    return values


def subtract_reference(
    phases: PhaseSeries,
    buffer_phases: PhaseSeries | None,
    non_specific_phases: PhaseSeries | None = None,
    buffer_non_specific_phases: PhaseSeries | None = None,
) -> PhaseSeries:
    """Subtract a reference sensor, and optionally a non-specific binding one.

    ``buffer_phases`` is a sensor carrying the ligand but exposed to buffer
    only, so it measures drift and bulk-index shifts. ``non_specific_phases``
    is a sensor without ligand exposed to the analyte; if its own buffer
    reference is given too, that is removed from it first.

    All series must be aligned the same way. Phase by phase, a reference that
    shares the sample's time stamps is subtracted element by element; one from
    another run, with different stamps or a different duration, is first
    interpolated onto the sample's times relative to the start of the phase,
    and never extrapolated -- see :func:`_reference_on`.
    """
    out = PhaseSeries(phases).copy_arrays()
    for name, (times, signal) in out.items():
        if buffer_phases is not None:
            signal -= _reference_on(times, buffer_phases, name)
        if non_specific_phases is not None:
            if buffer_non_specific_phases is not None:
                correction = (_reference_on(times, non_specific_phases, name)
                              - _reference_on(times, buffer_non_specific_phases, name))
            else:
                correction = _reference_on(times, non_specific_phases, name)
            signal -= correction
    return out


#: Name fragments that mark a sensor as a reference. A name matching any of
#: them, at a word boundary, is a reference; the order carries no meaning.
REFERENCE_KEYWORDS = ("reference", "ref", "ntc")

#: Names that are a reference and nothing else: with several references, one
#: named exactly this (and only one) is preferred over the first.
EXACT_REFERENCE_NAMES = ("reference", "ntc")


def _matches_keyword(name: str, keyword: str) -> bool:
    """Match a keyword unless it touches another letter.

    Digits and separators are allowed. ``ref2`` and ``ref_ntc`` match ``ref``,
    while ``prefix_sample`` does not.
    """
    return re.search(r"(?<![a-z])%s(?![a-z])" % re.escape(keyword),
                     name.lower()) is not None


def looks_like_reference(name: str,
                         keywords: Sequence[str] = REFERENCE_KEYWORDS) -> bool:
    """Check the sensor name for any reference keyword."""
    return any(_matches_keyword(name, keyword) for keyword in keywords)


def choose_reference(references: Sequence[str]) -> str:
    """Prefer a unique exact ``reference`` or ``ntc`` match, otherwise use the first."""
    exact = [name for name in references
             if name.strip().lower() in EXACT_REFERENCE_NAMES]
    return exact[0] if len(exact) == 1 else references[0]


def assign_references(sensor_names: Iterable[str],
                      candidate_keywords: Sequence[str] = REFERENCE_KEYWORDS,
                      reference_names=None):
    """Assign one shared reference for CSV input.

    Use ``reference_names`` when supplied, otherwise detect references by keyword.
    Return the sensor-to-reference mapping and all candidates. If several
    match, warn and use :func:`choose_reference`. With no match, return an
    empty mapping and list.
    """
    mapping: dict[str, str] = {}
    sensor_names = list(sensor_names)
    references = [name for name in sensor_names
                  if (looks_like_reference(name, candidate_keywords) if reference_names is None
                      else name in reference_names)]

    if not references:
        sys.stderr.write(
            "**ERROR** assign_references(): no reference sensor matched %s in %s\n"
            % (list(candidate_keywords), [s.lower() for s in sensor_names]))
        return mapping, references

    if len(references) > 1:
        chosen = choose_reference(references)
        named_exactly = sum(name.strip().lower() in EXACT_REFERENCE_NAMES
                            for name in references) == 1    # for the message only
        warnings.warn(
            "This run names %d reference sensors (%s). CSV input uses one shared "
            "reference. Using %r (%s) for every sample and leaving %s unused. "
            "To change it, set references in the config or rename mislabelled "
            "samples in the sensors mapping."
            % (len(references), references, chosen,
               "the one named exactly %r" % chosen.strip().lower() if named_exactly
               else "the first",
               [name for name in references if name != chosen]),
            stacklevel=2)
        for name in sensor_names:
            mapping[name] = chosen
        return mapping, references

    print("ONLY 1 candidate reference sensor found = %s\n assigning this one to all sensors"
          % (references[0],))
    for name in sensor_names:
        mapping[name] = references[0]
    return mapping, references


def plot_range(all_phases: Mapping[str, PhaseSeries],
               dilate_y_by: float = 0.05, dilate_x_by: float = 0.0):
    """Axis ranges covering every sensor, padded by the given fractions."""
    y_min = y_max = x_min = x_max = None
    for series in all_phases.values():
        for times, signal in series.values():
            lo, hi = np.nanmin(signal), np.nanmax(signal)
            t_lo, t_hi = np.nanmin(times), np.nanmax(times)
            y_min = lo if y_min is None else min(y_min, lo)
            y_max = hi if y_max is None else max(y_max, hi)
            x_min = t_lo if x_min is None else min(x_min, t_lo)
            x_max = t_hi if x_max is None else max(x_max, t_hi)
    y_pad = dilate_y_by * (y_max - y_min)
    x_pad = dilate_x_by * (x_max - x_min)
    return (y_min - y_pad, y_max + y_pad), (x_min - x_pad, x_max + x_pad)
