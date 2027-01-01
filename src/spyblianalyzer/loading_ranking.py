"""Loading proxies and comparisons within each plate.

Under pseudo-first-order capture, ``R(t) = C (1 - exp(-k t))`` and
``k = k_on,eff * [capturable binder]``. SpyCatcher loading sets the sensor's
capacity ``C`` assuming 1:1 capture. Interpreting rate ratios as binder amount
ratios also assumes comparable effective capture rates.

``k_half = ln 2 / t_half`` is read from the loading curve after subtracting
the sample's assigned NTC if available. It underlies each comparison. The
original shared-plateau fit on that curve can strengthen or veto a comparison
when its call survives excluding occupancy > 2 samples. The published fit on
uncorrected curves is preserved separately.

Rankable and tentative samples are compared in pairs; consistent transitive
relations give their rank intervals. These are not confidence intervals, and
agreement between algorithms is not independent confirmation: both use the
same curve and ntc. Thresholds remain conventions pending experimental
calibration. See ``docs/loading-method.md`` for the rules and their rationale.
"""

from __future__ import annotations

import json
import math
import statistics
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from . import analysis, loading
from .config import SPYCATCHER003_MW_KDA
from .phases import PhaseSeries, looks_like_reference, subtract_reference

__all__ = [
    "STATES", "STATE_REFERENCE", "STATE_NOT_RANKABLE", "STATE_APPARENT", "STATE_HIGH_BACKGROUND",
    "STATE_BELOW_HALF", "STATE_TENTATIVE", "STATE_RANKABLE", "LOADING_COLUMNS",
    "LoadingRanking", "HalfTime", "window_slope", "smooth", "held_crossing", "read_half_time",
    "rank_binders",
]

# --------------------------------------------------------------------------
# Constants. Rationale and calibration limits: docs/loading-method.md, appendix.

#: Centred smoothing half-width in seconds, and minimum measured points.
SMOOTH_HALF_S = 0.5
SMOOTH_MIN_POINTS = 3

#: Seconds the smoothed curve must remain at or above a crossing, observed throughout.
HOLD_S = 2.0

#: Maximum gap in seconds across a crossing or within its hold.
MAX_GAP_S = 1.0

#: Maximum median sampling interval in seconds; Octet records at 0.2 s.
MAX_SAMPLING_S = 0.34

#: C/2 crossings before this time in seconds give only a lower bound on k_half.
T_EARLY_S = 15.0

#: Held dips after C/2, as fractions of capacity: tentative, then no k_half.
DIP_TENTATIVE = 0.48
DIP_UNRELIABLE = 0.40

#: A curve needs this many measured points, and this many in its last
#: :data:`TAIL_S` s (the tail gives ``f_end`` and decides an upper bound).
MIN_POINTS = 20
TAIL_S = 10.0
TAIL_MIN_POINTS = 5

#: Detected: ``f_end`` (tail mean over C) at least this, the net slope over the
#: sample's window above this many of its standard errors, and the sample's own
#: raw slope positive.
F_END_MIN = 0.10
DETECTION_SE = 3.0

#: The start of the slope window for a point or an upper bound, and the window
#: for a lower bound, in s.
WINDOW_START_S = 10.0
EARLY_WINDOW_S = (5.0, T_EARLY_S)

#: ``|E_ntc| / max(E_raw, E_net)`` over the sample's window: at or above the
#: first tentative, at or above the second high background. For an ntc that
#: rises it is the share of the raw rise the ntc accounts for; for one that
#: falls, the share of the net rise the subtraction adds.
BACKGROUND_TENTATIVE = 0.2
BACKGROUND_HIGH = 0.5

#: Occupancy above the first: tentative; above the second: apparent only (no
#: expression rank). 1.3 is the flag of :func:`spyblianalyzer.loading.loading_amounts`.
OCCUPANCY_TENTATIVE = loading.OCCUPANCY_LIMIT
OCCUPANCY_APPARENT = 2.0

#: ``k70 / k_half`` outside this range: tentative (the curve is not one capture
#: exponential between 50% and 70% of capacity).
SHAPE_RANGE = (0.75, 1.33)

#: A SpyCatcher step further than this from the plate's median: tentative.
SPYCATCHER_DEVIATION = 0.20

#: Pair thresholds: both rankable, and otherwise.
THRESHOLD_RANKABLE = 1.25
THRESHOLD_OTHER = 2.0

#: Observations that are not expression comparisons (apparent-only samples
#: among themselves, and samples below half capacity against the rest) need at
#: least these ratios of bounds.
APPARENT_THRESHOLD = 1.25
OBSERVATION_THRESHOLD = 2.0
CONDITIONAL_THRESHOLD = 2.0

#: The original method's plateau is at a +/-50% bound within this fraction of
#: it (or beyond: the bound is a soft penalty), near one within the second --
#: where the original gives no second evidence.
AT_BOUND = 0.001
NEAR_BOUND = 0.05
ORIGINAL_TOLERANCE = 0.5
MIN_KT = 1.0

STATE_REFERENCE = "reference"
STATE_NOT_RANKABLE = "not rankable"
STATE_APPARENT = "apparent only"
STATE_HIGH_BACKGROUND = "high background"
STATE_BELOW_HALF = "below half capacity"
STATE_TENTATIVE = "tentative"
STATE_RANKABLE = "rankable"
STATES = (STATE_RANKABLE, STATE_TENTATIVE, STATE_BELOW_HALF, STATE_APPARENT,
          STATE_HIGH_BACKGROUND, STATE_NOT_RANKABLE, STATE_REFERENCE)
_PAIRED = (STATE_RANKABLE, STATE_TENTATIVE)

_SCENARIOS = ("all", "excluding_occupancy_above_2")

LOADING_COLUMNS = (
    # Identity and reference pairing.
    "sample", "well", "plate", "reference", "ntc_subtracted", "run", "reference_run",
    "minutes_after_reference",
    # Loading amounts, capacity and occupancy.
    "delta_SpyCatcher_nm", "u_delta_SpyCatcher_nm", "drift_SpyCatcher_nm", "capacity_nm",
    "delta_binder_raw_nm", "u_delta_binder_raw_nm", "delta_binder_ntc_corrected_nm",
    "u_delta_binder_ntc_corrected_nm", "drift_binder_nm", "occupancy", "u_occupancy",
    "occupancy_basis", "amount_flags", "amount_note",
    # Quality status and expression ranks.
    "state", "reasons", "rank_best", "rank_worst", "n_assessable", "rank_note", "needs_review",
    # Half-capacity reading and curve diagnostics.
    "k_half_per_s", "k_half_kind", "k_half_bound_per_s", "t_half_s", "k_half_problem",
    "t70_s", "shape_ratio", "dip_after_crossing", "f_end", "k_end_per_s", "ntc_coverage",
    # Detection and background diagnostics.
    "window_start_s", "window_end_s", "E_net_nm_per_s", "u_E_net_nm_per_s", "E_raw_nm_per_s",
    "E_ntc_nm_per_s", "background_ratio", "conditional_high_k_per_s", "conditional_below",
    # Pair comparisons and algorithm agreement.
    "above", "below", "not_separated_from", "unresolved_with", "observations", "pairs_json",
    "agreement_median_fold", "agreement_n_pairs",
    # Original net-curve fits, with and without occupancy > 2 samples.
    "original_all_plateau_nm", "original_all_k_per_s", "original_all_Rmax_nm",
    "original_all_bound", "original_all_kT", "original_all_verdict", "original_all_valid",
    "original_all_why",
    "original_excluding_occupancy_above_2_plateau_nm",
    "original_excluding_occupancy_above_2_k_per_s",
    "original_excluding_occupancy_above_2_Rmax_nm",
    "original_excluding_occupancy_above_2_bound", "original_excluding_occupancy_above_2_kT",
    "original_excluding_occupancy_above_2_verdict",
    "original_excluding_occupancy_above_2_valid", "original_excluding_occupancy_above_2_why",
    # Published fit and transformed screening values.
    "published_k_per_s", "published_proxy_nM", "published_slope5_nm_per_s",
    "published_Rmax_nm", "published_R2", "published_verdict",
    "ln_k_half", "log2_k_half", "note")


@dataclass
class LoadingRanking:
    """The loading table and what the figure needs."""

    #: One row per well that loads, :data:`LOADING_COLUMNS`, plate by plate.
    table: pd.DataFrame
    #: Sample -> the curve ``k_half`` was read on (net, or raw without an ntc).
    net: dict[str, PhaseSeries] = field(default_factory=dict)
    #: Sample -> ``(C/2 in nm, t_half in s or None)``, for the figure.
    marks: dict[str, tuple[float, float | None]] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Reading the curve


def window_slope(times, signal, window) -> tuple[float, float]:
    """``(slope, u)`` of a least-squares line over ``window`` (s).

    ``u`` is the slope's standard error from the residuals, inflated for their
    lag-1 autocorrelation ``rho`` by ``(1 + rho) / (1 - rho)`` -- the AR(1)
    effective sample size :func:`spyblianalyzer.loading.window_mean` uses,
    capped the same way. Gaps (NaN) are left out. NaN for both with fewer than
    three points.
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=float)
    keep = (np.isfinite(times) & np.isfinite(signal)
            & (times >= window[0]) & (times <= window[1]))
    t, y = times[keep], signal[keep]
    n = len(t)
    if n < 3 or np.ptp(t) == 0:
        return float("nan"), float("nan")
    tc = t - t.mean()
    sxx = float(np.sum(tc * tc))
    slope = float(np.sum(tc * (y - y.mean())) / sxx)
    residual = y - y.mean() - slope * tc
    squares = float(np.sum(residual * residual))
    rho = float(np.sum(residual[:-1] * residual[1:]) / squares) if squares > 0 else 0.0
    rho = min(rho, loading._MAX_LAG1_AUTOCORRELATION)
    inflation = 1.0 if rho <= 0 else (1.0 + rho) / (1.0 - rho)
    return slope, float(np.sqrt(squares / (n - 2) / sxx * inflation))


def smooth(times, signal) -> np.ndarray:
    """Centred mean of the measured points within +/- :data:`SMOOTH_HALF_S`.

    On the original time axis: a point that was not measured, or has fewer
    than :data:`SMOOTH_MIN_POINTS` measured neighbours in its window, has none.
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=float)
    measured = np.isfinite(signal) & np.isfinite(times)
    tv, yv = times[measured], signal[measured]
    sums = np.concatenate([[0.0], np.cumsum(yv)])
    lo = np.searchsorted(tv, times - SMOOTH_HALF_S - 1e-9, side="left")
    hi = np.searchsorted(tv, times + SMOOTH_HALF_S + 1e-9, side="right")
    count = hi - lo
    out = np.full(times.shape, np.nan)
    enough = measured & (count >= SMOOTH_MIN_POINTS)
    out[enough] = (sums[hi[enough]] - sums[lo[enough]]) / count[enough]
    return out


def held_crossing(times, smoothed, level, after=-np.inf) -> tuple[float, str]:
    """The first upward crossing of ``level`` held for :data:`HOLD_S`.

    ``(time, problem)``. The crossing is the first smoothed point at or above
    the level whose previous smoothed point is below it, with no gap over
    :data:`MAX_GAP_S` between the two; from it, the smoothed curve must be
    *observed* up to ``HOLD_S`` later -- points every ``MAX_GAP_S`` at most, the
    last at or past the end of the hold -- and stay at or above the level. The
    time is interpolated between the two points either side.

    Each candidate is tested in this order. If any point observed within the
    hold is back below the level, it is not a crossing and the search goes
    on -- a gap elsewhere does not matter then. Otherwise a gap across the
    crossing or inside the hold, or a hold not observed to its end, makes it
    not a held crossing either; the first such problem is kept, and returned
    only if no later candidate is a held crossing.
    """
    times = np.asarray(times, dtype=float)
    smoothed = np.asarray(smoothed, dtype=float)
    ok = np.isfinite(smoothed) & np.isfinite(times)
    tv, sv = times[ok], smoothed[ok]
    if tv.size < 2:
        return float("nan"), "no smoothed data"
    problem = ""
    for m in range(1, tv.size):
        if tv[m] <= after or not (sv[m] >= level > sv[m - 1]):
            continue
        end = tv[m] + HOLD_S
        span = (tv >= tv[m] - 1e-9) & (tv <= end + MAX_GAP_S + 1e-9)
        ts, ss = tv[span], sv[span]
        if np.any(ss[ts <= end + 1e-9] < level):
            continue                       # observed to drop back: not a crossing
        if tv[m] - tv[m - 1] > MAX_GAP_S:
            problem = problem or "a gap of %.1f s spans the crossing" % (tv[m] - tv[m - 1])
            continue
        if ts[-1] < end - 1e-9:
            problem = problem or ("crosses in the last %g s" % HOLD_S if tv[-1] < end - 1e-9
                                  else "the %g s after the crossing are not observed" % HOLD_S)
            continue
        gaps = np.diff(ts)
        if gaps.size and gaps.max() > MAX_GAP_S:
            problem = problem or "a gap of %.1f s inside the %g s hold" % (gaps.max(), HOLD_S)
            continue
        a, b = sv[m - 1], sv[m]
        return float(tv[m - 1] + (level - a) / (b - a) * (tv[m] - tv[m - 1])), ""
    return float("nan"), problem or "never crosses"


def _held_below(times, smoothed, level, after) -> bool:
    return bool(np.isfinite(held_crossing(times, -np.asarray(smoothed, dtype=float),
                                          -level, after=after)[0]))


@dataclass
class HalfTime:
    """How far a curve's crossing of half its capacity goes."""

    #: ``point``, ``lower`` (crossed before :data:`T_EARLY_S`), ``upper`` (never
    #: crossed; the step ended below C/2) or ``unreliable``.
    kind: str
    k: float = float("nan")
    #: ``ln 2 / T_EARLY_S`` for ``lower``, ``ln 2 / T`` for ``upper``.
    bound: float = float("nan")
    t_half: float = float("nan")
    t70: float = float("nan")
    #: ``k70 / k_half``, where both exist.
    shape: float = float("nan")
    #: Tail mean over C.
    f_end: float = float("nan")
    #: The last measured time.
    T: float = float("nan")
    #: Held below :data:`DIP_TENTATIVE` C after crossing.
    dip: bool = False
    problem: str = ""
    #: Why a point has no t70, when it has none.
    t70_problem: str = ""

    @property
    def at_least(self) -> float:
        return self.k if self.kind == "point" else (self.bound if self.kind == "lower" else np.nan)

    @property
    def at_most(self) -> float:
        if self.kind == "point":
            return self.k
        if self.kind == "upper":
            return self.bound
        return np.inf if self.kind == "lower" else np.nan

    @property
    def k_end(self) -> float:
        """``-ln(1 - f_end) / T``: an extrapolation, for diagnosis only."""
        if np.isfinite(self.f_end) and 0 < self.f_end < 1 and self.T > 0:
            return -math.log(1 - self.f_end) / self.T
        return float("nan")


def read_half_time(times, signal, capacity) -> HalfTime:
    """``k_half`` of one curve, in the order ``docs/loading-method.md`` gives."""
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=float)
    if not (np.isfinite(capacity) and capacity > 0):
        return HalfTime("unreliable", problem="no capacity")
    measured = np.isfinite(times) & np.isfinite(signal)
    if measured.sum() < MIN_POINTS:
        return HalfTime("unreliable", problem="fewer than %d measured points" % MIN_POINTS)
    step = float(np.median(np.diff(times[measured])))
    if step > MAX_SAMPLING_S:
        return HalfTime("unreliable", problem="sampled every %.2f s: the reading needs at "
                        "least %d points in each %g s window (the Octet's 5 Hz)"
                        % (step, SMOOTH_MIN_POINTS, 2 * SMOOTH_HALF_S))
    T = float(times[measured][-1])
    tail = measured & (times >= T - TAIL_S)
    if tail.sum() < TAIL_MIN_POINTS:
        return HalfTime("unreliable", T=T, problem="fewer than %d measured points in the "
                        "last %g s" % (TAIL_MIN_POINTS, TAIL_S))
    f_end = float(np.mean(signal[tail])) / capacity
    smoothed = smooth(times, signal)
    first = smoothed[np.isfinite(smoothed)]
    if first.size == 0:
        return HalfTime("unreliable", f_end=f_end, T=T, problem="too sparse to smooth")
    if first[0] >= 0.5 * capacity:
        return HalfTime("unreliable", f_end=f_end, T=T, problem="starts at or above C/2")
    t_half, problem = held_crossing(times, smoothed, 0.5 * capacity)
    if np.isfinite(t_half):
        if _held_below(times, smoothed, DIP_UNRELIABLE * capacity, after=t_half):
            return HalfTime("unreliable", t_half=t_half, f_end=f_end, T=T,
                            problem="falls back below %.2f C after crossing C/2" % DIP_UNRELIABLE)
        dip = _held_below(times, smoothed, DIP_TENTATIVE * capacity, after=t_half)
        if t_half < T_EARLY_S:
            return HalfTime("lower", bound=math.log(2) / T_EARLY_S, t_half=t_half, f_end=f_end,
                            T=T, dip=dip)
        k = math.log(2) / t_half
        t70, t70_problem = held_crossing(times, smoothed, 0.7 * capacity, after=t_half)
        shape = (-math.log(0.3) / t70) / k if np.isfinite(t70) else float("nan")
        return HalfTime("point", k=k, t_half=t_half, t70=t70, shape=shape, f_end=f_end, T=T,
                        dip=dip, t70_problem="" if np.isfinite(t70) else t70_problem)
    if problem == "never crosses" and f_end < 0.5:
        return HalfTime("upper", bound=math.log(2) / T, f_end=f_end, T=T)
    return HalfTime("unreliable", f_end=f_end, T=T,
                    problem=problem if problem != "never crosses"
                    else "no held crossing although the end is above C/2")


def _window(half: HalfTime) -> tuple[float, float]:
    if half.kind == "lower":
        return EARLY_WINDOW_S
    if half.kind == "point":
        return (WINDOW_START_S, half.t_half)
    return (WINDOW_START_S, half.T if np.isfinite(half.T) else np.inf)


# --------------------------------------------------------------------------
# One sample


def _association(series: PhaseSeries) -> PhaseSeries:
    only = PhaseSeries()
    only["association"] = series["association"]
    return only


def _minutes_after(later: str, earlier: str) -> float:
    try:
        return (datetime.fromisoformat(later)
                - datetime.fromisoformat(earlier)).total_seconds() / 60.0
    except (TypeError, ValueError):
        return float("nan")


def _curves(sample, aligned, reference):
    """``(times, raw, ntc or None, net series, notes)`` of one sample's binder step."""
    raw_series = _association(aligned[sample])
    times, raw = (np.asarray(a, dtype=float) for a in raw_series["association"])
    notes = []
    if reference is None or reference not in aligned:
        if reference is not None:
            notes.append("the reference %r has no loading step: not subtracted" % reference)
        return times, raw, None, raw_series, notes
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        net_series = subtract_reference(raw_series, _association(aligned[reference]))
    notes.extend(str(w.message) for w in caught)
    net = np.asarray(net_series["association"][1], dtype=float)
    return times, raw, raw - net, net_series, notes


def _assess(times, raw, ntc, capacity) -> dict:
    """``k_half``, detection and background of one sample; ntc None without one."""
    net = raw - ntc if ntc is not None else raw
    half = read_half_time(times, net, capacity)
    window = _window(half)
    E_net, u_net = window_slope(times, net, window)
    E_raw, _ = window_slope(times, raw, window)
    E_ntc, background, conditional = float("nan"), float("nan"), float("nan")
    coverage = ""
    if ntc is not None:
        E_ntc, _ = window_slope(times, ntc, window)
        denominator = max(E_raw, E_net)
        background = abs(E_ntc) / denominator if denominator > 0 else float("nan")
        covered = np.isfinite(ntc) & np.isfinite(raw)
        if (np.isfinite(raw) & ~np.isfinite(ntc)).any() and covered.any():
            ends = float(times[covered][-1]), float(times[np.isfinite(raw)][-1])
            if ends[0] < ends[1] - 1e-9:
                coverage = "the ntc ends at %.0f s, before the sample (%.0f s)" % ends
        if np.isfinite(background) and background >= BACKGROUND_HIGH:
            # The fastest the binder can be if the sample's matrix signal lies,
            # at every time, between 0 and the ntc's: raw - min(0, ntc).
            envelope = read_half_time(times, raw - np.minimum(0.0, ntc), capacity)
            conditional = envelope.at_most if envelope.kind in ("point", "upper") else np.nan
    detected = bool(np.isfinite(half.f_end) and half.f_end >= F_END_MIN
                    and E_net > DETECTION_SE * u_net and E_raw > 0)
    return dict(half=half, window=window, E_net=E_net, u_net=u_net, E_raw=E_raw, E_ntc=E_ntc,
                background=background, conditional=conditional, detected=detected,
                coverage=coverage, has_ntc=ntc is not None)


def _classify(assessment, capacity_problem, occupancy, spycatcher, median_spycatcher,
              occupancy_uncorrected=False):
    """``(state, reasons)`` for one sample, the method's section 6.

    Every condition that applies is listed, those of a state higher in the
    order included; the state is the highest of them. ``occupancy_uncorrected``:
    the occupancy is from the raw binder step although the curve is ntc-subtracted
    (the ntc's own binder amount could not be read).
    """
    stop, apparent, high, below, tentative = [], [], [], [], []
    if capacity_problem:
        stop.append(capacity_problem)
    half = assessment["half"] if assessment is not None else None
    background = assessment["background"] if assessment is not None else float("nan")
    if assessment is not None:
        if not assessment["detected"]:
            stop.append("not detected")
        if half.kind == "unreliable":
            stop.append("k_half unreliable: " + half.problem
                        + ("; " + assessment["coverage"] if assessment["coverage"] else ""))
        if np.isfinite(background) and background >= BACKGROUND_HIGH:
            high.append("background %.2f (%g or more: no comparison)"
                        % (background, BACKGROUND_HIGH))
        if half.kind == "upper":
            below.append("did not reach C/2 within %.0f s: an observation, not an expression "
                         "rank" % half.T)
        if not assessment["has_ntc"]:
            tentative.append("%s: not subtracted, background not assessable, occupancy from "
                             "the uncorrected step (bias of unknown sign)"
                             % assessment.get("no_ntc_reason", "no ntc on this plate"))
        elif occupancy_uncorrected and np.isfinite(occupancy):
            tentative.append("occupancy from the uncorrected step: the ntc's binder amount "
                             "was not read (bias of unknown sign)")
        if half.kind == "point" and not np.isfinite(half.t70):
            tentative.append("0.7 C not read (%s): shape not checked"
                             % (half.t70_problem or "never crosses"))
        elif np.isfinite(half.shape) and not SHAPE_RANGE[0] <= half.shape <= SHAPE_RANGE[1]:
            tentative.append("shape k70/k_half %.2f outside %g-%g" % ((half.shape,) + SHAPE_RANGE))
        if half.dip:
            tentative.append("drops below %.2f C after crossing C/2" % DIP_TENTATIVE)
        if np.isfinite(background) and BACKGROUND_TENTATIVE <= background < BACKGROUND_HIGH:
            tentative.append("background %.2f" % background)
        if half.kind == "lower":
            tentative.append("C/2 before %g s: lower bound" % T_EARLY_S)
    if not np.isfinite(occupancy):
        tentative.append("occupancy not assessable")
    elif occupancy > OCCUPANCY_APPARENT:
        apparent.append("occupancy %.2f above %g: apparent rate only, no expression rank"
                        % (occupancy, OCCUPANCY_APPARENT))
    elif occupancy > OCCUPANCY_TENTATIVE:
        tentative.append("occupancy %.2f" % occupancy)
    if (np.isfinite(spycatcher) and np.isfinite(median_spycatcher) and median_spycatcher > 0
            and abs(spycatcher / median_spycatcher - 1) > SPYCATCHER_DEVIATION):
        tentative.append("SpyCatcher %+.0f%% of the plate median"
                         % (100 * (spycatcher / median_spycatcher - 1)))
    reasons = stop + apparent + high + below + tentative
    for state, found in ((STATE_NOT_RANKABLE, stop), (STATE_APPARENT, apparent),
                         (STATE_HIGH_BACKGROUND, high), (STATE_BELOW_HALF, below),
                         (STATE_TENTATIVE, tentative)):
        if found:
            return state, reasons
    return STATE_RANKABLE, []


def _occupancy_alternatives(occupancy, u_occupancy) -> list[float]:
    """Occupancies just across a state threshold that lies within the reported u."""
    out = []
    if np.isfinite(occupancy) and np.isfinite(u_occupancy) and u_occupancy > 0:
        for threshold in (OCCUPANCY_TENTATIVE, OCCUPANCY_APPARENT):
            if abs(occupancy - threshold) < u_occupancy:
                out.append(threshold + 1e-9 if occupancy <= threshold else threshold - 1e-9)
    return out


# --------------------------------------------------------------------------
# The original method on the net curves


def _bound_of(Rmax, Rc) -> str:
    lower, upper = (1 - ORIGINAL_TOLERANCE) * Rc, (1 + ORIGINAL_TOLERANCE) * Rc
    if Rmax <= lower * (1 + AT_BOUND):
        return "lower"
    if Rmax >= upper * (1 - AT_BOUND):
        return "upper"
    if Rmax <= lower * (1 + NEAR_BOUND):
        return "near lower"
    if Rmax >= upper * (1 - NEAR_BOUND):
        return "near upper"
    return "free"


def _original_on_net(series: Mapping[str, PhaseSeries], samples, occupancy) -> dict:
    """``sample -> scenario -> info`` of the original method on the net curves of one plate."""
    out: dict[str, dict] = {name: {} for name in samples}
    usable = [name for name in samples
              if np.isfinite(np.asarray(series[name]["association"][1], dtype=float)).sum()
              >= MIN_POINTS]
    groups = {"all": usable,
              "excluding_occupancy_above_2": [n for n in usable
                                              if not occupancy.get(n, np.nan) > OCCUPANCY_APPARENT]}
    done: dict[tuple, tuple] = {}
    for scenario, members in groups.items():
        if len(members) < 2:
            continue
        key = tuple(members)
        if key not in done:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    Rc, result = loading.estimate_global_Rmax(series, sensors=members)
                    if not (bool(result.converged) and np.isfinite(Rc) and Rc > 0):
                        continue
                    fits = loading.fit_loading(series, sensors=usable, Rmax_center=Rc)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
            done[key] = (Rc, fits)
        Rc, fits = done[key]
        for name in usable:
            fit = fits[name]
            bound = _bound_of(fit.loading_Rmax, Rc)
            # The last *measured* time of the curve fitted: a net curve whose
            # ntc ended early has no points past it, and those do not count.
            times, values = (np.asarray(a, dtype=float) for a in series[name]["association"])
            T = float(times[np.isfinite(values) & np.isfinite(times)][-1])
            kT = fit.kass_times_conc * T
            verdict = fit.verdict()
            if fit.verdict_code() != analysis.VERDICT_USABLE:
                why = "fit: " + verdict
            elif bound.startswith("near"):
                why = "plateau near the %s bound" % bound.split()[1]
            elif bound == "free" and kT < MIN_KT:
                why = "kT %.2f below %g" % (kT, MIN_KT)
            else:
                why = ""
            out[name][scenario] = dict(plateau=Rc, k=fit.kass_times_conc, Rmax=fit.loading_Rmax,
                                       bound=bound, kT=kT, verdict=verdict, valid=not why,
                                       why=why)
    return out


def _original_call(a, b, threshold, scenario):
    """``(call, ratio)`` of the original on one pair in one scenario, or ``(None, nan)``.

    ``call`` is ``(passes, direction)``: ``passes`` +1/-1 when the ratio passes
    the threshold towards A/B, 0 when not; ``direction`` the sign of ratio - 1.
    """
    oa, ob = a["original"].get(scenario), b["original"].get(scenario)
    if not oa or not ob or not (oa["valid"] and ob["valid"]) or oa["bound"] != ob["bound"]:
        return None, float("nan")
    ratio = oa["k"] / ob["k"]
    passes = 1 if ratio >= threshold else (-1 if 1 / ratio >= threshold else 0)
    return (passes, int(np.sign(ratio - 1))), ratio


# --------------------------------------------------------------------------
# Pairs


def _k_half_call(a: HalfTime, b: HalfTime, threshold):
    """``(result, kind, ratio)``: result +1/-1/0, or None when nothing can be compared.

    ``kind`` is ``=`` for two points, ``>=``/``<=`` for a conservative bound.
    """
    if a.kind == b.kind == "point":
        ratio = a.k / b.k
        return (1 if ratio >= threshold else -1 if 1 / ratio >= threshold else 0), "=", ratio
    la, ua, lb, ub = a.at_least, a.at_most, b.at_least, b.at_most
    if np.isfinite(la) and np.isfinite(ub) and la / ub >= threshold:
        return 1, ">=", la / ub
    if np.isfinite(lb) and np.isfinite(ua) and lb / ua >= threshold:
        return -1, "<=", ua / lb
    if np.isfinite(la) and np.isfinite(ub):
        return 0, ">=", la / ub
    if np.isfinite(lb) and np.isfinite(ua):
        return 0, "<=", ua / lb
    return None, "n/a", float("nan")


def _not_comparable_why(a, b, scenario) -> str:
    """Why the original gives no ratio for a pair in one scenario."""
    why = []
    for name, record in (("A", a), ("B", b)):
        info = record["original"].get(scenario)
        if not info:
            why.append("no fit for %s" % record.get("name", name))
        elif not info["valid"]:
            why.append("%s: %s" % (record.get("name", name), info.get("why") or "not valid"))
    if why:
        return "; ".join(why)
    return "on different bounds (%s %s, %s %s)" % (
        a.get("name", "A"), a["original"][scenario]["bound"],
        b.get("name", "B"), b["original"][scenario]["bound"])


def _pair(a, b, state_a=None, state_b=None) -> dict:
    """One expression comparison, the method's section 7 table."""
    state_a, state_b = state_a or a["state"], state_b or b["state"]
    threshold = THRESHOLD_RANKABLE if state_a == state_b == STATE_RANKABLE else THRESHOLD_OTHER
    result, kind, ratio = _k_half_call(a["half"], b["half"], threshold)
    first, original_ratio = _original_call(a, b, threshold, "all")
    second, _ = _original_call(a, b, threshold, "excluding_occupancy_above_2")
    out = dict(threshold=threshold, k_kind=kind, k_ratio=ratio, original_ratio=original_ratio)
    if first is None:
        note = "original not comparable (%s)" % _not_comparable_why(a, b, "all")
    elif second is None and not all("excluding_occupancy_above_2" in s["original"]
                                    for s in (a, b)):
        note = "original: no plateau without the occupancy > 2 samples"
    elif second != first:
        note = "original changes without the occupancy > 2 samples"
    else:
        note = ""
    stable = first is not None and not note
    if result is None:
        return dict(out, result=0, tier="not separated",
                    note="no k_half evidence; the original never decides alone")
    if result == 0:
        return dict(out, result=0, tier="not separated",
                    note="k_half below the threshold" + ("; " + note if note else ""))
    if not stable:
        return dict(out, result=result, tier="k_half only", note=note)
    passes, direction = first
    if passes == result:
        return dict(out, result=result, tier="both algorithms", note="")
    if passes == -result:
        return dict(out, result=0, tier="unresolved",
                    note="the algorithms disagree past the threshold: look at the curves")
    return dict(out, result=result, tier="k_half; original %s, below the threshold"
                % ("same direction" if direction == result else
                   "without a direction (ratio 1)" if direction == 0 else "opposite direction"),
                note="")


def _ratio_text(kind, value, invert=False) -> str:
    if kind == "n/a" or not np.isfinite(value):
        return "n/a"
    if invert:
        kind, value = {"=": "=", ">=": "<=", "<=": ">="}[kind], 1 / value
    return ("%.3g" % value) if kind == "=" else "%s %.3g" % (kind, value)


def _call(pair) -> tuple:
    """What a comparison concluded, for telling two outcomes apart."""
    return pair["result"], pair["tier"] == "unresolved"


def _rank_plate(records: Mapping[str, dict]) -> dict:
    """Pairs, sensitivity, closure, consistency, ranks and observations of one plate."""
    pool = [n for n, r in records.items() if r["state"] in _PAIRED]

    def states(name):
        return [records[name]["state"]] + list(records[name]["alternative_states"])

    pairs = {}
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            pair = _pair(records[a], records[b])
            outcomes = {(_call(_pair(records[a], records[b], sa, sb))
                         if sa in _PAIRED and sb in _PAIRED else "out")
                        for sa in states(a) for sb in states(b)}
            pair["occupancy_sensitive"] = len(outcomes) > 1
            pairs[(a, b)] = pair

    # A pair with a sample outside the comparison whose occupancy, within its
    # uncertainty, could put it inside: every combination of the states either
    # could take is tried; the call is reported only when they all agree.
    hypothetical = {}
    names = list(records)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if x in pool and y in pool:
                continue
            inside_x = [s for s in states(x) if s in _PAIRED]
            inside_y = [s for s in states(y) if s in _PAIRED]
            if not inside_x or not inside_y:
                continue
            tried = [_pair(records[x], records[y], sx, sy) for sx in inside_x for sy in inside_y]
            if len({_call(p) for p in tried}) == 1:
                pair = dict(tried[0])
            else:
                pair = dict(tried[0], result=0, tier="not separated",
                            note="depends on which side of an occupancy threshold the "
                                 "samples fall")
            pair["occupancy_sensitive"] = True
            hypothetical[(x, y)] = pair

    above = {n: set() for n in pool}
    for (a, b), pair in pairs.items():
        if pair["result"] == 1:
            above[a].add(b)
        elif pair["result"] == -1:
            above[b].add(a)
    changed = True
    while changed:
        changed = False
        for a in pool:
            extra = set().union(*(above[b] for b in above[a])) - above[a] if above[a] else set()
            if extra:
                above[a] |= extra
                changed = True
    # A cycle (not possible from k_half calls alone, which order strictly)
    # withholds its members; an implied relation over an unresolved pair, the
    # two samples of that pair.
    conflicts = {name for name in pool if name in above[name]}
    for (a, b), pair in pairs.items():
        if (b in above[a] or a in above[b]) and pair["tier"] == "unresolved":
            conflicts |= {a, b}
    n = len(pool)
    ranks = {}
    for name in pool:
        if name in conflicts:
            ranks[name] = (np.nan, np.nan)
        else:
            ranks[name] = (1 + sum(name in above[o] for o in pool if o != name),
                           n - len(above[name] - {name}))

    observations = []
    for b, rb in records.items():
        if rb["state"] != STATE_BELOW_HALF:
            continue
        for a, ra in records.items():
            # Only samples whose k_half is evidence: not a high-background or
            # not-rankable sample's.
            if a == b or ra["half"] is None or ra["state"] not in _PAIRED + (STATE_APPARENT,):
                continue
            la, ub = ra["half"].at_least, rb["half"].at_most
            if np.isfinite(la) and np.isfinite(ub) and la / ub >= OBSERVATION_THRESHOLD:
                observations.append((a, b, "reaches C/2 sooner", la / ub))
    apparent = [n for n, r in records.items() if r["state"] == STATE_APPARENT]
    for a in apparent:
        for b in apparent:
            la, ub = records[a]["half"].at_least, records[b]["half"].at_most
            if a != b and np.isfinite(la) and np.isfinite(ub) and la / ub >= APPARENT_THRESHOLD:
                observations.append((a, b, "reaches C/2 sooner (apparent only)", la / ub))
    return dict(pool=pool, pairs=pairs, hypothetical=hypothetical, ranks=ranks,
                conflicts=conflicts, observations=observations, n=n)


def _entries_for(name, plate) -> list[dict]:
    """The pair list of one sample, as written to ``pairs_json``."""
    entries = []
    for (a, b), pair in list(plate["pairs"].items()) + list(plate["hypothetical"].items()):
        if name not in (a, b):
            continue
        mine = name == a
        other = b if mine else a
        result = pair["result"] if mine else -pair["result"]
        relation = {1: "above", -1: "below", 0: "not separated"}[result]
        if pair["tier"] == "unresolved":
            relation = "unresolved"
        entries.append(dict(
            other=other, kind="hypothetical" if (a, b) in plate["hypothetical"] else "expression",
            relation=relation, tier=pair["tier"], threshold=pair["threshold"],
            k_half_ratio=_ratio_text(pair["k_kind"], pair["k_ratio"], invert=not mine),
            original_ratio=_ratio_text("=", pair["original_ratio"], invert=not mine),
            occupancy_sensitive=bool(pair["occupancy_sensitive"]), note=pair["note"]))
    for a, b, what, ratio in plate["observations"]:
        if name not in (a, b):
            continue
        mine = name == a
        entries.append(dict(
            other=b if mine else a, kind="observation",
            relation=what if mine else what.replace("sooner", "later"), tier="",
            threshold=APPARENT_THRESHOLD if "apparent" in what else OBSERVATION_THRESHOLD,
            k_half_ratio=_ratio_text(">=", ratio, invert=not mine), original_ratio="n/a",
            occupancy_sensitive=False, note=""))
    return entries


def _agreement(name, records) -> tuple[float, int]:
    """Median fold difference between the two algorithms' ratios, and the count."""
    r = records[name]
    mine = r["original"].get("all")
    if r["half"] is None or r["half"].kind != "point" or not mine or not mine["valid"]:
        return float("nan"), 0
    differences = []
    for other, q in records.items():
        theirs = q["original"].get("all")
        if (other == name or q["half"] is None or q["half"].kind != "point" or not theirs
                or not theirs["valid"] or theirs["bound"] != mine["bound"]):
            continue
        differences.append(abs(math.log((r["half"].k / q["half"].k) / (mine["k"] / theirs["k"]))))
    if not differences:
        return float("nan"), 0
    return math.exp(statistics.median(differences)), len(differences)


# --------------------------------------------------------------------------
# The whole plate


def rank_binders(
    aligned: Mapping[str, PhaseSeries],
    amounts: pd.DataFrame | None,
    reference_map: Mapping[str, str] | None = None,
    binder_mw_kDa: tuple[float, float] | None = None,
    plates: Mapping[str, str] | None = None,
    runs: Mapping[str, tuple[str, str]] | None = None,
    published_fits: Mapping[str, object] | None = None,
    spycatcher_mw_kDa: float = SPYCATCHER003_MW_KDA,
    reference_aligned: Mapping[str, PhaseSeries] | None = None,
    reference_names=None,
) -> LoadingRanking:
    """The loading table of every well that loads.

    ``aligned`` is sample -> the aligned loading series
    (:func:`spyblianalyzer.workflow.analyse_loading` builds them), references
    included; ``amounts`` is :func:`spyblianalyzer.loading.loading_amounts`'
    table; ``reference_map`` sample -> its own plate's reference (a sample
    without an entry is not subtracted); ``plates`` sample -> plate (one plate
    when not given); ``runs`` sample -> ``(run label, start)``;
    ``published_fits`` the original method without whole-reference subtraction.
    ``reference_aligned`` supplies the curves before short matched-blank subtraction
    when the other view already has an exchange transient removed.
    """
    reference_map = dict(reference_map or {})
    plates = dict(plates or {})
    runs = dict(runs or {})
    published_fits = published_fits or {}
    by_sample = (amounts.set_index("sample") if amounts is not None and len(amounts)
                 else pd.DataFrame())

    def amount(sample, column):
        if sample in by_sample.index and column in by_sample.columns:
            value = by_sample.loc[sample, column]
            return value
        return float("nan")

    records: dict[str, dict] = {}
    net_curves: dict[str, PhaseSeries] = {}
    marks: dict[str, tuple[float, float | None]] = {}
    for sample in aligned:
        is_reference = (looks_like_reference(sample) or reference_map.get(sample) == sample
                        if reference_names is None else sample in reference_names)
        reference = None if is_reference else reference_map.get(sample)
        spycatcher = float(amount(sample, "delta_SpyCatcher_nm"))
        u_spycatcher = float(amount(sample, "u_delta_SpyCatcher_nm"))
        record = dict(name=sample, state=STATE_REFERENCE if is_reference else "", reasons=[],
                      half=None,
                      assessment=None, original={}, alternative_states=[], notes=[],
                      reference=reference, spycatcher=spycatcher, capacity=float("nan"),
                      occupancy=float(amount(sample, "occupancy")),
                      u_occupancy=float(amount(sample, "u_occupancy")))
        records[sample] = record
        if is_reference:
            continue
        source = (reference_aligned if reference_aligned is not None
                  and reference in aligned else aligned)
        times, raw, ntc, net_series, notes = _curves(sample, source, reference)
        record["notes"].extend(notes)
        record["ntc_subtracted"] = ntc is not None
        net_curves[sample] = net_series
        if binder_mw_kDa is None:
            record["capacity_problem"] = ("the config gives no binder (vhh, scfv or its MW in "
                                          "kDa): no capacity")
        elif sample not in by_sample.index:
            record["capacity_problem"] = "no loading amounts for it: no capacity"
        elif not np.isfinite(spycatcher):
            record["capacity_problem"] = ("SpyCatcher amount not computed (see amount_note): "
                                          "no capacity")
        elif not loading.spycatcher_measured(spycatcher, u_spycatcher):
            record["capacity_problem"] = "no SpyCatcher amount above its noise: no capacity"
        else:
            record["capacity_problem"] = ""
            record["capacity"] = spycatcher * binder_mw_kDa[0] / spycatcher_mw_kDa
        if not record["capacity_problem"]:
            record["assessment"] = _assess(times, raw, ntc, record["capacity"])
            if ntc is None and reference is not None:
                record["assessment"]["no_ntc_reason"] = ("its reference %r has no loading step"
                                                         % reference)
            record["half"] = record["assessment"]["half"]
            half = record["half"]
            marks[sample] = (0.5 * record["capacity"],
                             half.t_half if half.kind in ("point", "lower") else None)

    # Per plate: the median SpyCatcher, the states, the original method, the ranks.
    plate_of = {s: plates.get(s, "") for s in records}
    plate_results = {}
    for plate in dict.fromkeys(plate_of.values()):
        members = [s for s in records if plate_of[s] == plate]
        samples = [s for s in members if records[s]["state"] != STATE_REFERENCE]
        steps = [records[s]["spycatcher"] for s in samples
                 if np.isfinite(records[s]["spycatcher"]) and records[s]["spycatcher"] > 0]
        median = float(np.median(steps)) if steps else float("nan")
        for s in samples:
            r = records[s]

            uncorrected = (s in by_sample.index and not np.isfinite(
                float(amount(s, "delta_binder_ntc_corrected_nm"))))

            def classify(occupancy, r=r, median=median, uncorrected=uncorrected):
                return _classify(r["assessment"], r["capacity_problem"], occupancy,
                                 r["spycatcher"], median, occupancy_uncorrected=uncorrected)

            r["state"], r["reasons"] = classify(r["occupancy"])
            r["alternative_states"] = [classify(x)[0] for x in
                                       _occupancy_alternatives(r["occupancy"], r["u_occupancy"])]
        original = _original_on_net({s: net_curves[s] for s in samples}, samples,
                                    {s: records[s]["occupancy"] for s in samples})
        for s in samples:
            records[s]["original"] = original[s]
        plate_results[plate] = _rank_plate({s: records[s] for s in samples})

    rows = []
    for sample, r in records.items():
        plate = plate_of[sample]
        result = plate_results[plate]
        entries = [] if r["state"] == STATE_REFERENCE else _entries_for(
            sample, result)
        run, reference_run = runs.get(sample, ("", "")), runs.get(r["reference"] or "", ("", ""))
        half, assessment = r["half"], r["assessment"]
        best, worst = result["ranks"].get(sample, (np.nan, np.nan))
        needs_review = bool(sample in result["conflicts"]
                            or any(e["occupancy_sensitive"] or e["relation"] == "unresolved"
                                   for e in entries))
        rank_note = ""
        if sample in result["conflicts"]:
            rank_note = "inconsistent comparisons: look at the curves"
        hypothetical = sorted({e["other"] for e in entries if e["kind"] == "hypothetical"})
        if r["state"] in _PAIRED:
            others = sorted({y if x == sample else x for (x, y) in result["hypothetical"]
                             if sample in (x, y)})
            if others:
                rank_note = "; ".join(filter(None, [rank_note, "may change if %s entered the "
                                                    "comparison (occupancy near a threshold)"
                                                    % ", ".join(others)]))
        elif hypothetical:
            rank_note = ("occupancy near a threshold: would be compared with %s"
                         % ", ".join(hypothetical))
        conditional_below = ""
        if r["state"] == STATE_HIGH_BACKGROUND and np.isfinite(assessment["conditional"]):
            x = assessment["conditional"]
            below = sorted(o for o in result["pool"]
                           if np.isfinite(records[o]["half"].at_least)
                           and records[o]["half"].at_least >= CONDITIONAL_THRESHOLD * x)
            conditional_below = (
                "if its matrix signal lies between 0 and the ntc's at every time, k_half <= "
                "%.3g /s, below %s" % (x, ", ".join(below) if below else "no sample by %gx"
                                       % CONDITIONAL_THRESHOLD))
        fold, n_pairs = _agreement(sample, {s: records[s] for s in records
                                            if plate_of[s] == plate and records[s]["state"]
                                            != STATE_REFERENCE}) \
            if r["state"] != STATE_REFERENCE else (float("nan"), 0)
        published = published_fits.get(sample)
        row = dict(
            sample=sample, well=amount(sample, "well") if sample in by_sample.index else "",
            plate=plate, reference=r["reference"] or "",
            ntc_subtracted=bool(r.get("ntc_subtracted", False)),
            run=run[0], reference_run=reference_run[0] if r["reference"] else "",
            minutes_after_reference=_minutes_after(run[1], reference_run[1])
            if r["reference"] else float("nan"),
            delta_SpyCatcher_nm=r["spycatcher"],
            u_delta_SpyCatcher_nm=amount(sample, "u_delta_SpyCatcher_nm"),
            drift_SpyCatcher_nm=amount(sample, "drift_SpyCatcher_nm"),
            capacity_nm=r["capacity"],
            delta_binder_raw_nm=amount(sample, "delta_binder_raw_nm"),
            u_delta_binder_raw_nm=amount(sample, "u_delta_binder_raw_nm"),
            delta_binder_ntc_corrected_nm=amount(sample, "delta_binder_ntc_corrected_nm"),
            u_delta_binder_ntc_corrected_nm=amount(sample, "u_delta_binder_ntc_corrected_nm"),
            drift_binder_nm=amount(sample, "drift_binder_nm"),
            occupancy=r["occupancy"], u_occupancy=r["u_occupancy"],
            occupancy_basis=("" if r["state"] == STATE_REFERENCE or not np.isfinite(r["occupancy"])
                             else "ntc-corrected step"
                             if np.isfinite(amount(sample, "delta_binder_ntc_corrected_nm"))
                             else "uncorrected step"),
            amount_flags=amount(sample, "flags") if sample in by_sample.index else "",
            amount_note=amount(sample, "note") if sample in by_sample.index else "",
            state=r["state"], reasons="; ".join(r["reasons"]),
            rank_best=best, rank_worst=worst,
            n_assessable=result["n"] if r["state"] in _PAIRED else np.nan,
            rank_note=rank_note, needs_review=needs_review,
            k_half_per_s=half.k if half else np.nan, k_half_kind=half.kind if half else "",
            k_half_bound_per_s=half.bound if half else np.nan,
            t_half_s=half.t_half if half else np.nan, k_half_problem=half.problem if half else "",
            t70_s=half.t70 if half else np.nan, shape_ratio=half.shape if half else np.nan,
            dip_after_crossing=bool(half.dip) if half else False,
            f_end=half.f_end if half else np.nan, k_end_per_s=half.k_end if half else np.nan,
            ntc_coverage=assessment["coverage"] if assessment else "",
            window_start_s=assessment["window"][0] if assessment else np.nan,
            window_end_s=assessment["window"][1] if assessment else np.nan,
            E_net_nm_per_s=assessment["E_net"] if assessment else np.nan,
            u_E_net_nm_per_s=assessment["u_net"] if assessment else np.nan,
            E_raw_nm_per_s=assessment["E_raw"] if assessment else np.nan,
            E_ntc_nm_per_s=assessment["E_ntc"] if assessment else np.nan,
            background_ratio=assessment["background"] if assessment else np.nan,
            conditional_high_k_per_s=assessment["conditional"] if assessment else np.nan,
            conditional_below=conditional_below,
            above=", ".join(e["other"] for e in entries
                            if e["kind"] == "expression" and e["relation"] == "above"),
            below=", ".join(e["other"] for e in entries
                            if e["kind"] == "expression" and e["relation"] == "below"),
            not_separated_from=", ".join(e["other"] for e in entries
                                         if e["kind"] == "expression"
                                         and e["relation"] == "not separated"),
            unresolved_with=", ".join(e["other"] for e in entries
                                      if e["kind"] == "expression" and e["relation"] == "unresolved"),
            observations="; ".join("%s %s (%s)" % (e["relation"], e["other"], e["k_half_ratio"])
                                   for e in entries if e["kind"] == "observation"),
            pairs_json=json.dumps(entries, sort_keys=True),
            agreement_median_fold=fold, agreement_n_pairs=n_pairs,
            published_k_per_s=published.kass_times_conc if published else np.nan,
            published_proxy_nM=published.concentration_proxy_nM() if published else np.nan,
            published_slope5_nm_per_s=published.slope_proxy() if published else np.nan,
            published_Rmax_nm=published.loading_Rmax if published else np.nan,
            published_R2=float(published.result.R2) if published else np.nan,
            published_verdict=published.verdict() if published else "",
            ln_k_half=(math.log(half.k) if r["state"] == STATE_RANKABLE and half
                       and half.kind == "point" else np.nan),
            log2_k_half=math.log2(half.k) if half and half.kind == "point" else np.nan,
            note="; ".join(r["notes"]))
        for scenario in _SCENARIOS:
            info = r["original"].get(scenario, {})
            for key in ("plateau", "k", "Rmax", "bound", "kT", "verdict", "valid", "why"):
                column = {"plateau": "plateau_nm", "k": "k_per_s", "Rmax": "Rmax_nm"}.get(key, key)
                default = "" if key in ("bound", "verdict", "why") else (
                    False if key == "valid" else np.nan)
                row["original_%s_%s" % (scenario, column)] = info.get(key, default)
        rows.append(row)

    table = pd.DataFrame(rows, columns=list(LOADING_COLUMNS))
    order = {state: i for i, state in enumerate(STATES)}
    plate_order = {p: i for i, p in enumerate(dict.fromkeys(plate_of.values()))}
    table["_plate"] = table["plate"].map(plate_order)
    table["_state"] = table["state"].map(order)
    table["_k"] = -table["k_half_per_s"].fillna(table["k_half_bound_per_s"]).fillna(0)
    table = (table.sort_values(["_plate", "_state", "rank_best", "_k"], na_position="last")
             .drop(columns=["_plate", "_state", "_k"]).reset_index(drop=True))
    # Whole numbers, empty where there is none (not 1.0 and nan in the CSV).
    for column in ("rank_best", "rank_worst", "n_assessable"):
        table[column] = table[column].astype("Int64")
    return LoadingRanking(table=table, net=net_curves, marks=marks)
