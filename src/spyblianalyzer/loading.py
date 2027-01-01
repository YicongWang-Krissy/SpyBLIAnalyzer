"""Measure SpyCatcher and binder loading and fit concentration proxies.

The covalent capture model uses ``Rmax * (1 - exp(-k t))``. Dividing the
fitted rate by an assumed association rate gives a concentration proxy.
Comparisons depend on similar effective capture kinetics and sensor
capacities. Check the fit verdict before ranking samples.

The second proxy is the average slope of the same fitted curve over about
five seconds. It depends on both the rate and capacity, so agreement with
the concentration proxy provides no independent check.

:func:`loading_amounts` measures loading increments between buffer baselines
without fitting and uses molecular weights to estimate occupancy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from . import analysis, sweep
from .config import SPYCATCHER003_MW_KDA, SPYCATCHER003_MW_UNCERTAINTY_KDA
from .fitting import FitResult, fit_curve, fit_curve_global
from .models import association_covalent
from .phases import PhaseSeries, looks_like_reference

__all__ = [
    "SPYCATCHER003_SPYTAG003_KASS",
    "LOADING_FLAG_CHECKS",
    "PROXY_NAME",
    "UNUSABLE_LOADING_VERDICTS",
    "VERDICT_POOR_FIT",
    "VERDICT_REFERENCE_CONTROL",
    "LoadingFit",
    "build_loading_series",
    "estimate_global_Rmax",
    "fit_loading",
    "loading_table",
    "LOADING_WINDOW_S",
    "window_mean",
    "loading_amounts",
    "rmax_plausibility",
    "SPYCATCHER_MIN_SE",
    "spycatcher_measured",
]

# Association rate constant for the SpyCatcher003/SpyTag003 pair, in 1/Ms: a
# value measured earlier in the lab, carried over from the original notebook.
# It is not a literature value. Keeble et al., PNAS 2019 report
# 5.5 +/- 0.6 x 10^5 1/Ms for the reaction in solution (25 C, pH 7.0), about
# 12 times this, and neither was measured on a sensor surface in a cell-free
# matrix. The concentration proxy is only as accurate as this constant --
# which is why the result is a proxy for ranking, not a concentration.
SPYCATCHER003_SPYTAG003_KASS = 44805.0

# Time at which the initial-slope proxy is evaluated, in seconds. Early enough
# that the curve is still near-linear, late enough to be above the noise.
_SLOPE_TIME_S = 5.0


def fit_loading_onset(times, response, valid):
    """Fit a diagnostic exponential anchored at the first retained measurement."""
    x, y = times[valid], response[valid]
    elapsed = x - x[0]
    start = y[0]

    def exponential(t, amplitude, rate):
        return start - amplitude * np.expm1(-rate * t)

    amplitude, rate = curve_fit(
        exponential, elapsed, y, p0=(max(0.002, y.max() - start), 0.01),
        bounds=(0, np.inf), maxfev=5000,
    )[0]
    prediction = exponential(elapsed, amplitude, rate)
    signal = np.full(times.shape, np.nan)
    signal[valid] = prediction
    residual = y - prediction
    stats = {
        "intercept_nm": start,
        "amplitude_nm": amplitude,
        "k_per_s": rate,
        "rmse_first_5_retained_s_nm": np.sqrt(np.mean(residual[elapsed < _SLOPE_TIME_S] ** 2)),
        "rmse_fit_window_nm": np.sqrt(np.mean(residual ** 2)),
    }
    return (times, signal), stats

#: How the concentration proxy is named where a verdict has to name it. It is
#: the column header of :func:`loading_table` so that the phrase in the
#: ``verdict`` cell and the column it refers to are the same string.
PROXY_NAME = "Concentration Proxy (nM)"

#: The verdict for a sensor whose sample name marks it as a reference.
#:
#: A reference sensor is loaded with everything except the binder, so it is
#: *expected* not to load: a loading fit that determines nothing there is the
#: experiment working, not a defect. What is wrong is presenting its rate as a
#: concentration next to a real one -- on the bundled example the reference
#: reports ``1.833e-07 nM`` with a standard error on ``Rmax`` of 91,596 nm,
#: which is a number-shaped absence of signal. So the proxy is withheld as a
#: verdict rather than qualified, and the fit's own diagnostics are still
#: reported beside it, because a reference that *did* load is worth seeing.
#:
#: Which names count is :func:`spyblianalyzer.phases.looks_like_reference` and
#: nothing else -- the same definition the reference subtraction uses, so a
#: sensor cannot be a reference for one and a sample for the other.
VERDICT_REFERENCE_CONTROL = "not applicable (reference control)"

#: The verdict for a fit whose parameters the data pinned down while the curve
#: it describes is not the one that was measured.
#:
#: Being determined is not the same as being right, and for the kinetic fits
#: those two questions are answered in two places: ``verdict`` says whether the
#: parameters were determined, and :meth:`spyblianalyzer.sweep.SweepResult.best`
#: refuses a fit below :data:`spyblianalyzer.sweep.POOR_FIT_R2` on top of it.
#: The loading table has no such second gate -- nothing downstream reads it --
#: so its ``verdict`` cell has to carry both answers, or it repeats in smaller
#: form the defect it was added to fix. Both tests are still the package's own,
#: :func:`spyblianalyzer.analysis.verdict_code` and
#: :func:`spyblianalyzer.sweep.check_fit_quality`, asked in that order: a fit
#: that determined nothing has the more fundamental problem, and naming its R2
#: instead would bury that.
VERDICT_POOR_FIT = "does not follow the data"

#: The verdict codes whose concentration proxy must not be read as a
#: measurement. :data:`spyblianalyzer.analysis.UNUSABLE_VERDICTS` -- so the
#: loading analysis and the kinetic analysis cannot drift apart on what "not a
#: result" means -- plus the reference, whose proxy is not a result for a
#: different reason (nothing was measured because nothing was supposed to be),
#: and :data:`VERDICT_POOR_FIT`, which is the kinetic side's ``min_R2`` refusal
#: written as a verdict because this table is where it has to be read.
UNUSABLE_LOADING_VERDICTS = analysis.UNUSABLE_VERDICTS + (
    VERDICT_REFERENCE_CONTROL, VERDICT_POOR_FIT)

#: Apply the shared checks in order. Loading has no dissociation phase,
#: so the kinetic KD uncertainty check does not apply.
LOADING_FLAG_CHECKS = (sweep.check_convergence, sweep.check_identifiability,
                       sweep.check_fit_quality)


@dataclass
class LoadingFit:
    """Loading-step fit for one sensor."""

    sensor: str
    sample: str
    result: FitResult
    fit_times: np.ndarray
    fit_signal: np.ndarray
    #: Resolved role from workflow; None preserves the standalone name heuristic.
    reference_override: bool | None = None

    @property
    def kass_times_conc(self) -> float:
        """Fitted pseudo-first-order rate, in 1/s."""
        return float(self.result.parameters[0])

    @property
    def loading_Rmax(self) -> float:
        """Fitted plateau of the loading curve, in nm."""
        return float(self.result.parameters[1])

    def concentration_proxy_nM(self, kass: float = SPYCATCHER003_SPYTAG003_KASS) -> float:
        """Rate-based concentration proxy, in nM. Ranking only -- see module docs."""
        return 1e9 * self.kass_times_conc / kass

    def concentration_proxy_error_nM(
            self, kass: float = SPYCATCHER003_SPYTAG003_KASS) -> float:
        return 1e9 * float(self.result.parameter_errors[0]) / kass

    def slope_proxy(self) -> float:
        """Average fitted response change in nm/s from the first point to the one nearest 5 s.

        Use the actual elapsed time on the fit grid. Return NaN if the interval
        is missing or has no positive duration.
        """
        index = int(np.abs(self.fit_times - _SLOPE_TIME_S).argmin())
        elapsed = float(self.fit_times[index]) - float(self.fit_times[0])
        if not np.isfinite(elapsed) or elapsed <= 0:
            return float("nan")
        return (float(self.fit_signal[index]) - float(self.fit_signal[0])) / elapsed

    @property
    def is_reference(self) -> bool:
        """Use the assigned reference status when available, otherwise check the sample name."""
        if self.reference_override is not None:
            return self.reference_override
        return looks_like_reference(self.sample)

    @property
    def unidentifiable_parameters(self) -> list[str]:
        """Names of the fitted parameters the data did not determine.

        :meth:`spyblianalyzer.fitting.FitResult.unidentifiable`, which reports
        every parameter when no covariance came back -- the case the standard
        errors cannot express, because they are stored as ``0.0`` there.
        """
        return list(self.result.unidentifiable())

    @property
    def determined(self) -> bool:
        """Whether the data pinned down both fitted parameters.

        A fit that did not converge determines nothing whatever its covariance
        says, as in
        :meth:`spyblianalyzer.analysis.ConcentrationSeriesFit.is_determined`:
        the standard errors are evaluated at a point the solver never claimed
        was the solution.
        """
        return bool(self.result.converged) and not self.unidentifiable_parameters

    def proxy_relative_error(self) -> float:
        """``abs(standard error / value)`` on the concentration proxy.

        The proxy is the fitted rate divided by a constant, so this is the
        rate's own relative error -- the constant cancels. It is passed to
        :func:`spyblianalyzer.analysis.verdict_code` as the relative error of
        the exported quantity, which for the loading step is the proxy rather
        than a ``KD``.

        Read out of :attr:`spyblianalyzer.fitting.FitResult.relative_errors`
        rather than divided here, so a rate fitted to exactly zero maps to
        infinity instead of raising -- and so there is one implementation of
        the division.
        """
        names = self.result.parameter_names
        name = names[0] if names else "p0"
        return float(self.result.relative_errors.get(name, float("nan")))

    def diagnostic_row(self) -> dict:
        """The facts the flag checks read, as the one row they expect.

        The checks in :mod:`spyblianalyzer.sweep` take a mapping and nothing
        else -- deliberately, so that they also work on a quality table read
        back from a CSV -- so a loading fit is handed to them in that shape
        instead of a second set of checks being written against
        :class:`~spyblianalyzer.fitting.FitResult`.
        """
        return {
            "converged": bool(self.result.converged),
            "covariance_available": bool(self.result.covariance_available),
            "n_unidentifiable": len(self.unidentifiable_parameters),
            "n_parameters": len(self.result.parameters),
            "R2": float(self.result.R2),
        }

    def verdict_code(self) -> str:
        """Which verdict this loading fit earns, as a bare code.

        :data:`VERDICT_REFERENCE_CONTROL` for a reference sensor, because the
        proxy is not a claim about a reference at all. Otherwise
        :func:`spyblianalyzer.analysis.verdict_code` -- the criterion the
        kinetic verdict and every gate in the package derive from -- applied to
        this fit's convergence, its count of undetermined parameters and
        :meth:`proxy_relative_error`.

        A fit that passes that criterion and still does not follow the data
        earns :data:`VERDICT_POOR_FIT`, decided by
        :func:`spyblianalyzer.sweep.check_fit_quality` against the sweep's own
        :data:`spyblianalyzer.sweep.POOR_FIT_R2` floor rather than by a second
        R2 rule written here. Identifiability is checked first.

        An ``R2`` that is not finite is decided by the shared criterion itself,
        which reports it as ``fit quality not measured`` -- the same verdict,
        in the same words, as a kinetic fit in that state.
        """
        if self.is_reference:
            return VERDICT_REFERENCE_CONTROL
        code = analysis.verdict_code(bool(self.result.converged),
                                     len(self.unidentifiable_parameters),
                                     self.proxy_relative_error(),
                                     R2=float(self.result.R2))
        if code in analysis.UNUSABLE_VERDICTS:
            return code
        if sweep.check_fit_quality(self.diagnostic_row()):
            return VERDICT_POOR_FIT
        return code

    def verdict(self) -> str:
        """The short answer to "can I use this sensor's proxy?".

        :meth:`verdict_code`, with the names of what was not determined
        appended when that is the answer -- the same shape as
        :meth:`spyblianalyzer.analysis.ConcentrationSeriesFit.verdict`, so the
        two tables are read the same way. ``order of magnitude only`` means the
        proxy places the sensor on a scale without supporting a comparison
        against another sensor on it, which for a number whose purpose is
        ranking is the distinction that matters.
        """
        code = self.verdict_code()
        if code != analysis.VERDICT_NOT_DETERMINED:
            return code
        return "%s: %s" % (code, ", ".join(self.unidentifiable_parameters or [PROXY_NAME]))

    def flags(self) -> tuple[str, ...]:
        """Every flag :data:`LOADING_FLAG_CHECKS` raises for this fit."""
        return tuple(sweep.run_checks(self.diagnostic_row(), LOADING_FLAG_CHECKS))

    def not_a_result(self) -> bool:
        """Whether this sensor's proxy must not be read as a measurement.

        :meth:`verdict_code` against :data:`UNUSABLE_LOADING_VERDICTS`, so a
        caller that wants to rank sensors by their proxy has the same one-call
        gate :meth:`spyblianalyzer.analysis.ConcentrationSeriesFit.
        not_a_result` gives the kinetic side, rather than re-deriving it from
        the standard errors.

        ``order of magnitude only`` is not included, as it is not on the
        kinetic side either: a coarse proxy is still a proxy, and dropping it
        would discard exactly the weakly expressed designs the ranking exists
        to find.
        """
        return self.verdict_code() in UNUSABLE_LOADING_VERDICTS


def build_loading_series(
    by_phase_by_sensor: Mapping,
    sensor: str,
    loading_index: int,
    include_spycatcher_loading: bool = True,
) -> PhaseSeries:
    """Assemble the phases around the loading step.

    ``loading_index`` is the step where the binder is loaded. The baseline
    before it and the baseline after are included, and optionally the
    SpyCatcher loading two steps earlier -- worth plotting to check every
    sensor took up a similar amount of SpyCatcher, since uneven SpyCatcher
    makes the concentration proxy meaningless.

    The phases are named ``association``/``dissociation`` so the shared
    alignment code applies, even though they are a loading and a wash.
    """
    keys = list(by_phase_by_sensor.keys())
    position = keys.index(loading_index)

    # One step before the loading step is the baseline, at every setting of
    # include_spycatcher_loading, so the bound belongs to the baseline and not
    # to the option. At position 0 the negative index below silently selected
    # keys[-1] -- the last step of the run -- and produced a "baseline before
    # loading" recorded minutes *after* the association, with no error raised.
    if position < 1:
        raise IndexError(
            "the loading step needs a baseline before it, and step %r is the "
            "first phase of the run" % (loading_index,))

    series = PhaseSeries()
    if include_spycatcher_loading:
        if position < 2:
            raise IndexError(
                "include_spycatcher_loading needs two steps before the loading step")
        key = keys[position - 2]
        series["SpyCatcherLoading"] = [by_phase_by_sensor[key]["Times"],
                                       by_phase_by_sensor[key][sensor]]
    baseline_key = keys[position - 1]
    series["baseline"] = [by_phase_by_sensor[baseline_key]["Times"],
                          by_phase_by_sensor[baseline_key][sensor]]
    for j in range(2):
        key = keys[position + j]
        name = "association" if j == 0 else "dissociation"
        series[name] = [by_phase_by_sensor[key]["Times"], by_phase_by_sensor[key][sensor]]
    return series


def estimate_global_Rmax(
    aligned: Mapping[str, PhaseSeries],
    sensors: Sequence[str] | None = None,
    guess: Sequence[float] = (1.5, 0.05),
) -> tuple[float, FitResult]:
    """Fit one ``Rmax`` shared across sensors, with a rate for each.

    Every sensor carries the same SpyCatcher surface, so in principle they
    share a capacity. In practice the loading traces are noisy -- residual
    impurities, uneven streptavidin, uneven SpyCatcher -- so fitting ``Rmax``
    per sensor is unstable. Fitting it globally gives a value to bound the
    per-sensor fits with instead.

    Returns ``(Rmax, full fit result)``.

    The fit result names the shared plateau ``Rmax`` and each sensor's rate
    ``kass_times_conc[<sensor>]``. The per-sensor names have to differ:
    :meth:`~.fitting.FitResult.as_dict` and
    :attr:`~.fitting.FitResult.relative_errors` are plain dicts, so one name
    repeated once per sensor collapses every rate into a single entry and
    leaves the individual values reachable only by position.
    """
    names = list(sensors) if sensors is not None else list(aligned)
    times = [aligned[name]["association"][0] for name in names]
    signals = [aligned[name]["association"][1] for name in names]

    # Rmax must come first: fit_curve_global returns shared parameters first,
    # so the model takes [Rmax, rate] and swaps them back.
    def model(t, p):
        return association_covalent(t, [p[1], p[0]])

    packed_guess = [guess[0], guess[1]]
    result = fit_curve_global(
        model, times, signals, packed_guess, local_parameter_indices=[1],
        parameter_names=["Rmax"] + ["kass_times_conc[%s]" % name for name in names])
    return float(result.parameters[0]), result


def fit_loading(
    aligned: Mapping[str, PhaseSeries],
    sample_names: Mapping[str, str] | None = None,
    sensors: Sequence[str] | None = None,
    Rmax_center: float | None = None,
    Rmax_tolerance: float = 0.5,
    rate_guess: float = 0.005,
) -> dict[str, LoadingFit]:
    """Fit each sensor's loading curve for its pseudo-first-order rate.

    ``Rmax_center`` bounds the fitted plateau to within ``Rmax_tolerance`` of
    it; pass the value from :func:`estimate_global_Rmax`. Without a bound the
    rate and the plateau trade off against each other on a curve that has not
    saturated. The bound is a penalty on the residual rather than a hard
    constraint, so a fit can settle slightly outside it.
    """
    names = list(sensors) if sensors is not None else list(aligned)
    sample_names = sample_names or {}
    fits: dict[str, LoadingFit] = {}

    bounds = None
    if Rmax_center is not None:
        bounds = [None, [(1 - Rmax_tolerance) * Rmax_center,
                         (1 + Rmax_tolerance) * Rmax_center]]

    for sensor in names:
        times, signal = aligned[sensor]["association"]
        guess = [rate_guess, Rmax_center if Rmax_center is not None else 1.2 * np.nanmax(signal)]
        result = fit_curve(
            lambda t, p: association_covalent(t, p), times, signal, guess,
            bounds=bounds, parameter_names=["KassTimesConc", "LoadingRmax"])
        fit_times, fit_signal = result.curve(
            times, lambda t, p: association_covalent(t, p), extra_fraction=0.0)
        fits[sensor] = LoadingFit(
            sensor=sensor, sample=sample_names.get(sensor, sensor),
            result=result, fit_times=fit_times, fit_signal=fit_signal)
    return fits


def loading_table(fits: Mapping[str, LoadingFit],
                  kass: float = SPYCATCHER003_SPYTAG003_KASS) -> pd.DataFrame:
    """Return each sensor's loading proxies, fit verdict and supporting diagnostics.

    The two ``Least-Squared-Error`` columns report the fitted rate's standard
    error converted to nM and the loading Rmax standard error in nm. When
    covariance is unavailable, zero errors are placeholders.
    """
    rows = []
    for sensor, fit in fits.items():
        unidentifiable = fit.unidentifiable_parameters
        if not fit.result.covariance_available:
            condition: float | str = analysis.SINGULAR_CONDITION_NUMBER
        elif fit.result.condition_number is None:
            condition = analysis.UNCOMPUTABLE_CONDITION_NUMBER
        else:
            condition = float(fit.result.condition_number)

        rows.append({
            "Sensor": sensor,
            "Sample": fit.sample,
            "verdict": fit.verdict(),
            "determined": "yes" if fit.determined else "no",
            "flags": ", ".join(fit.flags()),
            PROXY_NAME: fit.concentration_proxy_nM(kass),
            "Slope at %gs Concentration Proxy (nm/s)" % _SLOPE_TIME_S: fit.slope_proxy(),
            "Loading Rmax (nm)": fit.loading_Rmax,
            "RMSE": fit.result.RMSE,
            "RMSE/range (%)": fit.result.RMSE_over_range_percent,
            "R2": fit.result.R2,
            "Least-Squared-Error Concentration Proxy (nM)":
                fit.concentration_proxy_error_nM(kass),
            "Least-Squared-Error Loading Rmax (nm)": float(fit.result.parameter_errors[1]),
            "sum_of_squared_residuals": fit.result.sum_of_squared_residuals,
            "converged": bool(fit.result.converged),
            "covariance_available": bool(fit.result.covariance_available),
            "n_unidentifiable": len(unidentifiable),
            "unidentifiable": analysis.UNIDENTIFIABLE_SEPARATOR.join(unidentifiable),
            "condition_number": condition,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Loading amounts: model-free, from the buffer baselines
#
# What is bound to the sensor is read where the sensor sits in buffer: the
# step between the baseline before a loading and the baseline after it. Both
# ends are in the same buffer, so the bulk and matrix shifts of the loading
# well itself cancel, and nothing is fitted. The steps are found by position,
# as build_loading_series() finds them: the SpyCatcher loading two steps
# before the binder loading, a baseline between each.

#: Length of the window a baseline is averaged over: its last 30 s (the whole
#: phase when it is shorter). 150 points at the Octet's 5 Hz.
LOADING_WINDOW_S = 30.0

#: The lag-1 autocorrelation is capped here, so a window that is nothing but
#: drift still gets a finite uncertainty rather than a division by zero.
_MAX_LAG1_AUTOCORRELATION = 0.99

#: ``saturated``: the rise over the last minute of the binder step, relative to
#: the whole rise in it, is below this. The ratio is taken between the last
#: 30 s and the 30 s ending 60 s earlier, so it needs a step of 90 s or more.
SATURATION_LATE_RISE = 0.03
_SATURATION_LOOKBACK_S = 60.0

#: The SpyCatcher loading the lab aims for, in nm, and outside which a sensor
#: is flagged -- the same range PROTOCOL.md recommends. The SpyBLI paper finds
#: 0.1-0.2 nm gives good signal-to-noise with negligible mass-transport and
#: crowding artefacts, and that loading more raises both the signal and the
#: deviation from the binding models; the lab loads up to 0.3 nm, which a
#: small analyte or a weak binder can justify.
SPYCATCHER_TARGET_NM = (0.1, 0.3)

#: ``baseline not settled``: the drift that could be in a step exceeds this
#: fraction of it, and :data:`DRIFT_FLOOR_NM`. See :func:`_drift_in_step`.
DRIFT_FRACTION = 0.10
DRIFT_FLOOR_NM = 0.005

#: ``occupancy above 1.3``: more binder than SpyCatcher sites, by more than the
#: molecular weights' uncertainty can explain (about 4 standard uncertainties
#: with the VHH preset).
OCCUPANCY_LIMIT = 1.3

#: A SpyCatcher step counts as measured -- a capacity to divide by -- when it
#: is above this many of its own noise uncertainties. At or below it (a step of
#: zero, a sensor that took up nothing) there is no occupancy and no capacity.
SPYCATCHER_MIN_SE = 3.0


def spycatcher_measured(delta_nm: float, u_nm: float) -> bool:
    """Whether a SpyCatcher step gives a capacity: finite, positive, above its noise."""
    if not np.isfinite(delta_nm) or delta_nm <= 0:
        return False
    return not (np.isfinite(u_nm) and delta_nm <= SPYCATCHER_MIN_SE * u_nm)

FLAG_SATURATED = "saturated"
FLAG_BASELINE_NOT_SETTLED = "baseline not settled"
FLAG_SPYCATCHER_OUTSIDE = "SpyCatcher outside %g-%g nm" % SPYCATCHER_TARGET_NM
FLAG_OCCUPANCY_ABOVE = "occupancy above %g (excess deposition or wrong MW)" % OCCUPANCY_LIMIT

#: The kinetic Rmax against the 1:1 bound, :func:`rmax_plausibility`.
RMAX_RATIO_ABOVE = 1.3
RMAX_RATIO_BELOW = 0.2
FLAG_RMAX_ABOVE = "above the 1:1 bound: non-specific binding, aggregation or wrong MW"
FLAG_RMAX_BELOW = "mostly inactive or weak binder"

LOADING_AMOUNT_COLUMNS = (
    "sample", "well", "reference",
    "delta_SpyCatcher_nm", "u_delta_SpyCatcher_nm", "drift_SpyCatcher_nm",
    "delta_binder_raw_nm", "u_delta_binder_raw_nm", "drift_binder_nm",
    "delta_binder_ntc_corrected_nm", "u_delta_binder_ntc_corrected_nm",
    "occupancy", "u_occupancy", "flags", "note")

RMAX_PLAUSIBILITY_COLUMNS = (
    "sample", "model", "verdict", "Rmax_nm", "delta_SpyCatcher_nm", "occupancy",
    "U_nm", "E_nm", "r", "flag", "note")


def _window(times, signal, window_s: float = LOADING_WINDOW_S, end: float | None = None):
    """The measured points of the ``window_s`` seconds ending at ``end``.

    ``end`` defaults to the last measured time, so the window is the end of
    the phase; a phase shorter than the window is taken whole.
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=float)
    keep = np.isfinite(times) & np.isfinite(signal)
    times, signal = times[keep], signal[keep]
    if not len(times):
        return times, signal
    if end is None:
        end = times[-1]
    inside = (times <= end) & (times > end - window_s)
    return times[inside], signal[inside]


def window_mean(times, signal, window_s: float = LOADING_WINDOW_S,
                end: float | None = None) -> tuple[float, float]:
    """``(mean, u)`` of the last ``window_s`` seconds of a phase.

    ``u`` is the standard uncertainty of the mean from the noise alone:
    ``s / sqrt(n_eff)``, where ``n_eff = n (1 - rho) / (1 + rho)`` is the
    effective number of independent points of an AR(1) series whose lag-1
    autocorrelation is ``rho``. The Octet samples at 5 Hz, and neighbouring
    points are correlated, so ``s / sqrt(n)`` would claim far more than the
    data hold. ``rho <= 0`` gives ``n_eff = n``; ``rho`` is capped below 1.

    ``u`` is a **lower bound**. Drift, the matrix and differences between
    sensors are not in it, and they are one to two orders of magnitude larger
    on real plates; replicate sensors give the uncertainty to quote.

    NaN for ``u`` with fewer than three points; NaN for both with none.
    """
    # Correlated observations: GUM (JCGM 100:2008) clause 4.2.7 says the usual
    # standard deviation of the mean may be inappropriate for them; the AR(1)
    # effective sample size follows Zhang, Metrologia 45 (2008) 549.
    _, y = _window(times, signal, window_s, end)
    n = len(y)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(y))
    if n < 3:
        return mean, float("nan")
    deviation = y - mean
    squares = float(np.sum(deviation * deviation))
    rho = float(np.sum(deviation[:-1] * deviation[1:]) / squares) if squares > 0 else 0.0
    rho = min(rho, _MAX_LAG1_AUTOCORRELATION)
    n_eff = n if rho <= 0 else n * (1.0 - rho) / (1.0 + rho)
    return mean, float(np.std(y, ddof=1) / np.sqrt(n_eff))


def _slope_per_minute(times, signal, window_s: float = LOADING_WINDOW_S) -> float:
    """Linear drift over the last ``window_s`` seconds of a phase, in nm/min."""
    t, y = _window(times, signal, window_s)
    if len(t) < 3 or t[-1] == t[0]:
        return float("nan")
    return float(np.polyfit(t, y, 1)[0]) * 60.0


def _centre(times, signal) -> float:
    """The mean time of a phase's averaging window, in s."""
    t, _ = _window(times, signal)
    return float(np.mean(t)) if len(t) else float("nan")


def _drift_in_step(before, after) -> tuple[float, str]:
    """How much baseline drift a step read between ``before`` and ``after`` may hold.

    A step is the difference of two baseline means, so a baseline that is
    still moving puts its movement into it. Two estimates, the larger taken:
    the earlier baseline's drift carried over the time between the two
    averaging windows (what the step would contain had the baseline kept
    going), and the later baseline's drift over one more minute (how much the
    step would still change were it read a minute later -- material washing
    off after the binder shows here). Returns ``(nm, description)``.
    """
    slope_before, slope_after = _slope_per_minute(*before), _slope_per_minute(*after)
    elapsed_min = (_centre(*after) - _centre(*before)) / 60.0
    carried = abs(slope_before) * elapsed_min if np.isfinite(slope_before) else 0.0
    still = abs(slope_after) if np.isfinite(slope_after) else 0.0
    return max(carried, still), ("baseline before %+.3f nm/min, after %+.3f nm/min"
                                 % (slope_before, slope_after))


#: The steps around the binder that the amounts are read from, by offset from
#: it: baseline, SpyCatcher loading, baseline, the binder (typed LOADING or
#: ASSOC), baseline -- as ``Step Type Name`` spells them in either input.
_LOADING_LAYOUT = {-3: ("baseline",), -2: ("loading",), -1: ("baseline",),
                   0: ("loading", "association"), 1: ("baseline",)}
#: The offsets each amount is read from: a wrong step on one side leaves the
#: other amount standing (the baseline between them serves both).
_SPYCATCHER_OFFSETS, _BINDER_OFFSETS = (-3, -2, -1), (-1, 0, 1)
_EXPECTED_STEP = {-3: "baseline", -2: "SpyCatcher loading", -1: "baseline",
                  0: "binder", 1: "baseline"}


def layout_mismatch(keys: Sequence, loading_index, step_types: Mapping | None,
                    offsets: Sequence[int]) -> str:
    """What is wrong with the steps at ``offsets`` from the binder step; "" if nothing.

    ``keys`` are the run's phase keys, ``step_types`` phase key -> ``Step
    Type Name`` (None: not checked). A step missing at an offset is wrong too.
    """
    if step_types is None:
        return ""
    position = list(keys).index(loading_index)
    found = {offset: str(step_types.get(keys[position + offset], "?")).lower()
             if 0 <= position + offset < len(keys) else "none" for offset in offsets}
    if all(found[offset] in _LOADING_LAYOUT[offset] for offset in offsets):
        return ""
    return "the steps are %s, not %s" % (", ".join(found[o] for o in offsets),
                                         ", ".join(_EXPECTED_STEP[o] for o in offsets))


def _loading_row(by_sensor: Mapping, sensor: str, loading_index,
                 step_types: Mapping | None = None) -> dict:
    """One sensor's loading amounts and the flags that need only its own data.

    The baselines are found by position around the binder step, so with
    ``step_types`` (phase key -> ``Step Type Name``) the layout is checked
    first: a protocol with another step in between would otherwise have a
    step read as a baseline, and the amounts would be wrong with nothing said.
    The SpyCatcher amount and the binder amount are checked separately.
    """
    nan = float("nan")
    keys = list(by_sensor.keys())
    if loading_index not in keys:
        return {"delta_SpyCatcher_nm": nan, "u_delta_SpyCatcher_nm": nan,
                "drift_SpyCatcher_nm": nan, "delta_binder_raw_nm": nan,
                "u_delta_binder_raw_nm": nan, "drift_binder_nm": nan, "flags": [],
                "notes": ["amounts not computed: the loading step %r is not one of the "
                          "phases" % (loading_index,)]}
    position = keys.index(loading_index)
    notes: list[str] = []
    ok = {}
    for name, offsets in (("SpyCatcher", _SPYCATCHER_OFFSETS), ("binder", _BINDER_OFFSETS)):
        problem = layout_mismatch(keys, loading_index, step_types, offsets)
        ok[name] = not problem
        if problem:
            notes.append("%s amount not computed: %s" % (name, problem))
    sc_ok, binder_ok = ok["SpyCatcher"], ok["binder"]

    def phase(offset):
        at = position + offset
        if at < 0 or at >= len(keys):
            return None
        return by_sensor[keys[at]]["Times"], by_sensor[keys[at]][sensor]

    before_sc, between, after_binder, binder = phase(-3), phase(-1), phase(1), phase(0)
    b0 = window_mean(*before_sc) if before_sc else (float("nan"),) * 2
    b2 = window_mean(*between) if between else (float("nan"),) * 2
    b4 = window_mean(*after_binder) if after_binder else (float("nan"),) * 2
    if before_sc is None and sc_ok:
        notes.append("no baseline before the SpyCatcher step, so no SpyCatcher amount")
    delta_sc, u_sc = ((b2[0] - b0[0], float(np.hypot(b2[1], b0[1]))) if sc_ok
                      else (nan, nan))
    delta_b, u_b = ((b4[0] - b2[0], float(np.hypot(b4[1], b2[1]))) if binder_ok
                    else (nan, nan))

    flags: list[str] = []
    if binder is not None and binder_ok:
        t, _ = _window(*binder, window_s=np.inf)
        if len(t) and t[-1] - t[0] >= LOADING_WINDOW_S + _SATURATION_LOOKBACK_S:
            last = window_mean(*binder)[0]
            earlier = window_mean(*binder, end=t[-1] - _SATURATION_LOOKBACK_S)[0]
            rise = last - b2[0]
            if rise > 0 and (last - earlier) / rise < SATURATION_LATE_RISE:
                flags.append(FLAG_SATURATED)

    drifting, drift_in = [], {}
    for name, before, after, delta in (("SpyCatcher", before_sc, between, delta_sc),
                                       ("binder", between, after_binder, delta_b)):
        if before is None or after is None or not np.isfinite(delta):
            drift_in[name] = float("nan")
            continue
        drift, slopes = _drift_in_step(before, after)
        drift_in[name] = drift
        if drift > max(DRIFT_FRACTION * abs(delta), DRIFT_FLOOR_NM):
            share = ("%.0f%% of %.3f nm" % (100 * drift / abs(delta), delta) if delta
                     else "the step is 0 nm")
            drifting.append("%s step: up to %.3f nm of drift (%s; %s)"
                            % (name, drift, share, slopes))
    if drifting:
        flags.append(FLAG_BASELINE_NOT_SETTLED)
        notes.extend(drifting)
    low, high = SPYCATCHER_TARGET_NM
    if np.isfinite(delta_sc) and not low <= delta_sc <= high:
        flags.append(FLAG_SPYCATCHER_OUTSIDE)
    # The drift is reported, not subtracted: the settling slows during the
    # step (the baseline after it is flat), so carrying the earlier slope
    # across it would over-correct. It bounds how much of the step may be
    # drift rather than loading.
    return {"delta_SpyCatcher_nm": delta_sc, "u_delta_SpyCatcher_nm": u_sc,
            "drift_SpyCatcher_nm": drift_in["SpyCatcher"],
            "delta_binder_raw_nm": delta_b, "u_delta_binder_raw_nm": u_b,
            "drift_binder_nm": drift_in["binder"],
            "flags": flags, "notes": notes}


def loading_amounts(
    sources: Mapping[str, tuple[Mapping, str, object]],
    reference_map: Mapping[str, str] | None = None,
    binder_mw_kDa: tuple[float, float] | None = None,
    spycatcher_mw_kDa: tuple[float, float] = (SPYCATCHER003_MW_KDA,
                                              SPYCATCHER003_MW_UNCERTAINTY_KDA),
    step_types: Mapping[str, Mapping] | None = None,
    reference_names=None,
) -> pd.DataFrame:
    """How much SpyCatcher and binder each sensor carries, and the occupancy.

    ``sources`` maps each sample to ``(by_phase_by_sensor, sensor column,
    loading_index)`` -- its loading run cut into phases, as for
    :func:`build_loading_series`. ``reference_map`` maps a sample to its
    reference sample; ``binder_mw_kDa`` is ``(MW, u)``, or None to skip the
    occupancy.

    Per sample, with W the last :data:`LOADING_WINDOW_S` of a phase
    (:func:`window_mean`):

    * ``delta_SpyCatcher`` = W of the baseline after the SpyCatcher step - W
      of the baseline before it;
    * ``delta_binder_raw`` = W of the baseline after the binder step - W of
      the baseline before it;
    * ``delta_binder_ntc_corrected`` = that, less the same step on the
      sample's own reference: what the cell-free matrix alone leaves on a
      sensor. One reference gives no estimate of how much that varies between
      sensors, which the note says;
    * ``occupancy`` = (delta_binder / MW_binder) / (delta_SpyCatcher /
      MW_SpyCatcher): binder molecules per SpyCatcher, if the shift is
      proportional to the mass bound. From the corrected step, or the raw one
      where there is no reference (said in the note). None, with the reason,
      when the SpyCatcher step is not above :data:`SPYCATCHER_MIN_SE` of its
      own uncertainty (:func:`spycatcher_measured`). About 1 is a surface
      filled 1:1; below 1, not filled (and only then does the amount say
      anything about the binder's concentration).

    Every ``u`` is the noise-only standard uncertainty -- a lower bound, see
    :func:`window_mean` -- combined in quadrature for a difference and by
    first-order propagation for the occupancy, which includes the molecular
    weights' uncertainties.

    ``flags``, where they apply: ``saturated`` (the binder step rose less than
    3% of its total rise in its last minute), ``baseline not settled`` (the
    drift a step may hold, :func:`_drift_in_step`, exceeds 10% of it and
    0.005 nm), ``SpyCatcher outside 0.1-0.3 nm`` and ``occupancy above 1.3``.

    ``step_types`` (sample -> phase key -> ``Step Type Name``), when given,
    has each sensor's layout checked before its amounts are read; a sensor
    whose steps around the binder are not baseline, SpyCatcher loading,
    baseline, binder, baseline gets NaN and a note saying what was found.
    Use unshifted instrument readings for both samples and references.
    """
    reference_map = reference_map or {}
    step_types = step_types or {}
    rows = {sample: _loading_row(*source, step_types.get(sample))
            for sample, source in sources.items()}
    mw_sc, u_mw_sc = spycatcher_mw_kDa
    out = []
    for sample, (_, sensor, _) in sources.items():
        row = rows[sample]
        notes = list(row.pop("notes"))
        flags = row.pop("flags")
        reference = reference_map.get(sample)
        is_reference = (reference == sample or looks_like_reference(sample)
                        if reference_names is None else sample in reference_names)
        corrected = u_corrected = float("nan")
        if is_reference:
            notes.append("reference: its binder step is the matrix signal the samples' "
                         "correction subtracts")
        elif reference is None:
            notes.append("no reference, so the binder step is not ntc-corrected")
        elif reference not in rows:
            notes.append("the reference %r has no loading step, so the binder step is not "
                         "ntc-corrected" % reference)
        else:
            ntc = rows[reference]
            corrected = row["delta_binder_raw_nm"] - ntc["delta_binder_raw_nm"]
            u_corrected = float(np.hypot(row["u_delta_binder_raw_nm"],
                                         ntc["u_delta_binder_raw_nm"]))
            if np.isfinite(ntc["delta_binder_raw_nm"]):
                notes.append("ntc-corrected with one reference (%s): how much the matrix "
                             "signal varies between sensors is not estimated" % reference)
            else:
                notes.append("the reference %r has no binder amount, so the binder step is "
                             "not ntc-corrected" % reference)

        occupancy = u_occupancy = float("nan")
        delta_sc = row["delta_SpyCatcher_nm"]
        if is_reference:
            pass
        elif binder_mw_kDa is None:
            notes.append("binder MW not in the config: no occupancy, no Rmax bound")
        elif not spycatcher_measured(delta_sc, row["u_delta_SpyCatcher_nm"]):
            # A SpyCatcher step that did not rise above its noise gives no
            # capacity to divide by: the occupancy is missing, with the reason,
            # rather than an infinity, a noise ratio or a ZeroDivisionError.
            notes.append("SpyCatcher step %s: no capacity, no occupancy"
                         % ("not measured" if not np.isfinite(delta_sc) else
                            "is %.4g nm, not above %g x its uncertainty"
                            % (delta_sc, SPYCATCHER_MIN_SE)))
        else:
            mw_b, u_mw_b = binder_mw_kDa
            delta_b, u_b = corrected, u_corrected
            if not np.isfinite(delta_b):
                delta_b, u_b = row["delta_binder_raw_nm"], row["u_delta_binder_raw_nm"]
                notes.append("occupancy from the raw binder step")
            delta_sc, u_sc = row["delta_SpyCatcher_nm"], row["u_delta_SpyCatcher_nm"]
            occupancy = (delta_b / mw_b) / (delta_sc / mw_sc)
            # First-order propagation (GUM clause 5.1.2), written with the
            # derivative in delta_binder so that a step of zero keeps its u.
            u_occupancy = float(np.sqrt(
                (u_b * mw_sc / (mw_b * delta_sc)) ** 2
                + occupancy ** 2 * ((u_sc / delta_sc) ** 2 + (u_mw_b / mw_b) ** 2
                                    + (u_mw_sc / mw_sc) ** 2)))
            if occupancy > OCCUPANCY_LIMIT:
                flags.append(FLAG_OCCUPANCY_ABOVE)

        out.append(dict(
            sample=sample, well=sensor, reference=reference or "", **row,
            delta_binder_ntc_corrected_nm=corrected,
            u_delta_binder_ntc_corrected_nm=u_corrected,
            occupancy=occupancy, u_occupancy=u_occupancy,
            flags=", ".join(flags), note="; ".join(notes)))
    return pd.DataFrame(out, columns=list(LOADING_AMOUNT_COLUMNS))


def _fitted_Rmax(fit) -> tuple[float, str, str] | None:
    """A kinetic fit's Rmax, its parameter name and what it is; None without one.

    Models with one Rmax report it; ``localRmax`` has one per concentration,
    and the largest -- the one nearest saturation -- is the one to set against
    the surface's capacity.
    """
    if fit.result is None:
        return None
    values = dict(zip(fit.result.parameter_names, fit.result.parameters, strict=False))
    if "Rmax" in values:
        return float(values["Rmax"]), "Rmax", ""
    local = {name: float(value) for name, value in values.items() if name.startswith("Rmax")}
    if not local:
        return None
    name = max(local, key=local.get)
    return local[name], name, "the largest of %d per-concentration Rmax" % len(local)



def rmax_plausibility(
    fits: Mapping[str, object],
    amounts: pd.DataFrame,
    analyte_mw_kDa: float,
    spycatcher_mw_kDa: float = SPYCATCHER003_MW_KDA,
) -> pd.DataFrame:
    """Each fitted kinetic Rmax against what the surface could hold.

    ``fits`` are :class:`~spyblianalyzer.analysis.ConcentrationSeriesFit`
    keyed by sample; ``amounts`` is :func:`loading_amounts`' table. Per sample
    with an Rmax and an occupancy:

    * ``U = delta_SpyCatcher * MW_analyte / MW_SpyCatcher``: the signal of one
      analyte on every SpyCatcher, the 1:1 upper bound. It is set from the
      SpyCatcher and not from the binder step, which non-specific deposition
      inflates;
    * ``E = U * min(occupancy, 1)``: one analyte on every captured binder;
    * ``r = Rmax / E``. Above 1.3 the fit claims more analyte than there are
      binders -- non-specific binding, aggregation, or a wrong MW. Below 0.2
      most of the binder does not bind: inactive, or too weak for the ladder.

    No ``r`` (and no flag) when the fit did not converge, its quality was
    not measured, or the data did not determine that Rmax: a number the fit
    did not pin down says nothing about the binder. Every fitted sample with
    an Rmax gets a row, with the reason when there is no ``r``; models without
    a fitted Rmax (``None``) are skipped.
    """
    by_sample = amounts.set_index("sample")
    nan = float("nan")
    rows = []
    for sample, fit in fits.items():
        rmax = _fitted_Rmax(fit)
        if rmax is None:
            continue
        verdict = fit.verdict()
        notes = [rmax[2]] if rmax[2] else []
        occupancy = delta_sc = upper = expected = ratio = nan
        flag = ""
        if sample in by_sample.index:
            amount = by_sample.loc[sample]
            occupancy = float(amount["occupancy"])
            delta_sc = float(amount["delta_SpyCatcher_nm"])
        no_r = ("the fit did not converge" if verdict.startswith("did not converge")
                else "the fit quality was not measured"
                if verdict.startswith("fit quality not measured")
                else "the data did not determine %s" % rmax[1]
                if rmax[1] in fit.unidentifiable_parameters
                else "no loading amounts for it" if sample not in by_sample.index
                else "no occupancy (see the loading table)"
                if not (np.isfinite(occupancy) and np.isfinite(delta_sc))
                else "")
        if no_r:
            notes.append(no_r + ", so no r")
        else:
            upper = delta_sc * analyte_mw_kDa / spycatcher_mw_kDa
            expected = upper * min(occupancy, 1.0)
            if expected > 0:
                ratio = rmax[0] / expected
                flag = (FLAG_RMAX_ABOVE if ratio > RMAX_RATIO_ABOVE
                        else FLAG_RMAX_BELOW if ratio < RMAX_RATIO_BELOW else "")
            else:
                notes.append("no binder captured (occupancy not above 0), so no r")
        rows.append(dict(sample=sample, model=fit.model, verdict=verdict, Rmax_nm=rmax[0],
                         delta_SpyCatcher_nm=delta_sc, occupancy=occupancy,
                         U_nm=upper, E_nm=expected, r=ratio, flag=flag,
                         note="; ".join(notes)))
    return pd.DataFrame(rows, columns=list(RMAX_PLAUSIBILITY_COLUMNS))
