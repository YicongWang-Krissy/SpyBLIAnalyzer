"""What the loading table says a concentration proxy is worth.

The release that introduced ``verdict()`` and the ``determined`` column applied
them to the kinetic fits and not to the loading analysis, so the one table whose
entire purpose is a number to rank by was the one table that never said whether
the number meant anything. On the bundled example it reported

    Ref non specific   proxy 1.833e-07 nM   R2 -3.96   sterr(Rmax) 91596 nm

beside a real measurement, with ``converged`` and ``covariance_available`` both
true and no column of any kind to separate them. The diagnostic that tells them
apart already existed and already gave the right answer -- the reference's two
parameters carry relative errors of 2.5e+05 -- and nothing asked it.

The tests below pin four things:

* the verdict is :func:`spyblianalyzer.analysis.verdict_code`, the criterion the
  kinetic verdict and every gate in the package derive from, and not a second
  rule that can drift away from it;
* a fit whose parameters are pinned while its curve does not follow the data is
  refused too, on the sweep's own :data:`spyblianalyzer.sweep.POOR_FIT_R2`
  floor -- real data produce that combination;
* a reference sensor is marked a control rather than measured, on
  :func:`spyblianalyzer.phases.looks_like_reference` and no second name rule;
* the two reported proxies are not independent of each other, which the module
  used to claim in so many words. The slope is ``k * Rmax`` less the curvature
  over the window, so doubling the fitted ``Rmax`` doubles it.

And that adding all of that changed no fitted number: the concentration proxy
is still the fitted rate over the same rate constant, exactly.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from spyblianalyzer import analysis, loading, phases, sweep
from spyblianalyzer.fitting import FitResult
from spyblianalyzer.models import association_covalent
from spyblianalyzer.phases import PhaseSeries

#: The rate and plateau of the synthetic fits below, in 1/s and nm. Chosen at
#: the scale of the real loading fits (a proxy of ~110 nM at the package's
#: constant) so that the slope-versus-rate comparisons sit where they do on
#: real data rather than in a limit.
RATE = 0.005
RMAX = 1.0

#: Seconds of loading curve the synthetic fitted curves span, and how many
#: points they are sampled on. 3000 is what
#: :meth:`~spyblianalyzer.fitting.FitResult.curve` uses.
SPAN_S = 120.0
CURVE_POINTS = 3000


def fitted_curve(rate: float = RATE, Rmax: float = RMAX, span: float = SPAN_S,
                 points: int = CURVE_POINTS):
    """``(times, signal)`` of the covalent loading model on a regular grid.

    The same shape :meth:`~spyblianalyzer.fitting.FitResult.curve` returns, so
    the slope proxy is measured here exactly as it is in the analysis.
    """
    times = np.linspace(0.0, span, points)
    return times, association_covalent(times, [rate, Rmax])


def loading_fit(sample: str = "Design1", rate: float = RATE, Rmax: float = RMAX,
                rate_error: float = 1e-4, Rmax_error: float = 1e-3,
                R2: float = 0.99, covariance_available: bool = True,
                success: int | None = 1, span: float = SPAN_S,
                points: int = CURVE_POINTS) -> loading.LoadingFit:
    """A :class:`~spyblianalyzer.loading.LoadingFit` with the stated diagnostics.

    Built rather than fitted so that each case below is exactly the one it
    describes: a singular covariance, an error as large as its value, or an
    ``R2`` below the floor, none of which a well-behaved synthetic trace
    produces on demand. ``parameter_guess`` differs from the fitted values so
    that :attr:`~spyblianalyzer.fitting.FitResult.converged` reflects
    ``success`` rather than a fit that never moved.
    """
    result = FitResult(
        parameters=np.array([rate, Rmax]),
        parameter_errors=np.array([rate_error, Rmax_error]),
        sum_of_squared_residuals=0.1,
        reduced_chi2=1.0,
        R2=R2,
        RMSE=0.01,
        RMSE_over_range_percent=1.0,
        parameter_names=["KassTimesConc", "LoadingRmax"],
        success=success,
        covariance=np.diag([rate_error ** 2, Rmax_error ** 2]),
        covariance_available=covariance_available,
        parameter_guess=np.array([0.5 * rate, 0.5 * Rmax]),
    )
    times, signal = fitted_curve(rate, Rmax, span, points)
    return loading.LoadingFit(sensor="A1", sample=sample, result=result,
                              fit_times=times, fit_signal=signal)


def one_row(fit: loading.LoadingFit) -> dict:
    """:func:`~spyblianalyzer.loading.loading_table` for one fit, as a dict."""
    table = loading.loading_table({fit.sensor: fit})
    assert len(table) == 1
    return table.iloc[0].to_dict()


# --------------------------------------------------------------------------
# The table now answers the question at all.
# --------------------------------------------------------------------------

def test_the_loading_table_says_what_each_proxy_is_worth():
    """``verdict``, ``determined`` and ``flags`` exist, and come before the number.

    Position is part of the fix. The table is read by a person scanning a CSV
    for which design expressed best, and a verdict in the last column of
    nineteen is a verdict nobody reads. The columns that were there before keep
    their names, because ``run_analysis.py`` and the notebook select by name.
    """
    row = one_row(loading_fit())
    columns = list(loading.loading_table({"A1": loading_fit()}).columns)

    for name in ("verdict", "determined", "flags"):
        assert name in columns, "%r is missing from the loading table" % name
    assert (columns.index("verdict") < columns.index(loading.PROXY_NAME)), (
        "the verdict must precede the number it qualifies")

    for name in (loading.PROXY_NAME, "Loading Rmax (nm)", "R2", "RMSE",
                 "RMSE/range (%)", "sum_of_squared_residuals",
                 "Least-Squared-Error Concentration Proxy (nM)",
                 "Least-Squared-Error Loading Rmax (nm)"):
        assert name in columns, "%r was renamed or dropped" % name

    # The evidence for the verdict, in the spellings the kinetic diagnostics
    # file already uses, so one reader knows both tables.
    for name in ("converged", "covariance_available", "n_unidentifiable",
                 "unidentifiable", "condition_number"):
        assert name in columns, "%r is missing from the loading table" % name
    assert row["verdict"] == analysis.VERDICT_USABLE
    assert row["determined"] == "yes"
    assert row["flags"] == ""


def test_a_singular_covariance_is_not_reported_as_perfect_precision():
    """No covariance means nothing was determined, though the errors read 0.0.

    ``leastsq`` returns no covariance for a singular Jacobian and the fitter
    records 0.0 for every standard error, which an ``error >= value`` rule reads
    as the most precisely determined fit on the page.
    :meth:`~spyblianalyzer.fitting.FitResult.unidentifiable` is what tells the
    two apart, and the loading table now asks it.
    """
    row = one_row(loading_fit(rate_error=0.0, Rmax_error=0.0,
                              covariance_available=False))

    assert row["determined"] == "no"
    assert row["verdict"].startswith(analysis.VERDICT_NOT_DETERMINED)
    assert "KassTimesConc" in row["verdict"] and "LoadingRmax" in row["verdict"]
    assert "singular covariance" in row["flags"]
    assert row["n_unidentifiable"] == 2
    assert row["condition_number"] == analysis.SINGULAR_CONDITION_NUMBER, (
        "a condition number that does not exist must not be a blank cell")


def test_the_example_reference_numbers_are_called_undetermined():
    """The bundled example's reference row, as the defect reported it.

    A rate of 8.2e-12 1/s with a standard error of 2.0e-06, and an ``Rmax`` of
    0.372 nm with a standard error of 91,596 nm on a signal of 0.1-1 nm. The
    fit converged and a covariance came back, so nothing except the relative
    errors distinguishes this from a measurement.
    """
    fit = loading_fit(sample="Design1", rate=8.21e-12, Rmax=0.372109,
                      rate_error=8.21e-12 * 249568, Rmax_error=91596.15,
                      R2=-3.9619)
    row = one_row(fit)

    assert row["converged"] is True and row["covariance_available"] is True, (
        "the defect is that these two are true; the test is worthless otherwise")
    assert row["determined"] == "no"
    assert row["verdict"].startswith(analysis.VERDICT_NOT_DETERMINED)
    assert "2/2 not determined" in row["flags"]
    assert "R2 below" in row["flags"]


def test_a_fit_that_never_converged_determines_nothing():
    """A solver that did not converge determines nothing, whatever its errors say.

    The standard errors are evaluated at a point the solver never argued was
    the solution -- the same reading
    :meth:`spyblianalyzer.analysis.ConcentrationSeriesFit.is_determined` takes.
    """
    row = one_row(loading_fit(success=5))

    assert row["verdict"] == analysis.VERDICT_DID_NOT_CONVERGE
    assert row["determined"] == "no"
    assert "did not converge" in row["flags"]


# --------------------------------------------------------------------------
# Determined is not the same as right.
# --------------------------------------------------------------------------

def test_a_pinned_fit_that_does_not_follow_the_data_is_refused():
    """Well-determined parameters do not make a negative R² acceptable."""
    fit = loading_fit(rate_error=0.10 * RATE, Rmax_error=0.15 * RMAX, R2=-0.50)
    row = one_row(fit)

    assert fit.determined is True, "both parameters are determined; that is the point"
    assert row["verdict"] == loading.VERDICT_POOR_FIT
    assert "R2 below %.2f" % sweep.POOR_FIT_R2 in row["flags"]
    assert fit.not_a_result() is True


def test_an_undetermined_fit_is_named_that_way_and_not_by_its_R2():
    """When both tests fail, the verdict names the more fundamental failure."""
    fit = loading_fit(rate_error=10 * RATE, Rmax_error=10 * RMAX, R2=-3.0)

    assert fit.verdict_code() == analysis.VERDICT_NOT_DETERMINED
    assert "R2 below %.2f" % sweep.POOR_FIT_R2 in fit.flags(), (
        "the R2 is still reported as evidence, it just does not name the verdict")


def test_an_R2_that_is_not_a_number_is_a_refusal_on_a_live_fit():
    """A non-finite ``R2`` means the fit's quality was never measured.

    Decided by the shared criterion, so the loading table and the kinetic
    table give the same verdict, in the same words, for the same condition --
    and it is a refusal, not the "does not follow the data" of a finite R2
    below the floor, because nothing was measured to fall below it.
    """
    for value in (float("nan"), float("-inf")):
        fit = loading_fit(R2=value)
        assert fit.verdict_code() == analysis.VERDICT_FIT_QUALITY_UNKNOWN, (
            "R2 = %r was accepted" % value)
        assert fit.not_a_result()


# --------------------------------------------------------------------------
# One criterion, shared with the kinetic fits.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("rate_error", "expected"),
    [(1e-4, analysis.VERDICT_USABLE),
     (0.5 * RATE, analysis.VERDICT_ORDER_OF_MAGNITUDE),
     (2.0 * RATE, analysis.VERDICT_NOT_DETERMINED)])
def test_the_loading_verdict_is_the_shared_criterion(rate_error, expected):
    """The verdict is :func:`~spyblianalyzer.analysis.verdict_code`, not a copy.

    Asserted against a direct call with the same facts, so a change to the
    shared criterion -- the thresholds, or what an unjudged error means --
    reaches the loading table by construction rather than by someone
    remembering to edit a second implementation. The middle case is the one
    only the shared criterion has: a proxy good to an order of magnitude places
    a design on a scale without supporting a comparison against another on it,
    which for a number whose only purpose is ranking is the distinction that
    matters.
    """
    fit = loading_fit(rate_error=rate_error)
    expected_from_criterion = analysis.verdict_code(
        True, len(fit.result.unidentifiable()), fit.proxy_relative_error())

    assert fit.verdict_code() == expected_from_criterion
    assert fit.verdict_code() == expected


def test_the_proxy_relative_error_is_the_rate_relative_error():
    """The proxy is the rate over a constant, so the constant cancels.

    That is why the rate's relative error is what goes to the shared criterion
    as the relative error of the exported quantity: for the loading step the
    exported number is the proxy, not a ``KD``.
    """
    fit = loading_fit(rate_error=0.25 * RATE)

    assert fit.proxy_relative_error() == pytest.approx(0.25)
    assert (fit.concentration_proxy_error_nM() / fit.concentration_proxy_nM()
            == pytest.approx(fit.proxy_relative_error()))


def test_not_a_result_follows_the_verdict():
    """The one-call gate agrees with the verdict, for every verdict there is."""
    cases = {
        analysis.VERDICT_USABLE: loading_fit(),
        analysis.VERDICT_ORDER_OF_MAGNITUDE: loading_fit(rate_error=0.5 * RATE),
        analysis.VERDICT_NOT_DETERMINED: loading_fit(rate_error=2.0 * RATE),
        analysis.VERDICT_DID_NOT_CONVERGE: loading_fit(success=5),
        loading.VERDICT_POOR_FIT: loading_fit(R2=0.1),
        loading.VERDICT_REFERENCE_CONTROL: loading_fit(sample="Ref non specific"),
    }
    for code, fit in cases.items():
        assert fit.verdict_code() == code, "case %r built the wrong fit" % code
        assert fit.not_a_result() == (code in loading.UNUSABLE_LOADING_VERDICTS)

    assert loading.UNUSABLE_LOADING_VERDICTS[:len(analysis.UNUSABLE_VERDICTS)] == \
        analysis.UNUSABLE_VERDICTS, (
        "the shared codes must stay shared, not be restated")
    assert analysis.VERDICT_ORDER_OF_MAGNITUDE not in loading.UNUSABLE_LOADING_VERDICTS, (
        "a coarse proxy is still a proxy; excluding it drops the weak expressers")


# --------------------------------------------------------------------------
# A reference is a control, not a measurement.
# --------------------------------------------------------------------------

def test_a_reference_sensor_is_marked_a_control_rather_than_measured():
    """A reference is *expected* not to load, so its proxy is not a result.

    Its own diagnostics are still reported beside it, because a reference that
    did load is worth seeing -- non-specific binding is the reason it is on the
    plate.
    """
    fit = loading_fit(sample="Ref non specific", rate=8.21e-12, Rmax=0.372109,
                      rate_error=8.21e-12 * 249568, Rmax_error=91596.15,
                      R2=-3.9619)
    row = one_row(fit)

    assert row["verdict"] == loading.VERDICT_REFERENCE_CONTROL
    assert fit.not_a_result() is True
    assert row["determined"] == "no", "the evidence is still reported"
    assert "2/2 not determined" in row["flags"]


def test_a_reference_that_did_load_is_still_marked_a_control():
    """The verdict is about what the sensor is, not about how its fit came out.

    A well-determined loading fit on a reference means non-specific loading,
    which is a finding about the blank rather than a concentration to rank.
    """
    fit = loading_fit(sample="reference")

    assert fit.determined is True
    assert fit.verdict_code() == loading.VERDICT_REFERENCE_CONTROL
    assert fit.flags() == (), "nothing is wrong with the fit itself"


def test_which_names_count_as_references_is_decided_in_one_place():
    """Loading and kinetic fits must use the same reference label rule."""
    for sample in ("reference", "Ref non specific", "reference2"):
        assert phases.looks_like_reference(sample), "test premise"
        assert loading_fit(sample=sample).is_reference is True

    for sample in ("prefixed_delta", "Design1", "sample_alpha"):
        assert not phases.looks_like_reference(sample), "test premise"
        fit = loading_fit(sample=sample)
        assert fit.is_reference is False
        assert fit.verdict_code() == analysis.VERDICT_USABLE, (
            "%r was treated as a control" % sample)


# --------------------------------------------------------------------------
# The two proxies are not independent of each other.
# --------------------------------------------------------------------------

def test_the_slope_proxy_is_not_independent_of_the_fitted_Rmax():
    """The module claimed it was, in those words. It is ``k * Rmax`` less curvature.

    :func:`~spyblianalyzer.models.association_covalent` is
    ``Rmax * (1 - exp(-k t))``, whose slope at the origin is exactly
    ``k * Rmax``. So the slope carries no information the two fitted parameters
    do not, their agreement is evidence of nothing, and doubling ``Rmax``
    doubles the slope.
    """
    single = loading_fit(Rmax=RMAX)
    double = loading_fit(Rmax=2 * RMAX)

    assert double.slope_proxy() == pytest.approx(2 * single.slope_proxy(), rel=1e-12)

    window = 5.0
    chord = RMAX * (1 - np.exp(-RATE * window)) / window
    assert single.slope_proxy() == pytest.approx(chord, rel=1e-3)
    assert single.slope_proxy() < RATE * RMAX, (
        "the chord over a rising curve is below the slope at the origin")
    # Which is all the ratio to k*Rmax can ever say: it is a function of the
    # rate and the window, so it cannot report on the quality of the fit.
    assert (single.slope_proxy() / (RATE * RMAX)
            == pytest.approx(double.slope_proxy() / (RATE * 2 * RMAX), rel=1e-12))


def test_the_slope_is_divided_by_the_interval_it_was_actually_measured_over():
    """Use the actual interval when the grid misses the nominal 5 s sample."""
    # 11 points over 49 s: a grid of 4.9 s, whose nearest sample to 5 s is 4.9.
    fit = loading_fit(span=49.0, points=11)
    nearest = 4.9
    assert fit.fit_times[1] == pytest.approx(nearest)

    expected = RMAX * (1 - np.exp(-RATE * nearest)) / nearest
    assert fit.slope_proxy() == pytest.approx(expected, rel=1e-12)
    assert fit.slope_proxy() < RATE * RMAX

    # What the nominal divisor returned for this same chord, and by how much it
    # was wrong: 5/4.9, or 2%, in this grid.
    nominal = RMAX * (1 - np.exp(-RATE * nearest)) / 5.0
    assert fit.slope_proxy() / nominal == pytest.approx(5.0 / nearest, rel=1e-12)


def test_the_slope_is_not_a_number_when_there_is_no_interval_to_measure():
    """A curve that begins after 5 s has no initial slope to report.

    The nearest sample to 5 s is then the first one, so there is no interval
    between the two points the chord is taken over. Zero rather than NaN would
    read as a measured flat curve, which is the one thing it is not.
    """
    fit = loading_fit()
    fit.fit_times = np.linspace(6.0, 100.0, 50)
    fit.fit_signal = association_covalent(fit.fit_times, [RATE, RMAX])

    assert np.isnan(fit.slope_proxy())


# --------------------------------------------------------------------------
# And none of it changed a fitted number.
# --------------------------------------------------------------------------

def test_the_concentration_proxy_is_still_the_rate_over_the_constant():
    """Exactly, so adding the verdict cannot have moved the number it judges."""
    fit = loading_fit(rate=0.0053555)
    row = one_row(fit)

    assert row[loading.PROXY_NAME] == 1e9 * 0.0053555 / loading.SPYCATCHER003_SPYTAG003_KASS
    assert row[loading.PROXY_NAME] == fit.concentration_proxy_nM()
    assert row["Loading Rmax (nm)"] == RMAX


def test_the_fit_still_recovers_a_known_rate():
    """End to end through :func:`~spyblianalyzer.loading.fit_loading`.

    Noiseless, so the recovery is exact to fitting tolerance and the verdict on
    a curve that *is* the model comes out usable -- the case that must not be
    flagged, or the diagnostic fires on everything.
    """
    times = np.linspace(0.0, 300.0, 400)
    aligned = {}
    for sensor, rate in (("A1", 0.004), ("B1", 0.009)):
        series = PhaseSeries()
        series["association"] = [times, association_covalent(times, [rate, 1.4])]
        aligned[sensor] = series

    fits = loading.fit_loading(aligned, Rmax_center=1.4)
    table = loading.loading_table(fits)

    assert list(table["verdict"]) == [analysis.VERDICT_USABLE] * 2
    assert list(table["determined"]) == ["yes"] * 2
    assert list(table["flags"]) == [""] * 2
    for sensor, rate in (("A1", 0.004), ("B1", 0.009)):
        assert fits[sensor].kass_times_conc == pytest.approx(rate, rel=1e-6)


# --------------------------------------------------------------------------
# The baseline guard.
# --------------------------------------------------------------------------

def phase_dict(n_steps: int = 6):
    """``{step index: {"Times": ..., "A1": ...}}``, as the phase splitter returns.

    Each step's times are distinct and increasing across the run, so which step
    a series picked up is readable from the times themselves.
    """
    out = {}
    for index in range(n_steps):
        times = np.linspace(100.0 * index, 100.0 * index + 99.0, 50)
        out[index] = {"Times": times, "A1": np.full(times.shape, float(index))}
    return out


def test_a_loading_step_with_no_baseline_before_it_is_refused():
    """``keys[position - 1]`` at position 0 silently took the last step of the run.

    Python's negative indexing made the "baseline before loading" the final
    wash of the experiment, minutes *after* the association it was supposed to
    precede, and nothing raised. The guard for that was attached to
    ``include_spycatcher_loading`` instead, so it only fired for the option
    rather than for the index that needed it.
    """
    steps = phase_dict()

    with pytest.raises(IndexError, match="baseline"):
        loading.build_loading_series(steps, "A1", 0, include_spycatcher_loading=False)
    with pytest.raises(IndexError, match="baseline"):
        loading.build_loading_series(steps, "A1", 0, include_spycatcher_loading=True)


def test_the_baseline_is_the_step_immediately_before_the_loading_step():
    """And the SpyCatcher loading two before it, when it is asked for."""
    steps = phase_dict()

    series = loading.build_loading_series(steps, "A1", 1,
                                         include_spycatcher_loading=False)
    assert list(series) == ["baseline", "association", "dissociation"]
    assert series["baseline"][0][0] == pytest.approx(0.0), "step 0 is the baseline"
    assert series["association"][0][0] == pytest.approx(100.0)

    with pytest.raises(IndexError, match="include_spycatcher_loading"):
        loading.build_loading_series(steps, "A1", 1, include_spycatcher_loading=True)

    series = loading.build_loading_series(steps, "A1", 3,
                                         include_spycatcher_loading=True)
    assert list(series) == ["SpyCatcherLoading", "baseline", "association",
                            "dissociation"]
    assert series["SpyCatcherLoading"][0][0] == pytest.approx(100.0)
    assert series["baseline"][0][0] == pytest.approx(200.0)
    assert series["association"][0][0] == pytest.approx(300.0)


# --------------------------------------------------------------------------
# The shared plateau is estimated from the samples, not the reference control.
# --------------------------------------------------------------------------

def test_the_reference_control_does_not_set_the_shared_plateau(monkeypatch):
    """Exclude the reference control when estimating the shared plateau."""
    from spyblianalyzer import workflow
    from spyblianalyzer.config import ExperimentConfig

    seen = {}
    original = loading.estimate_global_Rmax

    def recording(aligned, sensors=None, **kwargs):
        seen["sensors"] = list(sensors) if sensors is not None else list(aligned)
        return original(aligned, sensors=sensors, **kwargs)

    monkeypatch.setattr(loading, "estimate_global_Rmax", recording)
    config = ExperimentConfig.from_yaml(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "examples", "Nb24_vs_b2m", "experiment.yaml"))
    workflow.analyse_loading(workflow.prepare(config), save=False)

    assert seen["sensors"] == ["Nb24"]
