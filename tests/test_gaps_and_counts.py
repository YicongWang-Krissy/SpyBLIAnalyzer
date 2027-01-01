"""Check CSV input and preserve missing readings at their measured times.

Synthetic gaps let us verify that one short trace leaves the shared time
axis and all other sensors intact.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from spyblianalyzer import analysis, io, models, phases, plotting, sweep
from spyblianalyzer.fitting import FitResult, fit_curve_global

SAMPLING_HZ = 5.0
PHASE_POINTS = 300


@pytest.mark.parametrize("source_first", [False, True])
def test_reader_hides_instrument_paths_but_keeps_warnings(tmp_path, capsys, source_first):
    source = "Source: /example/operator/run"
    header = "Time (s),A1"
    lines = [source, header] if source_first else [header, source]
    path = tmp_path / "instrument.csv"
    path.write_text("\n".join([*lines, "0,0.1", "0,0.2", "1,0.3"]))

    data = io.read_time_interpolated_data(str(path))
    assert data["A1"].tolist() == [0.2, 0.3]
    out, err = capsys.readouterr()
    assert "operator" not in out + err
    assert "duplicate time" in out
    assert ("replacing an earlier header" in out) == source_first


def two_sensor_run(n_steps: int = 3, gap: tuple[str, int] | None = None):
    """Use long phases so an optional missing reading is the only change."""
    times = np.arange(n_steps * PHASE_POINTS, dtype=float) / SAMPLING_HZ
    frame = pd.DataFrame(
        {"A1": 1.0 - np.exp(-0.01 * times), "B1": 0.2 * np.sin(times / 40.0)},
        index=times)
    if gap is not None:
        sensor, row = gap
        frame.iloc[row, frame.columns.get_loc(sensor)] = np.nan

    rows = []
    for step in range(n_steps):
        begins = times[step * PHASE_POINTS]
        last = (step + 1) * PHASE_POINTS
        ends = times[last] if last < len(times) else times[-1] + 1.0 / SAMPLING_HZ
        rows.append({"Step Begins": begins, "Step Ends": ends,
                     "Step Name": "step%d" % step})
    steps = pd.DataFrame(rows, index=range(n_steps))
    return frame, steps


# --------------------------------------------------------------------------
# 1. A gap in one sensor must not touch the shared time axis or any other
#    sensor.
# --------------------------------------------------------------------------


def test_a_sensor_with_nothing_in_one_phase_leaves_the_phase_to_the_others():
    """The phase used to be dropped from every sensor of the run.

    Each later phase was then named one step early on the sensors that had
    measured it. The phase stays; only the empty column is empty.
    """
    frame, steps = two_sensor_run(n_steps=3)
    frame.iloc[PHASE_POINTS:2 * PHASE_POINTS, frame.columns.get_loc("B1")] = np.nan
    by_phase, by_sensor = phases.separate_into_phases(
        frame, steps, add_smoothed=True, window_length=111, verbose=False)
    assert list(by_phase) == [0, 1, 2]
    assert np.isfinite(by_phase[1]["A1"]).all()
    assert np.isnan(by_phase[1]["B1"]).all() and np.isnan(by_phase[1]["Smoothed B1"]).all()
    assert np.isfinite(by_phase[2]["B1"]).all()

def test_a_gap_in_one_sensor_leaves_the_time_axis_and_the_other_sensors_alone():
    """The corruption was three separate things, and all three are checked.

    A single NaN in ``A1`` used to: be removed by compaction, so every later
    ``A1`` value was paired with an earlier time; crop the *shared* ``Times``
    by one, because the cropping was applied to whichever array was shorter;
    and so shorten ``B1``, a sensor with nothing missing at all, by dropping a
    valid point off its end.

    The whole phase is compared, not only its length: a length that happens to
    match says nothing about whether sample 200 still belongs to time 200.
    """
    clean_frame, steps = two_sensor_run()
    _, clean = phases.separate_into_phases(clean_frame, steps, window_length=111,
                                           verbose=False)
    holed_frame, _ = two_sensor_run(gap=("A1", PHASE_POINTS + 49))
    _, holed = phases.separate_into_phases(holed_frame, steps, window_length=111,
                                           verbose=False)

    phase = list(clean.keys())[1]
    assert len(holed[phase]["Times"]) == len(clean[phase]["Times"]) == PHASE_POINTS
    assert np.array_equal(holed[phase]["Times"], clean[phase]["Times"]), (
        "the shared time axis is not one sensor's to shorten")
    assert np.array_equal(holed[phase]["B1"], clean[phase]["B1"]), (
        "B1 has nothing missing and must come out bit for bit as before")

    a1 = holed[phase]["A1"]
    assert len(a1) == PHASE_POINTS
    assert np.flatnonzero(np.isnan(a1)).tolist() == [49], (
        "the gap belongs at the sample that was not measured, and nowhere else")
    elsewhere = np.arange(PHASE_POINTS) != 49
    assert np.array_equal(a1[elsewhere], clean[phase]["A1"][elsewhere]), (
        "removing the gap shifted every later value one time step earlier")


def test_the_gap_is_reported_against_the_sensor_that_has_it(capsys):
    """The message used to name the wrong sensor, which sends the reader hunting.

    It compared each sensor with an axis already cropped by an earlier one, so
    the sensor it named was whichever came next -- ``B1``, the one that was
    fine. It also said only "cropping both to the shorter", which describes
    what the code did rather than what is wrong with the data.
    """
    holed_frame, steps = two_sensor_run(gap=("A1", PHASE_POINTS + 49))
    capsys.readouterr()
    phases.separate_into_phases(holed_frame, steps, window_length=111, verbose=False)
    reported = capsys.readouterr().err

    assert "sensor A1" in reported, reported
    assert "sensor B1" not in reported, (
        "B1 has nothing missing and must not be named: %s" % reported)
    assert "index 49" in reported, reported
    assert "missing 1 of 300" in reported, reported
    # The time as well as the index, because an index is only findable in the
    # raw file if you know where the phase starts.
    assert "t = %g s" % (holed_frame.index[PHASE_POINTS + 49],) in reported, reported


def test_the_smoothed_copy_keeps_the_gap_where_the_measurement_is_missing():
    """The smoothed column was compacted too, and repadded at the wrong end.

    ``smooth`` already removes gaps, filters, and puts them back at the indices
    they came from. ``separate_into_phases`` removed them first, so ``smooth``
    never saw them, and the NaN appended afterwards to restore the length
    landed at the *end of the phase* -- which is both a value invented where
    one was measured and a value lost where none was.
    """
    holed_frame, steps = two_sensor_run(gap=("A1", PHASE_POINTS + 49))
    _, by_sensor = phases.separate_into_phases(
        holed_frame, steps, window_length=111, verbose=False)
    phase = list(by_sensor.keys())[1]

    smoothed = by_sensor[phase]["Smoothed A1"]
    assert len(smoothed) == PHASE_POINTS
    assert np.flatnonzero(np.isnan(smoothed)).tolist() == [49]
    assert not np.isnan(smoothed[-1]), (
        "the last sample of the phase was measured; nothing may be padded there")
    # And the smoothed copy is the smoothing of the raw column it sits beside,
    # with the same window, so the two are comparable sample for sample.
    raw = by_sensor[phase]["A1"]
    expected = phases.smooth(raw, 111, 2)
    assert np.allclose(smoothed, expected, equal_nan=True)


def test_a_gap_at_the_start_of_a_phase_does_not_turn_the_whole_trace_to_nan():
    """``align`` reads single points, so a gap on one of them is not local.

    The merge offset is the first point of a phase and the level is a short
    mean, both deliberately taken from few samples because the signal is steep
    there. Keeping a gap in place -- which is the point of the fix above --
    puts a NaN on exactly those samples now and then, and a NaN offset is not a
    shifted trace, it is no trace at all: every phase from there on becomes
    NaN, including the phases of that sensor that were measured perfectly.

    So the offsets skip the gaps, which is the same rule one step up: a missing
    measurement must not contaminate the ones that were taken.
    """
    times = np.linspace(0.0, 100.0, 300)
    series = phases.PhaseSeries()
    series["baseline"] = [times - 100.0, np.zeros_like(times)]
    series["association"] = [times, np.linspace(0.0, 1.0, 300)]
    series["dissociation0"] = [times + 100.0, np.linspace(1.0, 0.5, 300)]
    series["dissociation0"][1][0] = np.nan          # the merge offset's own point

    aligned = phases.align(series, all_merged=True,
                           association_begins_at_zero=True)

    for name, (_, signal) in aligned.items():
        assert np.isnan(signal).sum() <= 1, (
            "%s came back %d/%d NaN from one missing sample"
            % (name, int(np.isnan(signal).sum()), len(signal)))
    assert np.isnan(aligned["dissociation0"][1][0])
    assert np.isfinite(aligned["dissociation0"][1][1:]).all()


def test_alignment_is_untouched_when_nothing_is_missing():
    """The gap-skipping reductions must be the old arithmetic, not near it.

    ``tests/test_regression.py`` pins the aligned trace of the worked example
    bit for bit, so anything here that is merely equivalent to ``values[0]`` or
    ``np.mean`` would have to be equivalent in the last bit as well. It is not
    equivalent, it is the same call: the gap branch is tested for first.
    """
    values = np.array([0.3, -1.25, 7.0, 2.5])
    assert phases._first_measured(values) is values[0] or (
        phases._first_measured(values) == values[0])
    assert phases._mean_measured(values) == np.mean(values)
    assert phases._mean_measured(values[-3:]) == np.mean(values[-3:])
    # With a gap, the measured samples decide and nothing is invented.
    holed = np.array([np.nan, -1.25, 7.0, 2.5])
    assert phases._first_measured(holed) == -1.25
    assert phases._mean_measured(holed) == np.mean([-1.25, 7.0, 2.5])
    assert np.isnan(phases._mean_measured(np.array([np.nan, np.nan])))


# --------------------------------------------------------------------------
# 2. A non-finite R2 is a refusal, not a pass. An absent one is silence.
# --------------------------------------------------------------------------

PARAMETER_NAMES = ["kass (1/Ms)", "kdiss (1/s)", "Rmax"]


def determined_result(R2: float) -> FitResult:
    """A fit whose every parameter is tightly determined, carrying ``R2``.

    The point of the case: nothing about the parameters is wrong. Each standard
    error is well under a percent of its value, the covariance exists, the
    solver converged and moved. Only ``R2`` failed to come back.
    """
    errors = np.array([1.1e2, 3.5e-6, 1.8e-4])
    return FitResult(
        parameters=np.array([1.7e5, 0.012, 1.0]),
        parameter_errors=errors,
        sum_of_squared_residuals=0.0031,
        reduced_chi2=1.0e-6,
        R2=R2,
        RMSE=0.0018,
        RMSE_over_range_percent=1.85,
        parameter_names=list(PARAMETER_NAMES),
        success=1,
        covariance=np.diag(errors ** 2),
        covariance_available=True,
        parameter_guess=np.array([3.0e4, 0.1, 1.2]),
    )


def fit_with_R2(R2: float) -> analysis.ConcentrationSeriesFit:
    result = determined_result(R2)
    return analysis.ConcentrationSeriesFit(
        label="Nb24", model="standard",
        times=np.linspace(0.0, 100.0, 10), signal=np.linspace(0.0, 1.0, 10),
        phase_breaks=[100.0], concentrations_nM=np.array([25.0]),
        result=result, KD=0.012 / 1.7e5, KD_error=1e-11)


@pytest.mark.parametrize("R2", [float("nan"), float("inf"), float("-inf")])
def test_a_computed_R2_that_is_not_finite_is_refused(R2):
    """Not a poor fit -- no measurement of the fit at all.

    ``R2`` is the only number saying whether the curve follows the data, and
    every existing gate asks about the parameters instead. So this fit passed
    all of them: ``sweep.check_fit_quality`` returns nothing for NaN, and
    ``nan < POOR_FIT_R2`` is False, so ``best()``'s floor does not fire either.
    The parameters looked excellent while nothing had checked the shape.
    """
    fit = fit_with_R2(R2)

    assert fit.result.unidentifiable() == [], (
        "the premise: every parameter is determined")
    assert fit.converged is True
    assert fit.verdict_code() == analysis.VERDICT_FIT_QUALITY_UNKNOWN
    assert fit.verdict().startswith(analysis.VERDICT_FIT_QUALITY_UNKNOWN)
    assert str(R2) in fit.verdict(), (
        "the verdict quotes what came back, which is how no-variance is told "
        "apart from a gap in the trace")
    assert fit.not_a_result() is True
    assert analysis.VERDICT_FIT_QUALITY_UNKNOWN in analysis.UNUSABLE_VERDICTS


def test_the_gates_that_read_the_fit_itself_inherit_the_refusal():
    """``best()`` and the publication figure, without either file changing.

    Both ask the fit, not a table: ``sweep._fit_is_degenerate`` is
    ``ConcentrationSeriesFit.not_a_result`` and ``plotting._withheld`` calls the
    same method. Putting the criterion in ``verdict_code`` is therefore all it
    takes for them to agree with the verdict printed beside the numbers.
    """
    refused = fit_with_R2(float("nan"))
    usable = fit_with_R2(0.9999)

    assert sweep._fit_is_degenerate(refused) is True
    assert sweep._fit_is_degenerate(usable) is False

    withheld = plotting._withheld(refused, "Nb24", sweep.POOR_FIT_R2)
    assert withheld is not None and withheld[0] == "not determined", (
        "the constants must not be printed for a fit nothing checked")
    assert plotting._withheld(usable, "Nb24", sweep.POOR_FIT_R2) is None


def test_an_absent_R2_stays_silent_and_a_recorded_one_does_not():
    """The two situations that were conflated, told apart by ``None`` and NaN.

    A row of a cached quality table written before there was an ``R2`` column
    has no fit quality to judge, and absence of a diagnostic has always meant
    "not measured" rather than "failed" -- that row must stay as usable as it
    was. A recorded ``R2`` that is not finite is the opposite: it was computed,
    and it failed. So absence is ``None`` and never ``float("nan")``, which is
    why this is a separate argument rather than an overloaded NaN.
    """
    assert analysis.verdict_code(True, 0, 0.01, R2=None) == analysis.VERDICT_USABLE
    assert analysis.not_a_result(True, 0, 0.01, R2=None) is False
    # Default, for the callers that have no R2 to offer at all.
    assert analysis.verdict_code(True, 0, 0.01) == analysis.VERDICT_USABLE

    assert (analysis.verdict_code(True, 0, 0.01, R2=float("nan"))
            == analysis.VERDICT_FIT_QUALITY_UNKNOWN)
    assert analysis.not_a_result(True, 0, 0.01, R2=float("nan")) is True
    # Including for the row caller's reading of a missing KD error, which is the
    # signature ``sweep.is_degenerate`` uses: once it passes the R2 column
    # through, the row gate reaches the same verdict as the fit.
    assert analysis.not_a_result(True, 0, None, R2=float("nan"),
                                 unjudged_KD_is_not_determined=False) is True
    assert analysis.not_a_result(True, 0, None, R2=0.99,
                                 unjudged_KD_is_not_determined=False) is False


def test_a_more_specific_failure_is_still_the_one_reported():
    """Fit quality is asked after the parameters, so the verdict says the most.

    "the data did not determine kass" tells the reader where to look; "the fit
    quality was not measured" does not. Both refuse the fit, so the ordering
    changes only the sentence, and it is the sentence a user acts on.
    """
    result = determined_result(float("nan"))
    result.parameter_errors = np.array([1.0e6, 3.5e-6, 1.8e-4])   # kass undetermined
    fit = analysis.ConcentrationSeriesFit(
        label="Nb24", model="standard", times=np.zeros(3), signal=np.zeros(3),
        phase_breaks=[1.0], concentrations_nM=np.array([25.0]), result=result,
        KD=0.012 / 1.7e5, KD_error=1e-11)

    assert fit.verdict_code() == analysis.VERDICT_NOT_DETERMINED
    assert "kass" in fit.verdict()
    assert fit.not_a_result() is True

    not_converged = fit_with_R2(float("nan"))
    not_converged.result.success = 5
    assert not_converged.verdict_code() == analysis.VERDICT_DID_NOT_CONVERGE


CONCENTRATIONS_NM = [25.0, 50.0, 100.0, 200.0, 400.0]


def titration(gap_at: int | None = None) -> phases.PhaseSeries:
    """A five-concentration single-cycle series, optionally with one gap.

    Noise small enough that every parameter comes back to better than a tenth
    of a percent, which is the premise of the defect: a gap does not spoil the
    fit, it spoils the one number that says whether the fit is any good.
    """
    step, points = 120.0, 300
    series = phases.PhaseSeries()
    baseline = np.linspace(-60.0, 0.0, points)
    series["baseline"] = [baseline, np.zeros_like(baseline)]

    blocks, start = [], 0.0
    for index in range(len(CONCENTRATIONS_NM)):
        for kind in ("association", "dissociation"):
            blocks.append((kind, index, np.linspace(start, start + step, points)))
            start += step
    times = np.hstack([block[2] for block in blocks])
    breaks = [block[2][-1] for block in blocks]
    signal = models.simulate_standard(
        times, [1.7e5, 0.012, 1.0],
        analyte_conc=[1e-9 * c for c in CONCENTRATIONS_NM], Tbreak=breaks)
    signal = signal + np.random.default_rng(3).normal(0.0, 0.002, signal.size)
    if gap_at is not None:
        signal = signal.copy()
        signal[gap_at] = np.nan

    offset = 0
    for kind, index, block_times in blocks:
        suffix = "" if (kind == "association" and index == 0) else str(index)
        series[kind + suffix] = [block_times, signal[offset:offset + len(block_times)]]
        offset += len(block_times)
    return series


def test_one_gap_in_a_clean_titration_costs_that_point_not_the_fit():
    """One missing sample in the first association costs that sample, nothing more.

    This used to refuse the fit: the residuals were summed over the samples
    that exist while the total sum of squares was taken over the trace as
    supplied, so one gap turned R2 into NaN for a fit that was otherwise
    excellent. That was the right thing to do while nothing could say how well
    such a fit followed the data. R2 is now taken over the points fitted, so it
    says -- and the one gap makes no visible difference to anything.

    It matters beyond a dropped sample. With .frd input a reference can come
    from another run whose phases were shorter than the sample's; subtracting
    it leaves the uncovered tail as a gap rather than extrapolating, and under
    the old rule every such fit was refused.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = analysis.fit_concentration_series(
            titration(), CONCENTRATIONS_NM, model="standard",
            kass_kdiss_guess=(30000.0, 0.1), label="Nb24")
        holed = analysis.fit_concentration_series(
            titration(gap_at=400), CONCENTRATIONS_NM, model="standard",
            kass_kdiss_guess=(30000.0, 0.1), label="Nb24")

    assert clean.verdict() == analysis.VERDICT_USABLE
    assert clean.result.R2 > 0.999
    assert clean.not_a_result() is False

    assert holed.result.unidentifiable() == []
    assert max(holed.result.relative_errors.values()) < 0.01
    assert holed.KD_relative_error < 0.01
    assert holed.converged is True
    assert np.isfinite(holed.result.R2)
    assert holed.result.R2 == pytest.approx(clean.result.R2, abs=1e-3)
    assert holed.KD == pytest.approx(clean.KD, rel=1e-3)

    # A result like any other: every gate accepts it, and the figure prints it.
    assert holed.verdict_code() == analysis.VERDICT_USABLE
    assert holed.not_a_result() is False
    assert sweep._fit_is_degenerate(holed) is False
    assert plotting._withheld(holed, "Nb24", sweep.POOR_FIT_R2) is None
    # The verdict travels into the exported table on every row, KD's included.
    frame = holed.to_frame()
    assert set(frame["verdict"]) == {holed.verdict()}
    assert holed.diagnostics()["verdict"] == holed.verdict()


# --------------------------------------------------------------------------
# 3. The global fit's degrees of freedom and RMSE count every trace.
# --------------------------------------------------------------------------

def global_fit(traces, gap: tuple[int, int] | None = None):
    """One shared ``Rmax`` and a rate per trace, over traces of any lengths."""
    times, signals = [], []
    rng = np.random.default_rng(11)
    for length, duration, rate in traces:
        t = np.linspace(0.0, duration, length)
        y = models.association_covalent(t, [rate, 1.4]) + rng.normal(0.0, 0.002, length)
        times.append(t)
        signals.append(y)
    if gap is not None:
        trace, position = gap
        signals[trace] = signals[trace].copy()
        signals[trace][position] = np.nan

    def model(t, p):
        return models.association_covalent(t, [p[1], p[0]])

    return fit_curve_global(
        model, times, signals, [1.4, 0.005], local_parameter_indices=[1],
        parameter_names=["Rmax", "rate0", "rate1"]), times, signals


UNEQUAL = ((20, 60.0, 0.004), (50, 150.0, 0.009))


def test_the_global_fit_counts_every_traces_points_not_the_first_ones_twice():
    """87% on the RMSE and 81% on the reduced chi-square, on 20 and 50 points.

    The residual is summed over every trace, so both counts have to be over
    every trace. The degrees of freedom took the first trace's length times the
    number of traces, and the RMSE took the first trace's length and did not
    multiply it at all -- so the RMSE was wrong by ``sqrt(n_traces)`` even when
    every trace was the same length. The reduced chi-square scales the
    covariance, which means the reported parameter *errors* inherited it.
    """
    result, _, _ = global_fit(UNEQUAL)
    ssr = result.sum_of_squared_residuals
    total, free = 70, 3

    assert result.RMSE == pytest.approx(np.sqrt(ssr / total), rel=1e-12)
    assert result.RMSE != pytest.approx(np.sqrt(ssr / 20), rel=1e-6), (
        "the first trace's length is not the point count")
    assert result.reduced_chi2 == pytest.approx(ssr / (total - free), rel=1e-12)
    assert result.reduced_chi2 != pytest.approx(ssr / 37, rel=1e-6)
    # The errors are the covariance's diagonal, so they carry the same scaling.
    assert np.allclose(result.parameter_errors,
                       np.sqrt(np.diag(result.covariance)))


def test_the_free_parameters_are_the_packed_vector_not_a_recount_of_the_guess():
    """A caller may supply the local guesses one per trace already.

    The count was re-derived as ``len(guess) - n_local + n_local * n_traces``,
    which is the number of free parameters only when one local guess is reused
    for every trace. Given two traces and two local guesses -- one each, the
    other packing branch -- it counted two parameters that do not exist and
    reported degrees of freedom that low.
    """
    def model(t, p):
        return models.association_covalent(t, [p[1], p[0]])

    rng = np.random.default_rng(29)
    times = [np.linspace(0.0, 150.0, 40), np.linspace(0.0, 150.0, 40)]
    # Noise on purpose: a noiseless fit has a residual of zero, and every wrong
    # divisor divides it to zero as well.
    signals = [models.association_covalent(t, [rate, 1.4]) + rng.normal(0.0, 0.002, 40)
               for t, rate in zip(times, (0.004, 0.009), strict=True)]
    result = fit_curve_global(model, times, signals, [1.4, 0.004, 0.009],
                              local_parameter_indices=[1, 2],
                              parameter_names=["Rmax", "rate0", "rate1"])

    assert len(result.parameters) == 3
    assert result.sum_of_squared_residuals > 1e-6, "the residual must be measurable"
    assert result.reduced_chi2 == pytest.approx(
        result.sum_of_squared_residuals / (80 - 3), rel=1e-12)
    assert result.reduced_chi2 != pytest.approx(
        result.sum_of_squared_residuals / (80 - 5), rel=1e-9), (
        "two parameters that do not exist were being subtracted")


def test_a_gap_in_one_global_trace_is_dropped_from_that_trace_only():
    """``fit_curve`` has always dropped gaps; the global fit did not at all.

    Left in, a NaN makes every residual NaN and the whole fit meaningless --
    and after the phase fix above, a gap reaches here as a NaN rather than as a
    short column. Dropped, it must come out of the trace it is in and nowhere
    else, which is the same rule as for the shared time axis one level up.
    """
    with_gap, _, _ = global_fit(UNEQUAL, gap=(0, 7))
    assert np.all(np.isfinite(with_gap.parameters))

    # Identical to the fit of the same data with that one sample simply absent.
    result, times, signals = global_fit(UNEQUAL)
    keep = np.arange(20) != 7

    def model(t, p):
        return models.association_covalent(t, [p[1], p[0]])

    removed = fit_curve_global(
        model, [times[0][keep], times[1]], [signals[0][keep], signals[1]],
        [1.4, 0.005], local_parameter_indices=[1],
        parameter_names=["Rmax", "rate0", "rate1"])
    assert np.array_equal(with_gap.parameters, removed.parameters)

    # 69 points fitted, 70 recorded: the degrees of freedom, the RMSE and R2
    # all count what was fitted, exactly as fit_curve does -- a missing point
    # is not a residual of zero, so it must not dilute the RMSE either.
    ssr = with_gap.sum_of_squared_residuals
    assert with_gap.reduced_chi2 == pytest.approx(ssr / (69 - 3), rel=1e-12)
    assert with_gap.RMSE == pytest.approx(np.sqrt(ssr / 69), rel=1e-12)
    assert np.isfinite(with_gap.R2)


# --------------------------------------------------------------------------
# 4. Both places that smooth a phase adapt the window the same way.
# --------------------------------------------------------------------------

def short_series(points: int = 100) -> phases.PhaseSeries:
    """A 20 s dissociation at 5 Hz is 100 points, against a window of 111."""
    times = np.linspace(0.0, 20.0, points)
    series = phases.PhaseSeries()
    series["baseline"] = [times - 40.0, np.zeros_like(times)]
    series["association"] = [times, np.linspace(0.0, 1.0, points)]
    series["dissociation0"] = [times + 20.0, np.linspace(1.0, 0.4, points)]
    return series


def test_fit_uses_the_selected_trace_without_smoothing_again(monkeypatch):
    def unexpected_smoothing(*args, **kwargs):
        pytest.fail("The selected trace must reach the fit unchanged.")

    monkeypatch.setattr(analysis, "smooth", unexpected_smoothing)
    series = titration()
    times, signal, breaks = series.concatenated()
    fit = analysis.fit_concentration_series(series, CONCENTRATIONS_NM)
    np.testing.assert_array_equal(fit.signal, signal)
    np.testing.assert_array_equal(fit.times, times)
    assert fit.phase_breaks == breaks


def test_a_phase_shorter_than_the_window_is_smoothed_not_crashed_on():
    """Explicit smoothing must still report the shorter window."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        signal, times, smoothed, smoothed_times, breaks = analysis.series_data(
            short_series(), window_length=111, polyorder=2, smoothing_stride=20)

    assert len(breaks) == 2 and len(signal) == 200
    assert np.isfinite(smoothed).all() and len(smoothed) == len(smoothed_times)

    messages = [str(warning.message) for warning in caught]
    assert messages, "an adapted window must be reported, not applied quietly"
    for phase in ("association", "dissociation0"):
        assert any("phase %s" % phase in message for message in messages), messages
    assert all("smoothing_window_length is 111" in message for message in messages), (
        "the message has to name the setting the user would change")


def test_both_places_that_smooth_a_phase_choose_the_same_window():
    """Consistency is the point: one phase, one window, wherever it is smoothed.

    They disagreed, and not harmlessly. ``separate_into_phases`` shrank the
    window, so the trace that is plotted and the offsets every
    ``align_on_smoothed`` pipeline reads were computed with one window, while
    the fit -- when ``fit_smoothed`` is set -- used another.
    """
    points = 100
    window = phases._window_for(points, 111, "dissociation0", polyorder=2,
                                emit=lambda message: None)
    assert window == 51 and window < points

    series = short_series(points)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, smoothed, _, _ = analysis.series_data(
            series, window_length=111, polyorder=2, smoothing_stride=20)

    expected = []
    for name in ("association", "dissociation0"):
        whole = phases.smooth(series[name][1], window, 2)
        expected.append(whole[20:-20][::20])
    assert np.allclose(smoothed, np.hstack(expected))


def test_a_phase_too_short_for_any_window_says_which_phase_and_which_setting():
    """No window fits, so it raises -- but not with SciPy's message.

    ``savgol_filter`` says a window was too long for its input, which is true
    and unactionable: the reader has neither the phase nor the name of the
    setting that produced the number.
    """
    with pytest.raises(ValueError) as raised:
        phases._window_for(3, 111, "dissociation2", polyorder=2)
    message = str(raised.value)

    assert "phase dissociation2" in message
    assert "smoothing_polyorder=2" in message
    assert "smoothing_window_length is 111" in message


def test_the_window_is_chosen_from_the_samples_that_exist():
    """A gap is not a shorter phase: it is put back where it was.

    The filter only ever sees the measured samples, so they are what the window
    is chosen from -- but the phase keeps its length, and so does the smoothed
    copy.
    """
    series = short_series(100)
    series["dissociation0"][1][10] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        analysis.series_data(series, window_length=111, polyorder=2,
                             smoothing_stride=20)
    messages = [str(warning.message) for warning in caught]
    assert any("phase dissociation0 has 99 data points" in message
               for message in messages), messages
    assert len(phases.smooth(series["dissociation0"][1], 49, 2)) == 100


def test_csv_keys_to_fit_naming_only_a_dropped_sample_stops(monkeypatch):
    """The CSV input stops the same way when the one sample asked for is empty."""
    import os

    from spyblianalyzer import ExperimentConfig, workflow

    config = ExperimentConfig.from_yaml(os.path.join(
        os.path.dirname(__file__), os.pardir, "examples", "Nb24_vs_b2m", "experiment.yaml"))
    position = next(p for p, name in config.sensors.items() if name == "Nb24")
    real = phases.separate_into_phases

    def blanked(raw_data, assay_steps, **kwargs):
        row = assay_steps.loc[config.baseline_index + 1]
        rounded = np.round(raw_data.index.to_numpy(dtype=float), 2)   # as the split does
        inside = ((rounded >= round(row["Step Begins"], 2))
                  & (rounded < round(row["Step Ends"], 2)))
        raw_data = raw_data.copy()
        raw_data.loc[inside, position] = np.nan
        return real(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(phases, "separate_into_phases", blanked)
    config.keys_to_fit = ["Nb24"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="left out"):   # Nb24 is its only sample
            workflow.prepare(config)


def test_a_phase_too_short_to_smooth_costs_that_sensor_not_the_run(capsys):
    """Two measured points in one phase of one sensor used to raise for all.

    The phase is treated like an empty one: that sensor's smoothed column is
    left empty for it and said so, and every other sensor, and every other
    phase of this one, is smoothed as before.
    """
    frame, steps = two_sensor_run(n_steps=3)
    frame.iloc[PHASE_POINTS + 2:2 * PHASE_POINTS, frame.columns.get_loc("B1")] = np.nan
    by_phase, _ = phases.separate_into_phases(
        frame, steps, add_smoothed=True, window_length=111, verbose=False)

    assert np.isnan(by_phase[1]["Smoothed B1"]).all()
    assert np.isfinite(by_phase[1]["B1"]).sum() == 2
    assert np.isfinite(by_phase[1]["Smoothed A1"]).all()
    assert np.isfinite(by_phase[0]["Smoothed B1"]).all()
    assert np.isfinite(by_phase[2]["Smoothed B1"]).all()
    assert "sensor B1 has only 2 measured data points, too few to smooth" in (
        capsys.readouterr().err)


def test_too_few_to_smooth_is_exactly_where_the_window_gives_up():
    for n in range(0, 12):
        refused = False
        try:
            phases._window_for(n, 111, "p", polyorder=2, emit=lambda message: None)
        except ValueError:
            refused = True
        assert refused == phases.too_few_to_smooth(n, 111, 2), n
    assert phases.too_few_to_smooth(3, 111, 2) and not phases.too_few_to_smooth(4, 111, 2)



def _example_without(step_offsets):
    """The example's raw data with the rows of some steps removed."""
    import os

    from spyblianalyzer import ExperimentConfig

    config = ExperimentConfig.from_yaml(os.path.join(
        os.path.dirname(__file__), os.pardir, "examples", "Nb24_vs_b2m", "experiment.yaml"))
    raw = io.read_time_interpolated_data(config.raw_data_path)
    steps = io.read_assay_steps(config.assay_step_path)
    rounded = np.round(raw.index.to_numpy(dtype=float), 2)
    keep = np.ones(len(raw), dtype=bool)
    for step in step_offsets:
        row = steps.loc[step]
        keep &= ~((rounded >= round(row["Step Begins"], 2)) & (rounded < round(row["Step Ends"], 2)))
    return raw[keep], steps


def test_a_step_with_no_rows_between_steps_with_rows_stops():
    """Found in the V2 review: the CSV path skipped it and named every later
    phase one step early -- a dissociation fitted as an association."""
    raw, steps = _example_without([10])
    with pytest.raises(ValueError, match=r"step 10 \(Association2\) has no data point"):
        phases.separate_into_phases(raw, steps, add_smoothed=True, window_length=111)


def test_steps_missing_at_the_end_shift_nothing_and_pass():
    raw, steps = _example_without([17])
    by_phase, _ = phases.separate_into_phases(raw, steps, add_smoothed=True, window_length=111)
    assert 17 not in by_phase and 16 in by_phase
