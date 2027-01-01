"""Check parameter uncertainty on synthetic traces.

A high R² can coexist with poorly determined parameters. A singular Jacobian
can also leave the reported errors at zero, so the diagnostics must check
whether the solver returned a covariance matrix.
"""

from __future__ import annotations

import numpy as np

from spyblianalyzer import models
from spyblianalyzer.fitting import FitResult, fit_curve, fit_curve_global

#: Noise added to the synthetic traces, in response units. The example dataset
#: sits at roughly this level (RMSE/range around 2%).
NOISE_SD = 0.002

TRUE_KASS = 1.7e5
TRUE_KDISS = 0.012
TRUE_RMAX = 1.0
#: About 7.1e-8 M -- the scale that decides which concentrations are "far
#: below KD" in the degenerate case below.
TRUE_KD = TRUE_KDISS / TRUE_KASS

PARAMETER_NAMES = ["kass (1/Ms)", "kdiss (1/s)", "Rmax"]


def standard_series(concentrations_M, phase_seconds: float = 200.0, dt: float = 1.0):
    """Times and a model callable for one single-cycle concentration series.

    The phases alternate association / dissociation, one pair per
    concentration, which is the layout ``simulate_standard`` expects and the
    same one ``analysis._build_model`` hands to :func:`fit_curve`.
    """
    breaks = [phase_seconds * i for i in range(2 * len(concentrations_M) + 1)]
    times = np.arange(0.0, breaks[-1] + 0.5 * dt, dt)

    def model(t, p):
        return models.simulate_standard(t, p, analyte_conc=concentrations_M, Tbreak=breaks)

    return times, model


def noisy_trace(model, times, parameters, seed: int) -> np.ndarray:
    """A simulated trace plus Gaussian noise, from a fixed seed so tests repeat."""
    rng = np.random.default_rng(seed)
    return model(times, parameters) + rng.normal(0.0, NOISE_SD, times.size)


def well_determined_fit() -> FitResult:
    """A fit whose concentrations bracket KD, so all three parameters are pinned.

    Concentrations from 25 to 400 nM against a KD of about 71 nM: the curves
    both approach saturation at the top and stay well below it at the bottom,
    which is what separates ``Rmax`` from ``kass``.
    """
    concentrations_M = 1e-9 * np.array([25.0, 50.0, 100.0, 200.0, 400.0])
    times, model = standard_series(concentrations_M)
    signal = noisy_trace(model, times, [TRUE_KASS, TRUE_KDISS, TRUE_RMAX], seed=20240501)
    guess = [2.5e5, 0.01, 1.2 * signal.max()]
    return fit_curve(model, times, signal, guess, parameter_names=PARAMETER_NAMES)


def degenerate_fit() -> FitResult:
    """A fit at concentrations far below KD, where Rmax and kass trade off.

    Well below KD the trace only ever samples the initial, near-linear part of
    the binding curve, whose slope depends on the product ``kass * Rmax``.
    Scaling ``Rmax`` up and ``kass`` down by the same factor therefore leaves
    the curve essentially unchanged (see the test below, which measures it), so
    the data cannot determine either one separately -- only their product.

    Where along that flat valley the solver stops depends on the noise: across
    seeds the fitted ``kass`` ranged over four orders of magnitude and its
    relative error from about 1 to about 5000. The seed is therefore fixed, and
    the assertions below are about the flatness (which is stable) rather than
    about any particular landing point.
    """
    concentrations_M = 1e-9 * np.array([0.05, 0.1])
    times, model = standard_series(concentrations_M)
    signal = noisy_trace(model, times, [TRUE_KASS, TRUE_KDISS, TRUE_RMAX], seed=7)
    guess = [2.5e5, 0.01, 1.2 * signal.max()]
    return fit_curve(model, times, signal, guess, parameter_names=PARAMETER_NAMES)


def fit_with_an_unused_parameter() -> FitResult:
    """A fit whose second parameter does not enter the model at all.

    The Jacobian then has a column of zeros, so it is singular and ``leastsq``
    returns no covariance. The first parameter is still fitted, so the fit
    appears successful even though every standard error is 0.0.
    """
    x = np.linspace(0.0, 10.0, 200)
    rng = np.random.default_rng(20240503)
    y = 3.0 * x + rng.normal(0.0, 0.01, x.size)

    def model(t, p):
        return p[0] * t + 0.0 * p[1]

    return fit_curve(model, x, y, [1.0, 0.5], parameter_names=["slope", "unused"])


def test_scaling_rmax_up_and_kass_down_below_KD_leaves_the_curve_under_the_noise():
    """The degeneracy the diagnostics have to catch is real, not an artefact.

    If the two parameter sets were distinguishable in the data, a large
    standard error would be a solver problem rather than a property of the
    experiment. This measures the difference directly: far below KD it is some
    three orders of magnitude under the noise, so no fit could separate them.
    """
    concentrations_M = 1e-9 * np.array([0.05, 0.1])
    assert concentrations_M.max() < 0.01 * TRUE_KD
    times, model = standard_series(concentrations_M)

    reference = model(times, [TRUE_KASS, TRUE_KDISS, TRUE_RMAX])
    for factor in (2.0, 5.0, 10.0):
        scaled = model(times, [TRUE_KASS / factor, TRUE_KDISS, TRUE_RMAX * factor])
        assert np.abs(scaled - reference).max() < 0.01 * NOISE_SD


def test_a_well_determined_fit_reports_no_unidentifiable_parameters():
    """The baseline claim: a fit that did determine its parameters says nothing.

    Without this, a diagnostic that flagged everything would pass the tests
    below while being useless.
    """
    result = well_determined_fit()

    assert result.covariance_available is True
    assert result.covariance is not None
    assert result.covariance.shape == (3, 3)
    assert result.unidentifiable() == []
    # Recovered to well within the error bars, so the fit is genuinely good.
    assert abs(result.parameters[0] - TRUE_KASS) < 0.01 * TRUE_KASS
    assert abs(result.parameters[2] - TRUE_RMAX) < 0.01 * TRUE_RMAX


def test_a_well_determined_fit_is_converged_with_a_finite_condition_number():
    """``converged`` and ``condition_number`` must both work on the easy case.

    ``condition_number`` returns None when anything is wrong, so a test that
    only ever saw bad fits could not tell "no flat direction" from "could not
    be computed".
    """
    result = well_determined_fit()

    assert result.converged is True
    assert result.parameter_guess is not None
    assert result.parameter_guess.shape == result.parameters.shape
    condition_number = result.condition_number
    assert condition_number is not None
    assert np.isfinite(condition_number)


def test_relative_errors_are_small_for_a_well_determined_fit():
    """``relative_errors`` is the continuous form of the same measurement.

    ``unidentifiable`` thresholds it at 1.0; the numbers behind it are what a
    reader needs to judge a borderline fit, so they are named and returned too.
    """
    result = well_determined_fit()
    relative = result.relative_errors

    assert sorted(relative) == sorted(PARAMETER_NAMES)
    for name, value in relative.items():
        assert value < 0.05, "%s has relative error %g" % (name, value)


def test_a_degenerate_fit_reports_the_traded_off_parameters_as_unidentifiable():
    """The 12-of-42 case: a close fit whose parameters are not determined.

    ``kass`` and ``Rmax`` are the pair that trade off below KD, so both should
    be named. Nothing is asserted about ``kdiss``: whether it comes out
    constrained depends on the noise realisation, and it is not the point here.
    """
    result = degenerate_fit()

    assert result.covariance_available is True
    flagged = result.unidentifiable()
    assert flagged != []
    assert "kass (1/Ms)" in flagged
    assert "Rmax" in flagged
    # The individual parameters are hopeless even though the curve is followed.
    assert result.relative_errors["kass (1/Ms)"] > 1.0
    assert result.relative_errors["Rmax"] > 1.0


def test_a_degenerate_fit_has_a_far_larger_condition_number_than_a_good_one():
    """A flat direction in parameter space shows up in the covariance itself.

    The comparison is against a fit of the *same* model, because the condition
    number also reflects how the parameters are scaled -- ``kass`` of order 1e5
    beside ``kdiss`` of order 1e-2 is already ill-conditioned in that trivial
    sense, which is why even the good fit sits around 1e15. Between two fits of
    one parameterisation that cancels, and what is left is the degeneracy:
    measured here, some six further orders of magnitude. This is the more
    reliable of the two diagnostics -- across noise realisations it stayed
    above 1e21 while the individual relative errors moved by a factor of 1000.
    """
    good = well_determined_fit().condition_number
    degenerate = degenerate_fit().condition_number

    assert good is not None
    assert degenerate is not None
    assert degenerate > 1000.0 * good


def test_a_singular_covariance_reports_every_parameter_as_unidentifiable():
    """The regression test for the inversion: 0.0 errors mean nothing was fitted.

    ``leastsq`` returns no covariance for a singular Jacobian, and the fitter
    records 0.0 for every standard error. Read literally, ``error >= value``
    then calls each parameter perfectly determined, which is backwards. With no
    covariance nothing was determined, so every parameter must be listed --
    including the one whose value happens to be right.
    """
    result = fit_with_an_unused_parameter()

    assert result.covariance_available is False
    assert result.covariance is None
    assert result.condition_number is None
    # The historical zeros are still there: they are what makes this a trap.
    assert list(result.parameter_errors) == [0.0, 0.0]

    assert result.unidentifiable() == ["slope", "unused"]
    # Also at a stricter threshold: the answer does not depend on one.
    assert result.unidentifiable(threshold=0.01) == ["slope", "unused"]


def test_a_fit_that_never_left_its_guess_is_not_converged():
    """Constant residuals can give a success code without moving the parameters."""
    x = np.linspace(0.0, 10.0, 100)
    rng = np.random.default_rng(20240504)
    y = 2.0 + rng.normal(0.0, 0.01, x.size)
    guess = [2.5e5, 0.01]

    result = fit_curve(lambda t, p: np.full_like(t, 1.0), x, y, guess,
                       parameter_names=["kass (1/Ms)", "kdiss (1/s)"])

    assert result.success in (1, 2, 3, 4)
    assert np.array_equal(result.parameters, np.array(guess, dtype=float))
    assert result.converged is False
    # Nothing was determined here either, so everything is unidentifiable.
    assert result.covariance_available is False
    assert result.unidentifiable() == ["kass (1/Ms)", "kdiss (1/s)"]


def test_fit_curve_global_populates_the_diagnostic_fields():
    """The global fit needs the same diagnostics, with its own parameter order.

    ``fit_curve_global`` returns the shared parameters first and then each
    trace's local ones, which is not the order of the guess it was given. The
    stored ``parameter_guess`` has to follow the returned order, or ``converged``
    would be comparing unrelated numbers.
    """
    times = np.linspace(0.0, 300.0, 300)
    rng = np.random.default_rng(20240505)
    signals = [models.association_covalent(times, [rate, 1.0])
               + rng.normal(0.0, 0.005, times.size)
               for rate in (0.01, 0.02)]

    def model(t, p):
        # Rmax is shared and comes first; association_covalent takes [rate, Rmax].
        return models.association_covalent(t, [p[1], p[0]])

    result = fit_curve_global(
        model, [times, times], signals, [1.0, 0.005], local_parameter_indices=[1],
        parameter_names=["Rmax"] + ["rate"] * len(signals))

    assert result.covariance_available is True
    assert result.covariance is not None
    # One shared Rmax plus one rate per trace.
    assert result.covariance.shape == (3, 3)
    assert result.parameter_guess is not None
    assert result.parameter_guess.shape == result.parameters.shape
    assert result.converged is True
    assert result.condition_number is not None
    assert np.isfinite(result.condition_number)
    assert result.unidentifiable() == []


def test_relative_errors_does_not_raise_on_a_parameter_fitted_to_zero():
    """A zero-valued parameter has no scale to be relative to.

    Bounded fits do settle on exactly 0.0 -- the penalty-based bounds allow it
    -- and a diagnostic that raised there would take the whole sweep down. The
    parameter is reported as infinitely uncertain and also as unidentifiable,
    which is the honest reading.
    """
    result = FitResult(
        parameters=np.array([0.0, 2.0]),
        parameter_errors=np.array([0.5, 0.1]),
        sum_of_squared_residuals=1.0,
        reduced_chi2=1.0,
        R2=0.99,
        RMSE=0.1,
        RMSE_over_range_percent=1.0,
        parameter_names=["zeroed"],
        success=1,
        covariance=np.eye(2),
        covariance_available=True,
    )

    relative = result.relative_errors
    assert relative["zeroed"] == float("inf")
    # The unnamed second parameter falls back to as_dict's naming.
    assert relative["p1"] == 0.05
    assert result.unidentifiable() == ["zeroed"]
