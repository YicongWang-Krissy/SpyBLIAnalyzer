"""Verify fit recommendations, cached diagnostics and reported constants.

The fixtures give poorly determined fits a higher R² than reliable fits.
This separates the decision rules from the solver checks in test_fit_diagnostics.
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd
import pytest

from spyblianalyzer import analysis, fitting, pick, plotting, sweep
from spyblianalyzer.analysis import ConcentrationSeriesFit
from spyblianalyzer.fitting import FitResult, dissociation_constant
from spyblianalyzer.sweep import Pipeline

# After the imports, so that ruff's import ordering still holds: matplotlib
# honours a backend switch made once pyplot is already imported.
matplotlib.use("Agg")

RATE_NAMES = ["kass (1/Ms)", "kdiss (1/s)"]

#: A fit that determined everything: 1% standard errors on both rates.
DETERMINED = ([1.7e5, 0.012, 1.0], [1.7e3, 1.2e-4, 0.01], RATE_NAMES + ["Rmax"])

#: Both rates determined, but loosely enough that the propagated error on KD
#: lands between 0.3 and 1: sqrt(0.2^2 + 0.4^2) = 0.45.
COARSE = ([1.7e5, 0.012, 1.0], [0.2 * 1.7e5, 0.4 * 0.012, 0.01],
          RATE_NAMES + ["Rmax"])

#: The association rate is smaller than its standard error.
UNDETERMINED = ([1.56, 0.012] + [444.0] * 6,
                [1035.98, 0.001] + [500.0] * 6,
                RATE_NAMES + ["Rmax%g" % c
                              for c in (31.25, 62.5, 125, 250, 500, 1000)])


def make_result(values, errors, names, R2: float, *, converged: bool = True,
                covariance: bool = True) -> FitResult:
    """A ``FitResult`` with the standard errors and ``R2`` stated outright.

    ``covariance=False`` reproduces the singular-Jacobian case: ``leastsq``
    returns no covariance and the fitter records 0.0 for every standard error,
    which is the trap the diagnostics exist to avoid reading as "perfectly
    determined". ``converged=False`` uses a non-convergence code.
    """
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    return FitResult(
        parameters=values,
        parameter_errors=errors if covariance else np.zeros_like(values),
        sum_of_squared_residuals=1.0 - R2,
        reduced_chi2=1e-6,
        R2=R2,
        RMSE=0.01,
        RMSE_over_range_percent=1.5,
        parameter_names=list(names),
        success=1 if converged else 5,
        covariance=np.diag(errors ** 2) if covariance else None,
        covariance_available=covariance,
        # Half the fitted values, so `converged` sees a solver that moved.
        parameter_guess=values * 0.5,
    )


def make_fit(label: str, model: str, result: FitResult | None) -> ConcentrationSeriesFit:
    """A ``ConcentrationSeriesFit`` around ``result``, with a plottable trace.

    ``KD`` and its error are propagated by the same call
    ``fit_concentration_series`` makes, so the KD-level diagnostics are measured
    off the real error propagation rather than a number chosen to pass.
    """
    times = np.linspace(0.0, 400.0, 200)
    signal = np.linspace(0.0, 0.8, 200)
    KD = KD_error = None
    if result is not None:
        KD, KD_error = dissociation_constant(
            result.parameters[0], result.parameters[1],
            result.parameter_errors[0], result.parameter_errors[1])
    return ConcentrationSeriesFit(
        label=label, model=model, times=times, signal=signal,
        phase_breaks=[100.0, 200.0, 300.0, 400.0],
        concentrations_nM=np.array([31.25, 62.5]), result=result,
        KD=KD, KD_error=KD_error, fit_times=times, fit_signal=signal)


DEGENERATE_COMBO = Pipeline(model="localRmax", stick_correction_nM=2).to_combo_string()
CLEAN_COMBO = Pipeline(model="standard", stick_correction_nM=2).to_combo_string()


def make_sweep(**extra) -> sweep.SweepResult:
    """Both localRmax fits score higher on R² but have unresolved parameters."""
    fits = {
        ("Nb24", DEGENERATE_COMBO): make_fit(
            "Nb24", "localRmax", make_result(*UNDETERMINED, R2=0.9964)),
        ("Nb24", CLEAN_COMBO): make_fit(
            "Nb24", "standard", make_result(*DETERMINED, R2=0.9012)),
        ("Design9", DEGENERATE_COMBO): make_fit(
            "Design9", "localRmax", make_result(*UNDETERMINED, R2=0.9950)),
        ("Design9", CLEAN_COMBO): make_fit(
            "Design9", "standard", make_result(*DETERMINED, R2=0.8900)),
    }
    fits.update(extra)
    return sweep.SweepResult(fits=fits)


# --------------------------------------------------------------- the verdict


def test_a_fit_that_determined_everything_is_usable():
    """The baseline claim: a verdict that flagged everything would be useless."""
    fit = make_fit("Nb24", "standard", make_result(*DETERMINED, R2=0.9929))
    assert fit.verdict() == "usable"


def test_a_fit_that_determined_nothing_names_the_parameters():
    """Naming them is the point -- "bad fit" gives a reader nowhere to go.

    ``kass`` and the per-concentration ``Rmax`` values are what trade off in
    ``localRmax``, and they are what the verdict must name. ``kdiss``, whose
    standard error here is 8% of its value, must not be named: a verdict that
    condemned the whole fit would hide that the dissociation rate survived.
    """
    fit = make_fit("Nb24", "localRmax", make_result(*UNDETERMINED, R2=0.9964))
    verdict = fit.verdict()

    assert verdict.startswith("not determined: ")
    assert "kass (1/Ms)" in verdict
    assert "Rmax31.25" in verdict
    assert "kdiss (1/s)" not in verdict


def test_a_verdict_is_built_from_the_parameter_names_not_the_exported_keys():
    """``parameters()`` is not a list of free parameters, and cannot be used as one.

    It appends ``KD (M)`` and the four quality measures, none of which has a
    standard error from the covariance. A verdict derived from its keys would
    have to invent an answer for those five, and would name them to the reader
    as parameters the fit failed to determine.
    """
    fit = make_fit("Nb24", "localRmax", make_result(*UNDETERMINED, R2=0.9964))
    appended = set(fit.parameters()) - set(fit.result.parameter_names)

    assert "KD (M)" in appended
    assert "R2" in appended
    named = set(fit.verdict().removeprefix("not determined: ").split(", "))
    assert not (named & appended)


def test_a_KD_determined_only_to_an_order_of_magnitude_says_so():
    """Between the two useful answers there is a third, and it needs a name.

    Both rates here are determined -- 20% and 40% standard errors, well under
    their own values -- but they combine in quadrature to a 45% error on ``KD``.
    That number places a binder on a scale; it does not support comparing it
    with another binder on the same scale, and calling it "usable" would invite
    exactly that comparison.
    """
    fit = make_fit("Nb24", "standard", make_result(*COARSE, R2=0.9900))

    assert fit.result.unidentifiable() == []
    assert 0.3 <= fit.KD_relative_error < 1.0
    assert fit.verdict() == "order of magnitude only"


def test_a_KD_whose_error_reaches_it_is_not_determined_even_if_each_rate_is():
    """The quadrature sum can cross 1 while neither rate does.

    80% on each rate is under the line individually, but the propagated error on
    ``KD`` is about 113% of ``KD``. ``KD`` is the number that gets quoted, so
    reporting "usable" here because no single parameter tripped the check would
    be the same inversion in a new place.
    """
    values, _, names = DETERMINED
    errors = [0.8 * values[0], 0.8 * values[1], 0.01]
    fit = make_fit("Nb24", "standard", make_result(values, errors, names, R2=0.99))

    assert fit.result.unidentifiable() == []
    assert fit.KD_relative_error > 1.0
    assert fit.verdict() == "not determined: KD (M)"


def test_a_fit_that_did_not_converge_says_that_rather_than_anything_about_errors():
    """Convergence comes first: the standard errors of a failed search mean nothing."""
    fit = make_fit("Nb24", "standard",
                   make_result(*DETERMINED, R2=0.50, converged=False))
    assert fit.verdict() == "did not converge"


def test_a_singular_covariance_reports_every_parameter_as_undetermined():
    """The 23-fits case: all standard errors 0.0 because there is no covariance.

    Read literally those zeros say every parameter is perfectly determined, the
    exact inverse of the truth. The verdict has to name all of them, and
    ``KD_relative_error`` must refuse to compute rather than return the 0.0 that
    the zeros would give.
    """
    fit = make_fit("Nb24", "localRmax",
                   make_result(*UNDETERMINED, R2=0.9800, covariance=False))

    assert list(fit.result.parameter_errors) == [0.0] * 8
    assert fit.KD_relative_error is None
    verdict = fit.verdict()
    assert verdict.startswith("not determined: ")
    for name in UNDETERMINED[2]:
        assert name in verdict


def test_a_series_that_was_never_fitted_says_so_rather_than_passing_or_failing():
    """``model: "None"`` plots a non-binder or a reference; there is no fit to judge."""
    assert make_fit("reference", "None", None).verdict() == "not fitted"


def test_the_summary_adds_the_verdict_without_touching_its_first_line():
    """Logs recorded before the diagnostics existed have to stay comparable.

    The first line is the one every earlier version printed and the one the
    worked example's expected output is checked against, so the verdict goes on
    a second line. The condition number rides with it because a degenerate fit
    can fall just under the ``error >= value`` line on one noise realisation --
    and it carries its caveat, since parameter scaling alone puts a good
    three-parameter fit at ~1e15.
    """
    fit = make_fit("Nb24", "standard", make_result(*DETERMINED, R2=0.9929))
    head, tail = fit.summary().split("\n")

    assert head.startswith("Nb24: KD = ")
    assert head.endswith("RMSE/range = 1.50%")
    assert "verdict" not in head
    assert "verdict: usable" in tail
    assert "condition number" in tail
    assert "comparable only between fits of one model" in tail


# ------------------------------------------------------- quality() diagnostics


def test_quality_carries_the_diagnostics_beside_the_R2_it_ranks_on():
    """Preserve R² ordering while reporting poorly determined parameters."""
    quality = make_sweep().quality()

    for column in sweep.DIAGNOSTIC_COLUMNS:
        assert column in quality.columns, column
    top = quality.iloc[0]
    assert top["fit_model"] == "localRmax"
    assert top["R2"] == 0.9964
    assert top["n_unidentifiable"] == 7
    assert top["n_parameters"] == 8
    # Two separate failures, reported separately: seven of the eight parameters,
    # and the KD that both rates feed into.
    assert top["flags"] == "7/8 not determined, KD not determined"
    assert np.isfinite(top["condition_number"])

    clean = quality[quality["fit_model"] == "standard"].iloc[0]
    assert clean["n_unidentifiable"] == 0
    assert clean["flags"] == ""


def test_quality_reports_no_KD_error_rather_than_a_zero_one_without_a_covariance():
    """The zeros are an absence of information, and must not become a ratio.

    ``parameter_errors`` is all 0.0 when the Jacobian was singular, so
    ``KD_error / KD`` computes to 0.0 -- a perfect measurement, by any rule that
    reads the column. NaN is the only honest value, and the flag has to come
    from ``covariance_available`` instead.
    """
    singular = make_fit("Nb24", "localRmax",
                        make_result(*UNDETERMINED, R2=0.9800, covariance=False))
    quality = sweep.SweepResult(fits={("Nb24", DEGENERATE_COMBO): singular}).quality()
    row = quality.iloc[0]

    assert row["covariance_available"] is np.False_ or row["covariance_available"] is False
    assert np.isnan(row["KD_rel_error"])
    assert row["flags"] == "singular covariance"
    # No covariance means no condition number either, not a small one.
    assert np.isnan(row["condition_number"])


def test_quality_survives_the_csv_it_is_cached_in(tmp_path):
    """``pick`` reads ``<name>_fit_quality.csv``, not a live sweep.

    A sweep is minutes, so the picker reuses the cached CSV; if the checks only
    worked on an in-memory frame they would silently stop flagging anything at
    the moment a user actually looks. Everything they read therefore has to be a
    column that round-trips -- including the booleans, which come back as
    ``numpy.bool_``.
    """
    quality = make_sweep().quality()
    path = tmp_path / "demo_fit_quality.csv"
    quality.to_csv(path, index=False)
    restored = pd.read_csv(path)

    live = [sweep.run_checks(row) for _, row in quality.iterrows()]
    from_csv = [sweep.run_checks(row) for _, row in restored.iterrows()]
    assert from_csv == live
    assert any(flags for flags in from_csv)

    # And the same through the picker, which is what a user actually runs.
    offered = pick.candidates(restored, "Nb24")
    assert offered[0].model == "localRmax"
    assert offered[0].flags == ("7/8 not determined", "KD not determined")
    assert offered[1].flags == ()
    assert offered[0].condition_number is not None


def test_a_registered_flag_check_reaches_the_rendered_pick_table():
    """End to end: sweep row -> FLAG_CHECKS -> the table a user reads.

    The column existed before but was always empty. This is the wiring that
    makes the printed ranking show, on the row the eye lands on, that the fit
    determined nothing.
    """
    assert pick.FLAG_CHECKS == sweep.IDENTIFIABILITY_CHECKS
    table = pick.format_table(pick.candidates(make_sweep().quality(), "Nb24"))

    assert "flags" in table.splitlines()[0]
    assert "cond" in table.splitlines()[0]
    assert "7/8 not determined" in table.splitlines()[2]


def test_a_quality_row_predating_the_diagnostics_raises_no_flags():
    """Absence of a column means "not measured", never "failed".

    A cached CSV from before this change has none of the diagnostic columns.
    Flagging every one of its rows would be as misleading as flagging none of
    the real ones.
    """
    row = {"protein": "Nb24", "combo": CLEAN_COMBO, "fit_model": "standard",
           "n_parameters": 3, "R2": 0.99, "RMSE/range (%)": 1.5}
    assert sweep.run_checks(row) == ()
    assert sweep.is_degenerate(row) is False


# ------------------------------------------------------------- mean_quality()


def test_mean_quality_leaves_degenerate_fits_out_of_the_average_it_recommends():
    """Only the standard fits in this fixture have well-determined rates."""
    ranking = make_sweep().mean_quality()

    assert ranking.iloc[0]["combo"] == CLEAN_COMBO
    assert ranking.iloc[0]["fit_model"] == "standard"
    assert ranking.iloc[0]["n_sensors"] == 2
    assert ranking.iloc[0]["n_degenerate_excluded"] == 0
    assert ranking.iloc[0]["Mean R2"] == pytest.approx((0.9012 + 0.8900) / 2)


def test_mean_quality_says_how_many_fits_it_dropped():
    """A silent exclusion is a different table presented as the same one.

    The pipeline whose every fit was degenerate stays in the ranking with
    ``n_sensors = 0``, rather than disappearing and leaving a shorter list that
    looks complete. Both the per-pipeline count and the total are reported: the
    column because it survives the CSV, ``attrs`` because a caller wants one
    number.
    """
    ranking = make_sweep().mean_quality()
    dropped = ranking[ranking["combo"] == DEGENERATE_COMBO].iloc[0]

    assert dropped["n_sensors"] == 0
    assert dropped["n_degenerate_excluded"] == 2
    assert np.isnan(dropped["Mean R2"])
    assert ranking.attrs["n_degenerate_excluded"] == 2
    assert ranking.attrs["n_fits"] == 4


def test_mean_quality_keeps_its_original_columns_meaning_what_they_did():
    """Adding columns must not quietly redefine the three that were there.

    ``Mean R2``, ``Std R2`` and ``n_sensors`` are still the mean, sample
    standard deviation and count of ``R2`` per pipeline. They are checked against
    the single-series aggregation this method used to do, over the same rows.
    """
    result = make_sweep()
    ranking = result.mean_quality(include_degenerate=True).set_index("combo")
    expected = (result.quality().groupby("combo")["R2"]
                .agg(["mean", "std", "count"]))

    for combo in expected.index:
        assert ranking.loc[combo, "Mean R2"] == pytest.approx(expected.loc[combo, "mean"])
        assert ranking.loc[combo, "Std R2"] == pytest.approx(expected.loc[combo, "std"])
        assert ranking.loc[combo, "n_sensors"] == expected.loc[combo, "count"]


def test_mean_quality_can_still_average_everything_on_request():
    """The old behaviour, kept for comparing against results produced with it.

    It also shows what the default prevents: with the degenerate fits back in,
    the eight-parameter pipeline tops the ranking again.
    """
    ranking = make_sweep().mean_quality(include_degenerate=True)

    assert ranking.iloc[0]["combo"] == DEGENERATE_COMBO
    assert ranking.iloc[0]["n_sensors"] == 2
    assert ranking.attrs["include_degenerate"] is True


def test_a_coarse_KD_is_flagged_but_not_excluded_from_the_average():
    """A weak binder is a result, not a failed fit.

    Every parameter of this fit is determined; only the propagated error on
    ``KD`` is large. Dropping it would delete weak binders from the ranking for
    being weak, which is a different and worse error than the one being fixed.
    """
    coarse = make_fit("Design5", "standard", make_result(*COARSE, R2=0.9900))
    result = sweep.SweepResult(fits={("Design5", CLEAN_COMBO): coarse})
    row = result.quality().iloc[0]

    assert row["flags"] == "KD to order of magnitude"
    assert sweep.is_degenerate(row) is False
    assert result.mean_quality().iloc[0]["n_sensors"] == 1


def test_mean_quality_warns_rather_than_returning_an_empty_table_in_silence():
    """Nothing left to average is a finding about the sweep, not an empty CSV.

    This is what a badly wrong ``kass_kdiss_guess`` looks like, and the advice
    that fixes it belongs where the user meets the problem.
    """
    degenerate = make_fit("Nb24", "localRmax", make_result(*UNDETERMINED, R2=0.99))
    result = sweep.SweepResult(fits={("Nb24", DEGENERATE_COMBO): degenerate})

    with pytest.warns(UserWarning, match="kass_kdiss_guess"):
        ranking = result.mean_quality()
    assert ranking.iloc[0]["n_sensors"] == 0
    assert ranking.iloc[0]["n_degenerate_excluded"] == 1


# -------------------------------------------------------------------- best()


def test_best_refuses_to_hand_back_a_fit_that_determined_nothing():
    """Report which parameters failed when the highest-R² fit is undetermined."""
    with pytest.raises(ValueError) as error:
        make_sweep().best("Nb24")
    message = str(error.value)

    assert "kass (1/Ms)" in message
    assert "Rmax31.25" in message
    assert "localRmax" in message
    assert "allow_degenerate=True" in message
    # And it points somewhere: the best fit that did determine its parameters.
    assert "standard" in message
    assert "0.9012" in message


def test_best_returns_the_top_fit_when_it_is_identifiable():
    """The refusal must be about degeneracy, not about being strict in general."""
    result = sweep.SweepResult(fits={
        ("Nb24", CLEAN_COMBO): make_fit(
            "Nb24", "standard", make_result(*DETERMINED, R2=0.9012)),
        ("Nb24", DEGENERATE_COMBO.replace("localRmax", "Yinf")): make_fit(
            "Nb24", "Yinf", make_result(*COARSE, R2=0.9500)),
    })
    best = result.best("Nb24")

    assert best.model == "Yinf"
    assert best.result.R2 == 0.9500


def test_best_allow_degenerate_still_returns_the_maximum_R2_fit():
    """An escape hatch, for a caller who has read the diagnostics and wants it.

    Without one, code that legitimately needs the maximum -- comparing against
    an earlier analysis, say -- would have to reimplement the ranking and would
    lose the diagnostics on the way.
    """
    best = make_sweep().best("Nb24", allow_degenerate=True)

    assert best.model == "localRmax"
    assert best.result.R2 == 0.9964
    assert best.verdict().startswith("not determined: ")


def test_best_says_so_when_no_fit_in_the_sweep_determined_anything():
    """Pointing at a better fit that does not exist would be worse than useless."""
    result = sweep.SweepResult(fits={
        ("Nb24", DEGENERATE_COMBO): make_fit(
            "Nb24", "localRmax", make_result(*UNDETERMINED, R2=0.99)),
    })
    with pytest.raises(ValueError, match="no better one to take"):
        result.best("Nb24")


# ------------------------------------------------------- the publication figure


def _table_text(figure):
    """``{(row, column): text}`` for the constants table under the traces."""
    table = figure.axes[1].tables[0]
    return {key: cell.get_text().get_text()
            for key, cell in table.get_celld().items()}


def test_the_final_figure_withholds_a_degenerate_fit_the_R2_floor_let_through():
    """A high R² cannot override an identifiability failure."""
    clean = make_fit("Good", "standard", make_result(*DETERMINED, R2=0.9929))
    degenerate = make_fit("Bad", "localRmax", make_result(*UNDETERMINED, R2=0.9964))

    figure = plotting.plot_final_figure([clean, degenerate])
    cells = _table_text(figure)

    # The old gate would have passed this row: its R2 is far above the floor.
    assert degenerate.result.R2 > 0.75
    assert cells[(2, 1)] == "not determined"
    assert cells[(1, 1)] != "not determined"
    matplotlib.pyplot.close(figure)


def test_the_final_figure_marks_the_withheld_row_and_says_why_on_the_page():
    """A blank cell cannot be told from a number that was never computed.

    The row stays, carries a dagger, and the footnote names the parameters the
    data did not determine plus the condition number -- on the figure, because
    that is the artefact that leaves the lab.
    """
    clean = make_fit("Good", "standard", make_result(*DETERMINED, R2=0.9929))
    degenerate = make_fit("Bad", "localRmax", make_result(*UNDETERMINED, R2=0.9964))

    figure = plotting.plot_final_figure([clean, degenerate])
    cells = _table_text(figure)
    footnote = "\n".join(text.get_text() for text in figure.texts)

    assert cells[(2, 0)] == "Bad %s" % plotting.WITHHELD_MARK
    assert cells[(1, 0)] == "Good"
    assert plotting.WITHHELD_MARK in footnote
    assert "kass (1/Ms)" in footnote
    assert "did not determine" in footnote
    assert "condition number" in footnote
    assert "not against any absolute cut-off" in footnote
    matplotlib.pyplot.close(figure)


def test_the_final_figure_keeps_the_R2_floor_as_a_second_gate():
    """The two failures are different and a fit can have either.

    A curve that does not follow the data is still not worth quoting constants
    from, even when the standard errors are small -- so the floor stays, with a
    footnote that says which of the two gates stopped the row.
    """
    poor = make_fit("Poor", "standard", make_result(*DETERMINED, R2=0.40))

    figure = plotting.plot_final_figure([poor])
    footnote = "\n".join(text.get_text() for text in figure.texts)

    assert _table_text(figure)[(1, 1)] == "n/a"
    # The threshold is read from the constant rather than written in here. It
    # used to be a separate 0.75, which left a gap: a fit at R2 = 0.6 was
    # unflagged in the quality table and accepted by best(), then had its
    # constants withheld here under a footnote nothing had warned of. It is
    # now the same number everywhere, and this assertion should follow it
    # rather than pin a literal that made the inconsistency invisible.
    assert "%.2f floor" % sweep.POOR_FIT_R2 in footnote
    matplotlib.pyplot.close(figure)


def test_the_final_figure_does_not_footnote_a_trace_that_was_never_fitted():
    """A reference trace is not a withheld result; nothing was computed for it.

    Marking it would tell a reader that something went wrong with a sensor that
    was deliberately plotted without a fit.
    """
    reference = make_fit("reference", "None", None)

    figure = plotting.plot_final_figure([reference])
    cells = _table_text(figure)

    assert cells[(1, 0)] == "reference"
    assert cells[(1, 1)] == "n/a"
    assert figure.texts == []
    matplotlib.pyplot.close(figure)


def test_the_order_of_magnitude_case_is_reported_but_not_withheld():
    """A coarse KD is worth printing; the verdict is what says how coarse.

    Withholding it would hide a real measurement, so the figure prints the
    number with its error bar and ``verdict()`` carries the caveat.
    """
    coarse = make_fit("Weak", "standard", make_result(*COARSE, R2=0.9900))

    figure = plotting.plot_final_figure([coarse])

    assert coarse.verdict() == "order of magnitude only"
    assert _table_text(figure)[(1, 1)] not in ("n/a", "not determined")
    assert figure.texts == []
    matplotlib.pyplot.close(figure)


def test_the_order_of_magnitude_threshold_is_named_rather_than_inlined():
    """Both thresholds have reasons, and a reader has to be able to find them."""
    assert analysis.KD_ORDER_OF_MAGNITUDE_ERROR == 0.3
    assert "order of magnitude" in analysis.ConcentrationSeriesFit.verdict.__doc__


# ------------------------------- the gates and the verdict cannot disagree
#
# The verdict had known about an undetermined ``KD`` from the start: ``KD =
# kdiss / kass``, its error is propagated from both rates, and the quadrature
# sum can reach ``KD`` itself while each rate stays well under the line. The
# quality table flagged it, ``verdict()`` named it, and then every gate let it
# through -- ``best()`` recommended it, ``mean_quality()`` averaged it in, and
# the publication figure printed the KD. Each gate tested ``converged`` and the
# *fitted* parameters, and KD is not one of them. So the tool contradicted
# itself about the one number it exists to produce, while correctly withholding
# a fit with any single unidentifiable raw parameter.
#
# The fix is one predicate, ``ConcentrationSeriesFit.not_a_result()``, derived
# from the verdict rather than reimplementing it. These tests pin the case, the
# two thresholds, and the invariant that the two can no longer differ.

#: Both rates determined at 80% of their own values -- individually under the
#: ``error >= value`` line -- combining in quadrature to about 113% on ``KD``.
#: The KD error here is propagated by the same call the fitter makes, so this
#: is the real arithmetic and not a number chosen to trip the gate.
KD_UNDETERMINED = ([1.7e5, 0.012, 1.0], [0.8 * 1.7e5, 0.8 * 0.012, 0.01],
                   RATE_NAMES + ["Rmax"])

KD_COMBO = Pipeline(model="Yinf", stick_correction_nM=2).to_combo_string()


def make_KD_undetermined_fit(label: str = "Nb24", R2: float = 0.9964):
    """A fit that only the ``KD`` check can catch, at a high ``R2``.

    High on purpose: this failure does not look like a bad fit. The curve
    follows the data, every fitted parameter is determined, and an R2 ranking
    puts it first.
    """
    return make_fit(label, "Yinf", make_result(*KD_UNDETERMINED, R2=R2))


def make_KD_undetermined_sweep():
    """The KD-undetermined fit outranking a fully determined one, one sensor."""
    return sweep.SweepResult(fits={
        ("Nb24", KD_COMBO): make_KD_undetermined_fit(),
        ("Nb24", CLEAN_COMBO): make_fit(
            "Nb24", "standard", make_result(*DETERMINED, R2=0.9012)),
    })


def with_KD_relative_error(relative: float, label: str = "Nb24",
                           R2: float = 0.9900):
    """A fit whose two rates are determined and whose ``KD`` error is exact.

    The rates carry 10% standard errors, so no per-parameter check fires and
    the ``KD`` relative error is the only thing under test. That error is then
    set to exactly ``relative`` times ``KD`` rather than being propagated,
    because a threshold test needs to sit *on* the threshold: propagation
    through ``propagate_error``'s fixed 1e-8 step lands near a requested ratio,
    not on it, and "near 1.0" is precisely the case a boundary test must not
    leave to rounding.
    """
    values, _, names = DETERMINED
    errors = [0.1 * values[0], 0.1 * values[1], 0.01]
    fit = make_fit(label, "standard", make_result(values, errors, names, R2=R2))
    assert fit.result.unidentifiable() == []
    fit.KD_error = abs(fit.KD) * relative
    return fit


def test_a_KD_no_gate_could_see_was_recommended_averaged_and_published():
    """The defect, and the three places it reached.

    The fit is good by every test the gates used to apply: the solver
    converged, and no fitted parameter has a standard error as large as itself.
    What the data did not determine is ``KD`` -- the number a reader quotes --
    and the verdict and the flags column both said so while every decision
    point disagreed.
    """
    results = make_KD_undetermined_sweep()
    fit = results.fits[("Nb24", KD_COMBO)]

    # What the tool already knew, in the two places that read the criterion.
    assert fit.verdict() == "not determined: KD (M)"
    assert fit.KD_relative_error > 1.0
    row = results.quality().set_index("combo").loc[KD_COMBO]
    assert row["flags"] == "KD not determined"

    # The predicate the gates used to apply, spelled out: converged, and no
    # fitted parameter over the line. It calls this fit fine.
    assert fit.result.converged
    assert fit.result.unidentifiable() == []
    old_predicate = not fit.result.converged or bool(fit.result.unidentifiable())
    assert old_predicate is False

    # And the predicate they apply now.
    assert fit.not_a_result() is True
    assert sweep._fit_is_degenerate(fit) is True
    assert sweep.is_degenerate(row) is True

    # 1. best() refuses it, and says which number was not determined.
    with pytest.raises(ValueError) as error:
        results.best("Nb24")
    message = str(error.value)
    assert "KD = kdiss/kass is not" in message
    assert "113% of KD itself" in message
    # And it points at the fit that did determine everything it reports.
    assert "0.9012" in message
    assert results.best("Nb24", allow_degenerate=True) is fit

    # 2. mean_quality() leaves it out of the average it recommends.
    ranking = results.mean_quality().set_index("combo")
    assert ranking.loc[KD_COMBO]["n_degenerate_excluded"] == 1
    assert ranking.loc[KD_COMBO]["n_sensors"] == 0
    assert np.isnan(ranking.loc[KD_COMBO]["Mean R2"])
    assert ranking.loc[CLEAN_COMBO]["n_sensors"] == 1

    # 3. The figure withholds the constants, keeps the row, and says why.
    figure = plotting.plot_final_figure([fit])
    cells = _table_text(figure)
    footnote = "\n".join(text.get_text() for text in figure.texts)

    assert fit.result.R2 > 0.99            # nothing about the shape is wrong
    assert cells[(1, 1)] == "not determined"
    assert cells[(1, 0)] == "Nb24 %s" % plotting.WITHHELD_MARK
    assert "propagated onto KD = kdiss/kass" in footnote
    assert "reaches 113% of KD itself" in footnote
    matplotlib.pyplot.close(figure)


def test_the_two_KD_thresholds_are_exactly_where_they_are_documented():
    """0.3 opens the coarse band, 1.0 closes it, and both are closed below.

    Tested on the predicate itself with exact floats, because a boundary test
    routed through error propagation tests the propagation instead.
    """
    nearly = 1.0 - 1e-9

    assert analysis.verdict_code(True, 0, 0.0) == analysis.VERDICT_USABLE
    assert analysis.verdict_code(True, 0, 0.3 - 1e-9) == analysis.VERDICT_USABLE
    assert (analysis.verdict_code(True, 0, analysis.KD_ORDER_OF_MAGNITUDE_ERROR)
            == analysis.VERDICT_ORDER_OF_MAGNITUDE)
    assert (analysis.verdict_code(True, 0, nearly)
            == analysis.VERDICT_ORDER_OF_MAGNITUDE)
    assert (analysis.verdict_code(True, 0, analysis.KD_NOT_DETERMINED_ERROR)
            == analysis.VERDICT_NOT_DETERMINED)

    # Only the last of those is refused: the coarse band is usable.
    assert analysis.not_a_result(True, 0, 0.0) is False
    assert analysis.not_a_result(True, 0, analysis.KD_ORDER_OF_MAGNITUDE_ERROR) is False
    assert analysis.not_a_result(True, 0, nearly) is False
    assert analysis.not_a_result(True, 0, analysis.KD_NOT_DETERMINED_ERROR) is True
    assert analysis.not_a_result(True, 0, float("inf")) is True

    assert analysis.KD_ORDER_OF_MAGNITUDE_ERROR == 0.3
    assert analysis.KD_NOT_DETERMINED_ERROR == 1.0


@pytest.mark.parametrize("relative", [0.301, 0.45, 0.95, 0.999999])
def test_the_coarse_band_stays_a_result_everywhere_the_gate_is_applied(relative):
    """A weak binder must not be deleted for being weak.

    This is the documented design decision the change had to preserve: between
    0.3 and 1.0 the ``KD`` is worth an order of magnitude, which is a result.
    Excluding it would drop exactly the binders an affinity screen is looking
    for, so the whole band is checked at each gate rather than only the middle
    of it.
    """
    fit = with_KD_relative_error(relative)
    assert fit.KD_relative_error == pytest.approx(relative)
    assert analysis.KD_ORDER_OF_MAGNITUDE_ERROR <= fit.KD_relative_error < 1.0
    assert fit.verdict() == "order of magnitude only"
    assert fit.not_a_result() is False

    result = sweep.SweepResult(fits={("Nb24", CLEAN_COMBO): fit})
    row = result.quality().iloc[0]
    assert row["flags"] == "KD to order of magnitude"
    assert sweep.is_degenerate(row) is False
    assert result.mean_quality().iloc[0]["n_sensors"] == 1
    assert result.best("Nb24") is fit

    figure = plotting.plot_final_figure([fit])
    assert _table_text(figure)[(1, 1)] not in ("n/a", "not determined")
    assert figure.texts == []
    matplotlib.pyplot.close(figure)


def test_a_KD_error_exactly_at_one_is_refused_at_every_gate():
    """The other side of the band, on the boundary rather than past it."""
    fit = with_KD_relative_error(analysis.KD_NOT_DETERMINED_ERROR)
    assert fit.KD_relative_error == 1.0
    assert fit.verdict() == "not determined: KD (M)"
    assert fit.not_a_result() is True

    result = sweep.SweepResult(fits={("Nb24", CLEAN_COMBO): fit})
    row = result.quality().iloc[0]
    assert row["flags"] == "KD not determined"
    assert sweep.is_degenerate(row) is True
    with pytest.warns(UserWarning, match="kass_kdiss_guess"):
        assert result.mean_quality().iloc[0]["n_sensors"] == 0
    with pytest.raises(ValueError, match="KD = kdiss/kass is not"):
        result.best("Nb24")

    figure = plotting.plot_final_figure([fit])
    assert _table_text(figure)[(1, 1)] == "not determined"
    matplotlib.pyplot.close(figure)


def _every_kind_of_fit():
    """One fit per verdict the package can reach, all at a publishable ``R2``.

    ``R2`` is 0.99 throughout so that the fit-quality floor -- a separate gate,
    about the shape of the curve rather than about identifiability -- cannot be
    what withholds any of them. The one exception is the fit whose ``R2`` could
    not be computed: that is not the floor but a verdict of its own, and every
    gate has to agree with it like any other.
    """
    return {
        "usable": make_fit("s", "standard", make_result(*DETERMINED, R2=0.99)),
        "order of magnitude": make_fit("s", "standard",
                                       make_result(*COARSE, R2=0.99)),
        "top of the coarse band": with_KD_relative_error(0.999, label="s"),
        "KD not determined": make_KD_undetermined_fit("s", R2=0.99),
        "KD error exactly one": with_KD_relative_error(1.0, label="s"),
        "parameters not determined": make_fit(
            "s", "localRmax", make_result(*UNDETERMINED, R2=0.99)),
        "singular covariance": make_fit(
            "s", "standard", make_result(*DETERMINED, R2=0.99, covariance=False)),
        "did not converge": make_fit(
            "s", "standard", make_result(*DETERMINED, R2=0.99, converged=False)),
        "not fitted": make_fit("s", "None", None),
        "R2 not finite": make_fit(
            "s", "standard", make_result(*DETERMINED, R2=float("nan"))),
    }


@pytest.mark.parametrize("kind", sorted(_every_kind_of_fit()))
def test_no_gate_can_disagree_with_the_verdict_beside_the_numbers(kind):
    """The invariant this whole change is about.

    The verdict is the single source of truth for what a fit is worth. Every
    gate is that verdict read through ``UNUSABLE_VERDICTS``, so a fit the
    verdict refuses to call a result cannot be recommended by ``best()``,
    averaged into the ranking, or printed in the publication figure -- and one
    it calls a result, however coarse, cannot be silently dropped from any of
    them. Before, each gate re-derived the criterion from the standard errors
    and one of them was short by the case above.

    A series that was never fitted is a result about nothing rather than a
    refused result: it is not degenerate and not withheld, and only
    ``verdict_code`` tells it apart from a usable fit.
    """
    fit = _every_kind_of_fit()[kind]
    code = fit.verdict_code()
    refused = fit.not_a_result()

    assert fit.verdict().startswith(code)
    assert refused is (code in analysis.UNUSABLE_VERDICTS)
    assert refused is fit.verdict().startswith(("not determined",
                                                "did not converge",
                                                "fit quality not measured"))

    # The live-fit gate in best(), and the row gate in mean_quality().
    assert sweep._fit_is_degenerate(fit) is refused
    if fit.result is not None:
        result = sweep.SweepResult(fits={("s", CLEAN_COMBO): fit})
        assert bool(sweep.is_degenerate(result.quality().iloc[0])) is refused

    # The figure's gate. A withheld row is one with a footnote; "n/a" with no
    # footnote is the unfitted series, where nothing was computed to withhold.
    outcome = plotting._withheld(fit, "s", sweep.POOR_FIT_R2)
    withheld = outcome is not None and outcome[1] is not None
    assert withheld is refused


def test_a_row_predating_the_KD_column_is_still_not_degenerate():
    """Absence of a diagnostic means "not measured", including for ``KD``.

    ``is_degenerate`` now reads ``KD_rel_error``, and a cached quality CSV
    written before that column existed has no value in it. Concluding "not
    determined" from a missing column would flag every row of every old table.
    """
    row = {"protein": "Nb24", "combo": CLEAN_COMBO, "fit_model": "standard",
           "n_parameters": 3, "R2": 0.99, "RMSE/range (%)": 1.5,
           "converged": True, "covariance_available": True,
           "n_unidentifiable": 0}
    assert sweep.run_checks(row) == ()
    assert sweep.is_degenerate(row) is False
    assert sweep.is_degenerate(dict(row, KD_rel_error=float("nan"))) is False


# ------------------------------------------- the covariance term, diagnostic


def test_the_full_covariance_KD_error_stays_a_diagnostic_and_moves_no_number():
    """Evidence for v2, wired into nothing.

    ``dissociation_constant`` propagates in quadrature and ignores the
    kass-kdiss covariance, which is exact only if the two are uncorrelated. In
    a single-cycle fit they are strongly correlated -- a larger ``kass`` with a
    larger ``kdiss`` draws much the same curve -- so the quadrature error is
    the wrong size, usually too large. It is also the number
    ``tests/test_regression.py`` pins against the original implementation, so
    it does not move here: the full-covariance value is computed beside it and
    reported, and nothing consumes it.
    """
    values, _, _ = COARSE
    kass, kdiss = values[0], values[1]
    kass_error, kdiss_error = 0.2 * kass, 0.4 * kdiss

    KD, quadrature = dissociation_constant(kass, kdiss, kass_error, kdiss_error)
    independent = np.diag([kass_error ** 2, kdiss_error ** 2])
    full = fitting.diagnostic_dissociation_constant_error_with_covariance(
        kass, kdiss, independent)

    # With no correlation the two agree, which is what makes the comparison a
    # measurement of the covariance term rather than of two different formulas.
    # Not to machine precision: the exported error differentiates numerically
    # with a fixed absolute step of 1e-8, which against a ``kass`` of order 1e5
    # is close to float64 resolution, so it carries ~1e-4 of rounding noise.
    # That step is the original's and is kept deliberately.
    assert full == pytest.approx(quadrature, rel=1e-3)

    correlated = independent.copy()
    correlated[0, 1] = correlated[1, 0] = 0.9 * kass_error * kdiss_error
    with_covariance = fitting.diagnostic_dissociation_constant_error_with_covariance(
        kass, kdiss, correlated)
    assert with_covariance < quadrature

    # The exported pair is untouched by any of this.
    assert dissociation_constant(kass, kdiss, kass_error, kdiss_error) == (KD, quadrature)
    # And no covariance to read is None, not a zero that would read as exact.
    assert fitting.diagnostic_dissociation_constant_error_with_covariance(
        kass, kdiss, None) is None
    assert fitting.diagnostic_dissociation_constant_error_with_covariance(
        kass, kdiss, np.array([[1.0]])) is None


def test_only_automatic_screen_uses_covariance_error():
    """Protect the regression-pinned legacy paths while screening uses covariance."""
    package = os.path.dirname(analysis.__file__)
    users = []
    for name in sorted(os.listdir(package)):
        if not name.endswith(".py") or name == "fitting.py":
            continue
        with open(os.path.join(package, name), encoding="utf-8") as handle:
            if "diagnostic_dissociation_constant" in handle.read():
                users.append(name)
    assert users == ["screening.py"]
