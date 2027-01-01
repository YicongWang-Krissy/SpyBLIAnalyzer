"""Verify parameter and fit verdicts in exported CSVs.

Zero errors can indicate missing covariance. Even small errors are unreliable
if the solver never left its initial guess. Read back both tables to verify
that the diagnostic columns make these cases explicit.
"""

from __future__ import annotations

import csv
import os
import warnings

import numpy as np
import pytest

from spyblianalyzer import workflow
from spyblianalyzer.analysis import (
    NOT_APPLICABLE,
    QUALITY_MEASURE_NAMES,
    RESULT_COLUMNS,
    SINGULAR_CONDITION_NUMBER,
    ConcentrationSeriesFit,
)
from spyblianalyzer.config import ExperimentConfig
from spyblianalyzer.fitting import FitResult, dissociation_constant

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CONFIG = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m",
                              "experiment.yaml")

#: The four columns the file has always had, in the order it has always had
#: them. Anything reading the old file by position must still work.
ORIGINAL_COLUMNS = ("Variant", "Parameter", "value", "sterr")

RATE_NAMES = ["kass (1/Ms)", "kdiss (1/s)"]

#: Both rates tight: relative error on KD comes to sqrt(0.01^2 + 0.02^2).
CLEAN = ([1.7e5, 0.012, 0.6], [0.01 * 1.7e5, 0.02 * 0.012, 0.001],
         RATE_NAMES + ["Rmax"])

#: Both rates determined, but loosely enough that the propagated error on KD
#: lands between KD_ORDER_OF_MAGNITUDE_ERROR and 1: sqrt(0.2^2 + 0.4^2) = 0.45.
#: This is the case that needs the verdict as well as ``determined``.
COARSE = ([1.7e5, 0.012, 0.6], [0.2 * 1.7e5, 0.4 * 0.012, 0.001],
          RATE_NAMES + ["Rmax"])


def make_result(values, errors, names, R2: float = 0.99, *,
                converged: bool = True, covariance: bool = True) -> FitResult:
    """A ``FitResult`` with its standard errors stated outright.

    ``covariance=False`` reproduces the singular-Jacobian case: ``leastsq``
    hands back no covariance and the fitter stores ``0.0`` for every standard
    error. Those zeros are what makes this the worst case rather than a
    missing measurement, and they are why the file cannot be read on the
    ``sterr`` column alone. ``converged=False`` uses a non-convergence code.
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
    ``fit_concentration_series`` makes, so the KD row of the written file is
    judged on real error propagation rather than on a number chosen to pass.
    """
    times = np.linspace(0.0, 400.0, 50)
    signal = np.linspace(0.0, 0.8, 50)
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


def write_and_read(fits: dict, tmp_path) -> tuple[list[dict], list[dict]]:
    """Write both tables through the production writer, read them back as text.

    Returns ``(results_rows, diagnostics_rows)``. :mod:`csv` rather than
    pandas on purpose: ``read_csv`` turns an empty cell into ``NaN`` and a
    ``"True"`` into a bool, which would hide exactly the difference between a
    diagnostic that was written and one that came out blank.
    """
    config = ExperimentConfig(
        name="unit", time_interpolated_file="raw/data.csv",
        assay_step_file="raw/steps.txt", baseline_index=7,
        sensors={"A1": "sample"}, analyte_concentrations_nM=[31.25, 62.5],
        output_dir=str(tmp_path))
    paths = workflow.write_final_tables(fits, config)
    out = []
    for key in ("results", "diagnostics"):
        with open(paths[key], newline="") as handle:
            out.append(list(csv.DictReader(handle)))
    return out[0], out[1]


def rows_for(rows: list[dict], variant: str) -> dict[str, dict]:
    """The rows of one variant, keyed by parameter name."""
    return {row["Parameter"]: row for row in rows if row["Variant"] == variant}


# --------------------------------------------------------------------------
# 1. The written results file carries the diagnostics.
# --------------------------------------------------------------------------

def test_written_results_file_marks_every_undetermined_number(tmp_path):
    """A fit that determined nothing must not read like one that determined all.

    This is the whole point. The singular fit below has a standard error of
    ``0.0`` on every parameter, because that is what the fitter records when
    ``leastsq`` returns no covariance. Read on ``value`` and ``sterr`` alone --
    which is all the file used to hold -- it is the most precise fit in the
    table. It determined nothing at all.
    """
    fits = {
        "good": make_fit("good", "standard", make_result(*CLEAN)),
        "singular": make_fit("singular", "standard",
                             make_result(*CLEAN, covariance=False)),
    }
    results, _ = write_and_read(fits, tmp_path)

    good = rows_for(results, "good")
    singular = rows_for(results, "singular")

    # The parameters and KD of the good fit are marked determined ...
    for name in RATE_NAMES + ["Rmax", "KD (M)"]:
        assert good[name]["determined"] == "yes", name
        assert good[name]["verdict"] == "usable", name

    # ... and every one of the singular fit's is marked undetermined, despite
    # its standard errors all being written as 0.0.
    for name in RATE_NAMES + ["Rmax", "KD (M)"]:
        assert singular[name]["determined"] == "no", name
        assert singular[name]["verdict"].startswith("not determined"), name
    assert float(singular["kass (1/Ms)"]["sterr"]) == 0.0, (
        "the zero standard error is the trap; if it ever stops being written "
        "this test is no longer guarding what it claims to")


def test_written_results_file_keeps_its_original_columns_and_values(tmp_path):
    """The new columns are added, not substituted.

    Published files, scripts and the notebook all read this table. The four
    original columns must keep their names, their order and their values, or
    the diagnostics would have been bought by breaking everything that already
    reads the results.
    """
    fits = {"good": make_fit("good", "standard", make_result(*CLEAN))}
    results, _ = write_and_read(fits, tmp_path)

    assert tuple(results[0])[:4] == ORIGINAL_COLUMNS
    assert tuple(results[0]) == RESULT_COLUMNS

    good = rows_for(results, "good")
    assert float(good["kass (1/Ms)"]["value"]) == pytest.approx(1.7e5)
    assert float(good["kass (1/Ms)"]["sterr"]) == pytest.approx(0.01 * 1.7e5)
    # A quality measure has no standard error, and still has none.
    for name in QUALITY_MEASURE_NAMES:
        assert good[name]["sterr"] == ""
        assert good[name]["determined"] == NOT_APPLICABLE, (
            "a quality measure is computed exactly from the residuals, so "
            "'was it determined' does not apply -- and must not be blank, "
            "which would read as 'no'")


def test_a_singular_condition_number_is_spelled_out_not_left_blank(tmp_path):
    """The worst case must not arrive as an empty cell.

    ``FitResult.condition_number`` is ``None`` when there is no covariance,
    and ``None`` written to CSV is an empty cell. In a column of numbers
    around 1e15 an empty cell reads as "nothing to see here", while what it
    actually means is that the fit was rank-deficient and determined nothing.
    That inversion is why this is written out in words.
    """
    fits = {
        "good": make_fit("good", "standard", make_result(*CLEAN)),
        "singular": make_fit("singular", "standard",
                             make_result(*CLEAN, covariance=False)),
    }
    _, diagnostics = write_and_read(fits, tmp_path)
    by_variant = {row["Variant"]: row for row in diagnostics}

    assert by_variant["singular"]["condition_number"] == SINGULAR_CONDITION_NUMBER
    assert by_variant["singular"]["covariance_available"] == "False"
    # The good fit still gets a number, so the column is not simply prose.
    assert float(by_variant["good"]["condition_number"]) > 0.0

    for row in diagnostics:
        for column, value in row.items():
            if column == "unidentifiable":
                continue  # legitimately empty when nothing was flagged
            assert value != "", "%s left %s blank" % (row["Variant"], column)


def test_a_sample_that_was_not_fitted_is_still_listed(tmp_path):
    """Model ``None`` must leave a trace, or it looks like an omission.

    A reference or a non-binder is plotted beside the fits with model
    ``None``. It has no fitted quantities, so it contributes no rows at all to
    the long results table -- and a reader cannot tell "deliberately not
    fitted" from "somebody forgot this sensor". The diagnostics table has one
    row per sample rather than one per number, so it can say so.
    """
    fits = {
        "good": make_fit("good", "standard", make_result(*CLEAN)),
        "reference": make_fit("reference", "None", None),
    }
    results, diagnostics = write_and_read(fits, tmp_path)

    assert rows_for(results, "reference") == {}, (
        "an unfitted sample has no numbers to report in the long table")
    by_variant = {row["Variant"]: row for row in diagnostics}
    assert set(by_variant) == {"good", "reference"}
    assert by_variant["reference"]["verdict"] == "not fitted"
    # Not False, which would claim a solver ran and failed, and not blank.
    assert by_variant["reference"]["converged"] == NOT_APPLICABLE
    assert by_variant["reference"]["covariance_available"] == NOT_APPLICABLE
    assert by_variant["reference"]["condition_number"] == NOT_APPLICABLE


def test_an_order_of_magnitude_KD_is_flagged_by_the_verdict_not_by_determined(tmp_path):
    """Why the file needs both columns and not just the per-row one.

    ``determined`` draws the definitional line -- standard error smaller than
    the value. A ``KD`` with a 45% relative error passes that line and is
    still worth only "nanomolar rather than micromolar": it cannot support a
    comparison with another binder of the same scale. That distinction lives
    in the verdict, so a reader who only sees ``determined: yes`` on the KD row
    would over-trust the number.
    """
    fits = {"coarse": make_fit("coarse", "standard", make_result(*COARSE))}
    results, diagnostics = write_and_read(fits, tmp_path)

    KD = rows_for(results, "coarse")["KD (M)"]
    assert KD["determined"] == "yes"
    assert KD["verdict"] == "order of magnitude only"
    assert diagnostics[0]["verdict"] == "order of magnitude only"
    assert diagnostics[0]["n_unidentifiable"] == "0"


def test_a_fit_that_never_moved_is_not_reported_as_determined(tmp_path):
    """A fit stuck at its starting values must not report determined parameters."""
    fits = {"stuck": make_fit("stuck", "standard",
                              make_result(*CLEAN, converged=False))}
    results, diagnostics = write_and_read(fits, tmp_path)

    stuck = rows_for(results, "stuck")
    for name in RATE_NAMES + ["Rmax", "KD (M)"]:
        assert stuck[name]["determined"] == "no", name
        assert stuck[name]["verdict"] == "did not converge", name
    # The covariance existed, so the standard errors are real numbers; that is
    # precisely what makes this fit look trustworthy on the old four columns.
    assert float(stuck["kass (1/Ms)"]["sterr"]) > 0.0
    assert diagnostics[0]["converged"] == "False"


# --------------------------------------------------------------------------
# 2. A config naming a sensor the data does not have.
# --------------------------------------------------------------------------

def test_a_sensor_absent_from_the_data_fails_in_prepare_saying_what_the_file_has():
    """A mistyped well must be reported where it can be acted on.

    ``prepare`` used to skip any config position it could not match, so the
    sample was dropped in silence and the run failed several steps later with
    a bare ``KeyError: 'H9'`` out of a dict lookup in the loading analysis --
    naming neither where ``'H9'`` came from nor what the file did contain. With
    no ``loading_index`` set it did not fail at all: the experiment quietly
    analysed one sensor fewer than it was asked for.

    Someone hitting this has mistyped a well position or pointed at the wrong
    export, so the message has to carry all three facts needed to tell those
    apart without reading a traceback: which position, that it came from the
    config's ``sensors:`` mapping, and what the data file actually holds.
    """
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    config.sensors = {"A1": "Nb24", "H9": "Ghost", "B1": "Ref non specific"}

    with pytest.raises(ValueError) as error:
        workflow.prepare(config)
    message = str(error.value)

    assert "H9" in message, "the message must name the offending position"
    assert "sensors:" in message, "and say which config field it came from"
    assert "A1" in message and "B1" in message, (
        "and list what the file does contain, so a wrong export is "
        "distinguishable from a typo")
    assert os.path.basename(config.raw_data_path) in message, (
        "and name the file it looked in")
    assert "Ghost" in message, (
        "naming the sample makes the offending line findable in the YAML")


def test_prepare_still_accepts_a_config_whose_sensors_all_exist():
    """The new check must not reject the configs that were always valid.

    The columns being checked against are the sensor positions of the raw
    export. Checking the wrong collection -- the phase-separated dict, which
    also carries ``Times`` and a ``Smoothed <position>`` column per sensor --
    would pass the same positions and fail on nothing, or reject everything.
    The worked example is the reference config, so it must survive untouched.
    """
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    prepared = workflow.prepare(config)
    assert set(prepared.sensors) == set(config.sensors.values())


# --------------------------------------------------------------------------
# 3. The verdict reaches a person, not only a file.
# --------------------------------------------------------------------------

def test_the_verdict_is_reachable_from_finalise_without_touching_fit_result():
    """A caller driving the workflow must not have to unpack FitResult.

    ``finalise`` hands back ``ConcentrationSeriesFit`` objects. Everything
    needed to decide whether to use a number has to be reachable on them:
    ``fit.result`` is ``None`` for an unfitted series, so a caller reading the
    diagnostics through it needs a guard at every access, and that is the kind
    of guard people leave out.
    """
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    prepared = workflow.prepare(config)
    fits = workflow.finalise(prepared, save=False)

    fit = fits["Nb24"]
    assert fit.verdict() == "usable"
    assert fit.converged is True
    assert fit.covariance_available is True
    assert fit.condition_number > 0.0
    assert fit.unidentifiable_parameters == []
    assert "verdict: usable" in fit.summary()

    # The unfitted reference answers the same questions without raising,
    # though its own `result` is None.
    reference = fits["Ref non specific"]
    assert reference.result is None
    assert reference.verdict() == "not fitted"
    assert reference.converged is False
    assert reference.condition_number is None
    assert reference.unidentifiable_parameters == []

    table = workflow.verdicts(fits)
    assert list(table["Variant"]) == ["Nb24", "Ref non specific"]
    assert list(table["verdict"]) == ["usable", "not fitted"]


def test_finalise_warns_about_a_fit_that_is_not_usable():
    """An unattended run must not put an unusable number in a file in silence.

    ``run_analysis.py`` prints the verdict, but a workflow driven from a script
    prints nothing, and whoever later opens the results file may not be the
    person who ran it. So the verdict is also raised as a warning, which is
    visible without anyone having chosen to look.
    """
    fits = {
        "good": make_fit("good", "standard", make_result(*CLEAN)),
        "singular": make_fit("singular", "standard",
                             make_result(*CLEAN, covariance=False)),
        "reference": make_fit("reference", "None", None),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        workflow._warn_about_unusable_fits(fits)

    messages = [str(w.message) for w in caught]
    assert len(messages) == 1, (
        "one warning, for the one unusable fit: a usable fit must not cry "
        "wolf, and 'not fitted' is a choice recorded in the config rather "
        "than a problem with a result")
    assert "singular" in messages[0]
    assert "not determined" in messages[0]
