"""Tests for the R2 floor, the verdict column, and the example's imports.

These cover the three changes made after the four workstreams landed:
a fit can be well determined and still be the wrong shape; the verdict needs
to be visible in the published figure; and a script inside the repository
must exercise the repository's own code.
"""

from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from spyblianalyzer import analysis, models, plotting, sweep

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))


def _series(kass=1.7e5, kdiss=1.2e-2, Rmax=1.0, noise=0.002, seed=0):
    """A synthetic single-cycle trace with a known answer."""
    from spyblianalyzer.phases import PhaseSeries

    concs = np.array([25, 50, 100, 200, 400], dtype=float) * 1e-9
    rng = np.random.default_rng(seed)
    series, breaks, t0 = PhaseSeries(), [], 0.0
    series["baseline"] = [np.linspace(-60, 0, 61), np.zeros(61)]
    for i, _ in enumerate(concs):
        for name, dur in ((("association" if i == 0 else "association%d" % i), 200.0),
                          (("dissociation0" if i == 0 else "dissociation%d" % i), 200.0)):
            t = np.arange(t0, t0 + dur, 1.0)
            breaks.append(t[-1])
            series[name] = [t, np.zeros(len(t))]
            t0 += dur
    times, _, brk = series.concatenated()
    y = models.simulate_standard(times, [kass, kdiss, Rmax],
                                 analyte_conc=concs, Tbreak=brk)
    y = y + rng.normal(0, noise, y.size)
    cut = 0
    for name in list(series):
        if name == "baseline":
            continue
        n = len(series[name][0])
        series[name][1] = y[cut:cut + n]
        cut += n
    return series


def test_a_well_determined_fit_of_the_wrong_shape_is_still_refused():
    """Identifiability and goodness of fit are different failures.

    A fit can pin its parameters precisely while describing a shape the data
    never had. ``best()`` ranked on R2 alone before, and then gained an
    identifiability gate; neither catches this, so the R2 floor is a third,
    independent test.
    """
    assert sweep.POOR_FIT_R2 == 0.5


def test_the_poor_fit_message_says_what_to_check_before_reaching_for_a_model():
    """The advice order matters more than the refusal.

    A low R2 at every pipeline is usually the wrong phases or no binding, and
    both are hidden rather than helped by a more flexible model, so the message
    must not send the reader to one first.
    """
    fit = analysis.fit_concentration_series(
        _series(), [25, 50, 100, 200, 400], model="standard",
        kass_kdiss_guess=(2.5e5, 0.01),
        label="x")
    text = sweep._poor_fit_message(fit, "x", "combo", None, 0.5)
    assert "Is there binding at all" in text
    assert "baseline_index or loading_index" in text
    # The three checks must come before the paragraph that entertains the
    # model being at fault, so a reader who stops early stops at the right
    # place.
    assert text.index("Is there binding at all") < text.index("Only then is the model")
    assert text.index("baseline_index") < text.index("Only then is the model")
    assert "min_R2=None" in text


def test_a_poor_fit_is_flagged_in_the_quality_table():
    """The refusal in ``best()`` is not the only place this must show.

    Anyone reading the table or the picker never calls ``best()``, so the same
    judgement has to be a flag on the row.
    """
    assert sweep.check_fit_quality({"R2": 0.2}) == ("R2 below 0.50",)
    assert sweep.check_fit_quality({"R2": 0.9}) == ()
    assert sweep.check_fit_quality({"R2": None}) == ()
    assert sweep.check_fit_quality({}) == ()
    assert sweep.check_fit_quality in sweep.IDENTIFIABILITY_CHECKS


def test_the_verdict_can_be_a_column_in_the_published_figure():
    """The verdict belongs next to the numbers it qualifies.

    It cannot be an ordinary column: cells are looked up in ``parameters()``,
    whose key set is pinned by the regression baseline and cannot gain entries.
    The pseudo-column reads the fit instead.
    """
    fit = analysis.fit_concentration_series(
        _series(), [25, 50, 100, 200, 400], model="standard",
        kass_kdiss_guess=(2.5e5, 0.01),
        label="Binder")
    assert plotting.VERDICT_COLUMN not in fit.parameters()

    figure = plotting.plot_final_figure(
        [fit], columns=("KD (M)", plotting.VERDICT_COLUMN))
    cells = [c.get_text().get_text()
             for ax in figure.axes for tbl in ax.tables
             for c in tbl.get_celld().values()]
    assert plotting.VERDICT_COLUMN in cells, cells
    assert fit.verdict() in cells, cells
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_the_example_script_imports_the_repository_it_lives_in():
    """A script inside the repo must exercise the repo.

    An editable install elsewhere on the machine puts an absolute path in
    site-packages that wins from any working directory, so without this the
    example demonstrates whichever checkout happened to be installed. That
    misled a review of this very change.
    """
    script = os.path.join(REPO, "examples", "Nb24_vs_b2m", "run_analysis.py")
    header = open(script).read().split("HERE =")[0]
    probe = (
        "__file__ = %r\n" % script
        + header
        + "\nimport os, spyblianalyzer\n"
          "print(os.path.dirname(spyblianalyzer.__file__))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                         text=True, cwd=os.path.join(REPO, "examples", "Nb24_vs_b2m"))
    assert out.returncode == 0, out.stderr[-2000:]
    loaded = out.stdout.strip().splitlines()[-1]
    assert loaded == os.path.join(REPO, "src", "spyblianalyzer"), loaded

def test_best_refuses_a_fit_that_is_determined_but_does_not_follow_the_data():
    """A well-determined fit must still pass the independent R² check."""
    from spyblianalyzer.fitting import FitResult

    result = FitResult(
        parameters=np.array([1.7e5, 1.2e-2, 1.0]),
        parameter_errors=np.array([1.7e3, 1.2e-4, 1.0e-2]),   # 1% -- well determined
        sum_of_squared_residuals=1.0,
        reduced_chi2=1.0,
        R2=0.40,                                              # but the wrong shape
        RMSE=0.05,
        RMSE_over_range_percent=12.0,
        parameter_names=["kass (1/Ms)", "kdiss (1/s)", "Rmax"],
        success=1,
        parameter_guess=np.array([2.5e5, 1.0e-2, 1.2]),
        covariance=np.diag([1.7e3, 1.2e-4, 1.0e-2]) ** 2,
        covariance_available=True,
    )
    fit = analysis.ConcentrationSeriesFit(
        label="determined but wrong", model="standard",
        times=np.linspace(0, 100, 10), signal=np.zeros(10),
        phase_breaks=[50.0, 100.0],
        concentrations_nM=np.array([25.0, 50.0]),
        result=result, KD=7.1e-8, KD_error=7.1e-10)

    assert result.unidentifiable() == []
    assert result.converged
    assert not sweep._fit_is_degenerate(fit)
    assert result.R2 < sweep.POOR_FIT_R2

    results = sweep.SweepResult(fits={("determined but wrong", "combo"): fit})
    with pytest.raises(ValueError, match="below the"):
        results.best()

    assert results.best(min_R2=None) is fit

def test_a_sticking_correction_cannot_swallow_the_whole_titration():
    """A plausible finite number must not silently flatten the series.

    ``corrected_concentrations`` floors any non-positive concentration at a
    quarter of the smallest nominal one. That is right for the bottom of the
    series and ruinous above it: the floor is the *same* value every time, so a
    large enough correction turns a titration into one concentration repeated,
    the fit converges on it, and a kass, kdiss and KD come back looking exactly
    like real ones. A 400 nM correction on a 25-400 nM series produced five
    copies of 6.25 nM, with nothing in the output saying so.

    This is the same failure the non-finite check prevents -- ``nan`` got there
    because ``nan > 0`` is False -- so closing one and leaving the other open
    would have been incoherent.
    """
    nominal = [25, 50, 100, 200, 400]

    def pipeline(stick):
        return sweep.Pipeline(
            align_on_smoothed=True, subtract_reference=False,
            association_begins_at_zero=True, all_merged=False,
            fit_smoothed=False, stick_correction_nM=stick, model="standard")

    # what the sweep actually uses: untouched
    assert list(pipeline(0).corrected_concentrations(nominal)) == nominal
    assert list(pipeline(2).corrected_concentrations(nominal)) == [23, 48, 98, 198, 398]

    # flooring the lowest alone is the case the fallback exists for
    floored = pipeline(30).corrected_concentrations(nominal)
    assert floored[0] == 25 / 4
    assert list(floored[1:]) == [20, 70, 170, 370]

    # flooring more than one is refused
    for stick in (380, 400, 1000):
        with pytest.raises(ValueError, match="leaves nothing of the titration"):
            pipeline(stick).corrected_concentrations(nominal)
