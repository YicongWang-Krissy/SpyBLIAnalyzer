"""Check pipeline inputs, exports, unique fit parameter names and reference labels."""

from __future__ import annotations

import numpy as np
import pytest

from spyblianalyzer import fitting, loading, phases
from spyblianalyzer.config import ExperimentConfig
from spyblianalyzer.models import association_covalent
from spyblianalyzer.phases import PhaseSeries
from spyblianalyzer.sweep import Pipeline

#: A valid combo string, of the form found in the results CSVs.
VALID = ("sub-al-smooth:True subtract-refe:False assoc-start-0:True "
         "all-phas-merg:False fit-smooth-da:False stick-correct:2 "
         "fit-model:YinfLin")

#: The worked example's analyte series, in nM.
NOMINAL_nM = [25, 50, 100, 200, 400]


def with_stick_correction(text: str) -> str:
    """``VALID`` with ``stick-correct`` set to ``text``, field order intact."""
    return " ".join(
        token if not token.startswith("stick-correct:") else "stick-correct:" + text
        for token in VALID.split())


# --------------------------------------------------------------------------
# Fix 1: a non-finite sticking correction.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["nan", "NaN", "-nan", "inf", "-inf",
                                 "Infinity", "-Infinity"])
def test_a_non_finite_stick_correction_is_rejected(bad):
    """``stick-correct:nan`` must raise, not quietly flatten the series.

    ``_parse_number`` tries ``int`` and then ``float``, and ``float`` accepts
    all of these spellings. What happens next is worse than the NaN
    contamination it looks like. The value is subtracted from every nominal
    concentration in :meth:`Pipeline.corrected_concentrations`, which then
    replaces anything not greater than zero with a quarter of the smallest
    nominal concentration. ``nan > 0`` is False, so every concentration takes
    that floor: the example's 25/50/100/200/400 nM series becomes five copies
    of 6.25 nM. ``-inf`` is the mirror image and leaves five copies of ``inf``.

    Either way nothing raises. The fit runs on a concentration series that no
    longer varies, converges, and reports a kass, a kdiss and a KD -- numbers
    that cannot mean anything, printed in the same format as ones that do, in
    a results table that records the combo string as the pipeline that was
    asked for. A combo string is copied by hand out of a spreadsheet into an
    experiment YAML, so a value like this arrives by transcription rather than
    by intent, and there is nothing in the output to catch it.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(with_stick_correction(bad))
    message = str(error.value)
    assert "stick-correct" in message, "the error must name the field that is wrong"
    assert bad in message, "the error must quote back the value that was given"
    assert "finite" in message, "the error must say what is accepted"

    # The consequence described above is now closed at the second layer too.
    # It used to be demonstrated here: the parser could no longer build such a
    # pipeline, but the dataclass still could, and the series silently
    # collapsed to one repeated value. `corrected_concentrations` now refuses
    # it instead, so what is executable is the refusal rather than the damage.
    #
    # That guard has to test for "not usable" rather than "<= 0": NaN makes
    # every comparison False and would slip past, and -inf leaves every
    # concentration at +inf, which passes `> 0` while being equally useless.
    # Each spelling here reaches it by a different route, which is why they
    # are all still parametrized.
    with pytest.raises(ValueError, match="leaves nothing of the titration"):
        Pipeline(stick_correction_nM=float(bad)).corrected_concentrations(
            NOMINAL_nM)


# --------------------------------------------------------------------------
# Fix 2: fit_curve_global was not exported.
# --------------------------------------------------------------------------

def test_fit_curve_global_is_declared_in_the_fitting_modules_public_api():
    """A function this package already imports must not be missing from ``__all__``.

    ``__all__`` is the module's own statement of what it exports: it is what a
    star import binds, and what API documentation and re-export tooling read to
    decide which names are public. ``fit_curve_global`` was absent from it while
    :mod:`spyblianalyzer.loading` imported it by name to estimate the shared
    loading ``Rmax`` -- so the package's only global-fit entry point looked
    private to anyone who asked the module what it provides, while the package
    itself treated it as public. Anyone following ``__all__`` would have
    concluded they had to reach into module internals for it, or reimplemented
    the shared-parameter fit rather than calling the one that exists.
    """
    assert "fit_curve_global" in fitting.__all__

    exported: dict = {}
    exec("from spyblianalyzer.fitting import *", exported)
    assert "fit_curve_global" in exported
    assert exported["fit_curve_global"] is fitting.fit_curve_global

    # The other direction: nothing is named in __all__ that does not exist.
    for name in fitting.__all__:
        assert hasattr(fitting, name), "__all__ names %r, which is not defined" % name


# --------------------------------------------------------------------------
# Fix 3: per-sensor names in the global loading fit.
# --------------------------------------------------------------------------

def loading_series(rates: dict, Rmax: float = 1.4, n_points: int = 200):
    """Noiseless loading curves, one per sensor, with known distinct rates.

    Noiseless because what is under test is which name each fitted number is
    filed under, not how well it is recovered; a deterministic fit makes the
    "unchanged numerically" half of the test exact.
    """
    times = np.linspace(0.0, 300.0, n_points)
    aligned = {}
    for sensor, rate in rates.items():
        series = PhaseSeries()
        series["association"] = [times, association_covalent(times, [rate, Rmax])]
        aligned[sensor] = series
    return aligned


def test_the_global_loading_fit_gives_every_sensor_its_own_parameter_name():
    """Each sensor's fitted rate must be reachable by name, not only by position.

    :func:`~spyblianalyzer.loading.estimate_global_Rmax` fits one ``Rmax``
    shared across sensors and one pseudo-first-order rate per sensor. It used to
    name every one of those rates ``kass_times_conc``.
    :meth:`~spyblianalyzer.fitting.FitResult.as_dict` builds a plain dict, so
    the repeated name collapsed: a three-sensor fit reported four fitted numbers
    as two entries, and the rate that survived was whichever sensor came last.

    The collapse is inherited by
    :attr:`~spyblianalyzer.fitting.FitResult.relative_errors` and
    :meth:`~spyblianalyzer.fitting.FitResult.unidentifiable`, which is where it
    does real damage: those are the diagnostics a user consults to find out
    *which* sensor's loading the data did not determine, and with one shared
    name they cannot answer that question at all. On this assay that matters --
    an uneven loading fit is the signal that a sensor's concentration proxy
    should not be trusted, and the proxy is the whole point of the loading step.

    The fitted values themselves were never wrong, only unaddressable, so this
    is a naming change and not a numerical one. The assertions at the end pin
    that: the shared plateau and the per-sensor rates come back as before.
    """
    rates = {"A1": 0.004, "B1": 0.009, "Ref non specific": 0.016}
    Rmax_center, result = loading.estimate_global_Rmax(loading_series(rates))

    assert len(result.parameter_names) == len(result.parameters), (
        "every fitted parameter must carry a name")
    assert len(set(result.parameter_names)) == len(result.parameter_names), (
        "names must be distinct or as_dict cannot report them separately")
    assert result.parameter_names[0] == "Rmax", "the shared parameter comes first"

    # Each rate is named after the sensor it belongs to, in the order the
    # sensors were passed in -- which is the order fit_curve_global packs them.
    for position, sensor in enumerate(rates, start=1):
        assert sensor in result.parameter_names[position], (
            "%r is not named after any sensor" % result.parameter_names[position])

    exported = result.as_dict()
    relative = result.relative_errors
    for position, (sensor, rate) in enumerate(rates.items(), start=1):
        name = result.parameter_names[position]
        assert name in exported, "%s has no entry of its own" % sensor
        assert name in relative, "%s has no relative error of its own" % sensor
        assert exported[name][0] == pytest.approx(float(result.parameters[position]))
        assert exported[name][0] == pytest.approx(rate, rel=1e-6), (
            "%s's rate must be filed under %s's name" % (sensor, sensor))

    # Unchanged numerically: the shared plateau is still the first parameter and
    # still what the function returns.
    assert Rmax_center == pytest.approx(float(result.parameters[0]))
    assert Rmax_center == pytest.approx(1.4, rel=1e-6)


# --------------------------------------------------------------------------
# "ref" inside a word is not a reference sensor
# --------------------------------------------------------------------------

# Four synthetic sample names include "ref" as part of a longer word.
SENSORS = {
    "A1": "sample_alpha",
    "B1": "sample_beta",
    "C1": "prefixed_alpha",
    "D1": "prefixed_beta",
    "E1": "prefixed_gamma_prefix",
    "F1": "sample_gamma",
    "G1": "prefixed_delta",
    "H1": "sample_delta (control batch)",
    "A2": "reference",
    "B2": "reference2",
}


def _config(sensors):
    return ExperimentConfig(
        name="probe",
        time_interpolated_file="x.csv",
        assay_step_file="x.txt",
        baseline_index=7,
        sensors=sensors,
        analyte_concentrations_nM=[31.25, 62.5],
    )


@pytest.mark.parametrize("name", [
    "reference",          # the ordinary spelling
    "reference2",         # a second reference, digit-suffixed
    "Reference",          # capitalised
    "ref",                # the short spelling
    "Ref non specific",   # as the bundled example names it
    "ref_prefixed",       # only the leading "ref" is a token
    "ref2",
])
def test_a_reference_sensor_is_still_recognised(name):
    assert phases.looks_like_reference(name)


@pytest.mark.parametrize("name", [
    "prefixed_delta",       # embedded token
    "prefixed_gamma_prefix",   # "ref" twice over, still a sample
    "prefixed",
    "refolded_design4",                # "ref" starts the word but is not it
    "prefrontal_thing",
    "sample_gamma",
])
def test_a_sample_whose_name_merely_contains_ref_is_not_a_reference(name):
    assert not phases.looks_like_reference(name)


def test_prefixed_binders_are_fitted_rather_than_taken_for_references():
    """Only the two explicit controls should be excluded from fitting."""
    config = _config(SENSORS)

    assert sorted(config.reference_sensors) == ["reference", "reference2"]

    targets = config.fit_targets
    assert len(targets) == 8
    for name in ("prefixed_alpha", "prefixed_beta",
                 "prefixed_gamma_prefix", "prefixed_delta"):
        assert name in targets, "%s was dropped from the samples to fit" % name
    assert "reference" not in targets
    assert "reference2" not in targets


def test_assign_references_does_not_offer_a_prefixed_sample_as_a_reference():
    """The short keyword in "ref_blank" must not match inside a sample name."""
    names = ["prefixed_delta", "sample_gamma", "ref_blank"]

    mapping, references = phases.assign_references(names)

    assert references == ["ref_blank"]
    assert mapping["prefixed_delta"] == "ref_blank"


def test_both_spellings_are_references_wherever_the_question_is_asked():
    """Target selection and reference assignment must recognise both spellings."""
    names = ["Design1", "reference", "ref_spare"]

    assert phases.looks_like_reference("reference")
    assert phases.looks_like_reference("ref_spare")
    assert _config({"A1": "Design1", "B1": "reference", "C1": "ref_spare"}).fit_targets \
        == ["Design1"]

    with pytest.warns(UserWarning, match="2 reference sensors"):
        mapping, references = phases.assign_references(names)
    assert references == ["reference", "ref_spare"]
    assert set(mapping.values()) == {"reference"}


@pytest.mark.parametrize("ladder", [[400, 200], [0, 200], [float("nan"), 200], ["400", "200"]])
def test_a_ladder_given_to_the_api_is_checked_as_a_config_one_is(ladder):
    """Found by the external audit: the API took what the config refuses."""
    with pytest.raises(ValueError, match="concentrations_nM"):
        Pipeline().corrected_concentrations(ladder)
    with pytest.raises(ValueError, match="concentrations_nM"):
        from spyblianalyzer.analysis import fit_concentration_series
        fit_concentration_series(PhaseSeries(), ladder)


def test_a_numpy_ladder_is_still_accepted_by_the_api():
    ladders = (np.array([25, 50, 100]), np.array([25.0, 50.0, 100.0]), (25, 50, 100))
    for ladder in ladders:
        assert list(Pipeline().corrected_concentrations(ladder)) == [25.0, 50.0, 100.0]


def test_a_list_of_numpy_numbers_is_a_ladder():
    """Found in the final review: list(np.array(...)) holds numpy scalars."""
    for ladder in (list(np.array([25, 50, 100])), list(np.array([25, 50, 100], "float32"))):
        assert list(Pipeline().corrected_concentrations(ladder)) == [25.0, 50.0, 100.0]


def test_a_sample_name_that_is_not_text_is_refused_at_load(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text("name: x\noctet_export: plate.zip\nsensors:\n  B11: 123\n")
    with pytest.raises(TypeError, match="sensors: B11 is 123, a int"):
        ExperimentConfig.from_yaml(str(path))


@pytest.mark.parametrize("block, message", [
    ("sensors:\n  B11:\n", "sensors: B11 has no sample name"),
    ("sensors:\n  - B11\n", "sensors: must map each well to its sample name"),
])
def test_a_malformed_sensors_block_is_refused_clearly(tmp_path, block, message):
    path = tmp_path / "experiment.yaml"
    path.write_text("name: x\noctet_export: plate.zip\n" + block)
    with pytest.raises(TypeError, match=message):
        ExperimentConfig.from_yaml(str(path))


# --------------------------------------------------------------------------
# Checked when the config is read, naming the field.
# --------------------------------------------------------------------------

CSV_CONFIG = {"name": "x", "time_interpolated_file": "d.csv", "assay_step_file": "s.txt",
              "baseline_index": 7, "sensors": {"A1": "Nb24", "B1": "reference"},
              "analyte_concentrations_nM": [25, 50]}


def test_a_keys_to_fit_name_not_under_sensors_is_refused_at_load():
    """A typo used to surface only after the sweep, as a missing pipeline."""
    with pytest.raises(ValueError) as error:
        ExperimentConfig.from_dict(dict(CSV_CONFIG, keys_to_fit=["Nb24", "Nb42"]))
    message = str(error.value)
    assert "keys_to_fit names 'Nb42', which is not a sample name under sensors:" in message
    assert "'Nb24', 'reference'" in message
    assert ExperimentConfig.from_dict(dict(CSV_CONFIG, keys_to_fit=["Nb24"])).keys_to_fit
    with pytest.raises(TypeError, match="keys_to_fit must be a list of sample names"):
        ExperimentConfig.from_dict(dict(CSV_CONFIG, keys_to_fit="Nb24"))
    # With an export the names are in the files, and prepare() checks them.
    ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip",
                                "keys_to_fit": ["Nb42"]})


@pytest.mark.parametrize("guess", [[0, 0.01], [250000, -0.01], [float("nan"), 0.01],
                                   [250000, float("inf")], ["250000", 0.01],
                                   [True, 0.01], [250000], [250000, 0.01, 1], 250000])
def test_kass_kdiss_guess_must_be_two_finite_positive_numbers(guess):
    with pytest.raises(ValueError, match="kass_kdiss_guess must be two finite positive"):
        ExperimentConfig.from_dict(dict(CSV_CONFIG, kass_kdiss_guess=guess))


@pytest.mark.parametrize("guess", [0, -1.5, float("nan"), float("inf"), "1.5", True])
def test_Rmax_guess_must_be_a_finite_positive_number(guess):
    with pytest.raises(ValueError, match="Rmax_guess must be a finite positive number"):
        ExperimentConfig.from_dict(dict(CSV_CONFIG, Rmax_guess=guess))


def test_valid_guesses_load_as_written():
    config = ExperimentConfig.from_dict(dict(CSV_CONFIG, kass_kdiss_guess=[250000, 0.01],
                                             Rmax_guess=1.5))
    assert config.kass_kdiss_guess == [250000, 0.01] and config.Rmax_guess == 1.5
    assert ExperimentConfig.from_dict(dict(CSV_CONFIG)).Rmax_guess is None


@pytest.mark.parametrize("stick", [float("nan"), float("inf"), -1.0])
def test_a_stick_correction_that_is_not_finite_and_non_negative_is_refused(stick):
    """With one concentration a nan correction took the floor in silence."""
    with pytest.raises(ValueError, match="stick_correction_nM"):
        Pipeline(stick_correction_nM=stick).corrected_concentrations([25])
    with pytest.raises(ValueError, match="stick_correction_nM|stick-correct"):
        Pipeline(stick_correction_nM=stick).corrected_concentrations([25, 50, 100])


def test_a_negative_stick_correction_parses_but_is_refused_when_applied():
    """The parser keeps reading one, as tests/test_pipeline_validation.py pins."""
    combo = Pipeline(stick_correction_nM=2).to_combo_string().replace(
        "stick-correct:2", "stick-correct:-2")
    pipeline = Pipeline.from_combo_string(combo)
    with pytest.raises(ValueError, match="stick_correction_nM is -2; it must be a finite "
                                         "number of nM, zero or more"):
        pipeline.corrected_concentrations([25, 50])
    assert list(Pipeline(stick_correction_nM=0).corrected_concentrations([25])) == [25.0]


def test_a_stick_correction_above_the_only_concentration_is_refused():
    """Found in the whole-branch review: with one concentration a finite
    correction above it replaced the whole titration by the floor."""
    with pytest.raises(ValueError, match="at or above every analyte concentration"):
        Pipeline(stick_correction_nM=30).corrected_concentrations([25])
    assert list(Pipeline(stick_correction_nM=2).corrected_concentrations([25])) == [23.0]


def test_a_ladder_is_read_by_position_whatever_its_index():
    """Found in the whole-branch review: a pandas Series indexed from 3 raised KeyError: 0."""
    import pandas as pd

    ladder = pd.Series([25.0, 50.0], index=[3, 4])
    assert list(Pipeline().corrected_concentrations(ladder)) == [25.0, 50.0]
