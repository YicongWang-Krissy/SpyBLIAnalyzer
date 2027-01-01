"""Validate the concentration ladder before fitting. Check phase counts separately."""

from __future__ import annotations

import ast
import json
import os

import pytest
import yaml

from spyblianalyzer.config import (
    ExperimentConfig,
    check_analyte_concentrations,
    pipeline_from_entry,
)
from spyblianalyzer.sweep import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_DIR = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m")
EXAMPLE_CONFIG = os.path.join(EXAMPLE_DIR, "experiment.yaml")

FIELD = "analyte_concentrations_nM"

#: The ladder the bundled example publishes.
EXAMPLE_LADDER = [25, 50, 100, 200, 400]

# The optional dataset check uses the same file as compare_with_original.py.
PARAMS_PATH = os.environ.get(
    "SPYBLI_PARAMS", os.path.join(os.environ.get("SPYBLI_DATA", "data"), "nbparams.json"))


def _config(concentrations) -> ExperimentConfig:
    """A config with no data behind it, for testing this one field."""
    return ExperimentConfig(
        name="unit", time_interpolated_file="raw/data.csv",
        assay_step_file="raw/steps.txt", baseline_index=7,
        sensors={"A1": "Nb24"}, analyte_concentrations_nM=concentrations)


@pytest.mark.parametrize("ladder", [
    [3.125, 6.25, 12.5, 25, 50, 100],
    [10, 20, 40, 80, 160, 320],
    EXAMPLE_LADDER,
])
def test_valid_concentration_ladders_are_accepted(ladder):
    check_analyte_concentrations(ladder)
    assert _config(ladder).analyte_concentrations_nM == ladder


def test_every_recorded_dataset_ladder_is_accepted():
    """Check recorded ladders as well as the examples above when data is available."""
    if not os.path.exists(PARAMS_PATH):
        pytest.skip("recorded dataset parameters not available at %s" % PARAMS_PATH)
    with open(PARAMS_PATH) as handle:
        params = json.load(handle)
    assert params, "%s is empty" % PARAMS_PATH
    checked = 0
    for experiment in sorted(params):
        recorded = params[experiment].get("concs")
        if not recorded:
            continue
        ladder = ast.literal_eval(recorded)
        check_analyte_concentrations(ladder, "%s[%r]" % (FIELD, experiment))
        checked += 1
    assert checked == len(params), (
        "%d of %d recorded experiments have no concs field"
        % (len(params) - checked, len(params)))


def test_the_example_config_still_loads_with_its_ladder_untouched():
    """The published example is what people copy; it must be unaffected.

    Also that the list is left exactly as written -- not coerced to floats.
    The config is fingerprinted for the sweep cache and written back out by
    ``spybli pick``, so quietly rewriting ``25`` as ``25.0`` would invalidate
    caches and dirty files for no reason.
    """
    with open(EXAMPLE_CONFIG) as handle:
        raw = yaml.safe_load(handle)
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    assert config.analyte_concentrations_nM == EXAMPLE_LADDER
    assert config.analyte_concentrations_nM == raw[FIELD]
    assert [type(v) for v in config.analyte_concentrations_nM] == [int] * 5


@pytest.mark.parametrize("ladder", [
    [25, 50, 100, 200, 400],            # all integers
    [31.25, 62.5, 125.0, 250.0],        # all floats
    [25, 50.5, 100, 200.25],            # a mixture
    [25, 50],                           # two concentrations
    [25],                               # one: valid, if uninformative
    [0.001, 0.002],                     # very small
    [1e5, 1e6],                         # very large
    [0.001, 1e6],                       # both ends at once
])
def test_legitimate_ladders_are_accepted(ladder):
    """The accepted range, pinned so a later tightening has to argue with it.

    A single association is a real experiment: one concentration constrains
    the fit poorly but there is nothing invalid about it, so no minimum length
    beyond non-empty is imposed.
    """
    check_analyte_concentrations(ladder)
    assert _config(ladder).analyte_concentrations_nM == ladder


def test_a_tuple_is_accepted_like_a_list():
    """YAML gives a list, but Python callers write tuples; both are sequences."""
    check_analyte_concentrations((25, 50, 100))


# --------------------------------------------------------------------------
# The empty list, which used to fail from inside the sweep.
# --------------------------------------------------------------------------

def test_an_empty_list_is_refused_by_name():
    """``[]`` reached ``min()`` inside the sticking correction.

    ``ValueError: min() iterable argument is empty`` names neither the field
    nor the config, and arrives after the raw data has been read.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([])
    message = str(error.value)
    assert FIELD in message
    assert "empty" in message


def test_an_empty_list_is_refused_while_the_config_is_read():
    """Not later, from inside the sweep, which is where it used to surface."""
    with pytest.raises(ValueError) as error:
        _config([])
    assert FIELD in str(error.value)


def test_an_empty_list_no_longer_reaches_the_sticking_correction():
    """Where the failure happens is the point, not that one happens.

    ``min() iterable argument is empty`` is still what the sticking correction
    does with an empty list, because this validation is on the config and not
    on every function in the package. What has changed is that a config can no
    longer hand it one, and the message a user sees now opens with the name of
    the field they have to fix.
    """
    with pytest.raises(ValueError) as direct:
        Pipeline().corrected_concentrations([])
    assert FIELD not in str(direct.value)

    with pytest.raises(ValueError) as through_config:
        _config([])
    assert str(through_config.value).startswith(FIELD)


# --------------------------------------------------------------------------
# Not a number. The rules champion_combos already applies.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ladder,index", [
    (["25", "50", "100", "200", "400"], 0),
    ([25, "50", 100], 1),
    ([25, 50, "1e2"], 2),
])
def test_a_quoted_number_is_refused_like_champion_combos_refuses_one(ladder, index):
    """This was silently accepted: R2 = 0.9929 and the identical answer.

    It works only because the fit hands the whole list to numpy, which parses
    the strings. One unparseable entry, or a list whose quotes hide that it is
    out of order, and it stops working -- and the same file's
    ``champion_combos`` has refused a quoted number since it was hardened.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations(ladder)
    message = str(error.value)
    assert "%s[%d]" % (FIELD, index) in message
    assert repr(ladder[index]) in message
    assert "quot" in message


def test_the_quoted_ladder_reaches_the_same_rule_through_the_config():
    with pytest.raises(ValueError) as error:
        _config(["25", "50", "100", "200", "400"])
    assert "%s[0]" % FIELD in str(error.value)


#: The pipeline the worked example is published with, as a mapping.
COMBO_MAPPING = {
    "align_on_smoothed": True,
    "subtract_reference": False,
    "association_begins_at_zero": True,
    "all_merged": False,
    "fit_smoothed": False,
    "stick_correction_nM": 2,
    "model": "YinfLin",
}


@pytest.mark.parametrize("bad", ["25", float("nan"), float("inf"), None])
def test_the_two_number_fields_in_a_config_now_agree(bad):
    """One file, one standard. This is the inconsistency being removed.

    A quoted number, a ``nan``, an ``inf`` and a ``null`` were all refused for
    ``stick_correction_nM`` -- a small correction term -- and all accepted for
    the concentrations that ``KD`` is proportional to. Asserted on both sides
    in one test so the two cannot drift apart again without this failing.
    """
    with pytest.raises(ValueError):
        pipeline_from_entry(dict(COMBO_MAPPING, stick_correction_nM=bad), "Nb24")
    with pytest.raises(ValueError):
        check_analyte_concentrations([25, bad, 100])


@pytest.mark.parametrize("ladder,index", [
    ([None, 50], 0),
    ([25, None, 100], 1),
])
def test_a_null_entry_is_refused(ladder, index):
    """A list entry left empty in YAML reads as null; there is no default."""
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations(ladder)
    message = str(error.value)
    assert "%s[%d]" % (FIELD, index) in message
    assert "null" in message


@pytest.mark.parametrize("value", [True, False])
def test_a_boolean_entry_is_refused(value):
    """``bool`` is an ``int`` in Python, so ``true`` would be fitted as 1 nM.

    ``False`` is worse: it is 0, which is the zero concentration two tests
    below, arriving through the type system instead of through the value.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([25, value, 100])
    message = str(error.value)
    assert "%s[1]" % FIELD in message
    assert "boolean" in message


@pytest.mark.parametrize("entry", [[50], {"nM": 50}, object()])
def test_an_entry_of_some_other_type_is_refused(entry):
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([25, entry, 100])
    assert "%s[1]" % FIELD in str(error.value)


@pytest.mark.parametrize("values", ["25, 50", b"25", 25, 400.0, None, {"a": 25}])
def test_something_that_is_not_a_list_at_all_is_refused(values):
    """A scalar or a string where the list goes, including the near-misses.

    A string is a sequence of characters, so without an explicit check
    ``"25, 50"`` would be read as five concentrations named ``'2'``, ``'5'``,
    ``','`` and so on -- each of which the entry rules would then reject, with
    a message about a quoted number that would make no sense to its reader.
    """
    with pytest.raises((TypeError, ValueError)) as error:
        check_analyte_concentrations(values)
    assert FIELD in str(error.value)


# --------------------------------------------------------------------------
# nan, inf, -inf: numbers to Python, not concentrations.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
def test_a_non_finite_entry_is_refused(text):
    """All three are read as numbers, so nothing downstream ever raises.

    An ``inf`` leaves the solver on its initial guesses and reports their
    ratio as the KD; a ``nan`` makes every comparison False and returns
    ``R2 = nan``. Both print like a measurement.
    """
    value = float(text)
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([25, value, 400])
    message = str(error.value)
    assert "%s[1]" % FIELD in message
    assert "nan, inf and -inf" in message


def test_a_non_finite_entry_written_as_yaml_is_refused():
    """``.nan`` and ``.inf`` are YAML spellings, so they arrive as floats.

    Checked through YAML because that is how one gets into a config: nothing
    in the file looks like a mistake, and ``yaml.safe_load`` hands over a
    perfectly ordinary ``float``.
    """
    loaded = yaml.safe_load("%s: [25, 50, .inf, 200]" % FIELD)
    assert loaded[FIELD][2] == float("inf")
    with pytest.raises(ValueError) as error:
        ExperimentConfig.from_dict(dict(
            name="unit", time_interpolated_file="raw/data.csv",
            assay_step_file="raw/steps.txt", baseline_index=7,
            sensors={"A1": "Nb24"}, **loaded))
    assert "%s[2]" % FIELD in str(error.value)


# --------------------------------------------------------------------------
# Zero and below: not a weak association, an absent one.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ladder,index", [
    ([0, 50, 100, 200, 400], 0),
    ([-25, 50, 100], 0),
    ([25, 50, 0], 2),
    ([0.0, 25], 0),
    ([-1e-9, 25], 0),
])
def test_a_concentration_of_zero_or_below_is_refused(ladder, index):
    """The one that produced a formatted KD with the solver never moving.

    ``[0, 50, 100, 200, 400]`` on the example gives ``KD = 4.000e-08``, which
    is ``kdiss_guess / kass_guess`` exactly, at ``R2 = -7.9e11``.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations(ladder)
    message = str(error.value)
    assert "%s[%d]" % (FIELD, index) in message
    assert "greater than zero" in message


def test_the_zero_in_the_example_ladder_is_refused_through_the_config():
    with pytest.raises(ValueError) as error:
        _config([0, 50, 100, 200, 400])
    assert "%s[0]" % FIELD in str(error.value)


# --------------------------------------------------------------------------
# Strictly increasing, which is a property of the experiment.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ladder,index", [
    ([400, 200, 100, 50, 25], 1),      # reversed
    ([100, 25, 400, 50, 200], 1),      # shuffled
    ([25, 50, 100, 400, 200], 4),      # one step out of place, at the end
    ([25, 50, 49.9, 100], 2),          # only just descending
])
def test_a_descending_or_shuffled_ladder_is_refused(ladder, index):
    """It used to fit and report a KD, flagged only ``R2 below``.

    That flag sends the reader to the traces. The fault is in the config, and
    the message has to say so and say where.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations(ladder)
    message = str(error.value)
    assert "%s[%d]" % (FIELD, index) in message
    assert "strictly increasing" in message


def test_the_ordering_message_explains_the_experiment_not_a_preference():
    """Whoever hits this must be able to tell it is not the software's taste.

    Single-cycle kinetics raises the concentration at each association without
    washing out in between, so the ascending ladder is the premise of the
    measurement; the models assume it too, with
    ``simulate_partial_dissociation`` constraining each dissociation plateau
    to be at least the previous one. Without that reason in the message, the
    obvious reading of the error is that the list wants sorting -- and sorting
    it would hide a data-ordering problem rather than fix it.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([400, 200, 100, 50, 25])
    message = str(error.value)
    assert "single-cycle" in message.lower()
    assert "without washing" in message
    assert "simulate_partial_dissociation" in message
    assert "not a preference" in message


@pytest.mark.parametrize("ladder,index", [
    ([25, 25], 1),
    ([25, 50, 50, 100], 2),
    ([25, 50, 100, 100], 3),
    ([100.0, 100, 200], 1),
])
def test_a_repeated_concentration_is_refused(ladder, index):
    """Equal neighbours collapse a step of the titration and add nothing.

    Reported separately from a descending ladder: the cause is different --
    a repeat is nearly always a typo for the concentration actually used,
    where a descending list is a question about which end is wrong.
    """
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations(ladder)
    message = str(error.value)
    assert "%s[%d]" % (FIELD, index) in message
    assert "the same as" in message
    assert "strictly increasing" in message


def test_the_repeat_and_the_descent_are_told_apart():
    """Two causes, two messages, so neither reads as the other's explanation."""
    with pytest.raises(ValueError) as repeated:
        check_analyte_concentrations([25, 25, 50])
    with pytest.raises(ValueError) as descending:
        check_analyte_concentrations([50, 25, 100])
    assert "the same as" in str(repeated.value)
    assert "the same as" not in str(descending.value)
    assert "below" in str(descending.value)


def test_the_first_offending_pair_is_the_one_reported():
    """One clear position, not a list of consequences of the first mistake."""
    with pytest.raises(ValueError) as error:
        check_analyte_concentrations([25, 50, 40, 30, 20])
    message = str(error.value)
    assert "%s[2]" % FIELD in message
    assert "%s[3]" % FIELD not in message
    assert "%s[4]" % FIELD not in message


def test_an_ascending_ladder_with_uneven_steps_is_fine():
    """Strictly increasing, not evenly spaced or doubling. Only the order."""
    check_analyte_concentrations([1, 2, 3, 7, 1000, 1000.5])


# --------------------------------------------------------------------------
# Not duplicating, and not contradicting, the sticking-correction guard.
# --------------------------------------------------------------------------

def test_the_sticking_correction_guard_is_unchanged():
    """``corrected_concentrations`` owns what the correction leaves behind.

    It refuses a correction that would floor more than one concentration. That
    is a different question from this list's own validity -- the list here is
    perfectly valid -- and its message and behaviour must not have moved.
    """
    pipeline = Pipeline(stick_correction_nM=400)
    with pytest.raises(ValueError) as error:
        pipeline.corrected_concentrations(EXAMPLE_LADDER)
    message = str(error.value)
    assert "stick-correct is 400 nM" in message
    assert "Only the lowest concentration may be floored." in message


def test_a_valid_ladder_still_gets_its_lowest_concentration_floored():
    """The documented fallback for the bottom of the series, still applied.

    A ladder this validation accepts must still pass through the correction
    exactly as it did before, floor included, or this check would have changed
    a number.
    """
    check_analyte_concentrations(EXAMPLE_LADDER)
    corrected = Pipeline(stick_correction_nM=25).corrected_concentrations(EXAMPLE_LADDER)
    assert list(corrected) == [25 / 4, 25, 75, 175, 375]


def test_this_validation_says_nothing_about_the_number_of_associations():
    """Counting the concentrations against the data belongs in the workflow.

    Pinned so that nobody adds a length rule here, where the data is not
    available and the only thing a rule could be based on is a guess.
    """
    check_analyte_concentrations([25])
    check_analyte_concentrations([25, 50, 100, 200, 400, 800, 1600, 3200])
