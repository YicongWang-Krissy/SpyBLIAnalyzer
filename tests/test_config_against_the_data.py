"""Three things the workflow held side by side and never compared.

:mod:`spyblianalyzer.workflow` is the only layer that has the config and the
data at once, so it is the only place these three questions can be asked. None
of them was, none of them raised, and each produced output that looked
complete -- which is why a green test suite was no evidence and why they are
pinned here.

1. **Two wells with one sample name.** Everything below the workflow is keyed
   by sample name, so two wells mapped to the same name collapsed into one
   curve, the later well overwriting the earlier. The serious case is two
   *reference* wells: ``assign_references`` is handed the keys of that
   dictionary, so two references arrived as one name, the count was one, and
   the "more than one reference sensor" error -- added so that reference
   subtraction is never guessed -- was bypassed in silence.

2. **The concentration ladder against the associations in the data.** The fit
   pairs association *n* with concentration *n*. One concentration too many
   was dropped without a word: on the worked example a sixth appended to the
   five-point ladder gives the same R2 to seven digits, the same KD, no flags
   and the verdict ``usable``. One too few failed with ``IndexError: list
   index out of range`` from inside ``models.py``, naming neither the config
   nor either count; an empty ladder failed in ``min()``.

3. **The samples the config asks for against the pipelines it records.**
   ``finalise`` iterated ``champion_combos``, so a sample named in
   ``keys_to_fit`` with no pipeline recorded was skipped: the final table and
   the published figure carried fewer samples than the experiment was
   configured to analyse, with nothing saying so.

The tests below also pin the false positives that would matter more than the
checks: the worked example, two wells of the same construct under distinct
names, a sensor whose series is shorter than another's, a champion entry for a
sample outside ``keys_to_fit``, and a sample deliberately plotted but not
fitted with ``model: "None"``.
"""

from __future__ import annotations

import os

import pytest

from spyblianalyzer import phases, workflow
from spyblianalyzer.config import ExperimentConfig

EXAMPLE_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples", "Nb24_vs_b2m", "experiment.yaml")

#: The worked example's ladder: five concentrations, five associations.
NOMINAL_nM = [25, 50, 100, 200, 400]


def example(**overrides) -> ExperimentConfig:
    """The worked example's config, with fields replaced."""
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


# --------------------------------------------------------------------------
# 1. Two wells, one sample name.
# --------------------------------------------------------------------------

def test_two_wells_with_the_same_sample_name_are_rejected():
    """One name for two wells used to keep one curve and drop the other.

    Silently: ``sensors`` came back with a single entry, nothing was printed,
    and every table downstream was consistent with an experiment that had one
    fewer sensor than the config describes.
    """
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(sensors={"A1": "Nb24", "B1": "Nb24"},
                                 keys_to_fit=["Nb24"]))

    message = str(error.value)
    assert "sensors:" in message, "the offending config field has to be named"
    assert "'Nb24'" in message, "and the name they share"
    assert "A1" in message and "B1" in message, (
        "and every conflicting well position, so the lines of the sensors: "
        "mapping that have to be edited can be found")


def test_every_clashing_position_is_named_even_with_three_wells():
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(
            sensors={"A1": "Nb24", "B1": "Ref non specific", "C1": "Nb24",
                     "D1": "Nb24"},
            keys_to_fit=["Nb24"]))

    message = str(error.value)
    assert "'Nb24' at A1, C1, D1" in message, (
        "every well sharing the name has to be listed, grouped under it")
    # The well that is not in conflict is not accused of anything.
    assert "'Ref non specific' at" not in message


def test_the_error_counts_the_curves_that_would_have_been_lost():
    """Both numbers, so the size of the loss is on the screen."""
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(
            sensors={"A1": "Nb24", "B1": "Nb24", "C1": "Ref non specific"},
            keys_to_fit=["Nb24"]))

    message = str(error.value)
    assert "2 curves" in message and "3 wells" in message


def test_the_error_says_how_to_run_replicates_rather_than_forbidding_them():
    """Two wells of one construct is a real experiment, not a mistake.

    So the message has to give the way to express it -- a distinct name per
    well -- or it reads as a rule against replicates and the user has no next
    step.
    """
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(sensors={"A1": "Nb24", "B1": "Nb24"},
                                 keys_to_fit=["Nb24"]))

    message = str(error.value)
    assert "Nb24_A1" in message and "Nb24_B1" in message, (
        "the message must show what distinct names look like")
    assert "real experiment" in message and "replicates" in message
    assert "pretty_labels" in message, (
        "and how two names can still read as one thing in the final figure")


def test_two_wells_of_one_construct_under_distinct_names_are_accepted():
    """The false positive that would matter more than the check.

    Nothing about a replicate is rejected: two wells, two names, two curves.
    """
    prepared = workflow.prepare(example(
        sensors={"A1": "Nb24_A1", "B1": "Nb24_B1"},
        keys_to_fit=["Nb24_A1", "Nb24_B1"]))

    assert sorted(prepared.sensors) == ["Nb24_A1", "Nb24_B1"]
    assert sorted(prepared.smoothed) == ["Nb24_A1", "Nb24_B1"]


def test_the_duplicate_is_reported_without_reading_the_data_files():
    """It needs only the config, and the config is what has to be edited.

    Pointing the config at a file that does not exist shows the order: the
    duplicate is reported rather than a ``FileNotFoundError`` from the read.
    """
    config = example(sensors={"A1": "Nb24", "B1": "Nb24"},
                     keys_to_fit=["Nb24"],
                     time_interpolated_file="no_such_export.csv")

    with pytest.raises(ValueError) as error:
        workflow.prepare(config)

    assert "more than one well" in str(error.value)


# --------------------------------------------------------------------------
# 1b. The reference guard the duplicate names were bypassing.
# --------------------------------------------------------------------------

def test_two_reference_wells_with_one_name_no_longer_slip_through():
    """The case this fix exists for.

    ``prepare`` used to return ``reference_map == {"Reference": "Reference"}``
    and no error at all: the two wells had already collapsed to one key by the
    time ``assign_references`` counted them, so a run with two reference
    sensors looked exactly like a run with one.
    """
    # Nothing downstream could have caught it -- one name is what the
    # reference check accepts, and one name is all it was given.
    mapping, references = phases.assign_references(["Reference"])
    assert references == ["Reference"]
    assert mapping == {"Reference": "Reference"}

    with pytest.raises(ValueError) as error:
        workflow.prepare(example(sensors={"A1": "Reference", "B1": "Reference"},
                                 keys_to_fit=None))

    message = str(error.value)
    assert "A1" in message and "B1" in message
    assert "reference" in message.lower(), (
        "the message should say why a repeated reference name is worse than "
        "a lost curve")


def test_with_distinct_names_both_reference_wells_reach_the_reference_check():
    """The fix is at the naming level, and that is what restores the guard.

    Once the two wells carry distinct names they arrive at
    ``assign_references`` as two, and the "more than one reference sensor"
    warning fires -- from :mod:`spyblianalyzer.phases`, undoubled -- naming the
    one used.
    """
    with pytest.warns(UserWarning, match="2 reference sensors") as caught:
        prepared = workflow.prepare(example(
            sensors={"A1": "Reference_A1", "B1": "Reference_B1"},
            keys_to_fit=None))

    assert "Using 'Reference_A1' (the first)" in str(caught[0].message)
    assert set(prepared.reference_map.values()) == {"Reference_A1"}


def test_the_worked_examples_one_reference_still_loads():
    """Two wells, two distinct names, one reference: the ordinary run."""
    prepared = workflow.prepare(example())

    assert list(prepared.sensors) == ["Nb24", "Ref non specific"]
    assert prepared.reference_map == {name: "Ref non specific"
                                      for name in prepared.sensors}


# --------------------------------------------------------------------------
# 2. The concentration ladder against the associations in the data.
# --------------------------------------------------------------------------

def test_one_concentration_too_many_is_no_longer_a_perfect_looking_fit():
    """The silent case: the extra was dropped and the answer looked right.

    With ``[25, 50, 100, 200, 400, 800]`` on this five-association data the
    run finished with R2 = 0.9929136, KD = 6.7921e-08, no flags and the
    verdict ``usable`` -- identical to the correct answer, and computed from a
    ladder the config does not describe.
    """
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(analyte_concentrations_nM=NOMINAL_nM + [800]))

    message = str(error.value)
    assert "5 association" in message and "6 concentrations" in message, (
        "both counts, so it is obvious which side to correct")
    assert "analyte_concentrations_nM" in message
    assert "800" in message, "and the ladder itself, to find the extra entry"


def test_one_concentration_too_few_stops_before_the_model_raises():
    """The crashing case, moved out of ``models.py`` and given the counts.

    Four concentrations for five associations used to reach the model, print a
    stderr line about ``t_breaks`` that names no file, and then raise
    ``IndexError: list index out of range`` -- from a module the user did not
    edit, naming neither the config nor either count.
    """
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(analyte_concentrations_nM=NOMINAL_nM[:4]))

    message = str(error.value)
    assert "5 association" in message and "4 concentrations" in message
    assert "analyte_concentrations_nM" in message
    assert "time_interpolated_file" in message, (
        "the data are the other side that may be wrong, so say so")


def test_a_single_concentration_is_caught_with_the_counts_too():
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(analyte_concentrations_nM=[25]))

    assert "1 concentration." in str(error.value)


def test_an_empty_ladder_is_caught_by_the_counts_not_inside_min():
    """``min()`` on an empty sequence was the whole of the old message."""
    with pytest.raises(ValueError) as error:
        workflow.prepare(example(analyte_concentrations_nM=[]))

    message = str(error.value)
    assert "min()" not in message
    assert "5 association" in message and "0 concentrations" in message


def test_the_worked_examples_five_concentrations_are_accepted():
    """The ordinary path: the check sits on it, so it must not fire."""
    prepared = workflow.prepare(example())

    counts = workflow._association_counts(prepared.sensors)
    assert counts == {"Nb24": 5, "Ref non specific": 5}
    assert len(prepared.config.analyte_concentrations_nM) == 5


def test_a_sensor_with_fewer_associations_than_another_is_not_an_error():
    """Why the count is per experiment rather than per sensor.

    Every sensor is cut at the same assay-steps table, so the phase list is a
    property of the run; a sensor whose own series is shorter -- a truncated
    export, or one trimmed by hand -- is fitted against the matching first
    concentrations, which is the right ladder for the injections it does have.
    So the number compared is the largest count over the sensors. Taking the
    largest is also what keeps the model's ``IndexError`` unreachable: that
    needs *some* sensor to have more associations than there are
    concentrations.
    """
    prepared = workflow.prepare(example())
    shorter = prepared.sensors["Ref non specific"]
    del shorter["association4"]
    del shorter["dissociation4"]
    counts = workflow._association_counts(prepared.sensors)
    assert counts == {"Nb24": 5, "Ref non specific": 4}

    # Five concentrations still match the run, and the short sensor is fine.
    workflow._check_concentration_count_matches_the_data(
        prepared.sensors, NOMINAL_nM)

    # Four do not: the longer sensor would index past the end of the ladder,
    # which is exactly the IndexError this check replaces.
    with pytest.raises(ValueError) as error:
        workflow._check_concentration_count_matches_the_data(
            prepared.sensors, NOMINAL_nM[:4])

    message = str(error.value)
    assert "Nb24: 5" in message and "Ref non specific: 4" in message, (
        "when the sensors disagree the per-sensor counts have to be shown, or "
        "the number being compared looks arbitrary")


def test_run_sweep_checks_a_ladder_passed_as_a_keyword():
    """``run_sweep`` can be handed a ladder that the config never saw.

    ``prepare`` checked the config's; this one replaces it, so it is checked
    where it arrives, and the message says where it came from rather than
    sending the user to a config field that is not at fault.
    """
    prepared = workflow.prepare(example())

    with pytest.raises(ValueError) as error:
        workflow.run_sweep(prepared, save=False, progress=False,
                           concentrations_nM=[25, 50, 100])

    message = str(error.value)
    assert "passed to run_sweep" in message
    assert "5 association" in message and "3 concentrations" in message


def test_finalise_checks_the_ladder_before_it_fits_anything():
    """A ``PreparedExperiment`` need not have come from ``prepare``."""
    prepared = workflow.prepare(example())
    prepared.config.analyte_concentrations_nM = NOMINAL_nM + [800]

    with pytest.raises(ValueError) as error:
        workflow.finalise(prepared, save=False)

    assert "6 concentrations" in str(error.value)


# --------------------------------------------------------------------------
# 3. Every sample the config asks for reaches the outputs.
# --------------------------------------------------------------------------

def test_finalise_refuses_to_leave_a_stated_target_out_of_the_outputs():
    """``fit_targets`` said two samples, ``champion_combos`` one, and the
    final table and figure came out with one -- silently.
    """
    config = example(keys_to_fit=["Nb24", "Ref non specific"])
    config.champion_combos = {"Nb24": config.champion_combos["Nb24"]}
    prepared = workflow.prepare(config)

    # The state the old code ran happily on.
    assert config.fit_targets == ["Nb24", "Ref non specific"]
    assert list(config.champion_combos) == ["Nb24"]

    with pytest.raises(ValueError) as error:
        workflow.finalise(prepared, save=False)

    message = str(error.value)
    assert "'Ref non specific'" in message, "the omitted sample has to be named"
    assert "keys_to_fit" in message, "and where it was asked for"
    assert "champion_combos" in message, "and what is missing for it"


def test_the_coverage_error_lists_both_sides_and_the_samples_in_the_data():
    """So a missing pipeline and a mistyped ``keys_to_fit`` are told apart."""
    config = example(keys_to_fit=["Nb24", "Nb42"])
    prepared = workflow.prepare(config)

    with pytest.raises(ValueError) as error:
        workflow.finalise(prepared, save=False)

    message = str(error.value)
    assert "'Nb42'" in message
    assert "samples in the data:" in message
    assert "Nb24, Ref non specific" in message, (
        "listing the samples that do exist is what makes a typo visible")


def test_nothing_is_written_when_a_stated_target_has_no_pipeline(tmp_path):
    """The check comes before the outputs, not after them.

    A half-written set of files is worse than none: the results table, the
    diagnostics table and the figure are what a collaborator opens, and a
    table that is complete except for one sample is indistinguishable from a
    correct one.
    """
    config = example(keys_to_fit=["Nb24", "Ref non specific"],
                     output_dir=str(tmp_path / "output"))
    config.champion_combos = {"Nb24": config.champion_combos["Nb24"]}
    prepared = workflow.prepare(config)

    with pytest.raises(ValueError):
        workflow.finalise(prepared, save=True)

    assert not os.path.exists(config.output_path) or \
        os.listdir(config.output_path) == []


def test_a_pipeline_recorded_for_a_sample_outside_keys_to_fit_is_fine():
    """The worked example's own shape, so the check is one-directional.

    ``keys_to_fit`` names only ``Nb24``; the reference has a pipeline as well,
    and gets plotted. An extra entry is not a defect and must not become one.
    """
    config = example()
    assert config.fit_targets == ["Nb24"]
    assert sorted(config.champion_combos) == ["Nb24", "Ref non specific"]

    fits = workflow.finalise(workflow.prepare(config), save=False)

    assert sorted(fits) == ["Nb24", "Ref non specific"]


def test_a_sample_plotted_but_not_fitted_counts_as_covered():
    """Why coverage is checked on the recorded pipelines, not on the fits.

    ``model: "None"`` is a deliberate, ordinary setting -- it puts a reference
    trace or a non-binder on the final figure without fitting it -- so having
    a champion entry is not the same as being fitted, and a check written
    against the fits that come back would reject this valid config.
    """
    config = example(keys_to_fit=["Nb24", "Ref non specific"])
    assert config.champion_combos["Ref non specific"]["model"] == "None"

    fits = workflow.finalise(workflow.prepare(config), save=False)

    assert sorted(fits) == ["Nb24", "Ref non specific"]
    assert fits["Ref non specific"].verdict() == "not fitted"
    assert fits["Nb24"].verdict() == "usable"


def test_an_empty_champion_combos_still_says_to_run_the_sweep():
    """The cold-start message is the more useful one, so it keeps priority."""
    config = example(champion_combos={})
    prepared = workflow.prepare(config)

    with pytest.raises(ValueError) as error:
        workflow.finalise(prepared, save=False)

    assert "no champion_combos in the config" in str(error.value)
