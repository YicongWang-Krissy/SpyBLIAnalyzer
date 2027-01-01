"""Check shared reference selection for manual runs.

A label matching the reference keyword exactly takes precedence over
suffixed forms. Report any other candidates so the choice can be reviewed.
"""

from __future__ import annotations

import os
import warnings

import pytest

from spyblianalyzer import phases, workflow
from spyblianalyzer.config import ExperimentConfig

EXAMPLE_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples", "Nb24_vs_b2m", "experiment.yaml")

TWO_REFERENCES = ["sample_alpha", "prefixed_delta", "reference", "reference2"]


def _config(sensors, **kwargs):
    return ExperimentConfig(
        name="probe",
        time_interpolated_file="x.csv",
        assay_step_file="x.txt",
        baseline_index=7,
        sensors={"A%d" % i: name for i, name in enumerate(sensors)},
        analyte_concentrations_nM=[31.25, 62.5],
        **kwargs)


def test_one_reference_is_assigned_to_every_sensor():
    """The ordinary case, and the only one that is guessed."""
    names = ["Design1", "Design2", "reference"]

    mapping, references = phases.assign_references(names)

    assert references == ["reference"]
    assert mapping == {name: "reference" for name in names}


def test_two_references_use_one_for_every_sample_and_say_so():
    with pytest.warns(UserWarning) as caught:
        mapping, references = phases.assign_references(TWO_REFERENCES)

    message = str(caught[0].message)
    assert "2 reference sensors" in message
    assert "reference" in message and "reference2" in message
    # It has to say how to choose differently, not just what it did.
    assert "rename" in message and "sensors" in message
    # The one named exactly "reference" is preferred over the first found.
    assert set(mapping.values()) == {"reference"}
    assert references == ["reference", "reference2"]


def test_the_warning_names_the_reference_used_and_the_ones_left_unused():
    with pytest.warns(UserWarning) as caught:
        phases.assign_references(TWO_REFERENCES)

    message = str(caught[0].message)
    assert "Using 'reference'" in message
    assert "leaving ['reference2'] unused" in message


def test_no_reference_at_all_is_not_an_error():
    """An experiment without a blank is ordinary; it just cannot subtract one."""
    names = ["Design1", "Design2"]

    mapping, references = phases.assign_references(names)

    assert references == []
    assert mapping == {}


def test_a_second_reference_spelled_differently_still_counts_as_two():
    """Two references are two however they are spelled; not one per spelling.

    ``assign_references`` used to try the keywords in order and keep only the
    matches of the first one that matched anything. A run naming ``Reference1``
    and ``Ref2`` therefore found ``Reference1``, counted one, and passed -- then
    handed ``Ref2``'s blank trace to every sample as though it were a sample.
    The count has to be over every reference-looking name, whichever keyword
    caught it, or it is not the count the one-reference rule is checking.
    """
    with pytest.warns(UserWarning) as caught:
        mapping, _ = phases.assign_references(["Nb24", "Reference1", "Ref2"])

    message = str(caught[0].message)
    assert "2 reference sensors" in message
    assert "Reference1" in message and "Ref2" in message
    # Neither is named exactly "reference", so the first is used.
    assert set(mapping.values()) == {"Reference1"}

    # Two matching the *same* keyword are counted as two as well.
    with pytest.warns(UserWarning, match="2 reference sensors"):
        mapping, _ = phases.assign_references(["Design1", "ref_a", "ref_b"])
    assert set(mapping.values()) == {"ref_a"}


def test_a_sensor_named_exactly_ntc_is_preferred_like_reference():
    """``ntc`` and ``reference`` mean the same here: either, alone, wins."""
    with pytest.warns(UserWarning, match="the one named exactly 'ntc'"):
        mapping, _ = phases.assign_references(["Nb24", "C0_ntc", "ntc"])
    assert set(mapping.values()) == {"ntc"}

    # Both spelled exactly: neither is singled out, so the first is used.
    with pytest.warns(UserWarning, match="the first"):
        mapping, _ = phases.assign_references(["Nb24", "ntc", "reference"])
    assert set(mapping.values()) == {"ntc"}


def test_three_references_are_all_named():
    """Nothing about the rule is specific to two, and the message must scale."""
    names = ["Nb24", "reference", "ref_spare", "Reference3"]

    with pytest.warns(UserWarning) as caught:
        mapping, _ = phases.assign_references(names)

    message = str(caught[0].message)
    assert "3 reference sensors" in message
    for name in names[1:]:
        assert name in message
    assert set(mapping.values()) == {"reference"}


#: Names spanning both spellings, the word-boundary near-misses, and plain
#: samples. Each one is a reference or not; the two functions must agree which.
AGREEMENT_CORPUS = [
    "reference", "reference2", "Reference", "Reference1", "ref", "Ref2",
    "ref_spare", "Ref non specific", "ref_prefixed",
    "prefixed_delta", "prefixed_gamma_prefix", "prefixed",
    "refolded_design4", "prefrontal_thing", "Design1", "nb_24",
]


@pytest.mark.parametrize("name", AGREEMENT_CORPUS)
def test_assign_references_and_looks_like_reference_agree(name):
    """One definition of "is a reference", used by both, invariant over names.

    These two disagreed, and the disagreement was the defect: this function
    answered for any spelling while ``assign_references`` only collected the
    first keyword's matches. Since ``reference_sensors`` is built on
    ``looks_like_reference``, the config said a run had two references while
    ``assign_references`` said one and carried on. Whichever of them is right
    about a name, they have to be right together -- so ask both, one name at a
    time, with a sample alongside so that a single reference does not raise.
    """
    _, references = phases.assign_references([name, "Design_sample"])

    assert (references == [name]) is phases.looks_like_reference(name)


def test_the_config_and_assign_references_count_the_same_references():
    """The disagreement as the user met it: config says two, assignment one.

    ``config.reference_sensors`` uses ``looks_like_reference``, so a run naming
    ``Reference1`` and ``Ref2`` had two references there and one here, and the
    run proceeded on the one without a word. Both count two now, and the choice
    of which to use is said.
    """
    names = ["Nb24", "Reference1", "Ref2"]

    assert _config(names).reference_sensors == ["Reference1", "Ref2"]
    with pytest.warns(UserWarning, match="2 reference sensors"):
        _, references = phases.assign_references(names)
    assert references == ["Reference1", "Ref2"]


def test_prepare_uses_one_reference_and_says_so_rather_than_a_half_filled_map():
    """Report conflicting references at preparation time and map every sensor."""
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    config.sensors = {"A1": "reference", "B1": "reference2"}
    config.keys_to_fit = None

    with pytest.warns(UserWarning, match="2 reference sensors"):
        prepared = workflow.prepare(config)

    assert set(prepared.reference_map) == {"reference", "reference2"}
    assert set(prepared.reference_map.values()) == {"reference"}


def test_prepare_still_accepts_the_worked_example():
    """One reference, which is how essentially every run is set up."""
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)

    prepared = workflow.prepare(config)

    assert prepared.reference_map == {name: "Ref non specific"
                                      for name in config.sensors.values()}


def test_a_prefixed_sample_does_not_count_as_a_second_reference():
    """An embedded "ref" does not create a second reference."""
    names = ["prefixed_delta", "prefixed_beta", "reference"]

    mapping, references = phases.assign_references(names)

    assert references == ["reference"]
    assert mapping["prefixed_delta"] == "reference"
    assert _config(names).fit_targets == ["prefixed_delta",
                                          "prefixed_beta"]


def test_choose_reference_is_the_rule_assign_references_applies():
    for names, used in ((["ref1", "reference"], "reference"),
                        (["ref1", "ref2"], "ref1"),
                        (["ntc", "reference"], "ntc"),
                        (["ref1", "ntc", "reference"], "ref1")):
        assert phases.choose_reference(names) == used
        with pytest.warns(UserWarning):
            mapping, _ = phases.assign_references(names + ["b1"])
        assert set(mapping.values()) == {used}


def _three_sensors(monkeypatch, blank):
    """The worked example with B1 copied to a third sensor C1, and ``blank``
    left without data in the first association."""
    import numpy as np

    from spyblianalyzer import io

    read = io.read_time_interpolated_data
    split = phases.separate_into_phases

    def with_c1(path):
        frame = read(path)
        return frame.assign(C1=frame["B1"] * 1.1)

    def blanked(raw_data, assay_steps, **kwargs):
        row = assay_steps.loc[8]
        rounded = np.round(raw_data.index.to_numpy(dtype=float), 2)
        inside = (rounded >= round(row["Step Begins"], 2)) & (rounded < round(row["Step Ends"], 2))
        raw_data = raw_data.copy()
        raw_data.loc[inside, blank] = np.nan
        return split(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(io, "read_time_interpolated_data", with_c1)
    monkeypatch.setattr(phases, "separate_into_phases", blanked)
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    config.sensors = {"A1": "Nb24", "B1": "reference", "C1": "reference2"}
    return config


def test_an_empty_phase_on_an_unused_reference_leaves_it_out(monkeypatch):
    """Only the reference that is subtracted has to be complete.

    The one-reference rule would leave ``reference2`` unused; an empty phase
    on it stopped the analysis all the same.
    """
    config = _three_sensors(monkeypatch, blank="C1")
    with pytest.warns(UserWarning) as caught:
        prepared = workflow.prepare(config)
    [message] = [str(w.message) for w in caught if "reference2" in str(w.message)
                 and "left out" in str(w.message)]
    assert "no measured point in phase association" in message
    assert "'reference' is the one used" in message
    assert prepared.dropped == ["reference2"] and "reference2" not in prepared.sensors
    assert prepared.reference_map == {"Nb24": "reference", "reference": "reference"}
    assert prepared.fit_targets == ["Nb24"]


def test_an_empty_phase_on_the_reference_used_still_stops(monkeypatch):
    config = _three_sensors(monkeypatch, blank="B1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="the reference 'reference' has no measured "
                                             "point"):
            workflow.prepare(config)
