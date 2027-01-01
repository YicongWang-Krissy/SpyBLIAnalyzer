"""The two forms a chosen pipeline can be recorded in, and the writer for them.

``champion_combos`` used to hold one thing: a 131-character positional string
copied by hand out of a results CSV. It now also accepts a mapping of the
pipeline's own field names, which YAML can type-check. The string form cannot
be dropped -- 114 existing configs use it, and results recorded against them
must stay readable -- so the contract these tests pin down is that the two
forms are the *same* pipeline, and that the mapping form refuses anything it
cannot turn into one.
"""

from __future__ import annotations

import os

import pytest
import yaml

from spyblianalyzer.analysis import MODELS
from spyblianalyzer.config import (
    ExperimentConfig,
    pipeline_fields,
    pipeline_from_entry,
    pipeline_to_entry,
    update_champion_combo,
)
from spyblianalyzer.sweep import Pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CONFIG = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m",
                              "experiment.yaml")

#: The pipeline the worked example is published with, in both notations.
COMBO_STRING = ("sub-al-smooth:True subtract-refe:False assoc-start-0:True "
                "all-phas-merg:False fit-smooth-da:False stick-correct:2 "
                "fit-model:YinfLin")

COMBO_MAPPING = {
    "align_on_smoothed": True,
    "subtract_reference": False,
    "association_begins_at_zero": True,
    "all_merged": False,
    "fit_smoothed": False,
    "stick_correction_nM": 2,
    "model": "YinfLin",
}


def _config(champion_combos: dict) -> ExperimentConfig:
    """A config with no data behind it, for testing the format alone."""
    return ExperimentConfig(
        name="unit", time_interpolated_file="raw/data.csv",
        assay_step_file="raw/steps.txt", baseline_index=7,
        sensors={"A1": "Nb24"}, analyte_concentrations_nM=[25, 50, 100],
        champion_combos=champion_combos)


def test_string_and_mapping_forms_give_the_same_pipeline():
    """The mapping is a notation change, not a different setting.

    If these ever diverged, a config converted to the new form would quietly
    publish a different fit from the one that was chosen in the sweep.
    """
    assert (pipeline_from_entry(COMBO_STRING, "Nb24")
            == pipeline_from_entry(COMBO_MAPPING, "Nb24"))


def test_both_forms_reach_the_pipeline_through_the_config():
    """The workflow asks the config, not the parser, so both must arrive here."""
    from_string = _config({"Nb24": COMBO_STRING}).champion_pipeline("Nb24")
    from_mapping = _config({"Nb24": COMBO_MAPPING}).champion_pipeline("Nb24")
    assert from_string == from_mapping
    assert from_string.model == "YinfLin"
    assert from_string.stick_correction_nM == 2


def test_unknown_key_in_the_mapping_names_the_offending_key():
    """A misspelt field must say which one, or the user hunts through seven."""
    entry = dict(COMBO_MAPPING, subtract_refrence=False)
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(entry, "Nb24")
    assert "subtract_refrence" in str(error.value)
    assert "Nb24" in str(error.value)


def test_missing_key_in_the_mapping_names_what_is_missing():
    """Silently defaulting a missing field would publish an unchosen pipeline.

    The mapping form spells out all seven fields so that the record is
    readable years later without knowing what the defaults were that day.
    """
    entry = {k: v for k, v in COMBO_MAPPING.items() if k != "stick_correction_nM"}
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(entry, "Nb24")
    assert "stick_correction_nM" in str(error.value)


def test_a_quoted_boolean_is_rejected():
    """This is the mistake the mapping form exists to catch.

    ``"False"`` is a non-empty string, so every truth test on it passes. The
    positional string form has no such value -- its parser turns the two
    accepted spellings into real booleans and rejects the rest -- but in a
    mapping a quoted boolean is easy to write, so it must not get past the
    loader.
    """
    entry = dict(COMBO_MAPPING, subtract_reference="False")
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(entry, "Nb24")
    assert "subtract_reference" in str(error.value)


def test_a_field_name_that_is_not_the_pipeline_attribute_is_rejected():
    """The mapping uses Pipeline's attribute names, not the string form's tags.

    Two vocabularies for one thing is how the old combo string became opaque;
    the tags from the positional form are deliberately not accepted here.
    """
    entry = dict(COMBO_MAPPING)
    entry["sub-al-smooth"] = entry.pop("align_on_smoothed")
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(entry, "Nb24")
    assert "sub-al-smooth" in str(error.value)


def test_to_yaml_writes_the_mapping_form_and_round_trips(tmp_path):
    """New configs get the checkable form, and a round trip keeps the meaning.

    The config is written from a string-form combo on purpose: converting an
    old config by loading and re-saving it must not change which pipeline it
    names.
    """
    path = tmp_path / "experiment.yaml"
    _config({"Nb24": COMBO_STRING}).to_yaml(str(path))

    written = yaml.safe_load(path.read_text())
    assert written["champion_combos"]["Nb24"] == COMBO_MAPPING

    reloaded = ExperimentConfig.from_yaml(str(path))
    assert (reloaded.champion_pipeline("Nb24")
            == pipeline_from_entry(COMBO_STRING, "Nb24"))


def test_round_trip_preserves_every_other_field(tmp_path):
    """A round trip is only safe if it touches nothing but the combo notation."""
    original = _config({"Nb24": COMBO_MAPPING})
    path = tmp_path / "experiment.yaml"
    original.to_yaml(str(path))
    reloaded = ExperimentConfig.from_yaml(str(path))

    for name in ("name", "baseline_index", "sensors", "analyte_concentrations_nM",
                 "kass_kdiss_guess", "smoothing_window_length", "output_dir"):
        assert getattr(reloaded, name) == getattr(original, name), name


def test_the_worked_example_still_names_its_published_pipeline():
    """The example config ships in the mapping form; the published fit is
    YinfLin with a 2 nM sticking correction, and converting the file must not
    have moved it."""
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    assert config.champion_pipeline("Nb24") == Pipeline.from_combo_string(COMBO_STRING)
    assert config.champion_pipeline("Ref non specific").model == "None"


# ---------------------------------------------------------------------------
# Writing a choice back into an existing file
# ---------------------------------------------------------------------------

COMMENTED_CONFIG = """\
# Why this experiment exists.
name: demo
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
baseline_index: 7
sensors:
  A1: Nb24
  B1: Ref non specific
analyte_concentrations_nM: [25, 50]

# Filled in after reading the sweep. Keep the same pipeline across samples
# you intend to compare.
champion_combos:
  Nb24: "sub-al-smooth:True subtract-refe:False assoc-start-0:True all-phas-merg:False fit-smooth-da:False stick-correct:0 fit-model:standard"
  # The reference is plotted, not fitted.
  Ref non specific: "sub-al-smooth:True subtract-refe:False assoc-start-0:True all-phas-merg:False fit-smooth-da:False stick-correct:2 fit-model:None"

notes: >
  Free text at the end.
"""


def test_writing_a_choice_keeps_the_comments_around_it(tmp_path):
    """The comments are the record of why a pipeline was chosen.

    They are the reason this writes text instead of dumping YAML: PyYAML
    keeps no comments, and re-saving the example config would delete the
    paragraph explaining why YinfLin was preferred over the higher-R2 Yinf.
    """
    path = tmp_path / "experiment.yaml"
    path.write_text(COMMENTED_CONFIG)
    update_champion_combo(str(path), "Nb24",
                          pipeline_from_entry(COMBO_MAPPING))

    text = path.read_text()
    assert "# Why this experiment exists." in text
    assert "# Filled in after reading the sweep." in text
    assert "# The reference is plotted, not fitted." in text
    assert "Free text at the end." in text


def test_writing_a_choice_rewrites_only_that_entry(tmp_path):
    """One sample's choice must not disturb the pipeline recorded for another."""
    path = tmp_path / "experiment.yaml"
    path.write_text(COMMENTED_CONFIG)
    before = ExperimentConfig.from_yaml(str(path))
    update_champion_combo(str(path), "Nb24", pipeline_from_entry(COMBO_MAPPING))
    after = ExperimentConfig.from_yaml(str(path))

    assert after.champion_pipeline("Nb24") == pipeline_from_entry(COMBO_MAPPING)
    assert (after.champion_pipeline("Ref non specific")
            == before.champion_pipeline("Ref non specific"))
    assert after.sensors == before.sensors
    assert after.notes == before.notes


def test_the_written_entry_is_in_the_mapping_form(tmp_path):
    """Writing the string back would reinstate the notation being replaced."""
    path = tmp_path / "experiment.yaml"
    path.write_text(COMMENTED_CONFIG)
    update_champion_combo(str(path), "Nb24", pipeline_from_entry(COMBO_MAPPING))

    entry = yaml.safe_load(path.read_text())["champion_combos"]["Nb24"]
    assert entry == COMBO_MAPPING
    assert "  align_on_smoothed: true\n" in path.read_text()


def test_a_sample_with_no_entry_yet_is_added(tmp_path):
    """The picker is used before every sample has been chosen for."""
    path = tmp_path / "experiment.yaml"
    path.write_text(COMMENTED_CONFIG)
    pipeline = Pipeline(model="Yinf", stick_correction_nM=2)
    update_champion_combo(str(path), "Design2", pipeline)

    config = ExperimentConfig.from_yaml(str(path))
    assert config.champion_pipeline("Design2") == pipeline
    assert config.champion_pipeline("Nb24").model == "standard"


def test_an_entry_written_twice_does_not_accumulate(tmp_path):
    """Changing your mind is normal; the file must not grow a second entry."""
    path = tmp_path / "experiment.yaml"
    path.write_text(COMMENTED_CONFIG)
    update_champion_combo(str(path), "Nb24", Pipeline(model="Yinf"))
    update_champion_combo(str(path), "Nb24", Pipeline(model="YinfLin"))

    text = path.read_text()
    assert text.count("  Nb24:") == 1
    assert (ExperimentConfig.from_yaml(str(path)).champion_pipeline("Nb24").model
            == "YinfLin")


UNEDITABLE_CONFIG = """\
name: demo
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
baseline_index: 7
sensors:
  A1: Nb24
analyte_concentrations_nM: [25]
champion_combos:
  Nb24:
    align_on_smoothed: true
# A comment flush left, in the middle of the entry.
    subtract_reference: false
    association_begins_at_zero: true
    all_merged: false
    fit_smoothed: false
    stick_correction_nM: 0
    model: standard
"""


def test_a_file_that_cannot_be_edited_safely_is_left_alone(tmp_path):
    """Corrupting a config silently is the one unacceptable failure here.

    The writer works on text, so a layout it cannot cut cleanly is possible.
    It parses what it produced and compares that with the original before
    writing anything; on any difference beyond the one entry it refuses, and
    reports the pipeline for pasting in by hand.
    """
    path = tmp_path / "experiment.yaml"
    path.write_text(UNEDITABLE_CONFIG)
    with pytest.raises(ValueError) as error:
        update_champion_combo(str(path), "Nb24", Pipeline(model="Yinf"))

    assert "model: Yinf" in str(error.value)
    assert path.read_text() == UNEDITABLE_CONFIG
    config = ExperimentConfig.from_yaml(str(path))
    assert config.champion_pipeline("Nb24").model == "standard"


def test_pipeline_to_entry_matches_pipeline_attribute_names():
    """The file format is Pipeline's own field names, with nothing invented."""
    pipeline = pipeline_from_entry(COMBO_STRING)
    entry = pipeline_to_entry(pipeline)
    for name, value in entry.items():
        assert getattr(pipeline, name) == value
    assert set(entry) == set(COMBO_MAPPING)


# ---------------------------------------------------------------------------
# The mapping written by spybli pick and the legacy combo string must reject
# the same invalid values before a correction changes the concentration ladder.
BAD_CONFIG = """\
name: demo
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
baseline_index: 7
sensors:
  A1: Nb24
analyte_concentrations_nM: [25, 50]
keys_to_fit:
  - Nb24
champion_combos:
  Nb24:
    align_on_smoothed: true
    subtract_reference: false
    association_begins_at_zero: true
    all_merged: false
    fit_smoothed: false
    stick_correction_nM: .nan
    model: YinfLin
"""

#: The combo string's tag for each pipeline field, paired up positionally --
#: ``to_combo_string`` writes the fields in the dataclass's own order. Pinned
#: by the test below rather than copied out of ``sweep._FIELDS``, which is
#: private.
COMBO_TAGS = dict(zip(
    pipeline_fields(),
    [token.partition(":")[0] for token in Pipeline().to_combo_string().split()],
    strict=True))


def combo_with(field: str, rendered: str) -> str:
    """The example's combo string with one field's value replaced by text."""
    tokens = Pipeline(**COMBO_MAPPING).to_combo_string().split()
    tokens[pipeline_fields().index(field)] = "%s:%s" % (COMBO_TAGS[field], rendered)
    return " ".join(tokens)


#: One row per value the mapping form used to wave through: the field, the
#: Python value YAML hands over, and how the same thing is written in a combo
#: string. Every row must be refused by both forms.
#:
#: ``model: null`` is deliberately absent -- a combo string has no null, and
#: ``fit-model:None`` is the *valid* model named "None" -- so it is tested on
#: its own below.
#: The last two columns are what each form's message must say, which is not
#: always the same wording: a combo string is text, so it has no "quoted
#: number" and no null to complain about and reports both as "not a number".
#: The rule enforced is the same one; only the explanation is addressed to the
#: notation in front of the user.
BAD_VALUES = [
    ("stick_correction_nM", "2", '"2"', "number", "number"),
    ("stick_correction_nM", float("nan"), "nan", "finite", "finite"),
    ("stick_correction_nM", float("inf"), "inf", "finite", "finite"),
    ("stick_correction_nM", float("-inf"), "-inf", "finite", "finite"),
    ("stick_correction_nM", None, "None", "null", "number"),
    ("model", "Quadratic", "Quadratic", "available", "available"),
    ("subtract_reference", "yes", "yes", "boolean", "True or False"),
]

BAD_IDS = ["%s=%r" % (field, value) for field, value, _, _, _ in BAD_VALUES]


def test_the_tag_for_each_field_is_the_one_sweep_writes():
    """Scaffolding check for the tests below, which pair fields with tags.

    ``to_combo_string`` writes one ``tag:value`` token per pipeline field in
    the dataclass's order, so zipping the two is right; this fails loudly if
    that stops being true rather than letting the tests below silently start
    checking the wrong field.
    """
    tokens = Pipeline().to_combo_string().split()
    assert len(tokens) == len(pipeline_fields())
    for name, token in zip(pipeline_fields(), tokens, strict=True):
        tag, separator, value = token.partition(":")
        assert separator == ":"
        assert COMBO_TAGS[name] == tag
        assert value == "%s" % getattr(Pipeline(), name)


@pytest.mark.parametrize("field,value,rendered,expected,combo_expected",
                         BAD_VALUES, ids=BAD_IDS)
def test_the_mapping_form_refuses_the_values_the_combo_string_refuses(
        field, value, rendered, expected, combo_expected):
    """Every row of the table, through the recommended form.

    The message has to name the sample and the field: whoever hits this has
    mistyped one line of a YAML file and needs to find it, and a config can
    hold a dozen samples.
    """
    entry = dict(COMBO_MAPPING)
    entry[field] = value
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(entry, "Sample1")
    message = str(error.value)
    assert "Sample1" in message, "the error must name the sample"
    assert field in message, "the error must name the field"
    assert expected in message, "the error must say what was wrong with it"


@pytest.mark.parametrize("field,value,rendered,expected,combo_expected",
                         BAD_VALUES, ids=BAD_IDS)
def test_the_combo_string_still_refuses_them(field, value, rendered, expected,
                                             combo_expected):
    """The legacy form was already right; tightening the mapping must not
    loosen it. 114 configs still use it."""
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(combo_with(field, rendered), "Sample1")
    message = str(error.value)
    assert COMBO_TAGS[field] in message
    assert combo_expected in message


@pytest.mark.parametrize("field,value,rendered,expected,combo_expected",
                         BAD_VALUES, ids=BAD_IDS)
def test_the_two_forms_agree_on_what_is_invalid(field, value, rendered, expected,
                                               combo_expected):
    """The invariant this whole area is about, stated as one assertion.

    Not "both happen to fail today": the same value is fed to both notations
    and both must refuse it. If someone adds a rule to one form only, or
    relaxes one, this is the test that says so -- which is why the two forms
    now share a single validator, the combo string's own parser, rather than
    having one each to drift apart.
    """
    mapping_entry = dict(COMBO_MAPPING)
    mapping_entry[field] = value

    with pytest.raises(ValueError):
        pipeline_from_entry(mapping_entry, "Sample1")
    with pytest.raises(ValueError):
        pipeline_from_entry(combo_with(field, rendered), "Sample1")


def test_a_valid_value_is_accepted_by_both_forms_identically():
    """The other half of agreement: what one accepts, the other accepts, and
    to the same value and the same Python type."""
    for value in (0, 2, 2.5, -1, 0.25):
        entry = dict(COMBO_MAPPING, stick_correction_nM=value)
        from_mapping = pipeline_from_entry(entry, "Sample1")
        from_string = pipeline_from_entry(
            combo_with("stick_correction_nM", "%s" % value), "Sample1")
        assert from_mapping == from_string
        assert type(from_mapping.stick_correction_nM) is \
            type(from_string.stick_correction_nM)


def test_a_yaml_null_model_is_not_the_model_named_None():
    """The one row where the two forms cannot be fed the same text.

    ``model: "None"`` is a meaningful setting -- plot this trace without
    fitting it, used for a non-binder or a reference sensor -- and the bundled
    example relies on it. ``model:`` with nothing after it is YAML null, which
    means the line was left unfinished. The two must not be confused, and they
    very nearly were: the model-name check lowercases ``str(name)``, so Python
    ``None`` would have passed it as the model called "None".
    """
    with pytest.raises(ValueError) as error:
        pipeline_from_entry(dict(COMBO_MAPPING, model=None), "Sample1")
    message = str(error.value)
    assert "Sample1" in message
    assert "model" in message
    assert "null" in message

    assert pipeline_from_entry(dict(COMBO_MAPPING, model="None"),
                               "Sample1").model == "None"
    assert pipeline_from_entry(combo_with("model", "None"), "Sample1").model == "None"


def test_every_model_name_is_still_accepted_in_the_mapping_form():
    """Driven by the model table, so a model added there needs nothing here."""
    for model in MODELS:
        entry = dict(COMBO_MAPPING, model=model)
        assert pipeline_from_entry(entry, "Sample1").model == model


def test_a_bad_value_is_refused_when_the_config_is_read(tmp_path):
    """Not on first use, days later, in the middle of a run.

    ``champion_pipeline`` would have caught it eventually, but by then the raw
    data has been loaded and a sweep possibly re-run, and the message arrives
    with nothing on screen to connect it to the file.
    """
    path = tmp_path / "experiment.yaml"
    path.write_text(BAD_CONFIG)
    with pytest.raises(ValueError) as error:
        ExperimentConfig.from_yaml(str(path))
    message = str(error.value)
    assert "Nb24" in message
    assert "stick_correction_nM" in message
    assert "finite" in message


def test_an_entry_for_a_sample_that_is_not_fitted_is_checked_too(tmp_path):
    """A config is checked as a whole. An unfitted sample's entry is still a
    record of a choice, and a broken one is still a typo to find."""
    path = tmp_path / "experiment.yaml"
    path.write_text(BAD_CONFIG.replace("keys_to_fit:\n  - Nb24\n", ""))
    with pytest.raises(ValueError) as error:
        ExperimentConfig.from_yaml(str(path))
    assert "stick_correction_nM" in str(error.value)


def test_to_yaml_cannot_write_a_config_that_will_not_load_again(tmp_path):
    """Whatever the loader refuses, the writer must refuse to produce.

    A ``Pipeline`` is a plain dataclass, so one can be built by hand holding a
    nan; writing it out would leave a file this package can no longer read.
    """
    path = tmp_path / "experiment.yaml"
    bad = dict(COMBO_MAPPING, stick_correction_nM=float("nan"))
    with pytest.raises(ValueError) as error:
        _config({"Nb24": bad}).to_yaml(str(path))
    assert "stick_correction_nM" in str(error.value)
    assert not path.exists(), "nothing may be written when the entry is refused"

    with pytest.raises(ValueError):
        pipeline_to_entry(Pipeline(stick_correction_nM=float("nan")))

    existing = tmp_path / "existing.yaml"
    existing.write_text(COMMENTED_CONFIG)
    with pytest.raises(ValueError):
        update_champion_combo(str(existing), "Nb24",
                              Pipeline(stick_correction_nM=float("inf")))
    assert existing.read_text() == COMMENTED_CONFIG


def test_a_valid_config_round_trips_through_yaml(tmp_path):
    """Write it, read it back, and get the same pipelines -- including the
    model named "None", which a null-vs-None mix-up would destroy."""
    original = _config({"Nb24": COMBO_MAPPING,
                        "Ref non specific": dict(COMBO_MAPPING, model="None")})
    path = tmp_path / "experiment.yaml"
    original.to_yaml(str(path))
    reloaded = ExperimentConfig.from_yaml(str(path))

    for sample in ("Nb24", "Ref non specific"):
        assert (reloaded.champion_pipeline(sample)
                == original.champion_pipeline(sample))
    assert reloaded.champion_pipeline("Ref non specific").model == "None"


def test_the_bundled_example_config_loads_and_round_trips(tmp_path):
    """The example ships with ``model: "None"`` for its reference sensor, so
    it is the case a stricter loader is most likely to break."""
    example = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    path = tmp_path / "experiment.yaml"
    example.to_yaml(str(path))
    reloaded = ExperimentConfig.from_yaml(str(path))

    for sample in example.champion_combos:
        assert (reloaded.champion_pipeline(sample)
                == example.champion_pipeline(sample))
