"""Strict parsing of combo strings.

A combo string is the printed form of a :class:`~spyblianalyzer.sweep.Pipeline`
-- the seven pre-processing choices plus the fit model, written into every
results table. It is also the one part of this package that users edit by
hand: to produce a final figure you read a combo out of the sweep's quality
table and paste it into ``champion_combos`` in the experiment YAML.

That makes a misread value uniquely dangerous. It does not crash and it does
not appear in the output; it silently analyses the data a different way and
reports the result as the pipeline that was asked for. The worst case was
``assoc-start-0:false``: the lowercase spelling was kept as the *string*
``'false'``, which is truthy in Python, so a user switching the correction off
got it switched on. Nothing anywhere said so.

These tests pin the rule that every field must be present exactly once and
spelled exactly as ``to_combo_string`` writes it, and -- just as importantly
-- that combo strings already recorded in results files still parse to exactly
the pipeline they always did.
"""

from __future__ import annotations

import itertools

import pytest

from spyblianalyzer.analysis import MODELS
from spyblianalyzer.sweep import Pipeline

#: A valid combo string, of the form found in the results CSVs.
VALID = ("sub-al-smooth:True subtract-refe:False assoc-start-0:True "
         "all-phas-merg:False fit-smooth-da:False stick-correct:2 "
         "fit-model:YinfLin")

#: The five fields that are written as ``True``/``False``.
BOOLEAN_TAGS = ("sub-al-smooth", "subtract-refe", "assoc-start-0",
                "all-phas-merg", "fit-smooth-da")

#: Every tag, in the order ``to_combo_string`` writes them.
ALL_TAGS = BOOLEAN_TAGS + ("stick-correct", "fit-model")


def replace_value(text: str, tag: str, new_value: str) -> str:
    """``text`` with ``tag``'s value replaced, leaving field order intact."""
    tokens = [token if not token.startswith(tag + ":") else "%s:%s" % (tag, new_value)
              for token in text.split()]
    return " ".join(tokens)


def drop_field(text: str, tag: str) -> str:
    """``text`` with the whole ``tag:value`` token removed."""
    return " ".join(token for token in text.split()
                    if not token.startswith(tag + ":"))


# --------------------------------------------------------------------------
# The regression that motivated all of this.
# --------------------------------------------------------------------------

def test_lowercase_false_is_rejected_rather_than_silently_true():
    """``assoc-start-0:false`` must raise, not quietly mean True.

    This is the specific failure this validation exists to close. The old
    parser matched only the exact string ``"False"`` and fell through to
    returning the raw text for anything else, so ``'false'`` reached the
    dataclass as a non-empty string. Every later ``if pipeline.
    association_begins_at_zero`` then took the True branch: the user asked for
    the correction to be off and got it on, with no error and nothing in the
    output to show it.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(replace_value(VALID, "assoc-start-0", "false"))
    message = str(error.value)
    assert "assoc-start-0" in message
    assert "false" in message
    assert "True or False" in message


def test_lowercase_false_would_have_been_truthy():
    """Documents *why* the case above is dangerous rather than merely wrong.

    If the rejected value had been accepted as a string, it would have been
    truthy -- the opposite of what was written. Kept as an executable note so
    the reason survives even if the parser is rewritten again.
    """
    assert bool("false") is True


# --------------------------------------------------------------------------
# Booleans.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tag", BOOLEAN_TAGS)
@pytest.mark.parametrize("bad", ["true", "false", "TRUE", "FALSE", "tRue",
                                 "1", "0", "yes", "no", "Y", "N", "None", ""])
def test_boolean_fields_accept_only_exact_True_and_False(tag, bad):
    """Every near-miss spelling is an error, on every boolean field.

    YAML itself treats ``true``, ``yes`` and ``on`` as booleans, so a user
    editing an experiment config has every reason to expect the same here.
    Rather than accept some spellings and not others, all five fields take
    only what ``to_combo_string`` writes, and anything else is refused with
    the value quoted back.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(replace_value(VALID, tag, bad))
    message = str(error.value)
    assert tag in message, "the error must name the field that is wrong"
    assert "True or False" in message, "the error must say what is accepted"


@pytest.mark.parametrize("tag", BOOLEAN_TAGS)
@pytest.mark.parametrize("good", ["True", "False"])
def test_boolean_fields_accept_the_two_canonical_spellings(tag, good):
    """The flip side: the spellings that are written must always parse."""
    pipeline = Pipeline.from_combo_string(replace_value(VALID, tag, good))
    assert pipeline.to_combo_string() == replace_value(VALID, tag, good)


# --------------------------------------------------------------------------
# Missing and duplicated fields.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tag", ALL_TAGS)
def test_every_field_is_required(tag):
    """A field left out is an error naming it, not a silent default.

    Falling back to the dataclass default is the same class of bug as the
    lowercase boolean: the pipeline that runs is not the pipeline that was
    written down, and nothing says so. It is particularly easy to hit when a
    combo string is copied out of a spreadsheet cell that clipped it.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(drop_field(VALID, tag))
    message = str(error.value)
    assert "missing" in message
    assert tag in message, "the error must name the field that is missing"


def test_missing_field_error_names_all_of_them():
    """One pass over the string should list everything wrong with it.

    Reporting one missing field at a time turns fixing a clipped combo into a
    guessing game of repeated runs.
    """
    text = drop_field(drop_field(VALID, "all-phas-merg"), "fit-smooth-da")
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(text)
    message = str(error.value)
    assert "all-phas-merg" in message
    assert "fit-smooth-da" in message


def test_empty_string_is_rejected():
    """An empty or blank config entry must not parse to the all-defaults pipeline.

    ``champion_combos: {sample: ""}`` is an easy YAML mistake, and it used to
    produce a complete, plausible-looking pipeline out of nothing.
    """
    with pytest.raises(ValueError):
        Pipeline.from_combo_string("")
    with pytest.raises(ValueError):
        Pipeline.from_combo_string("   ")


@pytest.mark.parametrize("tag", ALL_TAGS)
def test_a_repeated_field_is_an_error(tag):
    """Two values for one field means the string was edited badly.

    Last-one-wins is a silent choice between two things the user wrote, and
    the losing value is usually the one they meant to keep.
    """
    duplicate = [token for token in VALID.split() if token.startswith(tag + ":")][0]
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(VALID + " " + duplicate)
    message = str(error.value)
    assert tag in message
    assert "more than once" in message


def test_a_repeated_field_is_an_error_even_with_the_same_value():
    """Rejected on structure, not on whether the two values happen to agree."""
    with pytest.raises(ValueError):
        Pipeline.from_combo_string(VALID + " assoc-start-0:True")


# --------------------------------------------------------------------------
# stick-correct.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["two", "2nM", "1.2.3", "", "none", "N/A", "-"])
def test_stick_correction_must_be_a_number(bad):
    """Non-numeric text used to survive parsing and fail deep inside arithmetic.

    The value is subtracted from an array of concentrations, so a string
    reached NumPy and produced a TypeError about operands that gives the user
    no hint that the real problem is one token in their config.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(replace_value(VALID, "stick-correct", bad))
    message = str(error.value)
    assert "stick-correct" in message
    assert "number" in message


@pytest.mark.parametrize("good", ["0", "2", "0.0", "2.5", "-1", "10", "0.25"])
def test_stick_correction_accepts_the_numbers_results_tables_contain(good):
    """Whole numbers, decimals and negatives all round-trip as written.

    ``int`` must be tried before ``float`` or ``stick-correct:2`` would be
    written back as ``2.0`` and stop matching the combo strings already in
    results CSVs.
    """
    text = replace_value(VALID, "stick-correct", good)
    assert Pipeline.from_combo_string(text).to_combo_string() == text


@pytest.mark.parametrize("text,expected", [("1e-3", 0.001), ("1E-3", 0.001),
                                           ("2.50", 2.5), ("+3", 3)])
def test_stick_correction_accepts_other_numeric_spellings_by_value(text, expected):
    """Unusual spellings are accepted, but re-printed in Python's normal form.

    ``stick-correct:1e-3`` parses to the right number and then writes back as
    ``0.001``, so it is the one thing here that does not round-trip
    character-for-character. That is long-standing behaviour and harmless:
    ``to_combo_string`` never produces these spellings itself, so no combo
    string in a results table is affected. Pinned so the difference is a
    recorded property rather than a surprise.
    """
    pipeline = Pipeline.from_combo_string(replace_value(VALID, "stick-correct", text))
    assert pipeline.stick_correction_nM == expected


# --------------------------------------------------------------------------
# fit-model.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["YinfLinear", "Standard2", "linear", "", "1"])
def test_unknown_model_is_rejected_at_parse_time(bad):
    """An unknown model used to be caught only once the fit was attempted.

    In a sweep that can be a long way in, and in the final-figure path it
    surfaced as an error about a model name with no mention of the combo
    string it came from.
    """
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(replace_value(VALID, "fit-model", bad))
    message = str(error.value)
    assert "fit-model" in message
    assert "available" in message, "the error must list the models that exist"


@pytest.mark.parametrize("model", MODELS)
def test_every_canonical_model_name_parses(model):
    """The validation is driven by the model table, so it cannot drift from it.

    A model added to :data:`spyblianalyzer.analysis.MODELS` must become
    acceptable in a combo string without anyone remembering to update a second
    list here.
    """
    text = replace_value(VALID, "fit-model", model)
    assert Pipeline.from_combo_string(text).model == model


@pytest.mark.parametrize("alias", ["yinf", "partial", "yinflin", "partiallin",
                                   "yinffrac", "yinf_frac", "local_rmax",
                                   "localrmax", "none", "STANDARD"])
def test_model_aliases_and_casing_still_work(alias):
    """Accepted spellings are unchanged; the check did not tighten them.

    Model names are matched case-insensitively through an alias table, and
    existing CSVs and notebooks use those spellings. Validation must reject
    unknown models without rejecting known ones written differently.
    """
    text = replace_value(VALID, "fit-model", alias)
    pipeline = Pipeline.from_combo_string(text)
    assert pipeline.model == alias, "the spelling given must be kept verbatim"
    assert pipeline.to_combo_string() == text


# --------------------------------------------------------------------------
# Structure.
# --------------------------------------------------------------------------

def test_unknown_field_is_still_rejected():
    """Already correct before this change; pinned so it stays that way."""
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(VALID + " bogus-field:True")
    assert "unknown field" in str(error.value)


def test_a_token_without_a_colon_is_rejected():
    """A dropped colon must not read as a field set to the empty string."""
    with pytest.raises(ValueError) as error:
        Pipeline.from_combo_string(VALID.replace("fit-smooth-da:False",
                                                 "fit-smooth-da"))
    assert "field:value" in str(error.value)


# --------------------------------------------------------------------------
# Valid strings must be completely unaffected.
# --------------------------------------------------------------------------

def valid_combo_strings():
    """A representative spread of the combo strings that exist in the wild.

    Covers both values of all five booleans, the sticking corrections the
    default sweep uses, and every model -- the same space the sweep grid
    generates, which is where the strings in results CSVs come from.
    """
    for flags in itertools.product([True, False], repeat=5):
        for stick in ("0", "2", "0.0", "1.5"):
            for model in MODELS:
                yield ("sub-al-smooth:%s subtract-refe:%s assoc-start-0:%s "
                       "all-phas-merg:%s fit-smooth-da:%s stick-correct:%s "
                       "fit-model:%s" % (flags + (stick, model)))


def test_valid_combo_strings_round_trip_unchanged():
    """Parsing then re-printing must return the identical string.

    Combo strings are used as dictionary keys and joined against results
    tables, so a round trip that changed even the formatting of a number
    would orphan every row recorded before the change.
    """
    checked = 0
    for text in valid_combo_strings():
        assert Pipeline.from_combo_string(text).to_combo_string() == text, text
        checked += 1
    assert checked > 700, "expected to check a broad set of combo strings"


def test_parsed_values_have_the_expected_types():
    """Booleans must be real ``bool`` and the correction a real number.

    The old parser could return a ``str`` for any field. Everything
    downstream branches on these values or does arithmetic with them, so the
    types matter as much as the contents.
    """
    pipeline = Pipeline.from_combo_string(VALID)
    assert pipeline.align_on_smoothed is True
    assert pipeline.subtract_reference is False
    assert pipeline.association_begins_at_zero is True
    assert pipeline.all_merged is False
    assert pipeline.fit_smoothed is False
    assert isinstance(pipeline.stick_correction_nM, (int, float))
    assert not isinstance(pipeline.stick_correction_nM, bool)
    assert pipeline.stick_correction_nM == 2
    assert pipeline.model == "YinfLin"


def test_a_pipeline_survives_being_written_out_and_read_back():
    """The object -> string -> object direction, over the whole sweep grid.

    ``test_combo_strings_round_trip`` in ``test_regression.py`` checks this
    for the combos of one real sweep; this covers the grid without needing
    the data files.
    """
    for flags in itertools.product([True, False], repeat=5):
        for stick in (0, 2, 1.5):
            for model in MODELS:
                pipeline = Pipeline(
                    align_on_smoothed=flags[0], subtract_reference=flags[1],
                    association_begins_at_zero=flags[2], all_merged=flags[3],
                    fit_smoothed=flags[4], stick_correction_nM=stick,
                    model=model)
                assert Pipeline.from_combo_string(
                    pipeline.to_combo_string()) == pipeline


def test_field_order_does_not_matter():
    """Order was never significant, and tightening the parser must not change that.

    Worth pinning because the missing-field check works from a set of what was
    seen; an implementation that instead walked the tokens in order would pass
    every other test here and quietly start rejecting reordered strings.
    """
    tokens = VALID.split()
    reversed_text = " ".join(reversed(tokens))
    assert Pipeline.from_combo_string(reversed_text) == \
        Pipeline.from_combo_string(VALID)


def test_extra_whitespace_between_fields_is_tolerated():
    """``split()`` collapsed runs of whitespace before; it still must.

    Combo strings get wrapped and re-indented when pasted into YAML.
    """
    assert Pipeline.from_combo_string("  " + VALID.replace(" ", "   ") + "  ") == \
        Pipeline.from_combo_string(VALID)
