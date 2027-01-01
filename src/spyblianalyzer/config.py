"""Per-experiment settings, as a file rather than edited code.

Example YAML for a manual CSV analysis::

    name: Nb24_vs_b2m
    time_interpolated_file: raw_data/Time Interpolated Data.csv
    assay_step_file: raw_data/assay_steps.txt
    output_dir: output
    baseline_index: 7
    loading_index: 3
    sensors:
      A1: Nb24
      B1: Ref non specific
    analyte_concentrations_nM: [25, 50, 100, 200, 400]
    keys_to_fit: [Nb24]
    kass_kdiss_guess: [250000, 0.01]
    champion_combos:
      Nb24:
        align_on_smoothed: true
        subtract_reference: false
        association_begins_at_zero: true
        all_merged: false
        fit_smoothed: false
        stick_correction_nM: 2
        model: YinfLin

``champion_combos`` records the pre-processing pipeline chosen after the
sweep. It accepts either the mapping above or the positional combo string the
original used (``"sub-al-smooth:True ... fit-model:YinfLin"``); the two mean
exactly the same thing, and ``spybli pick`` writes the mapping form. They are
also checked against the same rules, by the same parser, so neither form
accepts a value the other refuses.

The inputs come in one of two forms. The one above names the instrument's
time-interpolated CSV and its assay step table, and everything else is typed:
the step indices, the sample in each well, the ladder. The other names the
instrument's own ``.frd`` files instead, as a ``.zip`` or the folder it
unpacks to, and they record all of that::

    name: plate
    octet_export: ../plate.zip
    binder: vhh         # vhh, scfv, or the binder construct's MW in kDa
    analyte_mw_kDa: 11.9
    sensors:            # optional: rename single wells' samples
      A2: binder_1

With ``octet_export`` the two file fields must not be given (one input per
experiment), nor ``baseline_index`` and ``loading_index`` (each run has its
own, read from the files). ``sensors`` and ``analyte_concentrations_nM``
become optional: ``sensors`` renames individual wells, and a ladder that
differs from the one the instrument recorded is reported, not used -- see
:mod:`spyblianalyzer.workflow`. ``binder`` and ``analyte_mw_kDa`` are
required for it (by ``prepare``) and optional for the CSV input, where
without them the diagnostics that need a molecular weight are skipped.

``analyte_concentrations_nM`` is checked here too, by
:func:`check_analyte_concentrations`. ``KD`` is proportional to it, so it is
the most consequential number in the file, and it must be a strictly
increasing ladder of finite positive numbers -- see that function for why the
ordering is part of the method rather than a preference.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from dataclasses import fields as dataclass_fields
from dataclasses import replace as dataclass_replace
from typing import Any

import numpy as np

from .phases import looks_like_reference
from .selection import check_selectors, resolve_samples
from .sweep import Pipeline

__all__ = ["ExperimentConfig", "ChampionCombo", "check_analyte_concentrations",
           "pipeline_fields", "pipeline_from_entry", "pipeline_to_entry",
           "update_champion_combo", "CSV_INPUT_FIELDS", "BINDER_MW_PRESETS_KDA",
           "SPYCATCHER003_MW_KDA", "SPYCATCHER003_MW_UNCERTAINTY_KDA",
           "MOLECULAR_WEIGHT_FIELDS"]

#: Molecular weights of the binder constructs ``binder: vhh`` and
#: ``binder: scfv`` stand for, in kDa, as ``(value, standard uncertainty)``.
#: Both are the SpyBLI construct binder-(G3S)2-SpyTag003, computed from
#: sequence (average isotopic masses): the VHH from Nb24 (PDB 4KDT, 16.71 kDa
#: with the initiator Met), the scFv from PDB 1X9Q with a (G4S)3 linker, and
#: SpyTag003 (RGVPHIVMVDAYKRYK) at 1,932 Da. The uncertainties cover the usual
#: spread of VHH and scFv lengths (CDR3, tags). They are presets, not
#: measurements: when a binder's sequence is known, give its MW as a number.
BINDER_MW_PRESETS_KDA = {"vhh": (16.7, 1.0), "scfv": (28.7, 1.5)}

#: Molecular weight of the lab's SpyCatcher003 as it sits on the sensor, in
#: kDa, with its standard uncertainty. It is the S49C variant, expressed with
#: an N-terminal His-tag that is removed with TEV protease, and labelled on
#: C49 with EZ-Link Maleimide-PEG2-Biotin (525.62 Da; the maleimide adds to
#: the thiol with no leaving group, so the whole reagent counts): 12.78 kDa of
#: protein plus the label is 13.30 kDa.
SPYCATCHER003_MW_KDA = 13.30
SPYCATCHER003_MW_UNCERTAINTY_KDA = 0.1

#: The two fields the loading diagnostics need. Required with
#: ``octet_export`` -- checked in :func:`spyblianalyzer.workflow.prepare`, so
#: that ``spybli assemble`` can read a starting config without them and report
#: them -- and optional for the CSV input.
MOLECULAR_WEIGHT_FIELDS = ("binder", "analyte_mw_kDa")

#: What one ``champion_combos`` entry may be. The string is the positional
#: combo the original recorded, kept working because existing configs are
#: full of it; the mapping is the form written from now on.
ChampionCombo = str | dict[str, Any]


def pipeline_fields() -> tuple[str, ...]:
    """The field names a ``champion_combos`` mapping must use.

    Read off :class:`~spyblianalyzer.sweep.Pipeline` rather than listed here,
    so the config format cannot drift from the object it builds. That is also
    the rule for the format: the keys are Pipeline's attribute names, not a
    second vocabulary to learn.
    """
    return tuple(f.name for f in dataclass_fields(Pipeline))


def _field_kinds() -> dict[str, str]:
    """Each pipeline field's YAML type: ``bool``, ``number`` or ``string``.

    Read off :class:`~spyblianalyzer.sweep.Pipeline`, like
    :func:`pipeline_fields`, so a field added there is type-checked here
    without a second list for anyone to forget. A field of some other type is
    reported as ``"other"`` and left to the value check below.
    """
    kinds = {}
    for f in dataclass_fields(Pipeline):
        if f.type in ("bool", bool) or isinstance(f.default, bool):
            kinds[f.name] = "bool"
        elif (f.type in ("int", "float", int, float)
                or isinstance(f.default, (int, float))):
            kinds[f.name] = "number"
        elif f.type in ("str", str) or isinstance(f.default, str):
            kinds[f.name] = "string"
        else:
            kinds[f.name] = "other"
    return kinds


#: The ``combo string field <tag>: `` that :mod:`spyblianalyzer.sweep` puts in
#: front of its parse errors. Dropped so the message can name the mapping's
#: own field instead of the combo string's tag for it; if that wording ever
#: changes the whole message is kept, which reads worse but is never wrong.
_COMBO_TAG_PREFIX = re.compile(r"^combo string field \S+:\s*")


def _check_type(where: str, name: str, kind: str, value: Any) -> None:
    """Refuse a value of the wrong Python type for ``name``.

    This is the one part of the mapping form's validation that cannot be
    borrowed from the combo string: a combo string is text, so "is this a
    number or a number in quotes?" is a question that only exists here. It
    also has to run first, because ``model: null`` reaches the parser printed
    as ``None`` and would be read as the model *named* "None", which means
    something quite different -- plot this trace without fitting it.

    Every rule about what a value may *be* comes from :func:`_checked_value`.
    """
    if kind == "bool":
        if isinstance(value, bool):
            return
        raise ValueError(
            "%s: %s must be a YAML boolean (true or false), not %r. A "
            "quoted boolean is a string, and every non-empty string is "
            "true -- which is the mistake this form exists to catch."
            % (where, name, value))
    if kind == "number":
        if isinstance(value, bool):
            raise ValueError(
                "%s: %s must be a number of nM, not the boolean %r. It is "
                "subtracted from every nominal concentration; write 0 for no "
                "correction." % (where, name, value))
        if isinstance(value, (int, float)):
            return
        if isinstance(value, str):
            raise ValueError(
                "%s: %s must be a YAML number, not the string %r. A quoted "
                "number stays a string and reaches the arithmetic as one; "
                "write %s without the quotes." % (where, name, value, value))
        if value is None:
            raise ValueError(
                "%s: %s must be a number of nM, not null. A YAML field left "
                "empty reads as null, which is not the same as no correction: "
                "write 0 for that." % (where, name))
        raise ValueError(
            "%s: %s must be a number of nM, not %s (%r)."
            % (where, name, type(value).__name__, value))
    if kind == "string":
        if isinstance(value, str):
            return
        if value is None:
            raise ValueError(
                "%s: %s must be a model name, not null. The model called "
                "\"None\" is a real choice here -- it plots the trace without "
                "fitting it -- but it is that name in quotes, not YAML null, "
                "which means nothing was written on the line at all."
                % (where, name))
        raise ValueError(
            "%s: %s must be a model name, not %s (%r)."
            % (where, name, type(value).__name__, value))


def _checked_value(where: str, name: str, value: Any) -> Any:
    """One mapping value, put through the combo string's own parser.

    Which values a pipeline field may take is defined once in this package, by
    the parsers in :mod:`spyblianalyzer.sweep` that read combo strings out of
    results tables. Restating those rules here would give the two recorded
    forms of a champion combo two definitions of "a valid sticking
    correction" and "a known model" -- which is exactly how they had already
    come apart: the mapping form, the recommended one, checked nothing but its
    booleans, so ``stick_correction_nM: nan`` loaded without complaint.

    So the value is printed into a combo string with every other field left at
    its default, and that string is parsed. Whatever the parser accepts the
    mapping form accepts; whatever it refuses is refused here with the same
    explanation, re-addressed to the sample and the field it came from. The
    value used is the one the parser produced, so the two forms cannot even
    disagree about the resulting number.
    """
    printed = "%s" % (value,)
    if any(character.isspace() for character in printed):
        raise ValueError(
            "%s: %s: %r contains whitespace, and no pipeline value may -- the "
            "combo string form separates its fields with spaces."
            % (where, name, value))
    probe = dataclass_replace(Pipeline(), **{name: value})
    try:
        parsed = Pipeline.from_combo_string(probe.to_combo_string())
    except ValueError as exc:
        detail = _COMBO_TAG_PREFIX.sub("", str(exc))
        raise ValueError("%s: %s: %s" % (where, name, detail)) from exc
    return getattr(parsed, name)


def pipeline_from_entry(entry: ChampionCombo, sample: str = "") -> Pipeline:
    """Build a :class:`Pipeline` from either recorded form of a champion combo.

    Both forms must produce the same pipeline, and must accept the same
    values: the mapping is a notation change, not a second dialect with its
    own idea of what a valid setting is. What it does change is that the
    fields are named rather than positional and that YAML types them, so
    ``subtract_reference: false`` arrives as a ``bool`` and never has to be
    read out of text -- and that the entry no longer has to be transcribed by
    hand, in the right order, before it can be checked at all.

    Values are checked in two steps. Their Python type is checked here, since
    that question exists only in the mapping form; everything else is handed
    to the combo string's parser by :func:`_checked_value`, so there is one
    table of accepted concentrations and model names rather than two.
    """
    where = "champion_combos[%r]" % sample if sample else "champion_combos entry"
    if isinstance(entry, str):
        return Pipeline.from_combo_string(entry)
    if not isinstance(entry, Mapping):
        raise TypeError("%s must be a combo string or a mapping of pipeline "
                        "fields, not %s" % (where, type(entry).__name__))

    known = pipeline_fields()
    unknown = sorted(str(key) for key in entry if key not in known)
    if unknown:
        raise ValueError("%s: unknown pipeline field(s) %s; the fields are %s"
                         % (where, unknown, list(known)))
    missing = [name for name in known if name not in entry]
    if missing:
        raise ValueError(
            "%s: missing pipeline field(s) %s; the mapping form spells out all "
            "%d, so the recorded pipeline can be read without knowing which "
            "defaults applied" % (where, missing, len(known)))

    kinds = _field_kinds()
    values = {}
    for name in known:
        _check_type(where, name, kinds[name], entry[name])
        values[name] = _checked_value(where, name, entry[name])
    return Pipeline(**values)


def pipeline_to_entry(pipeline: Pipeline) -> dict[str, Any]:
    """A pipeline as the mapping written into a config.

    Checked on the way out as well as on the way in. A :class:`Pipeline` is a
    plain dataclass and can be built by hand holding a value the loader
    refuses -- ``Pipeline(stick_correction_nM=float("nan"))`` constructs
    happily -- and writing that into a file would produce a config this
    package can no longer read. Validating here makes whatever
    :meth:`ExperimentConfig.to_yaml` and :func:`update_champion_combo` write
    loadable by construction rather than by inspection.
    """
    entry = {name: getattr(pipeline, name) for name in pipeline_fields()}
    pipeline_from_entry(entry)
    return entry


#: The config field :func:`check_analyte_concentrations` reports on. Named
#: once so every message spells it exactly as the YAML key does.
_CONCENTRATIONS = "analyte_concentrations_nM"

#: The fields the CSV input requires, and an ``octet_export`` makes optional.
CSV_INPUT_FIELDS = ("time_interpolated_file", "assay_step_file", "baseline_index",
                    "sensors", _CONCENTRATIONS)


def check_analyte_concentrations(values: Any, where: str = _CONCENTRATIONS) -> None:
    """Check the nominal nM ladder in acquisition order without sorting it.

    Each association starts with material left from the previous dose.
    The manual pipeline checks the adjusted concentrations separately.
    """
    if (isinstance(values, (str, bytes)) or isinstance(values, Mapping)
            or not hasattr(values, "__len__") or not hasattr(values, "__getitem__")):
        raise TypeError(
            "%s must be a list of concentrations in nM, one per association and "
            "in order, not %s (%r)." % (where, type(values).__name__, values))
    values = list(values)    # by position: a pandas Series may carry any index

    if len(values) == 0:
        raise ValueError(
            "%s is empty. It must give the analyte concentration of every "
            "association in the experiment, in nM and in order; an experiment "
            "with no concentrations has nothing to fit against. Left to run, "
            "this fails several steps later as \"min() iterable argument is "
            "empty\" from inside the sticking correction, which names neither "
            "this field nor the config it is in." % where)

    for index in range(len(values)):
        value = values[index]
        if isinstance(value, np.generic):   # a number numpy computed is a number
            value = value.item()
        at = "%s[%d]" % (where, index)
        if isinstance(value, bool):
            raise ValueError(
                "%s must be a number of nM, not the boolean %r. YAML's true "
                "and false are numbers to Python -- 1 and 0 -- so this would "
                "be fitted as a 1 nM or, worse, a 0 nM association."
                % (at, value))
        if isinstance(value, str):
            raise ValueError(
                "%s must be a YAML number, not the string %r. A quoted number "
                "stays a string, and here nothing complains: the fit converts "
                "the whole list with numpy, so a list of quoted numbers is "
                "accepted in silence and returns the same answer -- until one "
                "entry is not convertible, or the quotes hide that the ladder "
                "is out of order. Write %s without the quotes. This is the "
                "rule champion_combos already applies to a quoted number in "
                "the same file." % (at, value, value))
        if value is None:
            raise ValueError(
                "%s must be a number of nM, not null. A list entry left empty "
                "reads as null, and there is no default concentration to fall "
                "back on: write the concentration that association actually "
                "used." % at)
        if not isinstance(value, (int, float)):
            raise ValueError(
                "%s must be a number of nM, not %s (%r)."
                % (at, type(value).__name__, value))
        if not math.isfinite(value):
            raise ValueError(
                "%s is %r, and nan, inf and -inf are not concentrations. "
                "Python reads all three as numbers, so nothing downstream "
                "raises: an inf leaves the solver on its initial guesses and "
                "reports their ratio as the KD, and a nan makes every "
                "comparison in the fit False and returns R2 = nan. Both come "
                "back formatted exactly like a measured result." % (at, value))
        if value <= 0:
            raise ValueError(
                "%s is %r, and a concentration must be greater than zero. Zero "
                "or below is not a weak association but an absent one: on the "
                "worked example it leaves the solver where it started, so the "
                "reported KD is exactly kdiss_guess/kass_guess -- 4.000e-08 "
                "with the default guesses -- at R2 = -7.9e11, and the only "
                "sign of it is a \"did not converge, singular\" flag that "
                "reads like a complaint about the trace." % (at, value))

    for index in range(1, len(values)):
        previous, current = values[index - 1], values[index]
        if current == previous:
            raise ValueError(
                "%s[%d] is %r, the same as %s[%d]: %s must be strictly "
                "increasing. A repeated concentration adds nothing -- two "
                "associations at one concentration constrain the fit no better "
                "than one does -- and it flattens that step of the titration, "
                "so it is almost always a typo for the concentration actually "
                "used." % (where, index, current, where, index - 1, where))
        if current < previous:
            raise ValueError(
                "%s[%d] is %r, below %s[%d] (%r): %s must be strictly "
                "increasing. That is a rule of the method, not a preference of "
                "this software. Single-cycle kinetics raises the analyte "
                "concentration at each association without washing the sensor "
                "out in between, so each association starts from what the "
                "previous one left bound and the ascending ladder is the "
                "premise of the experiment; the kinetic models assume it too, "
                "and simulate_partial_dissociation constrains each "
                "dissociation plateau to be at least the previous one. A "
                "descending or shuffled list means either this ladder or the "
                "associations in the data are in the wrong order, and which "
                "one it is cannot be decided here. Left to run it fits and "
                "reports a KD, flagged only \"R2 below\", which points the "
                "reader at the data rather than at this line."
                % (where, index, current, where, index - 1, previous, where))


def _is_number(value: Any) -> bool:
    """A real number, and not a boolean or a quoted number."""
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool))


def _check_guesses(kass_kdiss_guess: Any, Rmax_guess: Any) -> None:
    """Refuse starting guesses the fit cannot start from.

    ``kass_kdiss_guess`` is two rates and ``Rmax_guess`` a signal, each
    positive by definition. A zero, negative, nan or quoted guess did not
    raise: the solver started from it, and a fit that never moved came back
    formatted like one that converged.
    """
    if (isinstance(kass_kdiss_guess, (str, bytes, Mapping))
            or not hasattr(kass_kdiss_guess, "__len__") or len(kass_kdiss_guess) != 2
            or not all(_is_number(v) and math.isfinite(v) and v > 0
                       for v in kass_kdiss_guess)):
        raise ValueError(
            "kass_kdiss_guess must be two finite positive numbers, the starting kass "
            "(1/Ms) and kdiss (1/s) -- [250000, 0.01] for instance -- not %r."
            % (kass_kdiss_guess,))
    if Rmax_guess is not None and not (_is_number(Rmax_guess) and math.isfinite(Rmax_guess)
                                       and Rmax_guess > 0):
        raise ValueError(
            "Rmax_guess must be a finite positive number (nm), or left out to start "
            "from 1.2 times the largest signal, not %r." % (Rmax_guess,))


#: Above this a molecular weight "in kDa" is almost certainly in Da (an IgM
#: pentamer is about 970 kDa).
MAX_MW_KDA = 2000.0


def _check_smoothing(window_length: Any, polyorder: Any) -> None:
    """Refuse a Savitzky-Golay window or order the smoothing cannot use."""
    for name, value in (("smoothing_window_length", window_length),
                        ("smoothing_polyorder", polyorder)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("%s must be a whole number without quotes, not %r."
                            % (name, value))
    if polyorder < 0 or window_length <= polyorder:
        raise ValueError(
            "smoothing_window_length (%d) must be larger than smoothing_polyorder (%d), "
            "and the order 0 or more; the defaults are 111 and 2."
            % (window_length, polyorder))


def _check_molecular_weights(binder: Any, analyte_mw_kDa: Any) -> None:
    """Refuse a ``binder`` or ``analyte_mw_kDa`` that is not a molecular weight.

    Both may be absent here; whether they are required depends on the input
    and is decided in :func:`spyblianalyzer.workflow.prepare`. A quoted number
    is refused rather than converted, as everywhere else in the config.
    """
    if binder is not None:
        known = isinstance(binder, str) and binder.strip().lower() in BINDER_MW_PRESETS_KDA
        number = _is_number(binder) and math.isfinite(binder) and 0 < binder <= MAX_MW_KDA
        if not (known or number):
            raise ValueError(
                "binder must be vhh, scfv, or the binder construct's molecular weight "
                "in kDa as a positive number up to %g (binder: 17.5), not %r. vhh and scfv "
                "stand "
                "for %s." % (MAX_MW_KDA, binder, ", ".join(
                    "%s %g +/- %g kDa" % (name, *mw)
                    for name, mw in BINDER_MW_PRESETS_KDA.items())))
    if analyte_mw_kDa is not None and not (
            _is_number(analyte_mw_kDa) and math.isfinite(analyte_mw_kDa)
            and 0 < analyte_mw_kDa <= MAX_MW_KDA):
        raise ValueError(
            "analyte_mw_kDa must be the analyte's molecular weight in kDa, a positive "
            "number up to %g without quotes (analyte_mw_kDa: 11.9), not %r."
            % (MAX_MW_KDA, analyte_mw_kDa))


@dataclass
class ExperimentConfig:
    """Everything that varies between experiments."""

    name: str

    #: The instrument's own export, a ``.zip`` or its folder of ``.frd``
    #: files, instead of the two CSV-path files below. With it, the step
    #: indices, the samples and the ladder are read from the files.
    octet_export: str | None = None

    #: One FRD analyte per analysis. None keeps the legacy whole-export path.
    analyte: str | None = None
    #: Sensor -> reference sensor. A None value skips subtraction for that sensor.
    reference_assignments: dict[str, str | None] | None = None
    #: Measurement identities used to check saved assignments against the export.
    reference_sources: dict[str, dict] = field(default_factory=dict)
    #: Screening records how each reference was chosen, including unmatched samples.
    reference_origins: dict[str, str] = field(default_factory=dict, kw_only=True)

    #: The CSV input: required unless ``octet_export`` is given.
    time_interpolated_file: str | None = None
    assay_step_file: str | None = None

    #: Index of the baseline step immediately before the first association,
    #: read off the overview plot. CSV input only.
    baseline_index: int | None = None

    #: Sensor position to sample name, e.g. ``{"A1": "Nb24"}``. Optional for FRD.
    #: By default, ref, reference and ntc mark references as separate words.
    sensors: dict[str, str] | None = None

    #: Analyte concentration of each association, in order, in nM. With
    #: ``octet_export`` optional: the instrument's record is used, and a
    #: ladder given here that differs from it is reported.
    analyte_concentrations_nM: list[float] | None = None

    output_dir: str = "output"

    #: Index of the step where the binder is loaded; ``None`` skips the
    #: loading analysis. CSV input only.
    loading_index: int | None = None

    #: Wells or sample names to fit. ``None`` fits every non-reference sensor.
    keys_to_fit: list[str] | None = None

    #: Explicit reference wells or sample names after sensors renaming.
    #: None retains name-based detection; [] explicitly disables references.
    references: list[str] | None = None

    #: The binder construct: ``vhh``, ``scfv`` (see
    #: :data:`BINDER_MW_PRESETS_KDA`) or its molecular weight in kDa. With the
    #: analyte's, it turns the loading amounts into an occupancy and a bound on
    #: the kinetic Rmax. Required with ``octet_export``; optional otherwise.
    binder: str | float | None = None

    #: The analyte's molecular weight in kDa. Required with ``octet_export``;
    #: optional otherwise.
    analyte_mw_kDa: float | None = None

    #: Starting values for ``kass`` (1/Ms) and ``kdiss`` (1/s). Poor guesses
    #: are the usual cause of a whole sweep fitting badly.
    kass_kdiss_guess: list[float] = field(default_factory=lambda: [250000.0, 0.01])

    Rmax_guess: float | None = None

    # Automatic screening uses the net response. Legacy pipelines filter individual sensors.
    screening_smoothing: bool = True
    screening_window_points: int = 11
    smoothing_window_length: int = 111
    smoothing_polyorder: int = 2

    #: Per-sample pipelines for manual analysis or a saved review.
    #: Accepts a Pipeline mapping (written by ``spybli pick``) or a combo string.
    champion_combos: dict[str, ChampionCombo] = field(default_factory=dict)

    #: Display names for the final figure, keyed by sample name.
    pretty_labels: dict[str, str] = field(default_factory=dict)

    notes: str = ""

    #: Only full corrects well changes. Neither mode joins steps during fitting.
    inter_step_correction: str = "off"
    #: Operator-confirmed matrix matches: overview run -> step -> seconds.
    inter_step_transient_windows_s: dict[str, dict[int, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the input form and ``analyte_concentrations_nM``, however built.

        Here rather than in :meth:`from_dict`, which is where
        :meth:`_check_champion_combos` runs, because this field has no second
        chance. A bad champion combo that reaches a config built in Python is
        still caught by :meth:`champion_pipeline` before it is used; a bad
        concentration is used, and returns a number. The notebook and the tests
        build an :class:`ExperimentConfig` directly, so the check has to be on
        the constructor to cover both ways in.

        Exactly one input form: without ``octet_export`` every field of
        :data:`CSV_INPUT_FIELDS` is required, as it always was; with it, the
        two file fields and the step indices are refused -- they would be a
        second, hand-typed account of what the ``.frd`` files record -- and a
        ladder is checked only when one is given.

        The starting guesses are checked for both forms
        (:func:`_check_guesses`). ``keys_to_fit`` is checked against the
        ``sensors:`` names for the CSV input only: with an export the names are
        in the files, and ``prepare`` checks it there.
        """
        if (not isinstance(self.inter_step_correction, str)
                or self.inter_step_correction not in ("off", "full")):
            raise ValueError(
                'inter_step_correction: use "off" (quoted in YAML) or full')
        windows = self.inter_step_transient_windows_s
        if not isinstance(windows, Mapping):
            raise ValueError("inter_step_transient_windows_s: expected a mapping of run1, run2, ... to steps")
        for run, steps in windows.items():
            if (not isinstance(run, str) or not re.fullmatch(r"run[1-9]\d*", run)
                    or not isinstance(steps, Mapping)):
                raise ValueError("inter_step_transient_windows_s: use run1, run2, ... with step mappings")
            for step, seconds in steps.items():
                if (type(step) is not int or step < 1 or type(seconds) not in (int, float)
                        or not math.isfinite(seconds) or seconds <= 0):
                    raise ValueError(
                        f"inter_step_transient_windows_s: {run} needs positive step numbers "
                        "and finite positive durations in seconds")
        _check_guesses(self.kass_kdiss_guess, self.Rmax_guess)
        _check_molecular_weights(self.binder, self.analyte_mw_kDa)
        if self.sensors is not None and not isinstance(self.sensors, Mapping):
            raise TypeError(
                "sensors: must map each well to its sample name, one per line "
                "(A1: Nb24), not a %s." % type(self.sensors).__name__)
        for well, name in (self.sensors or {}).items():
            if name is None or (isinstance(name, str) and not name.strip()):
                raise TypeError(
                    "sensors: %s has no sample name. Write it after the colon, or "
                    "remove the line." % well)
            if not isinstance(name, str):
                raise TypeError(
                    "sensors: %s is %r, a %s. A sample name is text: quote it in the "
                    "YAML ('%s') if it is meant to be a number." % (
                        well, name, type(name).__name__, name))
        if isinstance(self.keys_to_fit, str):
            raise TypeError("keys_to_fit must be a list of sample names, one per line "
                            "(- %s), not the text %r." % (self.keys_to_fit, self.keys_to_fit))
        check_selectors(self.references, "references")
        check_selectors(self.keys_to_fit, "keys_to_fit")
        if self.analyte is not None and (not isinstance(self.analyte, str)
                                        or not self.analyte.strip()):
            raise ValueError("analyte: use a name from the FRD analyte list")
        if self.reference_assignments is not None:
            if self.analyte is None:
                raise ValueError("reference_assignments requires a selected FRD analyte")
            if not isinstance(self.reference_assignments, Mapping):
                raise TypeError("reference_assignments: use {sensor: reference_sensor or null}")
            for sensor, reference in self.reference_assignments.items():
                if (not isinstance(sensor, str) or not sensor
                        or (reference is not None and (not isinstance(reference, str) or not reference))):
                    raise TypeError("reference_assignments: sensor IDs must be strings; use null for no reference")
        if not isinstance(self.reference_sources, Mapping):
            raise TypeError("reference_sources: expected saved measurement identities")
        if not isinstance(self.reference_origins, Mapping):
            raise TypeError("reference_origins: expected a source label per sensor")
        _check_smoothing(self.smoothing_window_length, self.smoothing_polyorder)
        if not isinstance(self.screening_smoothing, bool):
            raise ValueError("screening_smoothing must be true or false")
        n = self.screening_window_points
        if type(n) is not int or n < 5 or n % 2 == 0:
            raise ValueError("screening_window_points must be an odd integer of at least 5")
        if self.octet_export is None:
            if self.analyte is not None or self.reference_assignments is not None:
                raise ValueError("analyte and reference_assignments require FRD input (octet_export)")
            missing = [name for name in CSV_INPUT_FIELDS if getattr(self, name) is None]
            if missing:
                raise TypeError(
                    "the config is missing %s. Without octet_export these are "
                    "required: %s. Or name the instrument's .frd export with "
                    "octet_export instead, which records them."
                    % (", ".join(missing), ", ".join(CSV_INPUT_FIELDS)))
            check_analyte_concentrations(self.analyte_concentrations_nM)
            self._check_keys_to_fit()
            if self.references is not None:
                refs = resolve_samples(self.references, self.sensors, "references")
                if len(refs) > 1:
                    raise ValueError("references: specify at most one reference for the CSV input")
            return

        both = ["%s (%r)" % (name, getattr(self, name))
                for name in ("time_interpolated_file", "assay_step_file")
                if getattr(self, name) is not None]
        if both:
            raise ValueError(
                "the config gives two inputs: octet_export (%r) and %s. An "
                "experiment is read from one or the other -- the .frd export, or "
                "the time-interpolated CSV with its assay step table. Remove "
                "whichever this experiment should not use."
                % (self.octet_export, " and ".join(both)))
        indices = [name for name in ("baseline_index", "loading_index")
                   if getattr(self, name) is not None]
        if indices:
            raise ValueError(
                "the config gives %s together with octet_export. With a .frd "
                "export each run has its own step indices, read from the files "
                "(spybli assemble reports them), so a single hand-typed index "
                "would be a second account of the same thing. Remove %s."
                % (" and ".join(indices), "it" if len(indices) == 1 else "them"))
        if self.analyte_concentrations_nM is not None:
            check_analyte_concentrations(self.analyte_concentrations_nM)

    def _check_keys_to_fit(self) -> None:
        """Validate well positions or sample names in ``keys_to_fit``.

        A typo there used to surface only at the end, after the sweep, as a
        sample with no pipeline -- or, with a pipeline recorded under the same
        typo, not at all. The names are both in this file, so this is checked
        when the file is read.
        """
        if self.keys_to_fit is None:
            return
        known = list(self.sensors.values())
        unknown = [name for name in self.keys_to_fit
                   if name not in known and name not in self.sensors]
        if unknown:
            raise ValueError(
                "the config's keys_to_fit names %s, which %s not a sample name under "
                "sensors:. The samples named there are %s. Correct the name in "
                "keys_to_fit, or add the well to sensors:."
                % (", ".join(repr(name) for name in unknown),
                   "is" if len(unknown) == 1 else "are",
                   ", ".join(repr(name) for name in known)))
        resolve_samples(self.keys_to_fit, self.sensors, "keys_to_fit")

    def champion_pipeline(self, sample: str) -> Pipeline:
        """The pipeline chosen for one sample, from whichever form it is in."""
        if sample not in self.champion_combos:
            raise KeyError("no champion_combos entry for %r; this config names "
                           "%s" % (sample, sorted(self.champion_combos)))
        pipeline = pipeline_from_entry(self.champion_combos[sample], sample)
        if self.inter_step_correction == "full":
            return dataclass_replace(pipeline, all_merged=False, association_begins_at_zero=False)
        return dataclass_replace(pipeline, all_merged=False)

    @property
    def reference_sensors(self) -> list[str]:
        """Resolve explicit references first, otherwise detect them by sample name."""
        if self.references is not None:
            return resolve_samples(self.references, self.sensors or {}, "references")
        return [name for name in (self.sensors or {}).values()
                if looks_like_reference(name)]

    @property
    def fit_targets(self) -> list[str]:
        """CSV sample names to fit. FRD targets are resolved against the export in prepare()."""
        if self.keys_to_fit is not None:
            if self.octet_export is not None:
                return list(self.keys_to_fit)  # resolved against FRD wells by prepare()
            return resolve_samples(self.keys_to_fit, self.sensors, "keys_to_fit")
        references = set(self.reference_sensors)
        return [name for name in (self.sensors or {}).values() if name not in references]

    @property
    def binder_mw_kDa(self) -> tuple[float, float] | None:
        """``(MW, standard uncertainty)`` of the binder construct in kDa, or None.

        A preset carries its spread (:data:`BINDER_MW_PRESETS_KDA`); a number
        written in the config is taken as known exactly, uncertainty 0.
        """
        if self.binder is None:
            return None
        if isinstance(self.binder, str):
            return BINDER_MW_PRESETS_KDA[self.binder.strip().lower()]
        return float(self.binder), 0.0

    def missing_molecular_weights(self) -> str | None:
        """Why an Octet export cannot be analysed with this config, or None.

        Checked by :func:`spyblianalyzer.workflow.prepare` rather than when the
        config is read, so that ``spybli assemble`` can read its own starting
        config and report the two fields as a stop.
        """
        missing = [name for name in MOLECULAR_WEIGHT_FIELDS if getattr(self, name) is None]
        if self.octet_export is None or not missing:
            return None
        return ("the config does not give %s, which an Octet export needs for its loading "
                "diagnostics (the occupancy and the bound on each kinetic Rmax). Add, for "
                "instance:\n"
                "  binder: vhh            # vhh, scfv, or the binder construct's MW in kDa\n"
                "  analyte_mw_kDa: 11.9   # the analyte's MW in kDa"
                % " and ".join(missing))

    def resolve(self, path: str) -> str:
        """Resolve a path relative to the config file's directory."""
        base = getattr(self, "_base_dir", "")
        return os.path.join(base, path) if base and not os.path.isabs(path) else path

    @property
    def yaml_path(self) -> str | None:
        """The YAML this config was loaded from, if any."""
        return getattr(self, "_yaml_path", None)

    @property
    def octet_export_path(self) -> str | None:
        return None if self.octet_export is None else self.resolve(self.octet_export)

    @property
    def raw_data_path(self) -> str:
        return self.resolve(self.time_interpolated_file)

    @property
    def assay_step_path(self) -> str:
        return self.resolve(self.assay_step_file)

    @property
    def output_path(self) -> str:
        path = self.resolve(self.output_dir)
        return (os.path.join(path, "inter_step_full")
                if self.inter_step_correction == "full" else path)

    def output_file(self, filename: str) -> str:
        """Path inside the output directory, creating it if needed."""
        path = os.path.join(self.output_path, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: str = "") -> ExperimentConfig:
        legacy = "inter_step_sharp_jump_threshold_nm"
        if legacy in data:
            data = dict(data)
            if data.pop(legacy) is not None:
                warnings.warn(f"{legacy} is obsolete and ignored. Remove it from the YAML. "
                              "Full mode now compares each boundary with local variation.", stacklevel=2)
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError("unknown config keys: %s" % sorted(unknown))
        config = cls(**{k: v for k, v in data.items()})
        object.__setattr__(config, "_base_dir", base_dir)
        config._check_champion_combos()
        return config

    def _check_champion_combos(self) -> None:
        """Parse every recorded combo now, so a bad entry is a load error.

        :meth:`champion_pipeline` would catch it later, but later is after the
        raw data has been read and possibly a sweep re-run, and by then
        nothing on screen connects the message to the line of YAML that is
        wrong. The whole file is checked when it is read, including the
        entries for samples this particular run is not going to fit.
        """
        if not isinstance(self.champion_combos, Mapping):
            raise TypeError(
                "champion_combos must be a mapping of sample name to pipeline, "
                "not %s" % type(self.champion_combos).__name__)
        for sample, entry in self.champion_combos.items():
            pipeline_from_entry(entry, sample)

    @classmethod
    def from_yaml(cls, path: str) -> ExperimentConfig:
        """Load a config, resolving its relative paths against its own location."""
        import yaml
        with open(path) as handle:
            data = yaml.safe_load(handle)
        config = cls.from_dict(data, base_dir=os.path.dirname(os.path.abspath(path)))
        object.__setattr__(config, "_yaml_path", os.path.abspath(path))
        return config

    def updated(self, **changes) -> ExperimentConfig:
        """Return a checked copy, keeping paths relative to the original YAML."""
        config = dataclass_replace(self, **changes)
        for key in ("_base_dir", "_yaml_path", "_setting_changes"):
            if hasattr(self, key):
                object.__setattr__(config, key, getattr(self, key))
        config._check_champion_combos()
        return config

    def to_yaml(self, path: str) -> None:
        """Write the config out, champion combos in the mapping form.

        Combos loaded as strings are written back as mappings: the two are
        the same pipeline, and new files should carry the form the parser can
        check. Use :func:`update_champion_combo` instead when an existing
        file's comments matter -- this rewrites the whole file and PyYAML
        keeps no comments.
        """
        import yaml
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        data["champion_combos"] = {
            sample: pipeline_to_entry(pipeline_from_entry(entry, sample))
            for sample, entry in self.champion_combos.items()}
        with open(path, "w") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=False)


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_blank(line: str) -> bool:
    return not line.strip()


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def _key_of(line: str) -> str:
    """The mapping key a line opens, unquoted; "" if it opens none."""
    head, sep, _ = line.partition(":")
    if not sep:
        return ""
    head = head.strip()
    if len(head) >= 2 and head[0] == head[-1] and head[0] in "\'\"":
        head = head[1:-1]
    return head


def _render_entry(sample: str, pipeline: Pipeline, indent: int) -> list[str]:
    import yaml
    text = yaml.safe_dump({sample: pipeline_to_entry(pipeline)},
                          sort_keys=False, default_flow_style=False)
    pad = " " * indent
    return [pad + line if line.strip() else line
            for line in text.splitlines(keepends=True)]


def _splice_entry(lines: list[str], sample: str, pipeline: Pipeline,
                  indent: int) -> list[str]:
    """Return ``lines`` with ``sample``'s champion_combos entry rewritten."""
    lines = list(lines)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"

    header = re.compile(r"^champion_combos\s*:(?P<rest>.*)$")
    start = None
    for index, line in enumerate(lines):
        match = header.match(line)
        if match:
            start = index
            rest = match.group("rest").strip()
            break

    if start is None:
        return lines + ["\nchampion_combos:\n"] + _render_entry(sample, pipeline, indent)
    if rest == "{}":
        lines[start] = "champion_combos:\n"
    elif rest and not rest.startswith("#"):
        raise ValueError("champion_combos is written inline (%r); record the "
                         "pipeline by hand" % rest)

    end = len(lines)
    last_content = start
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if _is_blank(line) or _is_comment(line):
            continue
        if _indent_of(line) == 0:
            end = index
            break
        last_content = index

    body = [i for i in range(start + 1, end)
            if not _is_blank(lines[i]) and not _is_comment(lines[i])]
    entry_indent = _indent_of(lines[body[0]]) if body else indent

    for index in body:
        if _indent_of(lines[index]) != entry_indent:
            continue
        if _key_of(lines[index]) != sample:
            continue
        stop = index + 1
        while stop < end and not _is_blank(lines[stop]) \
                and _indent_of(lines[stop]) > entry_indent:
            stop += 1
        return (lines[:index] + _render_entry(sample, pipeline, entry_indent)
                + lines[stop:])

    at = last_content + 1
    return lines[:at] + _render_entry(sample, pipeline, entry_indent) + lines[at:]


def update_champion_combo(path: str, sample: str, pipeline: Pipeline,
                          indent: int = 2) -> None:
    """Record ``pipeline`` for ``sample`` in an existing config file, in place.

    The file is edited as text rather than parsed and dumped again, because a
    PyYAML round trip drops every comment -- and in these configs the comments
    are where the reasoning for this very choice is written down. Only the
    lines of the entry being replaced are rewritten; everything else, comments
    included, is left byte for byte.

    The one thing that cannot survive is a comment *inside* the replaced
    entry's own lines, since those lines are what gets rewritten. To make that
    safe rather than silent, the edited text is parsed and compared against
    the original before anything is written: if the edit would have changed
    anything but this one entry, the file is left alone and the pipeline is
    reported for recording by hand.
    """
    import yaml
    with open(path) as handle:
        original = handle.read()
    before = yaml.safe_load(original) or {}
    if not isinstance(before, Mapping):
        raise ValueError("%s does not contain a YAML mapping" % path)

    updated = "".join(_splice_entry(original.splitlines(keepends=True),
                                    sample, pipeline, indent))

    expected = dict(before)
    combos = dict(before.get("champion_combos") or {})
    combos[sample] = pipeline_to_entry(pipeline)
    expected["champion_combos"] = combos

    after = yaml.safe_load(updated) or {}
    if after != expected:
        raise ValueError(
            "editing %s in place would have changed more than the %r entry, so "
            "nothing was written. Record it by hand under champion_combos:\n%s"
            % (path, sample, "".join(_render_entry(sample, pipeline, indent))))

    with open(path, "w") as handle:
        handle.write(updated)
