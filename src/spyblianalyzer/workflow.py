"""Prepare CSV or Octet FRD data and run a manually configured analysis.

:func:`prepare` builds aligned series for both the manual workflow and the
automatic screen. CSV input uses the configured step indices. FRD input
supplies the steps and concentrations per run. A sensor's loading and
kinetic traces can come from different runs.

For manual analysis, inspect :func:`run_sweep` results and record the
selected pipelines in ``champion_combos`` before calling :func:`finalise``.
The notebook uses :func:`spyblianalyzer.screening.run` for automatic selection.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from datetime import datetime
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from . import io, loading, loading_ranking, octet, phases, plotting
from .analysis import (
    FINAL_DIAGNOSTIC_COLUMNS,
    RESULT_COLUMNS,
    ConcentrationSeriesFit,
    fit_concentration_series,
)
from .config import ExperimentConfig
from .phases import PhaseSeries
from .references import (
    confirm_references,
    no_reference_status,
    review_references,
    table_config,
    validate_sources,
)
from .selection import resolve_samples
from .sweep import SweepResult, apply_pipeline, sweep

__all__ = ["PreparedExperiment", "PreparedRun", "WellSource", "prepare",
           "review_references", "confirm_references",
           "plot_overviews", "run_sweep", "finalise",
           "write_final_tables", "verdicts", "analyse_loading", "rank_loading",
           "loading_amounts", "rmax_plausibility",
           "FINGERPRINT_FILE_SUFFIX", "FINGERPRINT_FORMAT",
           "NON_FITTING_CONFIG_FIELDS", "fitting_config_fields",
           "input_fingerprint", "fingerprint_path", "write_input_fingerprint",
           "read_input_fingerprint", "fingerprint_differences"]


@dataclass
class PreparedRun:
    """One acquisition's two tables, cut into phases once.

    The CSV input is one of these; an Octet export is one per run a used well
    needs (see :class:`spyblianalyzer.octet.Run`).
    """

    label: str
    raw_data: pd.DataFrame
    assay_steps: pd.DataFrame
    by_phase: Mapping
    by_sensor: Mapping
    start: str = ""
    #: Well -> sample name, for every well of the run that has a sample.
    sensor_names: dict[str, str] = field(default_factory=dict)
    #: Present only when this run also has a transient-corrected view.
    boundary_by_sensor: Mapping | None = None
    instrument_by_sensor: Mapping | None = None


@dataclass
class WellSource:
    """Where one sample's traces come from: its well, runs and step indices."""

    well: str
    kinetic_run: PreparedRun
    baseline_index: int
    loading_run: PreparedRun | None = None
    loading_index: int | None = None


@dataclass
class PreparedExperiment:
    """An experiment read in, split into phases and baseline-aligned.

    ``raw_data``, ``assay_steps``, ``by_phase`` and ``by_sensor`` are the CSV
    input's single run, and ``None`` for an Octet export, whose runs are in
    ``runs``. ``runs`` and ``wells`` are filled in from the CSV fields and the
    config when not given, so the CSV input is simply the one-run case and a
    PreparedExperiment built by hand still works.
    """

    config: ExperimentConfig
    raw_data: pd.DataFrame | None
    assay_steps: pd.DataFrame | None
    by_phase: Mapping | None
    by_sensor: Mapping | None
    sensors: dict[str, PhaseSeries]
    smoothed: dict[str, PhaseSeries]
    reference_map: dict[str, str]
    runs: list[PreparedRun] | None = None
    #: Sample name -> where it was measured, in plate (or config) order.
    wells: dict[str, WellSource] | None = None
    #: The ladder the .frd files recorded; None for the CSV input. Read it
    #: through :attr:`ladder_nM`, which falls back to the config's.
    concentrations_nM: list[float] | None = None
    #: The Octet export, when that is the input.
    plate: octet.OctetPlate | None = None
    #: What prepare() found worth reporting about the input, beyond the plate.
    notes: list[str] = field(default_factory=list)
    #: Samples left out because a phase of theirs holds no measured point, or
    #: too few to smooth.
    dropped: list[str] = field(default_factory=list)
    #: Inputs before a local blank window, for whole-reference subtraction.
    reference_inputs: tuple[dict[str, PhaseSeries], dict[str, PhaseSeries]] | None = None
    step_corrections: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.runs is None:
            self.runs = [PreparedRun(
                label=self.config.time_interpolated_file or "", raw_data=self.raw_data,
                assay_steps=self.assay_steps, by_phase=self.by_phase,
                by_sensor=self.by_sensor, sensor_names=dict(self.config.sensors or {}))]
        if self.wells is None:
            run, index = self.runs[0], self.config.loading_index
            self.wells = {
                sample: WellSource(position, run, self.config.baseline_index,
                                   run if index is not None else None, index)
                for position, sample in (self.config.sensors or {}).items()
                if sample not in self.dropped}

    @property
    def analyte(self):
        if self.plate is not None:
            for source in self.wells.values():
                name = self.plate.wells[source.well].analyte
                if name:
                    return name
        return self.config.analyte

    def step_doses(self, run):
        """Start at the kinetic baseline, even when binder loading is typed ASSOC."""
        baseline = next((w.baseline_index for w in self.wells.values()
                         if w.kinetic_run is run), None)
        steps = run.assay_steps
        if baseline is None or baseline not in steps.index:
            return {}
        associations = steps.iloc[steps.index.get_loc(baseline) + 1::2]
        return {i: dose for (i, row), dose in zip(associations.iterrows(), self.ladder_nM, strict=False)
                if row["Step Ends"] > row["Step Begins"]}

    def label_fits(self, fits, doses):
        """Carry nominal doses with the fit for plotting outside the workflow."""
        analyte = self.analyte
        nominal = tuple(doses)
        for fit in fits:
            fit.analyte = analyte
            fit.nominal_nM = nominal

    @property
    def plot_labels(self) -> dict[str, str]:
        """Keep sensor IDs as data keys. Only repeated binder names need a well suffix."""
        labels = {}
        for sample, source in self.wells.items():
            well = self.plate.wells[source.well] if self.plate is not None else None
            binder = (well.display_name if well else None) or sample
            labels[sample] = self.config.pretty_labels.get(sample, binder)
        counts = Counter(labels.values())
        return {key: f"{label} ({self.wells[key].well})" if counts[label] > 1 else label
                for key, label in labels.items()}

    @property
    def reference_sensors(self) -> list[str]:
        """Sample names that look like a reference sensor."""
        if self.plate is not None:
            return [w.sample for w in self.plate.wells.values()
                    if w.role == "reference" and w.sample in self.wells]
        return [name for name in self.config.reference_sensors if name in self.wells]

    @property
    def fit_targets(self) -> list[str]:
        """Sample names to fit: ``keys_to_fit`` if set, else the non-references.

        :attr:`ExperimentConfig.fit_targets`, with the samples this experiment
        actually has -- for an Octet export they are read from the files.
        """
        if self.config.keys_to_fit is not None:
            if self.plate is not None:
                selected = self.plate.select_samples(self.config.keys_to_fit, allow_unknown=True)
            else:
                selected = resolve_samples(self.config.keys_to_fit, self.config.sensors,
                                           "keys_to_fit", allow_unknown=True)
            return [name for name in selected if name not in self.dropped]
        references = set(self.reference_sensors)
        return [name for name in self.wells if name not in references]

    @property
    def ladder_nM(self):
        """The ladder the fits use: the .frd files', or else the config's.

        The config's is read when asked for, not when prepared, as it always was.
        """
        if self.concentrations_nM is not None:
            return self.concentrations_nM
        return self.config.analyte_concentrations_nM

    @property
    def ladder_source(self) -> str:
        """What the ladder is, for a message."""
        return ("the ladder recorded in the .frd files" if self.plate is not None
                else "the config's analyte_concentrations_nM")


def _check_sample_names_are_unique(sensors: Mapping[str, str],
                                   where: str = "the config's sensors: mapping") -> None:
    """Reject duplicate analysis keys before building the sensor dictionaries.

    CSV and whole-export runs use sample names. Analyte-specific FRD runs
    use sensor IDs, so repeated display names are allowed.
    """
    positions_by_name: dict[str, list[str]] = {}
    for position, sample in sensors.items():
        positions_by_name.setdefault(sample, []).append(position)
    clashes = {name: positions for name, positions in positions_by_name.items()
               if len(positions) > 1}
    if not clashes:
        return
    example_name, example_positions = next(iter(clashes.items()))
    raise ValueError(
        "%s gives one sample name to more than one "
        "well:\n"
        "%s\n"
        "Every step after this one is keyed by sample name, so only the last "
        "well of each group would survive: this run would analyse %d curve%s "
        "where %d wells are configured. A repeated reference name is worse "
        "than a lost curve -- two reference wells would reach the reference "
        "check as one name, and the error that stops reference subtraction "
        "from being guessed would never see the second one.\n"
        "Two wells carrying the same construct is a real experiment, so this "
        "is not a rule against replicates: give each well a name of its own, "
        "%r and %r for instance, and give them the same text under "
        "pretty_labels if they should read as one thing in the final figure. "
        "Each name then needs its own champion_combos entry."
        % (where,
           "\n".join("  %r at %s" % (name, ", ".join(positions))
                      for name, positions in clashes.items()),
           len(positions_by_name),
           "" if len(positions_by_name) == 1 else "s",
           len(sensors),
           "%s_%s" % (example_name, example_positions[0]),
           "%s_%s" % (example_name, example_positions[1])))


def _association_counts(sensors: Mapping[str, PhaseSeries]) -> dict[str, int]:
    """How many association phases each sensor's series carries.

    The phase names come from :func:`~spyblianalyzer.phases.build_phase_series`
    and are ``baseline``, ``association``, ``dissociation0``, ``association1``,
    ..., so counting the names that start with ``association`` counts the
    injections the data actually contain.
    """
    return {name: sum(1 for phase in series if str(phase).startswith("association"))
            for name, series in sensors.items()}


def _concentration_text(values) -> str:
    """A short rendering of a concentration list, for an error message."""
    text = ", ".join(str(value) for value in values)
    return text if len(text) <= 72 else text[:69] + "..."


def _check_concentration_count_matches_the_data(
        sensors: Mapping[str, PhaseSeries],
        concentrations,
        source: str = "the config's analyte_concentrations_nM") -> None:
    """Fail unless the config lists one concentration per association.

    The fit pairs association *n* with concentration *n*
    (``analyte_concs[j // 2]`` in :mod:`~spyblianalyzer.models`), so the two
    counts have to be equal, and nothing compared them. Both ways of getting
    it wrong reached the user:

    * **too many** concentrations were never used. On the worked example a
      sixth concentration appended to the five-point ladder gives the same
      R2 to seven digits, the same KD, no flags and the verdict ``usable`` --
      a full set of constants computed from a ladder the config does not
      describe. Editing the ladder without re-exporting the data, or
      mis-transcribing it, is exactly how that happens.
    * **too few** failed inside the model, as ``IndexError: list index out of
      range`` naming neither the config nor either count -- immediately after
      a stderr line from :mod:`~spyblianalyzer.models` about ``t_breaks``
      that nobody connects to a YAML file. An empty ladder failed earlier
      still, in ``min()``. This check runs before any fit, which makes both
      of those unreachable from the workflow.

    **The count is per experiment, not per sensor.** Every sensor is cut at
    the same assay-steps table, so they share one phase list and one
    concentration ladder; the ladder in the config is a property of the run.
    The number compared is therefore the largest number of associations any
    sensor has. A sensor whose own series is shorter -- a trimmed or truncated
    export -- is not an error: its fit is paired with the matching first
    concentrations, which is the right ladder for the injections it does have,
    and its counts are listed in the message when they differ so the short
    sensor is visible. Taking the largest rather than, say, the smallest is
    also what makes the model's ``IndexError`` unreachable: that needs some
    sensor to have more associations than there are concentrations.
    """
    counts = _association_counts(sensors)
    associations = max(counts.values()) if counts else 0
    if associations == 0:
        # Nothing to compare: no sensors, or a PreparedExperiment assembled by
        # a caller (as the sweep-cache tests do) that carries no phases.
        return
    listed = len(concentrations)
    if listed == associations:
        return

    detail = ["  associations in the data:  %d" % associations,
              "  concentrations listed:     %d%s"
              % (listed, "  (%s)" % _concentration_text(concentrations) if listed else "")]
    if len(set(counts.values())) > 1:
        detail.append(
            "  associations per sensor:   %s  (the count compared is the "
            "largest)"
            % ", ".join("%s: %d" % (name, count) for name, count in counts.items()))

    if listed > associations:
        extra = listed - associations
        consequence = (
            "The fit pairs association 1 with the first concentration, "
            "association 2 with the second, and so on, so the last %s would "
            "never be used: the fit would return a full set of constants, "
            "with an R2 and a verdict indistinguishable from a correct one, "
            "computed from a ladder this config does not describe."
            % ("concentration" if extra == 1 else "%d concentrations" % extra,))
    else:
        consequence = (
            "The fit pairs association 1 with the first concentration, "
            "association 2 with the second, and so on, so association %d has "
            "no concentration to pair with. Left to the model that is an "
            "\"IndexError: list index out of range\" raised inside models.py, "
            "naming neither this config nor either count."
            % (listed + 1,))

    raise ValueError(
        "this experiment's data contain %d association phase%s, but %s lists "
        "%d concentration%s.\n"
        "%s\n"
        "%s\n"
        "Correct whichever side is wrong: give "
        "analyte_concentrations_nM the %d concentration%s these %d "
        "association%s were injected at, or point time_interpolated_file and "
        "assay_step_file at the export of the run these %d concentration%s "
        "describe."
        % (associations, "" if associations == 1 else "s", source,
           listed, "" if listed == 1 else "s",
           "\n".join(detail), consequence,
           associations, "" if associations == 1 else "s",
           associations, "" if associations == 1 else "s",
           listed, "" if listed == 1 else "s"))


def _check_sensors_are_in_the_data(config: ExperimentConfig,
                                   raw_data: pd.DataFrame) -> None:
    """Fail on a config that names a sensor position the export does not have.

    The position is a well on the instrument, typed into the config by hand,
    and a typo in it used to survive this function. :func:`prepare` skips any
    column it cannot match, so the sample was dropped without a word; the run
    then failed several steps later with a bare ``KeyError: 'H9'`` raised by a
    dict lookup inside the loading analysis, naming neither where ``'H9'`` came
    from nor what the file did contain. Worse, with no ``loading_index`` set
    there was no error at all -- the experiment quietly analysed one sensor
    fewer than it was asked to.

    Raised as a ``ValueError`` rather than the ``KeyError`` it replaces, so
    the message prints as written: ``KeyError`` renders through ``repr``,
    which turns the line breaks below into a single line of ``\\n`` escapes,
    and the point of this message is that it can be read instead of the
    traceback.
    """
    available = [str(column) for column in raw_data.columns]
    missing = [position for position in config.sensors if position not in available]
    if not missing:
        return
    raise ValueError(
        "the config's sensors: mapping names %s, which %s not a column in the "
        "time-interpolated data file.\n"
        "  config sensors:  %s\n"
        "  file:            %s\n"
        "  file contains:   %s\n"
        "Either a sensor position is mistyped, or this is the wrong export. "
        "Fix the position in sensors:, or point time_interpolated_file at the "
        "export these positions came from."
        % (", ".join(repr(position) for position in missing),
           "is" if len(missing) == 1 else "are",
           ", ".join("%s -> %s" % (position, sample)
                     for position, sample in config.sensors.items()),
           config.raw_data_path,
           ", ".join(available) if available else "(no columns at all)"))


def _split_analysis_phases(config, raw_data, assay_steps, offsets, label, start="",
                           run_key="run1", references=None, baseline_steps=(), legacy_smoothing=True):
    """Use one preprocessing path for both CSV and FRD acquisitions."""
    options = {}
    boundary = {}
    instrument = {}
    if config.inter_step_correction == "full":
        protected = set(baseline_steps)
        if "Step Type Name" in assay_steps:
            kinds = assay_steps["Step Type Name"].astype("string").str.strip().str.lower()
            protected.update(assay_steps.index[kinds.eq("baseline")])
        options["inter_step_offsets"] = []
        options["instrument_by_sensor"] = instrument
        options["protected_baseline_steps"] = protected
        windows = config.inter_step_transient_windows_s.get(run_key, {})
        if set(windows) - set(assay_steps.index):
            raise ValueError(f"inter_step_transient_windows_s: {run_key} has no steps "
                             f"{sorted(set(windows) - set(assay_steps.index))}")
        if windows:
            options.update(transient_windows_s=windows, transient_references=references,
                           boundary_by_sensor=boundary)
    blocks = phases.separate_into_phases(
        raw_data, assay_steps, add_smoothed=legacy_smoothing,
        window_length=config.smoothing_window_length,
        polyorder=config.smoothing_polyorder, verbose=False, **options)
    offsets.extend({"run": label, "run_start": start, "overview_run": run_key, **row}
                   for row in options.get("inter_step_offsets", []))
    return (*blocks, boundary or None, instrument or None)


def _check_transient_run_keys(config, count):
    if config.inter_step_correction == "full":
        unknown = set(config.inter_step_transient_windows_s) - {f"run{i + 1}" for i in range(count)}
        if unknown:
            raise ValueError(f"inter_step_transient_windows_s: unknown overview runs {sorted(unknown)}")


def _prepare_reference_inputs(prepared):
    """Keep the full-reference path on data before short matched-blank subtraction."""
    if not any(run.boundary_by_sensor for run in prepared.runs):
        return
    raw, smoothed = dict(prepared.sensors), dict(prepared.smoothed)
    for sample, source in prepared.wells.items():
        frames = source.kinetic_run.boundary_by_sensor
        if frames:
            for col, target in ((source.well, raw),
                                (phases.SMOOTHED_PREFIX + source.well, smoothed)):
                if not target:
                    continue
                series = phases.build_phase_series(frames, col, source.baseline_index)
                target[sample] = phases.align(series, association_start_time_to_zero=True,
                                              all_merged=False, association_begins_at_zero=False)
    prepared.reference_inputs = raw, smoothed


def _write_inter_step_diagnostics(prepared, offsets, *, screen):
    config = prepared.config
    if config.inter_step_correction == "off":
        prepared.notes.append("Step correction: off. No jump correction or forced joins.")
        return
    steps = "diagnostics/step_corrections.csv" if screen else f"{config.name}_inter_step_offsets.csv"
    if screen:
        prepared.step_corrections = offsets
    pd.DataFrame(offsets).to_csv(config.output_file(steps), index=False)
    corrected = sum(r["status"] == "corrected" for r in offsets)
    matched = sum(r.get("transient_status") == "corrected" for r in offsets)
    prepared.notes.append(
        "Step correction: full. Each first point aligns to the mean of the previous three "
        "readings before reference subtraction and smoothing.")
    prepared.notes.append(
        f"Inter-step jumps: {corrected} corrected, {len(offsets) - corrected} skipped. "
        f"Matched blank windows: {matched}. See {steps}.")

    residuals = []
    raw, smoothed = prepared.reference_inputs or (prepared.sensors, prepared.smoothed)
    for sample, reference in prepared.reference_map.items():
        if sample == reference:
            continue
        for ref_kind, traces in (("raw", raw), ("smoothed", smoothed)):
            if not traces:
                continue
            row = dict(sample=sample, reference=reference, reference_signal=ref_kind)
            # The fitting path reports coverage itself. This table preserves the
            # resulting gaps and records the residual, never another correction.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="reference subtraction, phase .*")
                try:
                    net = phases.subtract_reference(raw[sample], traces[reference])
                except ValueError as error:
                    residuals.append(dict(row, reason=str(error)))
                    continue
            for (a, (_, y)), (b, (_, z)) in pairwise(net.items()):
                measured = len(y) and len(z) and np.isfinite(y[-1]) and np.isfinite(z[0])
                residuals.append(dict(row, previous_phase=a, phase=b,
                                      residual_jump_nm=float(z[0] - y[-1]) if measured else None,
                                      reason="measured" if measured else "missing endpoint after subtraction"))
    if residuals:
        prefix = "diagnostics/" if screen else f"{config.name}_"
        pd.DataFrame(residuals).to_csv(
            config.output_file(prefix + "ntc_boundary_residuals.csv"), index=False)


def prepare(config: ExperimentConfig, *, legacy_smoothing=True, screen=False) -> PreparedExperiment:
    """Read the files, split into phases, and baseline-align every sensor.

    The manual sweep needs per-sensor smoothed copies. The automatic screen
    skips those copies and filters only after paired subtraction.
    """
    if config.octet_export is not None:
        return _prepare_octet(config, legacy_smoothing=legacy_smoothing, screen=screen)

    # First, and before the files are read: it needs only the config, and a
    # duplicate name has to be rejected before any dictionary is keyed by one.
    _check_sample_names_are_unique(config.sensors)

    raw_data = io.read_time_interpolated_data(config.raw_data_path)
    assay_steps = io.read_assay_steps(config.assay_step_path)

    # Before the phase split, so the message can quote the file's own columns
    # and so no later step gets the chance to fail on the missing key first.
    _check_sensors_are_in_the_data(config, raw_data)

    offsets = []
    _check_transient_run_keys(config, 1)
    reference_wells = [well for well in raw_data.columns
                       if config.sensors.get(well, "") in config.reference_sensors]
    transient_references = {}
    if reference_wells and config.inter_step_correction == "full" and config.inter_step_transient_windows_s:
        name = phases.choose_reference([config.sensors[well] for well in reference_wells])
        reference = next(well for well in reference_wells if config.sensors[well] == name)
        transient_references = {well: reference for well in config.sensors}
    baseline_steps = [config.baseline_index]
    if config.loading_index is not None:
        baseline_steps.extend(config.loading_index + offset for offset in (-3, -1, 1))
    by_phase, by_sensor, boundary, instrument = _split_analysis_phases(
        config, raw_data, assay_steps, offsets, config.time_interpolated_file,
        references=transient_references, baseline_steps=baseline_steps,
        legacy_smoothing=legacy_smoothing)

    keys = list(by_sensor.keys())
    if config.baseline_index not in by_sensor:
        raise KeyError(
            "baseline_index %r is not one of the phases %s - read it off the "
            "overview figure" % (config.baseline_index, keys))

    sensors: dict[str, PhaseSeries] = {}
    smoothed: dict[str, PhaseSeries] = {}
    raw: dict[str, PhaseSeries] = {}
    for column in by_sensor[config.baseline_index]:
        if column == "Times":
            continue
        position = column.replace("Smoothed", "").strip()
        if position not in config.sensors:
            continue
        sample = config.sensors[position]
        series = phases.build_phase_series(by_sensor, column, config.baseline_index)
        aligned = phases.align(series, association_start_time_to_zero=True,
                               all_merged=False, association_begins_at_zero=False)
        if column.startswith("Smoothed "):
            smoothed[sample] = aligned
        else:
            sensors[sample], raw[sample] = aligned, series

    loading_series = {sample: _loading_series(by_sensor, position, config.loading_index)
                      for position, sample in config.sensors.items() if sample in sensors}
    # The one-reference rule, as assign_references() applies it below: an
    # empty phase stops the analysis only on the reference that is used.
    references = [name for name in sensors if name in config.reference_sensors]
    dropped, no_loading, notes = _drop_samples_with_an_empty_phase(
        raw, sensors, smoothed, loading_series, config.smoothing_window_length,
        config.smoothing_polyorder,
        used_references=[phases.choose_reference(references)] if references else [],
        reference_names=references)
    stop = _nothing_left_to_fit(config, dropped)
    if stop:
        raise ValueError(stop)

    # Both counts exist for the first time here, so this is the first point
    # at which they can be compared; before any fit, so the model is never
    # asked to pair an association with a concentration that is not there.
    _check_concentration_count_matches_the_data(
        sensors, config.analyte_concentrations_nM)

    reference_map: dict[str, str] = {}
    if config.reference_sensors:
        # Warns if the run names more than one reference; see assign_references.
        # Judged on every sample read, as the drop above was, so an unused
        # reference left out there cannot change which reference is used.
        reference_map, _ = phases.assign_references(list(raw), reference_names=references)
        reference_map = {name: ref for name, ref in reference_map.items() if name in sensors}

    prepared = PreparedExperiment(
        config=config, raw_data=raw_data, assay_steps=assay_steps,
        by_phase=by_phase, by_sensor=by_sensor, sensors=sensors,
        smoothed=smoothed, reference_map=reference_map, notes=notes, dropped=dropped)
    for sample in no_loading:
        prepared.wells[sample].loading_run = prepared.wells[sample].loading_index = None
    prepared.runs[0].boundary_by_sensor = boundary
    prepared.runs[0].instrument_by_sensor = instrument
    _prepare_reference_inputs(prepared)
    _write_inter_step_diagnostics(prepared, offsets, screen=screen)
    return prepared


def _nothing_left_to_fit(config: ExperimentConfig, dropped: list[str], targets=None) -> str | None:
    """Why no sample is left to fit when keys_to_fit named only dropped ones."""
    if not config.keys_to_fit or not dropped:
        return None
    if all(name in dropped for name in (config.fit_targets if targets is None else targets)):
        return ("the config's keys_to_fit names %s, and %s left out for a phase with no "
                "measured point (or too few to smooth), so nothing is left to fit; see the "
                "warnings above."
                % (", ".join(repr(name) for name in config.keys_to_fit),
                   "it was" if len(config.keys_to_fit) == 1 else "each was"))
    return None


#: How the phases of a loading series are named in a message.
_LOADING_PHASE_NAMES = {"SpyCatcherLoading": "SpyCatcher loading",
                        "baseline": "baseline before the binder loading",
                        "association": "binder loading",
                        "dissociation": "baseline after the binder loading"}


def _empty_phases(series: PhaseSeries | None) -> list[str]:
    """The phases of ``series`` that hold no measured point."""
    return [name for name, (_, y) in (series or {}).items()
            if not np.isfinite(np.asarray(y, dtype=float)).any()]


def _loading_series(by_sensor: Mapping, sensor: str, loading_index: int | None):
    """The unaligned loading series analyse_loading() fits, or None."""
    if loading_index is None:
        return None
    try:
        return loading.build_loading_series(by_sensor, sensor, loading_index,
                                            include_spycatcher_loading=True)
    except (IndexError, KeyError, ValueError):
        return None     # analyse_loading() reports this in its own words


def _short_phases(series: PhaseSeries, window_length: int, polyorder: int
                  ) -> list[tuple[str, int]]:
    """``(phase, measured points)`` of the phases too short to smooth.

    Those :func:`~spyblianalyzer.phases.separate_into_phases` left without a
    smoothed trace; see :func:`~spyblianalyzer.phases.too_few_to_smooth`.
    """
    counts = [(name, int(np.count_nonzero(np.isfinite(np.asarray(y, dtype=float)))))
              for name, (_, y) in series.items()]
    return [(name, n) for name, n in counts
            if n and phases.too_few_to_smooth(n, window_length, polyorder)]


def _drop_samples_with_an_empty_phase(raw: Mapping[str, PhaseSeries],
                                      sensors: dict[str, PhaseSeries],
                                      smoothed: dict[str, PhaseSeries],
                                      loading_series: Mapping[str, PhaseSeries | None],
                                      window_length: int, polyorder: int,
                                      used_references=None, reference_names=None
                                      ) -> tuple[list[str], list[str], list[str]]:
    """Leave out every sample with a phase that holds no measured point.

    ``raw`` holds the kinetic series before alignment (an empty baseline would
    otherwise empty every aligned phase, and be named as all of them) and
    ``loading_series`` the loading series analyse_loading() fits. Returns
    ``(dropped samples, references without a loading analysis, notes)`` and
    removes the dropped samples from ``sensors`` and ``smoothed``.

    A phase with no data at all is not a gap to fit around -- nothing was
    recorded on that sensor for that step, so the sample itself is suspect --
    and one such phase used to stop the whole sweep, or the whole loading
    analysis, every other sample with it. The sample is left out and that is
    said. A reference is subtracted from every sample, so an empty kinetic
    phase on it raises; an empty loading step on it only costs its own
    loading analysis. With every sample left out there is nothing to analyse,
    and that raises too.

    A kinetic phase with too few measured points to smooth
    (:func:`~spyblianalyzer.phases.too_few_to_smooth`) counts as empty: it
    cannot supply the smoothed copy prepared for alignment. ``used_references`` names
    the references that are subtracted, ``None`` for all of them. The CSV input
    uses one (:func:`~spyblianalyzer.phases.choose_reference`), so an extra
    reference that would go unused anyway is left out, with a note, rather
    than stopping the analysis for a trace nothing reads.
    """
    is_reference = (phases.looks_like_reference if reference_names is None
                    else lambda name: name in reference_names)
    dropped, no_loading, notes = [], [], []
    for sample in list(sensors):
        empty = _empty_phases(raw[sample])
        short = ["only %d measured point%s in phase %s, too few to smooth"
                 % (n, "" if n == 1 else "s", name)
                 for name, n in _short_phases(raw[sample], window_length, polyorder)] if smoothed else []
        loading_empty = [_LOADING_PHASE_NAMES.get(name, name)
                         for name in _empty_phases(loading_series.get(sample))]
        if is_reference(sample):
            kinetic = "; ".join(
                (["no measured point in phase%s %s" % ("" if len(empty) == 1 else "s",
                                                       ", ".join(empty))] if empty else [])
                + short)
            if not kinetic:
                if loading_empty:
                    message = ("the reference %r has no measured point in its %s; it is "
                               "subtracted as usual but has no loading analysis"
                               % (sample, ", ".join(loading_empty)))
                    warnings.warn(message, stacklevel=3)
                    notes.append("WARNING " + message)
                    no_loading.append(sample)
                continue
            if used_references is None or sample in used_references:
                raise ValueError(
                    "the reference %r has %s, so nothing can be subtracted from the "
                    "samples. Check that sensor's data and export." % (sample, kinetic))
            message = ("the reference %r has %s. The run names more than one "
                       "reference and %s is the one used, so this one is left out. "
                       "Check that sensor's data and export."
                       % (sample, kinetic, " and ".join(map(repr, used_references))))
        elif empty or short or loading_empty:
            where = ", ".join(["phase %s" % name for name in empty] + loading_empty)
            message = ("sample %r has %s; it is left out of the analysis. Check that "
                       "sensor's data and export."
                       % (sample, "; ".join((["no measured point in " + where] if where
                                             else []) + short)))
        else:
            continue
        warnings.warn(message, stacklevel=3)
        notes.append("WARNING " + message)
        del sensors[sample]
        smoothed.pop(sample, None)
        dropped.append(sample)
    samples_dropped = [name for name in dropped if not is_reference(name)]
    if samples_dropped and all(is_reference(name) for name in sensors):
        raise ValueError(
            "every sample was left out, each for a phase with no measured point or too "
            "few to smooth (%s), so there is nothing to analyse:\n%s"
            % (", ".join(samples_dropped),
               "\n".join(note[len("WARNING "):] for note in notes)))
    return dropped, no_loading, notes


def _format_ladder(values) -> str:
    return ", ".join("%g" % value for value in values)


def _prepare_octet(config: ExperimentConfig, *, legacy_smoothing=True, plate=None,
                   parsed=None, screen=False) -> PreparedExperiment:
    """:func:`prepare` for an Octet export: every setting from the ``.frd`` files.

    With a selected analyte, sensor IDs are the analysis keys and each sample
    needs a reference assignment. Whole-export mode uses one reference per plate.
    A stop in the plate stops here with the report. Used wells must share one
    analyte and ladder, since a sweep takes one.

    Each run a used well needs is cut into phases once, by the same
    :func:`~spyblianalyzer.phases.separate_into_phases` the CSV input uses,
    and each well is built from its own kinetic run with that run's
    ``baseline_index``, exactly as the CSV input builds every sensor. Then the
    same checks run: unique analysis keys and one concentration per association.

    The screen logs the plate and review notes in ``diagnostics/analysis.log``.
    Manual runs and stopped imports keep ``<name>_octet_report.txt``.
    """
    if config.analyte is not None and config.reference_assignments is None:
        raise ValueError("Review and confirm references before prepare(): use "
                         "workflow.review_references(), then workflow.confirm_references().")
    if plate is None:
        plate = octet.read_octet_export(
            config.octet_export_path, sensors=config.sensors, references=config.references,
            analyte=config.analyte, reference_assignments=config.reference_assignments, _parsed=parsed)
    validate_sources(config, plate)
    report_path = config.output_file("%s_octet_report.txt" % config.name)
    if plate.stops:
        _write_octet_report(report_path, plate, [])
        raise octet.OctetExportError(
            "the Octet export %s has %d problem%s that stop the analysis (report "
            "written to %s):\n\n%s"
            % (plate.source, len(plate.stops), "" if len(plate.stops) == 1 else "s",
               report_path, plate.report()))
    print(plate.report(), end="")

    used = [w for w in plate.wells.values()
            if w.sample and w.kinetic_run is not None and w.role in octet.USED_ROLES]
    if not used:
        raise ValueError("the Octet export %s has no well with both a sample and a "
                         "kinetic run, so there is nothing to analyse" % plate.source)
    kinds: dict[tuple, list[str]] = {}
    for w in used:
        kinds.setdefault((w.analyte, tuple(w.ladder_nM)), []).append(w.name)
    if len(kinds) > 1:
        raise ValueError(
            "the wells of %s were not all measured against one analyte at one "
            "ladder, and one sweep fits one ladder, so the analysis will not guess "
            "which to use:\n%s\nAnalyse the groups as separate experiments."
            % (plate.source, "\n".join("  wells %s: %r at [%s] nM"
                                       % (", ".join(names), analyte, _format_ladder(ladder))
                                       for (analyte, ladder), names in kinds.items())))
    analyte, ladder = next(iter(kinds))
    ladder = list(ladder)

    notes: list[str] = []
    if config.reference_assignments is not None:
        for well in used:
            if well.role == "sample" and well.name not in plate.reference_of:
                notes.append(f"{well.name}: {no_reference_status(config, well.name)}")
    configured = config.analyte_concentrations_nM
    # To a relative 1e-9: converting 700 pM gives 0.7000000000000001 nM.
    if configured is not None and (
            len(configured) != len(ladder)
            or not np.allclose([float(c) for c in configured], ladder, rtol=1e-9, atol=0.0)):
        message = (
            "the config's analyte_concentrations_nM [%s] differs from the ladder the "
            "instrument recorded, [%s] nM of %s. The analysis uses the instrument's. "
            "Check which is right, and correct or remove the config's."
            % (_format_ladder(configured), _format_ladder(ladder), analyte))
        warnings.warn(message, stacklevel=3)
        notes.append("WARNING " + message)

    sample_of = {w.name: w.sample for w in used}
    _check_sample_names_are_unique(
        sample_of, "the sample naming of the .frd files, after the config's sensors: "
        "renamings,")

    needed = {id(r) for w in used for r in (w.kinetic_run, w.loading_run) if r is not None}
    _check_transient_run_keys(config, len(needed))
    runs: dict[int, PreparedRun] = {}
    offsets = []
    for r in plate.runs:
        if id(r) not in needed:
            continue
        references = {well: ref for well, ref in plate.reference_of.items()
                      if well in r.raw_data.columns and ref in r.raw_data.columns}
        by_phase, by_sensor, boundary, instrument = _split_analysis_phases(
            config, r.raw_data, r.assay_steps, offsets, r.label, r.start,
            run_key=f"run{len(runs) + 1}", references=references, baseline_steps=(r.baseline_index,),
            legacy_smoothing=legacy_smoothing)
        runs[id(r)] = PreparedRun(
            label=r.label, raw_data=r.raw_data, assay_steps=r.assay_steps,
            by_phase=by_phase, by_sensor=by_sensor, start=r.start, boundary_by_sensor=boundary,
            instrument_by_sensor=instrument,
            sensor_names={well: plate.wells[well].sample for well in r.wells
                          if plate.wells[well].sample})

    wells: dict[str, WellSource] = {}
    sensors: dict[str, PhaseSeries] = {}
    smoothed: dict[str, PhaseSeries] = {}
    raw: dict[str, PhaseSeries] = {}
    for w in used:
        run = runs[id(w.kinetic_run)]
        loads = w.loading_index is not None
        wells[w.sample] = WellSource(
            well=w.name, kinetic_run=run, baseline_index=w.baseline_index,
            loading_run=runs[id(w.loading_run)] if loads else None,
            loading_index=w.loading_index)
        if not loads:
            notes.append("well %s (%s): no loading step for this sample in the .frd, so "
                         "it has no loading analysis" % (w.name, w.sample))
        for column, into in ((w.name, sensors), (phases.SMOOTHED_PREFIX + w.name, smoothed)):
            if into is smoothed and not legacy_smoothing:
                continue
            series = phases.build_phase_series(run.by_sensor, column, w.baseline_index)
            into[w.sample] = phases.align(series, association_start_time_to_zero=True,
                                          all_merged=False, association_begins_at_zero=False)
            if column == w.name:
                raw[w.sample] = series

    loading_series = {sample: _loading_series(source.loading_run.by_sensor, source.well,
                                              source.loading_index)
                      for sample, source in wells.items() if source.loading_run is not None}
    dropped, no_loading, dropped_notes = _drop_samples_with_an_empty_phase(
        raw, sensors, smoothed, loading_series, config.smoothing_window_length,
        config.smoothing_polyorder,
        reference_names=[w.sample for w in plate.wells.values() if w.role == "reference"])
    for sample in dropped:
        del wells[sample]
    for sample in no_loading:
        wells[sample].loading_run = wells[sample].loading_index = None
    notes += dropped_notes

    _check_concentration_count_matches_the_data(
        sensors, ladder, "the ladder recorded in the .frd files")

    reference_map: dict[str, str] = {}
    # The pairing the plate settled: each plate's samples against its own
    # reference; a sample on a plate without one has no entry, and is fitted
    # without reference subtraction.
    sample_of = {source.well: sample for sample, source in wells.items()}
    for sample, source in wells.items():
        reference_well = plate.reference_of.get(source.well)
        if reference_well in sample_of:
            reference_map[sample] = sample_of[reference_well]
    notes += _cross_run_notes(wells, sensors, reference_map)

    # Before anything is fitted: the samples to fit have to exist.
    stop = None
    if config.keys_to_fit is not None:
        targets = plate.select_samples(config.keys_to_fit, allow_unknown=True)
        unknown = [name for name in targets if name not in wells and name not in dropped]
        if unknown:
            # A well the export has but the assembly left out says why, not "unknown".
            left_out = {w.sample: w.role for w in plate.wells.values()
                        if w.sample and w.role not in octet.USED_ROLES}
            stop = ("the config's keys_to_fit names %s, which %s not analysed in this "
                    "export. Its samples are %s." % (
                        ", ".join("%r (%s)" % (name, left_out[name]) if name in left_out
                                  else "%r (not a sample of it)" % name for name in unknown),
                        "is" if len(unknown) == 1 else "are",
                        ", ".join(repr(name) for name in wells)))
        else:
            stop = _nothing_left_to_fit(config, dropped, targets)
    elif not any(w.role == "sample" and w.sample in wells for w in plate.wells.values()):
        stop = ("no sample to fit: every well analysed is a reference (%s). The other "
                "wells had no sample loaded, were left out, or have no kinetic run; the "
                "report above says which." % ", ".join(wells))

    # Last, so the stops above come first; checked here rather than when the
    # config is read, so that spybli assemble reports it among its checks.
    stops = [message for message in (stop, config.missing_molecular_weights()) if message]

    prepared = PreparedExperiment(
        config=config, raw_data=None, assay_steps=None, by_phase=None, by_sensor=None,
        sensors=sensors, smoothed=smoothed, reference_map=reference_map,
        runs=list(runs.values()), wells=wells, concentrations_nM=ladder,
        plate=plate, notes=notes, dropped=dropped)
    _prepare_reference_inputs(prepared)
    _write_inter_step_diagnostics(prepared, offsets, screen=screen)
    print("\nAnalysing %d well%s against %s at [%s] nM."
          % (len(wells), "" if len(wells) == 1 else "s", analyte, _format_ladder(ladder)))
    for note in notes:
        if screen or not note.startswith(("WARNING ", "Review ")):
            print(note)
    if not screen or stops:
        _write_octet_report(report_path, plate, notes + ["STOP " + message for message in stops])
    if stops:
        raise ValueError("\n".join(stops))

    return prepared


def _minutes_apart(later: str, earlier: str) -> str:
    try:
        minutes = (datetime.fromisoformat(later)
                   - datetime.fromisoformat(earlier)).total_seconds() / 60.0
    except ValueError:
        return "an unknown time apart (%s and %s)" % (earlier, later)
    return "%.0f min %s" % (abs(minutes), "after" if minutes >= 0 else "before")


def _cross_run_notes(wells: Mapping[str, WellSource], sensors: Mapping[str, PhaseSeries],
                     reference_map: Mapping[str, str]) -> list[str]:
    """What subtracting a reference measured in another run will do.

    Once per run: how far apart that run and the reference's were acquired
    (drift between two runs is not something subtraction can correct), and
    which phases of the reference are shorter than the samples' -- those
    samples beyond its end are left out, never extrapolated.
    """
    by_run: dict[tuple[str, int], list[str]] = {}
    for sample, source in wells.items():
        reference = reference_map.get(sample)
        if reference is not None and source.kinetic_run is not wells[reference].kinetic_run:
            by_run.setdefault((reference, id(source.kinetic_run)), []).append(sample)
    notes = []
    for (reference, _), samples in by_run.items():
        home = wells[reference].kinetic_run
        run = wells[samples[0]].kinetic_run
        notes.append(
            "reference from another run: %s %s measured in run %s, %s the reference "
            "%s (%s) in run %s. Reference subtraction removes what the reference "
            "measured then; drift between the two runs is not corrected by it."
            % (", ".join("%s (%s)" % (wells[s].well, s) for s in samples),
               "was" if len(samples) == 1 else "were", run.label,
               _minutes_apart(run.start, home.start), wells[reference].well, reference,
               home.label))
        for name, theirs, its in phases.reference_coverage(sensors[samples[0]],
                                                           sensors[reference]):
            if its is None:
                notes.append("  phase %s: the reference has no such phase; subtracting "
                             "it will fail" % name)
            else:
                notes.append("  phase %s: the reference's lasts %.1f s, theirs %.1f s; "
                             "with the reference subtracted, the last %.1f s of it are "
                             "left out as a gap (never extrapolated)"
                             % (name, its, theirs, theirs - its))
    return notes


def _write_octet_report(path: str, plate: octet.OctetPlate, notes: list[str]) -> None:
    with open(path, "w") as handle:
        handle.write(plate.report())
        if notes:
            handle.write("\nAnalysis\n")
            handle.write("".join("  %s\n" % note for note in notes))


def _overview_processing(prepared, number, group, raw):
    if raw:
        return "Steps unaligned · No NTC subtraction · No smoothing"
    records = [r for r in prepared.step_corrections
               if r["overview_run"] == f"run{number}" and r["sensor"] in group]
    alignment = plotting.step_alignment("full")
    skipped = sum(r["status"] == "skipped" for r in records)
    if skipped:
        alignment += f" · Skipped boundaries {skipped}/{len(records)}"
    if any(r.get("transient_status") == "corrected" for r in records):
        return f"{alignment} · Local blank correction only · No smoothing"
    return f"{alignment} · No NTC subtraction · No smoothing"


def plot_overviews(prepared: PreparedExperiment, *, combine_runs: bool = False, screen=False) -> dict:
    """Overview and numbered binder groups, keyed by output filename.

    Manual runs keep the original CSV and FRD overview filenames.
    """
    full = prepared.config.inter_step_correction == "full"
    labels = prepared.plot_labels

    def names_for(run):
        return {well: labels.get(key, key) for well, key in run.sensor_names.items()}

    if combine_runs and len(prepared.runs) > 1:
        first, *others = prepared.runs
        timings = ["Step Begins", "Step Ends"]
        step_types = "Step Type Name"
        seen = set(first.raw_data.columns)
        for run in others:
            if (not run.assay_steps.index.equals(first.assay_steps.index)
                    or step_types in first.assay_steps and not first.assay_steps[step_types].equals(
                        run.assay_steps.get(step_types))
                    or not np.allclose(first.assay_steps[timings], run.assay_steps[timings],
                                       atol=0.02, rtol=0)):
                raise ValueError("combined overview requires the same step sequence and timings")
            if seen.intersection(run.raw_data.columns):
                raise ValueError("combined overview requires distinct well labels")
            seen.update(run.raw_data.columns)

        figures = {}
        for aligned in ((False, True) if full else (False,)):
            frames = [(run.raw_data, names_for(run),
                       list(run.by_phase.values()) if aligned else None) for run in prepared.runs]
            data, names, steps = frames[0]
            figure = plotting.plot_overview(data, first.assay_steps, sensor_names=names,
                                            step_frames=steps, additional_runs=frames[1:],
                                            analyte=prepared.analyte, step_doses=prepared.step_doses(first))
            figure.axes[0].set_xlabel("Time from each run's start (s)")
            if aligned:
                figure.axes[0].set_ylabel("Response (nm, full correction)")
            stem = "01_overview_combined_raw" if full and not aligned else "01_overview_combined"
            figures[f"{stem}.png"] = figure
        return figures
    figures = {}
    for number, run in enumerate(prepared.runs, start=1):
        if screen:
            stem = f"{prepared.config.name}_run_{number:02d}"
        else:
            stem = "01_overview" if prepared.plate is None else f"01_overview_run{number}"
        wells = {key: key for key in run.raw_data if not key.startswith("Smoothed ")}
        controls = [key for key in wells if run.sensor_names.get(key) in prepared.reference_sensors]
        positions = {sample: key for key, sample in run.sensor_names.items()}
        refs = {key: positions.get(prepared.reference_map.get(sample))
                for key, sample in run.sensor_names.items()}
        for raw in ((True, False) if full else (True,)):
            if screen:
                suffix = "_raw" if raw else "_corrected"
            else:
                suffix = "_raw" if full and raw else ""
            frames = None if raw else list(run.by_phase.values())

            def draw(group, names, colors, run=run, frames=frames, raw=raw,
                     wells=wells, number=number):
                cols = [c for c in run.raw_data if c.removeprefix("Smoothed ") in group]
                fig = plotting.plot_overview(run.raw_data[cols], run.assay_steps,
                                             sensor_names=names, step_frames=frames, colors=colors,
                                             analyte=prepared.analyte, step_doses=prepared.step_doses(run))
                ax = fig.axes[0]
                if screen:
                    stage = "Raw sensor traces" if raw else "Step-corrected sensor traces"
                    wells_in_view = plotting.well_span(key for key in wells if key in group)
                    title = plotting.screen_title(prepared.analyte, f"Run {number:02d}",
                                                  f"Wells {wells_in_view}", stage)
                    fig.suptitle(title, y=.985, fontsize=13)
                    plotting.processing_footer(fig, _overview_processing(prepared, number, group, raw))
                elif prepared.plate is not None or full:
                    title = run.label
                    if full:
                        title += " | original" if raw else " | full step correction"
                    ax.get_legend().set_title(title)
                if not raw:
                    ax.set_ylabel("Response (nm, full correction)")
                return fig

            figures.update(plotting.grouped(stem + suffix, wells, names_for(run), controls, draw, refs))
    return figures


# --------------------------------------------------------------------------
# A saved sweep is reusable only when its analysis version, input contents
# and fit settings match. Keep this information alongside the CSV tables.
# Bump the format for incompatible layouts or changes within one version.
FINGERPRINT_FORMAT = 4
FINGERPRINT_FILE_SUFFIX = "_sweep_inputs.json"

# Include new config fields by default. Exclude display and diagnostic
# settings, and the choices written by pick after fitting. Input files are
# checked by content so moving a file alone does not invalidate the sweep.
NON_FITTING_CONFIG_FIELDS = frozenset({
    "screening_smoothing",  # Automatic screening never reuses the legacy sweep cache.
    "screening_window_points",
    "reference_origins",
    "name",
    "binder",
    "analyte_mw_kDa",
    "output_dir",
    "champion_combos",
    "pretty_labels",
    "notes",
    "time_interpolated_file",
    "assay_step_file",
    "octet_export",
    "inter_step_transient_windows_s",  # added explicitly only for full mode
})

#: Keyword arguments to :func:`run_sweep` that cannot change a fit, and so are
#: left out of the recorded sweep overrides. Any other keyword is recorded, so
#: an override this does not know about invalidates rather than passes.
_PRESENTATIONAL_SWEEP_OPTIONS = frozenset({"progress"})


def _jsonable(value: Any) -> Any:
    """``value`` as it will come back out of the sidecar's JSON.

    Both sides of the comparison go through this, so a tuple written as a JSON
    array does not read as a change when it is compared against the tuple it
    was written from. ``default=str`` keeps an unexpected type -- a numpy
    scalar out of a YAML loader, say -- from raising here; it only has to
    compare equal with itself.
    """
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _file_digest(path: str) -> str | None:
    """SHA-256 of a file's contents, or ``None`` when it cannot be read.

    Content, not mtime: copying a directory or checking a file out of git
    rewrites mtime without changing a byte, and an mtime check would then
    recompute a sweep on every fresh clone while still missing an edit made by
    a tool that preserves timestamps.

    Absence is recorded as ``None`` rather than raised, so a fingerprint can
    always be computed and compared. A file that appears or disappears is a
    change like any other.
    """
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _analysis_version() -> str:
    # Imported here, not at module scope: this module is imported from the
    # package's own __init__ before __version__ is bound.
    from . import __version__
    return __version__


def fitting_config_fields(config: ExperimentConfig) -> dict[str, Any]:
    """The config fields that can change a fit, as JSON-comparable values.

    Derived from :class:`ExperimentConfig`'s dataclass fields minus
    :data:`NON_FITTING_CONFIG_FIELDS`; see that constant for why the
    subtraction goes that way round.
    """
    included = {}
    for field_ in dataclass_fields(type(config)):
        if field_.name.startswith("_") or field_.name in NON_FITTING_CONFIG_FIELDS:
            continue
        included[field_.name] = getattr(config, field_.name)
    if config.inter_step_correction == "full":
        included["step_alignment"] = "previous-three-v1"
        included["inter_step_transient_windows_s"] = config.inter_step_transient_windows_s
    return _jsonable(included)


def input_fingerprint(config: ExperimentConfig,
                      sweep_overrides: Mapping[str, Any] | None = None
                      ) -> dict[str, Any]:
    """Everything a saved sweep depends on, in a form that can be compared.

    Three parts: the config fields that affect fitting, a content hash of each
    of the two input files, and the analysis version -- results from a
    different version of the code are not silently reused either.

    Hashing the whole time-interpolated export is not worth optimising:
    measured on the bundled example's 432 KB file it is 0.4-0.5 ms, against a
    sweep of minutes, and SHA-256 runs at about 1 GB/s here, so even a 50 MB
    export costs well under a tenth of a second.

    ``sweep_overrides`` records keyword arguments passed to :func:`run_sweep`
    that override what the config says, so a sweep run with, say, different
    concentrations is not reused for one run from the config alone.

    With an Octet export the input is one digest of its ``.frd`` files'
    contents (:func:`spyblianalyzer.octet.export_digest`): re-zipping or
    unpacking the export changes nothing, a changed file changes it.
    """
    overrides = {
        name: value for name, value in (sweep_overrides or {}).items()
        if name not in _PRESENTATIONAL_SWEEP_OPTIONS
    }
    if config.octet_export is not None:
        input_files = {"octet_export": octet.export_digest(config.octet_export_path)}
    else:
        input_files = {
            "time_interpolated_file": _file_digest(config.raw_data_path),
            "assay_step_file": _file_digest(config.assay_step_path),
        }
    return {
        "fingerprint_format": FINGERPRINT_FORMAT,
        "analysis_version": _analysis_version(),
        "config": fitting_config_fields(config),
        "input_files": input_files,
        "sweep_overrides": _jsonable(overrides),
    }


def fingerprint_path(config: ExperimentConfig) -> str:
    """Where the fingerprint of this experiment's saved sweep lives."""
    return os.path.join(config.output_path,
                        "%s%s" % (config.name, FINGERPRINT_FILE_SUFFIX))


def write_input_fingerprint(config: ExperimentConfig,
                            sweep_overrides: Mapping[str, Any] | None = None
                            ) -> str:
    """Write the fingerprint beside the sweep tables; return its path."""
    path = config.output_file("%s%s" % (config.name, FINGERPRINT_FILE_SUFFIX))
    with open(path, "w") as handle:
        json.dump(input_fingerprint(config, sweep_overrides), handle,
                  indent=2, sort_keys=True)
        handle.write("\n")
    return path


def read_input_fingerprint(config: ExperimentConfig) -> dict[str, Any] | None:
    """The fingerprint recorded beside the saved sweep, or ``None``.

    ``None`` for absent, unreadable and malformed alike: all three mean the
    saved sweep cannot be shown to match, and the answer to that is to
    recompute, not to fail. A caller that needs to explain itself says
    "no usable fingerprint", which is true of all three.
    """
    try:
        with open(fingerprint_path(config)) as handle:
            recorded = json.load(handle)
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) else None


def _short(value: Any, limit: int = 48) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def fingerprint_differences(recorded: Mapping[str, Any] | None,
                            current: Mapping[str, Any]) -> list[str]:
    """Short phrases naming how a recorded fingerprint differs from ``current``.

    Empty means they agree. The phrases are for a one-line message to the user,
    so they name the aspect that changed rather than describing it fully; the
    sidecar itself holds the values.
    """
    if not isinstance(recorded, Mapping):
        return ["no usable fingerprint was recorded"]
    if recorded.get("fingerprint_format") != current["fingerprint_format"]:
        return ["the fingerprint is in format %s, this version writes format %s"
                % (recorded.get("fingerprint_format"),
                   current["fingerprint_format"])]

    found: list[str] = []
    if recorded.get("analysis_version") != current["analysis_version"]:
        found.append("analysis version (%s, now %s)"
                     % (recorded.get("analysis_version"),
                        current["analysis_version"]))

    missing = object()
    for part, label in (("config", ""), ("sweep_overrides", "sweep option ")):
        was = recorded.get(part)
        was = was if isinstance(was, Mapping) else {}
        now = current[part]
        for name in sorted(set(was) | set(now)):
            before, after = was.get(name, missing), now.get(name, missing)
            if before == after:
                continue
            if before is missing:
                found.append("%s%s (added, %s)" % (label, name, _short(after)))
            elif after is missing:
                found.append("%s%s (removed, was %s)" % (label, name, _short(before)))
            else:
                found.append("%s%s (%s, now %s)"
                             % (label, name, _short(before), _short(after)))

    was_files = recorded.get("input_files")
    was_files = was_files if isinstance(was_files, Mapping) else {}
    for name, digest in current["input_files"].items():
        before = was_files.get(name, missing)
        if before == digest:
            continue
        if digest is None:
            found.append("%s (now missing)" % name)
        elif before is None or before is missing:
            found.append("%s (now present)" % name)
        else:
            found.append("%s (contents changed)" % name)
    return found


def run_sweep(prepared: PreparedExperiment, save: bool = True, **kwargs) -> SweepResult:
    """Fit the pipeline grid and, if asked, write the results tables.

    Extra keyword arguments go to :func:`spyblianalyzer.sweep.sweep`; pass
    ``subtract_reference_options=(False,)`` when there is no reference sensor.

    With ``save``, the three tables are written and a fourth, small file with
    them: ``<name>_sweep_inputs.json``, the fingerprint of the inputs these
    results came from (see :func:`input_fingerprint`). It is what lets
    ``spybli pick`` tell a cache of this experiment from a cache of an earlier
    version of it, and this is the only place it is written -- a saved sweep
    and its fingerprint are produced by one function so they cannot disagree.
    """
    config = prepared.config
    options = dict(
        concentrations_nM=prepared.ladder_nM,
        reference_map=prepared.reference_map,
        keys_to_fit=prepared.fit_targets,
        kass_kdiss_guess=tuple(config.kass_kdiss_guess),
        Rmax_guess=config.Rmax_guess,
    )
    if not prepared.reference_map:
        options["subtract_reference_options"] = (False,)
    options.update(kwargs)
    options["all_merged_options"] = (False,)
    if config.inter_step_correction == "full":
        options["association_begins_at_zero_options"] = (False,)
    if prepared.reference_inputs is not None:
        options["reference_inputs"] = prepared.reference_inputs

    # Repeated from prepare() rather than trusted from it: a caller may pass
    # concentrations_nM here, which replaces the ladder prepare() checked, and
    # a PreparedExperiment can be assembled without going through prepare().
    _check_concentration_count_matches_the_data(
        prepared.sensors, options["concentrations_nM"],
        "the concentrations_nM passed to run_sweep" if "concentrations_nM" in kwargs
        else prepared.ladder_source)

    result = sweep(prepared.sensors, prepared.smoothed, **options)
    prepared.label_fits(result.fits.values(), options["concentrations_nM"])

    if save:
        labels = table_config(config, prepared.plate)
        _reference_columns(result.to_frame(), labels, "protein").to_csv(
            config.output_file("%s_all_fits.csv" % config.name), index=False)
        quality = result.quality()
        _reference_columns(quality, labels, "protein").to_csv(
            config.output_file("%s_fit_quality.csv" % config.name), index=False)
        result.mean_quality(quality=quality).to_csv(
            config.output_file("%s_fit_quality_mean.csv" % config.name), index=False)
        write_input_fingerprint(config, kwargs)
    return result


def finalise(prepared: PreparedExperiment, save: bool = True
             ) -> dict[str, ConcentrationSeriesFit]:
    """Refit each sample with its chosen pipeline and write the final outputs.

    Reads ``champion_combos`` from the config, in either of the forms it
    accepts -- a mapping of pipeline fields, or the original's combo string.
    A sample whose model is ``None`` is processed and plotted but not fitted,
    which is how a non-binder or a reference trace is shown alongside the fits.

    With ``save``, writes three tables and the final figure -- and, when the
    config gives both molecular weights and the loading amounts exist, a
    fourth, ``<name>_rmax_plausibility.csv`` (see :func:`rmax_plausibility`).
    Two of the tables carry the fit diagnostics:

    ``<name>_final_fit_results.csv``
        One row per fitted quantity, as before, now with ``determined`` and
        ``verdict`` beside each number (see
        :meth:`~spyblianalyzer.analysis.ConcentrationSeriesFit.to_frame`).
    ``<name>_final_fit_diagnostics.csv``
        One row per sample: the verdict and the evidence behind it, from
        :func:`verdicts`.

    The returned fits carry the same information --
    ``fit.verdict()``, ``fit.converged``, ``fit.covariance_available``,
    ``fit.unidentifiable_parameters``, ``fit.condition_number`` -- so a caller
    reading it in Python does not need ``fit.result``.
    """
    config = prepared.config
    if not config.champion_combos:
        raise ValueError(
            "no champion_combos in the config - run the sweep and record one "
            "pipeline per sample, with 'spybli pick' or by hand")

    # The outputs below are the final table and the published figure, so they
    # have to cover what the config asked for; see the two checks for why
    # neither is left to be noticed in the result.
    _check_every_target_has_a_pipeline(config, prepared)
    _check_concentration_count_matches_the_data(
        prepared.sensors, prepared.ladder_nM, prepared.ladder_source)

    # Before anything is fitted: a pipeline cannot subtract a reference its
    # sample does not have (a plate without one never borrows another's), and
    # its stick correction has to be usable -- said here, naming the sample,
    # rather than after the other samples' fits.
    for sample in config.champion_combos:
        if sample not in prepared.sensors:
            continue
        pipeline = config.champion_pipeline(sample)
        if sample not in prepared.reference_map and pipeline.subtract_reference:
            raise ValueError(
                "champion_combos gives %r subtract_reference: true, but no reference is "
                "assigned to it%s. Set subtract_reference: false for it."
                % (sample, " (its plate has none of its own, and a reference on another "
                           "plate is never used)" if prepared.plate is not None else ""))
        try:
            pipeline.corrected_concentrations(prepared.ladder_nM)
        except ValueError as error:
            raise ValueError("champion_combos for %r: %s" % (sample, error)) from None

    fits: dict[str, ConcentrationSeriesFit] = {}
    for sample in config.champion_combos:
        if sample in prepared.dropped:
            warnings.warn("champion_combos names %r, which prepare() left out (a phase "
                          "with no measured point); it is not in the final outputs"
                          % sample, stacklevel=2)
            continue
        if sample not in prepared.sensors:
            raise KeyError("champion_combos names %r, which is not a sample in "
                           "this experiment (%s)" % (sample, list(prepared.sensors)))
        pipeline = config.champion_pipeline(sample)

        reference = smoothed_reference = None
        raw, smoothed = prepared.sensors, prepared.smoothed
        if pipeline.subtract_reference:
            raw, smoothed = prepared.reference_inputs or (raw, smoothed)
            reference_name = prepared.reference_map[sample]
            reference = raw[reference_name]
            smoothed_reference = smoothed[reference_name]

        aligned, aligned_smoothed = apply_pipeline(
            pipeline, raw[sample], smoothed[sample],
            reference, smoothed_reference)

        fits[sample] = fit_concentration_series(
            aligned_smoothed if pipeline.fit_smoothed else aligned,
            pipeline.corrected_concentrations(prepared.ladder_nM),
            model=pipeline.model,
            kass_kdiss_guess=tuple(config.kass_kdiss_guess),
            Rmax_guess=config.Rmax_guess, label=sample)

    prepared.label_fits(fits.values(), prepared.ladder_nM)
    return _finish_fits(prepared, fits, save)


def _finish_fits(prepared, fits, save, *, amounts=None, screen=False):
    """Publish selected fits, including those already evaluated by the automatic screen."""
    config = prepared.config
    _warn_about_unusable_fits(fits)
    plausibility = rmax_plausibility(prepared, fits, amounts=amounts)

    if save:
        prefix = "diagnostics/" if screen else f"{config.name}_"
        plausibility_file = config.output_file(prefix + "rmax_plausibility.csv")
        if plausibility is not None:
            plausibility.to_csv(plausibility_file, index=False)
        elif os.path.exists(plausibility_file):
            os.remove(plausibility_file)        # an earlier run's, beside this run's tables
        write_final_tables(fits, table_config(config, prepared.plate), screen=screen)
        source = pd.concat([f.source_data() for f in fits.values()], axis=1)
        curves = ("diagnostics/kinetic_curves.csv" if screen
                  else f"{config.name}_final_fit_source_data.csv")
        source.to_csv(config.output_file(curves), index=False)

        if not screen:
            save_final_figures(prepared, fits)
    return fits


def final_figures(prepared, fits, *, show_verdict=True, verdicts=None, stem="final_fit"):
    config = prepared.config
    columns = ("KD (M)", "kass (1/Ms)", "kdiss (1/s)", "RMSE/range (%)")
    if show_verdict:
        columns += (plotting.VERDICT_COLUMN,)

    def draw(group, labels, colors):
        return plotting.plot_final_figure(
            list(group.values()), labels=labels, colors=colors, color_key=True,
            columns=columns, verdicts=verdicts)

    labels = prepared.plot_labels
    if verdicts is not None:
        for sample in fits:
            if not prepared.reference_map.get(sample):
                labels[sample] += " · no NTC"
    return plotting.grouped(f"{config.name}_{stem}", fits, labels,
                            prepared.reference_sensors, draw, prepared.reference_map)


def save_final_figures(prepared, fits, *, show_verdict=True, verdicts=None):
    """Export only the images, without recomputing any fits or tables."""
    figures = final_figures(prepared, fits, show_verdict=show_verdict, verdicts=verdicts)
    plotting.save_figures(prepared.config, figures, close=True)
    return list(figures)


def _check_every_target_has_a_pipeline(config: ExperimentConfig,
                                       prepared: PreparedExperiment) -> None:
    """Fail unless every sample the config asks for has a pipeline recorded.

    :func:`finalise` iterates ``champion_combos``, so a sample named in
    ``keys_to_fit`` with no entry there was simply skipped: the final table
    and the final figure came out with fewer samples than the experiment was
    configured to analyse, and nothing anywhere said so. That is the same
    shape of defect as a lost curve -- output that looks complete -- and it
    lands in the two files a collaborator actually reads.

    **Required, rather than allowed and announced.** ``keys_to_fit`` is
    already the recorded, reviewable way to say that this experiment covers
    fewer samples than its wells; a second way of covering fewer -- omitting a
    pipeline -- would let the outputs disagree with the config with nothing in
    either file to show it. So there is no partial mode: either the config
    asks for a sample, in which case it is in the outputs, or it does not ask
    for it.

    Note that the requirement is a pipeline *recorded*, not a fit *produced*.
    ``model: "None"`` is a deliberate, ordinary setting -- it plots a
    reference or a non-binder beside the fits without fitting it -- so a
    sample having a champion entry is not the same as its being fitted, and
    this check is on the entries rather than on the fits that come back.
    Extra entries are fine and stay fine: the worked example records one for
    its reference, which ``keys_to_fit`` does not name.
    """
    targets = prepared.fit_targets
    missing = [sample for sample in targets
               if sample not in config.champion_combos]
    if not missing:
        return
    asked_by = ("the config's keys_to_fit" if config.keys_to_fit is not None
                else "the config's sensors: mapping (every non-reference well)"
                if prepared.plate is None
                else "the .frd export's samples (every non-reference well)")
    raise ValueError(
        "%s names %s as %s to analyse, and the config records no "
        "champion_combos pipeline for %s. finalise() would leave %s out of "
        "the final results table, the diagnostics table and the final figure "
        "without saying so, and those files would look complete.\n"
        "  asked for:           %s\n"
        "  pipelines recorded:  %s\n"
        "  missing:             %s\n"
        "  samples in the data: %s\n"
        "Record a pipeline for each missing sample -- 'spybli pick "
        "<config> --sensor <sample>' after reading the sweep, or by hand. A "
        "sample that should be plotted but not fitted is recorded too, with "
        "model: \"None\". If it is not meant to be analysed at all, take it "
        "out of keys_to_fit, which is where this experiment says which "
        "samples it covers."
        % (asked_by,
           ", ".join(repr(sample) for sample in missing),
           "a sample" if len(missing) == 1 else "samples",
           "it" if len(missing) == 1 else "them",
           "it" if len(missing) == 1 else "them",
           ", ".join(targets) or "(nothing)",
           ", ".join(sorted(config.champion_combos)) or "(none)",
           ", ".join(missing),
           ", ".join(prepared.sensors) or "(none)"))


def write_final_tables(fits: Mapping[str, ConcentrationSeriesFit],
                       config: ExperimentConfig, *, screen=False) -> dict[str, str]:
    """Write final parameters and fit checks. Return both output paths."""
    if fits:
        results = pd.concat([f.to_frame() for f in fits.values()], ignore_index=True)
    else:
        results = pd.DataFrame(columns=list(RESULT_COLUMNS))
    paths = {
        "results": config.output_file("kinetic_parameters.csv" if screen
                                      else f"{config.name}_final_fit_results.csv"),
        "diagnostics": config.output_file("diagnostics/kinetic_fit_quality.csv" if screen
                                          else f"{config.name}_final_fit_diagnostics.csv"),
    }
    _reference_columns(results, config, "Variant").to_csv(paths["results"], index=False)
    _reference_columns(verdicts(fits), config, "Variant").to_csv(paths["diagnostics"], index=False)
    return paths


def _reference_columns(frame, config, sample_column):
    """Keep sensor identity and explicit no-reference decisions beside the results."""
    if config.reference_assignments is None:
        return frame
    frame = frame.copy()
    assignments = config.reference_assignments
    frame["sample_name"] = frame[sample_column].map(
        lambda sensor: config.reference_sources.get(sensor, {}).get("sample", sensor))
    frame["reference_sensor"] = frame[sample_column].map(assignments)

    def status(row):
        sensor = row[sample_column]
        if sensor not in assignments:
            return "reference control"
        if assignments[sensor] is None:
            return no_reference_status(config, sensor)
        if "subtract_ref" in row:
            subtracted = row["subtract_ref"]
        elif "combo" in row:
            from .sweep import Pipeline
            subtracted = Pipeline.from_combo_string(row["combo"]).subtract_reference
        else:
            subtracted = config.champion_pipeline(sensor).subtract_reference
        return "reference-subtracted" if subtracted else "not reference-subtracted (pipeline)"

    frame["reference_status"] = frame.apply(status, axis=1) if len(frame) else pd.Series(dtype=str)
    return frame


def verdicts(fits: Mapping[str, ConcentrationSeriesFit]) -> pd.DataFrame:
    """One row per sample: the verdict and the evidence behind it.

    This is what :func:`finalise` writes to
    ``<name>_final_fit_diagnostics.csv``, exposed so a caller driving the
    workflow directly can get the same table without assembling it from
    :class:`~spyblianalyzer.fitting.FitResult` internals. The columns are
    :data:`~spyblianalyzer.analysis.FINAL_DIAGNOSTIC_COLUMNS`.

    Every sample named in ``fits`` gets a row, including one fitted with model
    ``None``. Those samples contribute no rows at all to the long results
    table -- they have no fitted quantities -- so without this table a
    deliberately unfitted trace is indistinguishable from a sample that was
    forgotten.
    """
    rows = [fit.diagnostics() for fit in fits.values()]
    return pd.DataFrame(rows, columns=list(FINAL_DIAGNOSTIC_COLUMNS))


def _warn_about_unusable_fits(fits: Mapping[str, ConcentrationSeriesFit]) -> None:
    """Warn, once per sample, about a final fit that is not usable.

    ``finalise`` is the end of the automated path: after it the numbers are in
    a file, and whoever reads that file may never have watched the run. A
    workflow driven from a script rather than from ``run_analysis.py`` prints
    nothing at all, so without this the verdict would reach the output files
    and stop there.

    ``"not fitted"`` is not warned about. It is what model ``None`` is for --
    a reference or non-binder plotted beside the fits -- so it is a choice
    recorded in the config, not a problem with a result.

    The message does not name an output file: this runs whether or not
    ``finalise`` was asked to save, and pointing at a file that may not have
    been written would send the reader looking for it.
    """
    for sample, fit in fits.items():
        verdict = fit.verdict()
        if verdict in ("usable", "not fitted"):
            continue
        warnings.warn(
            "final fit for sample %r is %s - the same verdict is on every row "
            "of that sample in the final fit results, with the evidence in the "
            "diagnostics table beside it" % (sample, verdict),
            stacklevel=3)


def analyse_loading(prepared: PreparedExperiment, save: bool = True, *, amounts=None):
    """Fit the loading step and report the concentration proxies.

    Returns ``(fits, table)``, or ``(None, None)`` when no well has a loading
    step: the config sets no ``loading_index`` (CSV input), or the export has
    no loading step for any sample. Each well's series comes from its own
    loading run, at its own ``loading_index``.

    With ``save`` it writes ``<name>_loading_fit_results.csv`` and
    ``<name>_loading.png`` -- the published method, on the curves without the
    ntc subtracted, as they always were -- and the loading table and figure of
    :func:`rank_loading`. In ``full`` mode, the same workflow also saves a
    paired diagnostic comparison for samples with a loading reference.
    A sample (not a reference) whose loading fit is not
    a result (:data:`~spyblianalyzer.loading.UNUSABLE_LOADING_VERDICTS`) is
    warned about, as an unusable kinetic fit is.
    """
    config = prepared.config
    aligned, fits, table = _loading_fits(prepared)
    if save and aligned:
        table.to_csv(config.output_file(f"{config.name}_loading_fit_results.csv"), index=False)
        figures = _loading_figures(
            prepared, "loading", aligned, fits=fits,
            title="Loading (step-corrected)" if config.inter_step_correction == "full" else "Loading")
        plotting.save_figures(config, figures)
        ranking, source = _loading_ranking(prepared, aligned, fits, amounts=amounts)
        _write_loading_ranking(prepared, aligned, ranking, source)
    return fits, table


def _loading_fits(prepared):
    aligned = _aligned_loading(prepared)
    if not aligned:
        return aligned, None, None
    fits = _fit_aligned_loading(aligned, prepared.reference_sensors)
    table = loading.loading_table(fits)
    for sample, fit in fits.items():
        if not fit.is_reference and fit.not_a_result():
            warnings.warn("loading fit for sample %r is %s - its concentration proxy is not a "
                          "measurement; the loading amounts are read without a fit"
                          % (sample, fit.verdict()), stacklevel=2)

    return aligned, fits, table


def screen_loading(prepared, amounts):
    """Keep the original numerical exports, drawing just the paired comparison."""
    aligned, fits, table = _loading_fits(prepared)
    if not aligned:
        return None, {}
    config = prepared.config
    table.to_csv(config.output_file("diagnostics/loading_fit_results.csv"), index=False)
    ranking, source = _loading_ranking(prepared, aligned, fits, amounts=amounts)
    ranking.table.to_csv(config.output_file("loading_results.csv"), index=False)
    net = _net_loading_display(prepared, aligned, ranking, reference_aligned=source)
    return ranking.table, _loading_comparison(prepared, source, net, ranking, screen=True)


def _loading_figures(prepared, stem, data, *, labels=None, **options):
    def draw(group, names, colors):
        return plotting.plot_loading(group, sample_names=names, colors=colors, **options)

    return plotting.grouped(f"{prepared.config.name}_{stem}", data, labels or prepared.plot_labels,
                            prepared.reference_sensors, draw, prepared.reference_map)


def _aligned_loading(prepared: PreparedExperiment, *, for_reference=False,
                     samples=None) -> dict[str, PhaseSeries]:
    """Every loading well's series, aligned as the loading fits read it.

    Each well's series comes from its own loading run, at its own
    ``loading_index``; empty when no well has a loading step. A well whose
    steps around the binder are not SpyCatcher loading, baseline, binder,
    baseline -- or that has none after it -- is left out, with a warning:
    a fit would read another step as the baseline.
    """
    aligned: dict[str, PhaseSeries] = {}
    for sample, source in prepared.wells.items():
        if source.loading_index is None or (samples is not None and sample not in samples):
            continue
        run = source.loading_run
        by_sensor = (run.boundary_by_sensor if for_reference and run.boundary_by_sensor
                     else run.by_sensor)
        steps = getattr(source.loading_run, "assay_steps", None)
        types = (steps["Step Type Name"].to_dict()
                 if steps is not None and "Step Type Name" in steps else None)
        try:
            problem = loading.layout_mismatch(list(by_sensor), source.loading_index, types,
                                              (-2, -1, 0, 1))
            series = None if problem else loading.build_loading_series(
                by_sensor, source.well, source.loading_index, include_spycatcher_loading=True)
        except (IndexError, KeyError, ValueError) as error:
            problem = str(error) or type(error).__name__
        if problem:
            warnings.warn("sample %r: its loading step cannot be read (%s); it is left out "
                          "of the loading fits and the loading table" % (sample, problem),
                          stacklevel=3)
            continue
        aligned[sample] = phases.align(
            series, association_start_time_to_zero=True, all_merged=False,
            association_begins_at_zero=False)
    return aligned


def _fit_aligned_loading(aligned: Mapping[str, PhaseSeries], reference_names=None):
    """Fit each loading trace using the plateau estimated from samples."""
    # The shared plateau bounds every sample's loading fit, so it is estimated
    # from the samples alone. A reference sensor carries no binder: its trace
    # says nothing about the capacity the samples share, and fitting it in
    # pulls that capacity -- and with it every sample's proxy -- towards a
    # sensor that did not load. With no sample to estimate from, the fits run
    # unbounded rather than bounded by a reference.
    samples = [name for name in aligned
               if not (phases.looks_like_reference(name) if reference_names is None
                       else name in reference_names)]
    Rmax_center = (loading.estimate_global_Rmax(aligned, sensors=samples)[0]
                   if samples else None)
    fits = loading.fit_loading(aligned, Rmax_center=Rmax_center)
    if reference_names is not None:
        for name, fit in fits.items():
            fit.reference_override = name in reference_names
    return fits


def rank_loading(prepared: PreparedExperiment,
                 save: bool = True) -> loading_ranking.LoadingRanking | None:
    """The loading table: each binder's k_half, state, comparisons and rank.

    :func:`spyblianalyzer.loading_ranking.rank_binders` on the series
    :func:`analyse_loading` builds, plate by plate, each sample against its own
    plate's ntc (none when its plate has none). With ``save``:
    ``<name>_loading.csv`` (one row per well that loads, everything the
    comparisons rest on) and ``<name>_loading_net.png`` (the curves k_half was
    read on, with each half capacity and its crossing), plus
    ``<name>_loading_agreement.png`` (whole-step fit vs k_half) and
    ``<name>_loading_legacy_scatter.png`` (unsubtracted fit proxy vs 5 s slope).
    None when no well has a loading step.
    """
    aligned = _aligned_loading(prepared)
    if not aligned:
        return None
    fits = _fit_aligned_loading(aligned, prepared.reference_sensors)
    ranking, source = _loading_ranking(prepared, aligned, fits)
    if save:
        _write_loading_ranking(prepared, aligned, ranking, source)
    return ranking


def _loading_ranking(prepared, aligned, published_fits, *, amounts=None):
    runs = {sample: (source.loading_run.label, source.loading_run.start)
            for sample, source in prepared.wells.items() if source.loading_run is not None}
    plates = {sample: octet._plate_of(source.well) for sample, source in prepared.wells.items()}
    reference_aligned = None
    if prepared.reference_inputs is not None:
        reference_aligned = _aligned_loading(prepared, for_reference=True, samples=aligned)
    if amounts is None:
        amounts = loading_amounts(prepared)
    ranking = loading_ranking.rank_binders(
        aligned, amounts, prepared.reference_map,
        prepared.config.binder_mw_kDa, plates=plates, runs=runs,
        published_fits=published_fits, reference_aligned=reference_aligned,
        reference_names=getattr(prepared, "reference_sensors", None))
    return ranking, reference_aligned or aligned


def _net_loading_display(prepared, aligned, ranking, *, reference_aligned):
    """Extend the existing net binder trace with surrounding steps for the plot."""
    referenced = ranking.table.set_index("sample")["ntc_subtracted"]
    display = {}
    for sample, binder in ranking.net.items():
        series = PhaseSeries(aligned[sample])
        if referenced[sample]:
            reference = prepared.reference_map[sample]
            surroundings = PhaseSeries((key, xy) for key, xy in reference_aligned[sample].items()
                                       if key != "association")
            series.update(phases.subtract_reference(surroundings, reference_aligned[reference]))
        series["association"] = binder["association"]
        display[sample] = series
    return display


def _loading_comparison(prepared, before_source, net, ranking, *, screen=False):
    """Compare the same samples and fit times before and after their reference subtraction."""
    rows = ranking.table.set_index("sample")
    samples = [sample for sample in net if rows.at[sample, "ntc_subtracted"]]
    if not net or (not samples and not screen):
        return {}
    references = list(dict.fromkeys(prepared.reference_map[sample] for sample in samples))
    # Keep unpaired binders in their original group on the left only.
    names = list(net) if screen else samples
    before = {name: before_source[name] for name in names + references}
    after = {name: net[name] for name in samples}
    before_curves, after_curves = {}, {}
    records = []
    for sample in samples:
        times, raw = before[sample]["association"]
        _, corrected = after[sample]["association"]
        valid = np.isfinite(times) & np.isfinite(raw) & np.isfinite(corrected)
        reference = prepared.reference_map[sample]
        record = dict(sample=sample, well=prepared.wells[sample].well,
                      reference=reference, reference_well=prepared.wells[reference].well,
                      n_fit_points=int(valid.sum()))
        for side, signal, curves in (("before", raw, before_curves),
                                     ("after", corrected, after_curves)):
            stats = dict.fromkeys(("intercept_nm", "amplitude_nm", "k_per_s",
                                   "rmse_first_5_retained_s_nm", "rmse_fit_window_nm"), np.nan)
            if record["n_fit_points"] < 3:
                status = "fewer than 3 shared points"
            else:
                try:
                    curves[sample], stats = loading.fit_loading_onset(times, signal, valid)
                    status = "fitted"
                except RuntimeError:
                    status = "did not converge"
            record.update({f"{side}_{key}": value for key, value in stats.items()})
            record[f"{side}_status"] = status
        records.append(record)

    config = prepared.config
    if records:
        filename = ("diagnostics/loading_fits_before_after_ntc.csv" if screen
                    else f"{config.name}_loading_paired_fits.csv")
        pd.DataFrame(records).to_csv(config.output_file(filename), index=False)
    labels = prepared.plot_labels
    if screen:
        for ref in references:
            labels[ref] = f"NTC · {prepared.wells[ref].well}"
        for name in names:
            if name not in after:
                labels[name] += " · no NTC"
            elif len(references) > 1:
                labels[name] += f" · ref {prepared.wells[prepared.reference_map[name]].well}"
    before_labels = labels.copy()
    after_labels = labels.copy()
    for row in records:
        for side, display in (("before", before_labels), ("after", after_labels)):
            if row[f"{side}_status"] != "fitted":
                display[row["sample"]] += " · " + row[f"{side}_status"]
    before_name = "loading_before_ntc" if screen else "loading_paired_before"
    after_name = "loading_after_ntc" if screen else "loading_paired_after"
    figures = _loading_figures(
        prepared, before_name, before, title="Before reference subtraction",
        labels=before_labels, onset_curves=before_curves, references=references)
    if screen:
        plotting.title_binder_figures(figures, prepared.analyte,
                                      "Binder loading before NTC subtraction", names)
    paired_figures = {}
    if after:
        # Use the same group boundaries and colours even on partially paired plates.
        def draw_after(group, names, colors):
            paired = {key: after[key] for key in group if key in after}
            if not paired:
                return None
            return plotting.plot_loading(
                paired, sample_names=names, colors=colors, title="After reference subtraction",
                onset_curves=after_curves, marks=ranking.marks)

        paired_figures = plotting.grouped(f"{config.name}_{after_name}",
                                          {name: net[name] for name in names}, after_labels, [], draw_after)
        if screen:
            plotting.title_binder_figures(paired_figures, prepared.analyte,
                                          "Binder loading after NTC subtraction", names, paired=after)
        figures.update(paired_figures)
    plotting.match_loading_axes(figures)
    if screen:
        alignment = plotting.step_alignment(config.inter_step_correction)
        for name, fig in figures.items():
            stage = "No NTC subtraction"
            if name in paired_figures:
                count = sum(key in after for key in names[plotting.binder_slice(name)])
                stage = f"NTC subtracted ({plotting.binder_count(count)})"
            plotting.processing_footer(fig, f"{alignment} · {stage} · Unsmoothed traces")
    return figures


def _write_loading_ranking(prepared: PreparedExperiment, aligned,
                           ranking: loading_ranking.LoadingRanking, source) -> None:
    config = prepared.config
    full = config.inter_step_correction == "full"
    ranking.table.to_csv(config.output_file("%s_loading.csv" % config.name), index=False)
    states = ranking.table.set_index("sample")["state"]
    net = (_net_loading_display(prepared, aligned, ranking, reference_aligned=source)
           if full else ranking.net)
    labels = prepared.plot_labels
    figures = _loading_figures(
        prepared, "loading_net", net,
        labels={name: f"{labels[name]} · {states[name]}" for name in net},
        title="Loading, ntc subtracted where the plate has one", marks=ranking.marks)
    plotting.save_figures(config, figures)
    agreement = plotting.plot_loading_agreement(
        ranking.table, inter_step_correction=config.inter_step_correction)
    agreement.savefig(config.output_file("%s_loading_agreement.png" % config.name),
                      dpi=200, bbox_inches="tight")
    legacy_scatter = plotting.plot_loading_legacy_scatter(
        ranking.table, inter_step_correction=config.inter_step_correction)
    legacy_scatter.savefig(config.output_file("%s_loading_legacy_scatter.png" % config.name),
                           dpi=200, bbox_inches="tight")
    if full:
        plotting.save_figures(config, _loading_comparison(prepared, source, net, ranking))


def loading_amounts(prepared: PreparedExperiment) -> pd.DataFrame | None:
    """:func:`spyblianalyzer.loading.loading_amounts` for every well that loads.

    Each well from its own loading run and index, each sample corrected with
    its own reference (``reference_map``), and the occupancy with the config's
    binder MW when it gives one. None when no well has a loading step.
    """
    # Keep both the sample and NTC on their instrument scales for stable-window amounts.
    sources = {}
    for sample, source in prepared.wells.items():
        if source.loading_index is not None:
            run = source.loading_run
            sources[sample] = (run.instrument_by_sensor or run.by_sensor, source.well, source.loading_index)
    if not sources:
        return None
    step_types = {}
    for sample, source in prepared.wells.items():
        steps = getattr(source.loading_run, "assay_steps", None)
        if sample in sources and steps is not None and "Step Type Name" in steps:
            step_types[sample] = steps["Step Type Name"].to_dict()
    return loading.loading_amounts(sources, prepared.reference_map,
                                   prepared.config.binder_mw_kDa, step_types=step_types,
                                   reference_names=getattr(prepared, "reference_sensors", None))


def rmax_plausibility(prepared: PreparedExperiment,
                      fits: Mapping[str, ConcentrationSeriesFit], *, amounts=None) -> pd.DataFrame | None:
    """Each final fit's Rmax against the surface's capacity, with a warning per flag.

    :func:`spyblianalyzer.loading.rmax_plausibility`. None -- and nothing is
    written -- when the config gives no binder or analyte MW, or no well has a
    loading step. A separate table rather than columns of the final ones, which
    stay as they were.
    """
    config = prepared.config
    if config.binder_mw_kDa is None or config.analyte_mw_kDa is None:
        return None
    if amounts is None:
        amounts = loading_amounts(prepared)
    if amounts is None:
        return None
    table = loading.rmax_plausibility(fits, amounts, config.analyte_mw_kDa)
    for _, row in table[table["flag"] != ""].iterrows():
        warnings.warn("sample %r: its fitted Rmax is %.3g times what one analyte per "
                      "captured binder would give (%.3f nm): %s"
                      % (row["sample"], row["r"], row["E_nm"], row["flag"]), stacklevel=3)
    return table
