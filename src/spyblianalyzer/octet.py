"""Reading the Octet's own ``.frd`` files instead of hand-typed settings.

The CSV path needs two exports -- the time-interpolated data and the assay step
table -- and a config in which everything else is typed by hand: the analyte
ladder, the sample in each well, which step is the baseline and which the
binder loading.

The instrument already records all of it. Each ``.frd`` file is one sensor
(well) in one acquisition: an XML document holding the sensor position, the run
it belongs to, and per step its type, sample, molar concentration, planned and
actual duration and the trace itself. This module reads those files and turns
them into

* for each run, the **same two tables** the CSV path produces --
  ``raw_data`` shaped like :func:`spyblianalyzer.io.read_time_interpolated_data`
  and ``assay_steps`` like :func:`spyblianalyzer.io.read_assay_steps` (plus a
  ``Step Type`` column) -- so :func:`spyblianalyzer.phases.separate_into_phases`
  takes them unmodified;
* per well, what is typed by hand today: the sample name, whether it is the
  reference, the analyte, the ladder in nM, and the loading and kinetic runs it
  was measured in;
* a list of assembly findings. :meth:`OctetPlate.raise_if_stopped` raises
  on a **stop** and allows a **note**. Parsing errors may raise earlier.

Octet export conventions:

* The unit of acquisition is the *run*: sensors sharing ``RunID`` **and**
  ``StartDateTime``. An Octet K2 reads two sensors at a time, so one plate is
  normally several runs, and sensors in one run share one time axis. The
  ``RunID`` alone is not enough -- it is the same for every pair of a plate.
* Traces are base64-encoded little-endian float32 (``AssayXData``,
  ``AssayYData``). The time stamps are the real acquisition times, which jitter
  by a few ms and drift up to ~10 ms late over an hour; the instrument's own
  time-interpolated CSV moves the same samples onto a nominal 0.2 s grid.
  Times are kept as recorded, rounded to the millisecond.
* Roles come from ``StepType`` (``BASELINE``, ``LOADING``, ``ASSOC``,
  ``DISASSOC``), never ``StepName``: one export names three different
  associations ``Association4``.
* A step that was cut short shows only as ``ActualTime < AssayTime``;
  ``StepStatus`` still reads ``OK``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import phases
from .config import check_analyte_concentrations

__all__ = [
    "STOP",
    "NOTE",
    "ASSAY_STEP_COLUMNS",
    "Problem",
    "OctetExportError",
    "Step",
    "FrdFile",
    "Run",
    "Well",
    "OctetPlate",
    "read_frd",
    "read_octet_export",
    "list_analytes",
    "assemble",
    "export_digest",
    "add_arguments",
    "run",
]

STOP = "stop"
NOTE = "note"

#: The columns of :attr:`Run.assay_steps`: those of
#: :func:`spyblianalyzer.io.read_assay_steps`, then the ``.frd`` StepType.
ASSAY_STEP_COLUMNS = ("Assay", "Step Number", "Step Name", "Step Time", "Step Type Name",
                      "Sample Location", "Step Begins", "Step Ends", "Step Type")

_TIME = "Time (s)"
_NM_PER_UNIT = {"pM": 1e-3, "nM": 1.0, "uM": 1e3, "µM": 1e3, "μM": 1e3,
                "mM": 1e6, "M": 1e9}
_TYPE_NAMES = {"BASELINE": "Baseline", "LOADING": "Loading",
               "ASSOC": "Association", "DISASSOC": "Dissociation"}
_LETTERS = {"BASELINE": "B", "LOADING": "L", "ASSOC": "A", "DISASSOC": "D"}
_KINETIC = {"ASSOC", "DISASSOC"}


#: The role of a reference well that is not used because the plate has another.
UNUSED_REFERENCE = "unused reference"
#: The role of a well whose sample is measured completely on another well.
UNUSED_REPEAT = "unused repeat"
#: The role of a well whose run stopped before the plate's last association
#: and was not repeated.
STOPPED_EARLY = "stopped early"
#: The roles of the wells an analysis uses.
USED_ROLES = ("sample", "reference")

#: A LOADING SampleID naming SpyCatcher (``SC12.5nM``, ``SpyCatcher003``) or
#: SpyTag (``ST``, ``SpyTag003``): the prefix not followed by a letter, so
#: ``scFv_12`` and ``Stefan`` are neither.
_SPYCATCHER = re.compile(r"(sc|spycatcher)(?![a-z])", re.IGNORECASE)
_SPYTAG = re.compile(r"(st|spytag)(?![a-z])", re.IGNORECASE)


@dataclass(frozen=True)
class Problem:
    """One finding: ``severity`` is :data:`STOP` or :data:`NOTE`."""

    severity: str
    message: str

    def __str__(self) -> str:
        return "%s  %s" % (self.severity.upper(), self.message)


class OctetExportError(ValueError):
    """Raised by :meth:`OctetPlate.raise_if_stopped` when a stop problem exists."""


@dataclass(eq=False)
class Step:
    """One step of one sensor, as recorded."""

    index: int                      #: 0-based position: the phase key of the CSV path
    type: str                       #: StepType: BASELINE, LOADING, ASSOC, DISASSOC
    name: str
    sample_id: str
    concentration: float            #: MolarConcentration as recorded; -1 is "none"
    units: str                      #: MolarConcUnits as recorded
    concentration_nM: float | None  #: None if there is none, or the unit is unknown
    planned_s: float                #: AssayTime
    actual_s: float                 #: ActualTime
    cycle_s: float                  #: CycleTime, the sampling interval
    location: str                   #: sample well, e.g. ``p1A7``
    times: np.ndarray = field(repr=False)
    signal: np.ndarray = field(repr=False)

    @property
    def truncated(self) -> bool:
        """Ran shorter than planned by at least one sample."""
        return self.actual_s < self.planned_s - self.cycle_s


@dataclass(eq=False)
class FrdFile:
    """One ``.frd`` file: one well in one run."""

    path: str
    well: str
    run_id: str
    start: str
    steps: list[Step]
    problems: list[Problem] = field(default_factory=list)
    #: ExperimentInfo PlateName: the sample plate, the same for every run of one.
    plate: str = ""

    @property
    def folder(self) -> str:
        return os.path.basename(os.path.dirname(self.path))

    @property
    def sequence(self) -> str:
        """The step types as letters, e.g. ``B A D A D``."""
        return " ".join(_LETTERS.get(step.type, "?") for step in self.steps)


@dataclass(eq=False)
class Run:
    """Sensors acquired together; one (raw data, assay steps) pair."""

    run_id: str
    start: str
    folder: str
    kind: str                   #: ``loading``, ``kinetic``, ``full`` or ``other``
    files: list[FrdFile]        #: one per well, in plate order
    raw_data: pd.DataFrame      #: as io.read_time_interpolated_data returns
    assay_steps: pd.DataFrame   #: as io.read_assay_steps returns, plus Step Type
    #: The BASELINE step immediately before the first ASSOC, or None.
    baseline_index: int | None = None
    #: The LOADING step that loads the samples (not a reagent), or None.
    loading_index: int | None = None
    #: The PlateName of its files.
    plate: str = ""

    @property
    def label(self) -> str:
        return "%s %s" % (self.folder, self.start)

    @property
    def wells(self) -> list[str]:
        return [f.well for f in self.files]

    def file(self, well: str) -> FrdFile:
        return next(f for f in self.files if f.well == well)


@dataclass(eq=False)
class Well:
    """One well across the runs it was measured in."""

    name: str
    loading_run: Run | None = None
    kinetic_run: Run | None = None
    sample: str | None = None
    #: ``reference``, ``sample``, ``no sample``, :data:`UNUSED_REFERENCE`,
    #: :data:`UNUSED_REPEAT`, or ``unknown`` with no loading run.
    role: str = "unknown"
    #: The step of ``loading_run`` that loaded this well's sample.
    loading_index: int | None = None
    analyte: str | None = None
    ladder_nM: list[float | None] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)
    #: Original sample label; per-sensor analyses use name as the internal key.
    display_name: str | None = None

    @property
    def mode(self) -> str:
        """``full`` (one run), ``split`` (two), or which half is missing."""
        if self.loading_run is not None and self.loading_run is self.kinetic_run:
            return "full"
        if self.loading_run is not None and self.kinetic_run is not None:
            return "split"
        return "loading only" if self.kinetic_run is None else "kinetic only"

    @property
    def baseline_index(self) -> int | None:
        """The baseline step of this well's kinetic run."""
        return None if self.kinetic_run is None else self.kinetic_run.baseline_index


@dataclass(eq=False)
class OctetPlate:
    """A whole export: its runs, its wells, and everything found wrong with it."""

    source: str
    runs: list[Run]
    wells: dict[str, Well]
    problems: list[Problem]
    #: The SampleIDs of the SpyCatcher and SpyTag LOADING steps.
    reagents: list[str] = field(default_factory=list)
    #: Well -> the reference well it is subtracted against: its own plate's. A
    #: well on a plate without a reference has no entry.
    reference_of: dict[str, str] = field(default_factory=dict)

    @property
    def stops(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == STOP]

    @property
    def notes(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == NOTE]

    @property
    def references(self) -> list[str]:
        """Wells whose sample is a reference."""
        return [w.name for w in self.wells.values() if w.role == "reference"]

    @property
    def sensors(self) -> dict[str, str]:
        """Well -> sample name, for the wells that have a sample."""
        return {w.name: w.sample for w in self.wells.values() if w.sample}

    def select_samples(self, selectors, field="keys_to_fit", allow_unknown=False):
        """Resolve unique sample labels or sensor IDs to the analysis keys."""
        from .selection import resolve_wells

        labels = {w.name: w.display_name or w.sample for w in self.wells.values() if w.sample}
        return [self.wells[name].sample if name in self.wells else name
                for name in resolve_wells(selectors, labels, field, allow_unknown)]

    @property
    def analyte(self) -> str | None:
        """The analyte most wells were measured against."""
        common = _most_common_kinetics(self.wells.values())
        return None if common is None else common[0]

    @property
    def ladder_nM(self) -> list[float | None] | None:
        """The ladder most wells were measured with, in nM."""
        common = _most_common_kinetics(self.wells.values())
        return None if common is None else list(common[1])

    def table(self) -> pd.DataFrame:
        """One row per well."""
        rows = []
        for w in self.wells.values():
            rows.append({
                "well": w.name,
                "sample": w.display_name or w.sample or "",
                "role": w.role,
                "loading run": w.loading_run.label if w.loading_run else "",
                "kinetic run": w.kinetic_run.label if w.kinetic_run else "",
                "mode": w.mode,
                "analyte": w.analyte or "",
                "ladder (nM)": _format_ladder(w.ladder_nM),
                "truncated steps": "; ".join(w.truncated),
            })
        return pd.DataFrame(rows, columns=["well", "sample", "role", "loading run",
                                           "kinetic run", "mode", "analyte",
                                           "ladder (nM)", "truncated steps"])

    def report(self) -> str:
        """Plain-text report: runs, wells, problems, verdict."""
        n_files, n_runs = sum(len(r.files) for r in self.runs), len(self.runs)
        lines = ["Octet export: %s" % self.source,
                 "%d sensor file%s in %d run%s." % (n_files, "" if n_files == 1 else "s",
                                                   n_runs, "" if n_runs == 1 else "s"),
                 "", "Runs"]
        for r in self.runs:
            lines.append("  %s  [%s]  wells %s" % (r.label, r.kind, ", ".join(r.wells)))
            lines.append("      steps %s   baseline_index=%s  loading_index=%s"
                         % (r.files[0].sequence, _dash(r.baseline_index), _dash(r.loading_index)))
        plates: dict[str, list[str]] = {}
        for r in self.runs:
            plates.setdefault(r.plate, []).append(r.label)
        if len(plates) > 1:
            lines += ["", "Plates (wells are named plate/position)"]
            lines += ["  %s: %s" % (name or "unnamed", "; ".join(labels))
                      for name, labels in plates.items()]
        lines += ["", "Reagents (the SpyCatcher and SpyTag LOADING steps): %s"
                  % (", ".join(self.reagents) or "none"), "", "Wells"]
        with pd.option_context("display.width", 250, "display.max_colwidth", 80):
            lines += ["  " + line for line in self.table().to_string(index=False).splitlines()]
        lines += ["", "Problems: %d stop, %d note%s"
                  % (len(self.stops), len(self.notes), "" if len(self.notes) == 1 else "s")]
        lines += ["  %s" % p for p in self.stops + self.notes]
        lines.append("")
        if self.stops:
            lines.append("Result: STOP -- the analysis must not proceed until the %d stop "
                         "problem%s above %s fixed in the data."
                         % (len(self.stops), "" if len(self.stops) == 1 else "s",
                            "is" if len(self.stops) == 1 else "are"))
        else:
            lines.append("Result: OK -- no stop problems.")
        return "\n".join(lines) + "\n"

    def raise_if_stopped(self) -> None:
        """Raise :class:`OctetExportError` listing every stop problem, if any."""
        if self.stops:
            raise OctetExportError(
                "the Octet export %s has %d problem%s that stop the analysis:\n%s"
                % (self.source, len(self.stops), "" if len(self.stops) == 1 else "s",
                   "\n".join("  - %s" % p.message for p in self.stops)))


# --------------------------------------------------------------------------
# Reading one file


def _text(element, tag: str) -> str:
    found = None if element is None else element.find(tag)
    return "" if found is None or found.text is None else found.text.strip()


def _number(text: str, default: float = float("nan")) -> float:
    try:
        return float(text)
    except ValueError:
        return default


def _decode(text: str) -> np.ndarray:
    """base64 little-endian float32 -> float64 array."""
    if not text:
        return np.empty(0)
    return np.frombuffer(base64.b64decode(text), dtype="<f4").astype(float)


def _to_nM(value: float, units: str) -> float | None:
    """``value`` in ``units`` as nM; None for -1 (none recorded) or an unknown unit."""
    if value == -1:
        return None
    factor = _NM_PER_UNIT.get(units.strip())
    return None if factor is None else value * factor


def read_frd(path: str, fileobj=None) -> FrdFile:
    """Read one ``.frd`` file (one well in one run).

    ``fileobj``, when given, is read instead of opening ``path`` -- a member of
    a zip archive, for instance -- and ``path`` only labels it. Raises if the
    file is not an Octet sensor file; problems with its content are returned in
    :attr:`FrdFile.problems` instead.
    """
    root = ET.parse(fileobj if fileobj is not None else path).getroot()
    kinetics = root.find("KineticsData")
    if root.tag != "ExperimentResults" or kinetics is None:
        raise ValueError("not an Octet sensor file (no ExperimentResults/KineticsData)")
    info = root.find("ExperimentInfo")
    well = _text(info, "SensorName")
    frd = FrdFile(path=path, well=well, run_id=_text(info, "RunID"),
                  start=_text(info, "StartDateTime"), steps=[],
                  plate=_text(info, "PlateName"))

    for index, element in enumerate(kinetics.findall("Step")):
        common = element.find("CommonData")
        step_type = _text(element, "StepType").upper()
        name = _text(element, "StepName")
        concentration = _number(_text(common, "MolarConcentration"), -1.0)
        units = _text(common, "MolarConcUnits")
        times = _decode(_text(element, "AssayXData"))
        signal = _decode(_text(element, "AssayYData"))
        where = "well %s, %s, step %d (%s '%s')" % (well, path, index, step_type, name)
        concentration_nM = _to_nM(concentration, units)
        # An ASSOC step's unit matters only if it is an analyte association,
        # which is known once the plate is assembled (a binder step may be
        # typed ASSOC); assemble() stops on those.
        if concentration != -1 and concentration_nM is None and step_type != "ASSOC":
            frd.problems.append(Problem(
                NOTE, "%s: concentration %g in unrecognised unit %r; known units are %s"
                % (where, concentration, units, ", ".join(_NM_PER_UNIT))))
        if len(times) != len(signal):
            frd.problems.append(Problem(STOP, "%s: %d time points but %d signal points"
                                        % (where, len(times), len(signal))))
            n = min(len(times), len(signal))
            times, signal = times[:n], signal[:n]
        frd.steps.append(Step(
            index=index, type=step_type, name=name, sample_id=_text(common, "SampleID"),
            concentration=concentration, units=units, concentration_nM=concentration_nM,
            planned_s=_number(_text(common, "AssayTime")),
            actual_s=_number(_text(element, "ActualTime")),
            cycle_s=_number(_text(element, "CycleTime"), 0.2),
            location="p%s%s%s" % (_text(common, "SamplePlate"), _text(common, "SampleRow"),
                                  _text(common, "SampleLocation")),
            # Milliseconds: below that the float32 stamps carry nothing.
            times=np.round(times, 3), signal=signal))
    return frd


# --------------------------------------------------------------------------
# Finding the files


def _skipped(parts: list[str]) -> bool:
    """Not a sensor file: macOS debris, hidden files, the software's Results/."""
    return (any(p == "__MACOSX" or p.lower() == "results" for p in parts[:-1])
            or parts[-1].startswith(".") or not parts[-1].lower().endswith(".frd"))


def _members(path: str):
    """``(label, opener)`` for every sensor file below ``path``, in a fixed order.

    A folder is walked, a ``.zip`` is read in place; the archive stays open
    while the caller iterates, so ``opener`` must be used before moving on.
    """
    if os.path.isdir(path):
        for directory, _, names in sorted(os.walk(path)):
            for name in sorted(names):
                full = os.path.join(directory, name)
                if not _skipped(os.path.relpath(full, path).split(os.sep)):
                    yield full, (lambda full=full: open(full, "rb"))
    else:
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                if not member.endswith("/") and not _skipped(member.split("/")):
                    yield "%s/%s" % (path, member), (lambda member=member: archive.open(member))


def _read_files(path: str) -> tuple[list[FrdFile], list[Problem]]:
    files, problems = [], []
    for label, opener in _members(path):
        try:
            with opener() as handle:
                frd = read_frd(label, handle)
        except (ET.ParseError, ValueError, OSError) as exc:
            problems.append(Problem(STOP, "could not read %s: %s" % (label, exc)))
            continue
        files.append(frd)
        problems.extend(frd.problems)
    return files, problems


def export_digest(path: str) -> str | None:
    """SHA-256 of the contents of an export's ``.frd`` files, or ``None``.

    What the analysis reads is the bytes of the sensor files, so that is what
    is hashed: each file's contents, digested, sorted, and digested together.
    Their names, the order they are stored in and the archive around them are
    left out, so re-zipping an export or unpacking it gives the same digest,
    and a change to any one file does not. ``None`` when the export cannot be
    read at all, which a fingerprint records as a change like any other.
    """
    try:
        digests = []
        for _, opener in _members(path):
            with opener() as handle:
                digests.append(hashlib.sha256(handle.read()).hexdigest())
    except (OSError, zipfile.BadZipFile):
        return None
    return hashlib.sha256("\n".join(sorted(digests)).encode()).hexdigest()


def _analytes_in_file(frd: FrdFile) -> set[str]:
    return {s.sample_id for s in frd.steps[_last_loading(frd.steps) + 1:]
            if s.type == "ASSOC" and s.sample_id}


def list_analytes(path: str) -> list[str]:
    """Analyte names recorded by FRD association steps, before plate validation."""
    return _analyte_names(*_read_files(path))


def _analyte_names(files, problems):
    unreadable = [p for p in problems if p.message.startswith("could not read ")]
    if unreadable:
        raise OctetExportError("\n".join(map(str, unreadable)))
    return sorted(set().union(*(_analytes_in_file(f) for f in files)))


def read_octet_export(path: str, sensors=None, references=None, *, analyte=None,
                      reference_assignments=None, _parsed=None) -> OctetPlate:
    """Read a plate from a ``.zip`` export or an unpacked folder.

    Every ``.frd`` below ``path`` is read, except inside ``__MACOSX`` or a
    ``Results`` folder and hidden files. Raises only if ``path`` does not
    exist; everything else found wrong is in :attr:`OctetPlate.problems`.
    ``sensors`` (well -> sample name) renames wells' samples, as in
    :func:`assemble`. With ``analyte``, select its sensor files and matching
    loading-only files before validation, and use sensor IDs as analysis keys.
    """
    if not os.path.exists(path):
        raise FileNotFoundError("no such file or folder: %s" % path)
    try:
        files, problems = _read_files(path) if _parsed is None else _parsed
    except zipfile.BadZipFile as exc:
        files, problems = [], [Problem(STOP, "%s is not a readable zip archive: %s"
                                       % (path, exc))]
    if not files and not problems:
        problems.append(Problem(STOP, "no .frd sensor file in %s (a Results folder, "
                                "hidden files and __MACOSX are skipped)" % path))
    if analyte is not None:
        # Keep IDs stable when selecting one analyte from a multi-plate export.
        if len({f.plate for f in files}) > 1:
            # Review and preparation share the original, unqualified FRD records.
            files = [replace(f, well="%s/%s" % (f.plate or "unnamed", f.well)) for f in files]
        selected = [f for f in files if analyte in _analytes_in_file(f)]
        if not selected:
            options = sorted(set().union(*(_analytes_in_file(f) for f in files)))
            raise ValueError(f"analyte {analyte!r} was not found. Available analytes: {options}")
        identities = {(f.plate, f.well) for f in selected}
        selected += [f for f in files if (f.plate, f.well) in identities
                     and not _analytes_in_file(f) and _last_loading(f.steps) >= 0]
        # Keep unreadable-file errors: their analyte cannot be established.
        file_problems = {id(p) for f in files for p in f.problems}
        problems = ([p for p in problems if id(p) not in file_problems]
                    + [p for f in selected for p in f.problems])
        files = selected
    return assemble(files, source=path, problems=problems, sensors=sensors,
                    references=references, individual_references=analyte is not None,
                    reference_assignments=reference_assignments)


# --------------------------------------------------------------------------
# Assembling runs and wells


def _plate_order(well: str):
    """Octet order: down each column, then the next column (C11, D11, ..., A12).

    With several plates a well is ``plate/position``, ordered by plate first.
    """
    plate, _, position = well.rpartition("/")
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", position)
    return ((plate, int(match.group(2)), match.group(1).upper(), "") if match
            else (plate, 10**9, "", position))


def _plate_of(well: str) -> str:
    """The plate part of a well name; empty for an export of one plate."""
    return well.rpartition("/")[0]


class _Findings:
    """Problems gathered per (severity, run, text), so a pair is one message."""

    def __init__(self):
        self._wells: dict[tuple[str, str, str], list[str]] = {}

    def add(self, severity: str, wells, run: Run | None, text: str) -> None:
        wells = [wells] if isinstance(wells, str) else list(wells)
        bucket = self._wells.setdefault((severity, run.label if run else "", text), [])
        for well in wells:
            if well not in bucket:
                bucket.append(well)

    def problems(self) -> list[Problem]:
        out = []
        for (severity, run, text), wells in self._wells.items():
            who = "%s %s" % ("well" if len(wells) == 1 else "wells", ", ".join(wells))
            out.append(Problem(severity, "%s%s: %s" % (who, ", run " + run if run else "", text)))
        return out


def _raw_data(files: list[FrdFile]) -> pd.DataFrame:
    def trace(f, attribute):
        return np.concatenate([getattr(s, attribute) for s in f.steps] or [np.empty(0)])

    frame = pd.concat({f.well: pd.Series(trace(f, "signal"), index=trace(f, "times"))
                       for f in files}, axis=1)
    frame.index = pd.Index(frame.index.to_numpy(dtype=float), name=_TIME)
    return frame


def _assay_steps(steps: list[Step]) -> pd.DataFrame:
    """The step table, with each boundary at the step's first sample.

    :func:`~spyblianalyzer.phases.separate_into_phases` compares times rounded
    to 0.01 s, so ``Step Begins`` is the step's first time stamp rounded to
    0.01 s -- a value both its rounding and numpy's leave unchanged -- and
    ``Step Ends`` the next step's ``Step Begins``. Every sample then falls in
    the step it was recorded in. (Boundaries at the raw millisecond stamps do
    not: 1750.005 rounds down in numpy and up in Python's ``round``, and the
    sample moves to the previous step.) ``Step Time`` is ``Ends - Begins``,
    keeping the CSV path's ``Ends = Begins + Step Time``; the recorded
    ``ActualTime`` is on :class:`Step`.
    """
    starts = [float(np.round(s.times[0], 2)) if len(s.times) else None for s in steps]
    rows, previous_end = [], 0.0
    for k, step in enumerate(steps):
        if starts[k] is None:
            begins = ends = previous_end
        else:
            later = [t for t in starts[k + 1:] if t is not None]
            begins = starts[k]
            ends = later[0] if later else float(np.round(step.times[-1] + step.cycle_s, 2))
        previous_end = ends
        rows.append({"Assay": 1, "Step Number": k + 1, "Step Name": step.name,
                     "Step Time": round(ends - begins, 2),
                     "Step Type Name": _TYPE_NAMES.get(step.type, step.type.title()),
                     "Sample Location": step.location, "Step Begins": begins,
                     "Step Ends": ends, "Step Type": step.type})
    return pd.DataFrame(rows, columns=list(ASSAY_STEP_COLUMNS))


def _last_loading(steps: list[Step]) -> int:
    """Index of the last LOADING step (the SpyTag block), or -1 if none.

    Everything up to it is the loading part of the protocol; the kinetics are
    what comes after. The binder step inside the loading part may be typed
    LOADING or ASSOC in the Octet software, so an ASSOC only counts as an
    association once the loading part is over.
    """
    return max((k for k, s in enumerate(steps) if s.type == "LOADING"), default=-1)


def _associations(steps: list[Step]) -> list[Step]:
    """The analyte associations that recorded data: ASSOC after the loading part."""
    return [s for s in steps[_last_loading(steps) + 1:] if s.type == "ASSOC" and len(s.times)]


def _build_run(files: list[FrdFile], findings: _Findings) -> Run:
    first = files[0]
    result = Run(run_id=first.run_id, start=first.start, folder=first.folder, kind="other",
                 files=files, raw_data=_raw_data(files), assay_steps=_assay_steps(first.steps),
                 plate=first.plate)
    result.raw_data.attrs["source_file"] = result.label

    for other in files[1:]:
        same_steps = [s.type for s in other.steps] == [s.type for s in first.steps]
        same_axis = same_steps and all(
            np.array_equal(a.times, b.times) for a, b in zip(other.steps, first.steps, strict=True))
        if not same_axis:
            findings.add(STOP, other.well, result,
                         "its steps (%s) or time axis differ from well %s's (%s) in the same "
                         "run; the run's step table follows %s"
                         % (other.sequence, first.well, first.sequence, first.well))

    # A step with no data point, followed by one with data, would vanish from
    # the phases, and every later step would be taken for the one before it.
    recorded = [k for k, s in enumerate(first.steps) if len(s.times)]
    for s in first.steps[:recorded[-1] if recorded else 0]:
        if not len(s.times):
            findings.add(STOP, result.wells, result,
                         "step %d (%s '%s') recorded no data point (ran %g s) but later steps "
                         "did, so every later step would be analysed as the one before it"
                         % (s.index, s.type, s.name, s.actual_s))

    last = _last_loading(first.steps)
    kinetics = [s for s in first.steps[last + 1:] if s.type in _KINETIC]
    if last >= 0:
        result.kind = "full" if kinetics else "loading"
    elif kinetics:
        result.kind = "kinetic"
    else:
        findings.add(NOTE, result.wells, result, "no LOADING, ASSOC or DISASSOC step (%s); "
                     "the run is ignored" % first.sequence)
        return result

    # One LOADING step and then ASSOC steps: the protocol has at least two
    # (SpyCatcher, binder), so the binder is typed ASSOC and nothing marks
    # where the loading part ends. Whether the steps after it happen to
    # alternate or not, the binder would be read as the first association.
    if sum(s.type == "LOADING" for s in first.steps) == 1 and any(
            s.type == "ASSOC" for s in first.steps[last + 1:]):
        findings.add(STOP, result.wells, result,
                     "one LOADING step (step %d), then ASSOC steps: %s. If the binder step "
                     "is typed ASSOC, the SpyTag LOADING step has to follow it, or the "
                     "binder cannot be told from the first association"
                     % (first.steps[last].index, first.sequence))
        return result

    if result.kind in ("kinetic", "full"):
        first_assoc = next((s.index for s in first.steps[last + 1:] if s.type == "ASSOC"),
                           None)
        if first_assoc is not None and first_assoc > 0 \
                and first.steps[first_assoc - 1].type == "BASELINE":
            result.baseline_index = first_assoc - 1
            after = [s.type for s in first.steps[first_assoc:]]
            if any(t != ("ASSOC" if i % 2 == 0 else "DISASSOC") for i, t in enumerate(after)):
                findings.add(STOP, result.wells, result,
                             "after the baseline (step %d) the steps do not alternate "
                             "ASSOC/DISASSOC: %s" % (result.baseline_index, first.sequence))
        else:
            findings.add(STOP, result.wells, result,
                         "no BASELINE step immediately before the first ASSOC, so there is "
                         "no baseline to align on: %s" % first.sequence)
    return result


def _fitted_steps(well: Well) -> list[tuple[str, float]]:
    """(step type, planned seconds) of the association and dissociation steps.

    Only the steps that are fitted: the baseline before them is not, and a
    step cut short is reported separately as truncated.
    """
    run = well.kinetic_run
    if run is None or run.baseline_index is None:
        return []
    steps = run.file(well.name).steps[run.baseline_index + 1:]
    return [(s.type, s.planned_s) for s in steps if s.type in ("ASSOC", "DISASSOC")]


def _step_labels(steps: list[tuple[str, float]]) -> list[str]:
    labels, n = [], 0
    for kind, _ in steps:
        n += kind == "ASSOC"
        labels.append("%s %d" % ("association" if kind == "ASSOC" else "dissociation", n))
    return labels


def _cut_short(well, common) -> bool:
    """The well's ladder is the plate's, stopped after fewer associations."""
    ladder = tuple(well.ladder_nM)
    return (common is not None and well.analyte == common[0]
            and len(ladder) < len(common[1]) and ladder == common[1][:len(ladder)])


def _incomplete(well, common) -> str | None:
    """Why a well is not a complete measurement, or None if it is.

    Only a measurement that ran short counts: a truncated step, or the plate's
    ladder stopped early. A different ladder is not incompleteness but a
    conflict, which the ladder check stops on.
    """
    if well.kinetic_run is None:
        return "no kinetic run"
    if well.truncated:
        return "truncated " + "; ".join(well.truncated)
    if _cut_short(well, common):
        return "stopped after %d of the plate's %d associations" % (len(well.ladder_nM),
                                                                     len(common[1]))
    return None


def _most_common_kinetics(wells):
    """The (analyte, ladder) most wells were measured with: the plate's.

    A run stopped early is a shorter copy of the complete one, so a ladder
    counts every well whose ladder begins it: wells stopped early vote for the
    complete ladder, and a plate where most wells stopped early is not taken
    for one measured at the short ladder. Between two equally supported, the
    longer ladder, so the answer never depends on the order of the plates.
    """
    counts = Counter((w.analyte, tuple(w.ladder_nM)) for w in wells
                     if w.kinetic_run is not None)

    def support(pair):
        return sum(n for (analyte, ladder), n in counts.items()
                   if analyte == pair[0] and ladder == pair[1][:len(ladder)])

    return max(counts, key=lambda pair: (support(pair), len(pair[1]))) if counts else None


def _format_ladder(ladder) -> str:
    return ", ".join("?" if c is None else "%g" % c for c in ladder)


def _dash(value) -> str:
    return "-" if value is None else str(value)


def _assign_samples(wells: dict[str, Well], findings: _Findings, sensors=None) -> list[str]:
    """Name each well's sample from the fixed protocol; return the reagents.

    The assay is a fixed sequence, whatever each step's duration: SpyCatcher
    is loaded, then the binder, then SpyTag blocks what the binder left free.
    So the loading part of a well's steps (up to the last LOADING step, see
    :func:`_last_loading`) holds, in order, SpyCatcher, binder and SpyTag --
    or SpyCatcher and binder, with no block -- as LOADING steps, the binder
    typed LOADING or ASSOC; the binder step's SampleID is the well's sample.
    Any other number of those steps is a stop.

    The names are the cross-check. A SpyCatcher step not named ``SC...`` or a
    SpyTag step not named ``ST...`` is a note, and costs only that well. A
    binder step with no SampleID, or named like SpyCatcher or SpyTag, loaded no
    sample. The well is reported and excluded from analysis.

    ``sensors`` (well -> name, the config's ``sensors:``) then renames single
    wells, each change a note. It is applied here, before any role is judged,
    because the one-reference rule and the repeat rule have to count the names
    the analysis will use, not the ones the instrument recorded.
    """
    loads: dict[str, list[Step]] = {}
    for w in wells.values():
        if w.loading_run is None:
            continue
        every = w.loading_run.file(w.name).steps
        steps = [s for s in every[:_last_loading(every) + 1] if s.type in ("LOADING", "ASSOC")]
        if len(steps) in (2, 3):
            loads[w.name] = steps
        else:
            findings.add(STOP, w.name, w.loading_run,
                         "%d loading step%s (%s); the protocol has SpyCatcher, binder and "
                         "SpyTag (or SpyCatcher and binder), so which one loaded the sample "
                         "is unknown" % (len(steps), "" if len(steps) == 1 else "s",
                                         ", ".join("'%s' (step %d %s)"
                                                   % (s.sample_id, s.index, s.type)
                                                   for s in steps) or "none"))

    # SpyCatcher and SpyTag are named SC... and ST...; a slot carrying
    # anything else is reported (the well still follows the fixed order).
    reagents: set[str] = set()
    for name, steps in loads.items():
        for step, pattern, what in ((steps[0], _SPYCATCHER, "SpyCatcher (SC...)"),
                                    (steps[2] if len(steps) == 3 else None, _SPYTAG,
                                     "SpyTag (ST...)")):
            if step is None or not step.sample_id:
                continue
            reagents.add(step.sample_id)
            if not pattern.match(step.sample_id):
                findings.add(NOTE, name, wells[name].loading_run,
                             "LOADING step %d carries '%s' where the protocol has %s"
                             % (step.index, step.sample_id, what))

    for name, steps in loads.items():
        w, binder = wells[name], steps[1]
        sid = binder.sample_id.strip()
        if sid and not (_SPYCATCHER.match(sid) or _SPYTAG.match(sid)):
            w.loading_index, w.sample = binder.index, binder.sample_id
            w.role = "reference" if phases.looks_like_reference(w.sample) else "sample"
            continue
        w.role = "no sample"
        elsewhere = ["'%s' on step %d (%s)" % (s.sample_id, s.index, s.type)
                     for s in w.loading_run.file(name).steps
                     if s.sample_id and s.type not in ("LOADING", "ASSOC")]
        findings.add(NOTE, name, w.loading_run,
                     "no sample loaded: the binder step (step %d) carries %s%s"
                     % (binder.index,
                        "'%s', a SpyCatcher or SpyTag name" % binder.sample_id
                        if binder.sample_id
                        else "no SampleID",
                        "; a SampleID sits on a non-LOADING step: " + ", ".join(elsewhere)
                        if elsewhere else ""))

    for name, sample in (sensors or {}).items():
        w = wells.get(name)
        if w is None:
            findings.add(STOP, name, None, "named in the config's sensors: (as '%s') but not "
                         "in this export, whose wells are %s" % (sample, ", ".join(wells)))
        elif w.role in ("sample", "reference", "no sample") and sample != w.sample:
            # An ambiguous loading (a stop already) or no loading run is not
            # settled by a name, so only these three roles are renamed.
            findings.add(NOTE, name, None, "sample %s in the .frd, named '%s' by the config's "
                         "sensors:" % ("'%s'" % w.sample if w.sample else "none", sample))
            w.sample = sample
            w.role = "reference" if phases.looks_like_reference(sample) else "sample"
            if w.loading_index is None and name in loads:
                w.loading_index = loads[name][1].index
    return sorted(reagents)


def _choose_reference(group: list[Well], common, plate: str,
                      problems: list[Problem]) -> Well | None:
    """The reference of one plate among ``group``; the others become unused.

    A complete one is preferred -- a reference re-run after a failed first
    attempt leaves an incomplete one behind -- then, among those, the one
    named exactly ``reference`` or ``ntc`` if only one is, then the first in
    plate order; with more than one, a note says which and why. One measured
    in no kinetic run is never used; None if none was measured.
    """
    where = "plate %s: " % plate if plate else ""
    measured = [w for w in group if w.kinetic_run is not None]
    if not measured:
        return None     # the caller stops on it
    if len(group) == 1:
        return group[0]
    why_not = {w.name: _incomplete(w, common) for w in group}
    complete = [w for w in group if why_not[w.name] is None]
    pool = complete or measured
    among = ("complete" if complete and len(complete) < len(group)
             else "measured" if len(pool) < len(group) else "")
    exact = [w for w in pool
             if (w.sample or "").strip().lower() in phases.EXACT_REFERENCE_NAMES]
    if len(pool) == 1:
        chosen = pool[0]
        why = ("the only complete one" if complete
               else "the only one measured in a kinetic run")
    elif len(exact) == 1:
        chosen = exact[0]
        why = "named exactly '%s'%s" % (
            chosen.sample.strip().lower(),
            {"complete": " among the complete ones",
             "measured": " among those measured in a kinetic run", "": ""}[among])
    else:
        chosen = pool[0]
        why = {"complete": "the first complete one",
               "measured": "the first measured in a kinetic run", "": "the first"}[among]
    for w in group:
        if w is not chosen:
            w.role = UNUSED_REFERENCE
    problems.append(Problem(NOTE, "%s%d reference wells: %s. Whole-export mode shares one "
                            "reference per plate, using %s ('%s', %s) and leaving %s out. "
                            "Set references to change the shared reference, or select an "
                            "analyte to assign references per sensor." % (
                                where, len(group),
                                ", ".join("%s ('%s'%s)" % (
                                    w.name, w.sample,
                                    "" if why_not[w.name] is None
                                    else ", incomplete: " + why_not[w.name])
                                    for w in group),
                                chosen.name, chosen.sample, why,
                                ", ".join(w.name for w in group if w is not chosen))))
    return chosen


def assemble(files: list[FrdFile], source: str = "",
             problems: list[Problem] | None = None, sensors=None, references=None, *,
             individual_references=False, reference_assignments=None) -> OctetPlate:
    """Group already-read files into runs and wells, and check them.

    :func:`read_octet_export` is this plus finding and reading the files.
    ``sensors`` (well -> sample name) overrides the sample names read from the
    files before the one-reference rule is applied; each override that changes
    a name is a note, and a well the export does not have is a stop.
    ``individual_references`` keeps distinct NTCs for per-sensor review;
    ``reference_assignments`` supplies the per-sensor pairings.
    """
    findings = _Findings()
    problems = list(problems or [])

    # One export is one experiment, which may take more than one plate (more
    # binders than one plate holds). A sensor position means one well only
    # within a plate, so with several plates a well is plate/position, and a
    # sensor's loading and kinetics are stitched within its plate.
    if len({f.plate for f in files}) > 1:
        for f in files:
            if "/" not in f.well:
                f.well = "%s/%s" % (f.plate or "unnamed", f.well)

    # A sensor twice in one run is a copied file or folder: the copy is set
    # aside and named, rather than read as a second measurement.
    # A run is one acquisition of one plate: its RunID and start, and its
    # plate, so two plates can never share a run whatever their other stamps.
    by_run: dict[tuple[str, str, str], list[FrdFile]] = {}
    for f in files:
        group = by_run.setdefault((f.plate, f.run_id, f.start), [])
        first = next((g for g in group if g.well == f.well), None)
        if first is None:
            group.append(f)
        else:
            problems.append(Problem(STOP, "well %s of run %s %s is in the export twice, as "
                                    "%s and %s -- a copied file or folder. Remove the copy."
                                    % (f.well, f.folder, f.start, first.path, f.path)))
    runs = [_build_run(sorted(group, key=lambda f: _plate_order(f.well)), findings)
            for _, group in sorted(by_run.items(),
                                   key=lambda item: (item[0][2], item[0][1], item[0][0]))]

    # Each well: one loading source and one kinetic source (the same run if full).
    loading_runs: dict[str, list[Run]] = {}
    kinetic_runs: dict[str, list[Run]] = {}
    for r in runs:
        for well in r.wells:
            if r.kind in ("loading", "full"):
                loading_runs.setdefault(well, []).append(r)
            if r.kind in ("kinetic", "full"):
                kinetic_runs.setdefault(well, []).append(r)
    names = sorted(set(loading_runs) | set(kinetic_runs), key=_plate_order)
    wells = {name: Well(name) for name in names}
    for name, well in wells.items():
        for sources, attribute, what in ((loading_runs, "loading_run", "loading"),
                                         (kinetic_runs, "kinetic_run", "kinetic")):
            found = sources.get(name, [])
            if len(found) > 1:
                findings.add(STOP, name, None, "appears in %d %s runs (%s); it must be in "
                             "one. If these are two plates, give each its own PlateName in "
                             "the Octet software" % (len(found), what,
                                                    "; ".join(r.label for r in found)))
            elif found:
                setattr(well, attribute, found[0])
        if name in kinetic_runs and name not in loading_runs:
            findings.add(STOP, name, None, "appears in a kinetic run (%s) but in no "
                         "loading run, so what was loaded on it is unknown"
                         % "; ".join(r.label for r in kinetic_runs[name]))
        if name in loading_runs and name not in kinetic_runs:
            findings.add(NOTE, name, None, "loaded (%s) but measured in no kinetic run"
                         % "; ".join(r.label for r in loading_runs[name]))

    explicit_references = references is not None
    reagents = _assign_samples(wells, findings, sensors)
    if references is not None:
        from .selection import resolve_wells

        eligible = {name: w.sample for name, w in wells.items()
                    if w.role in ("sample", "reference")}
        explicit = set(resolve_wells(references, eligible, "references"))
        plates = [_plate_of(name) for name in explicit]
        if not individual_references and len(plates) != len(set(plates)):
            raise ValueError("references: specify at most one reference per plate")
        for name in eligible:
            wells[name].role = "reference" if name in explicit else "sample"
        findings.add(NOTE, list(eligible), None,
                     "explicit references: %s; sample-name detection is disabled"
                     % (", ".join(sorted(explicit)) or "none"))
    loaded = [w for w in wells.values() if w.loading_run is not None]
    if loaded and all(w.role == "no sample" for w in loaded):
        # Said here, with the notes on each well, rather than only by prepare()
        # finding nothing to fit: the usual cause is a plate set up in another
        # order, and that is a fact about the whole plate.
        problems.append(Problem(STOP, "no well has a sample loaded; check the plate follows "
                                "SpyCatcher, binder, SpyTag -- see PROTOCOL.md"))

    for r in runs:
        indices = {w.name: w.loading_index for w in wells.values()
                   if w.loading_run is r and w.loading_index is not None}
        if len(set(indices.values())) == 1:
            r.loading_index = next(iter(indices.values()))
        elif indices:
            findings.add(STOP, list(indices), r, "the samples are loaded at different steps "
                         "(%s)" % ", ".join("%s step %d" % item for item in indices.items()))

    for w in wells.values():
        sources = [w.loading_run]
        if w.kinetic_run is not w.loading_run:
            sources.append(w.kinetic_run)
        for r in (x for x in sources if x is not None):
            for s in r.file(w.name).steps:
                if np.isnan(s.actual_s):
                    findings.add(NOTE, w.name, r, "step %d (%s '%s') has no ActualTime, so "
                                 "whether it ran its planned %g s cannot be told"
                                 % (s.index, s.type, s.name, s.planned_s))
                if s.truncated:
                    w.truncated.append("%s step %d %s: %g of %g s"
                                       % (r.kind, s.index, s.type, s.actual_s, s.planned_s))
                    findings.add(NOTE, w.name, r, "truncated step %d (%s '%s'): planned %g s, "
                                 "ran %g s" % (s.index, s.type, s.name, s.planned_s, s.actual_s))
        if w.kinetic_run is None:
            continue
        # An association that recorded no data point was never run (a data
        # point-less step before others stops the run above), so it is not
        # part of this well's ladder: the well stopped early.
        associations = _associations(w.kinetic_run.file(w.name).steps)
        analytes = dict.fromkeys(s.sample_id for s in associations if s.sample_id)
        w.analyte = "/".join(analytes) or None
        w.ladder_nM = [s.concentration_nM for s in associations]
        missing = [s.index for s in associations if s.concentration == -1]
        unknown = [s for s in associations if s.concentration != -1
                   and s.concentration_nM is None]
        if len(analytes) > 1:
            findings.add(STOP, w.name, w.kinetic_run, "its associations carry %d different "
                         "SampleIDs (%s), and every association of a titration is the same "
                         "analyte. A reagent step typed ASSOC is read as an association: "
                         "SpyCatcher and SpyTag are LOADING steps"
                         % (len(analytes), ", ".join("'%s'" % a for a in analytes)))
        if unknown:
            findings.add(STOP, w.name, w.kinetic_run, "ASSOC step%s %s: concentration in an "
                         "unrecognised unit (%s); known units are %s" % (
                             "" if len(unknown) == 1 else "s",
                             ", ".join(str(s.index) for s in unknown),
                             ", ".join(sorted({repr(s.units) for s in unknown})),
                             ", ".join(_NM_PER_UNIT)))
        if missing:
            findings.add(STOP, w.name, w.kinetic_run, "no concentration recorded on ASSOC "
                         "step%s %s" % ("" if len(missing) == 1 else "s",
                                        ", ".join(map(str, missing))))
        elif associations and None not in w.ladder_nM:
            try:
                check_analyte_concentrations(w.ladder_nM, where="ladder")
            except (TypeError, ValueError) as exc:
                findings.add(STOP, w.name, w.kinetic_run, "the ladder recorded on the "
                             "instrument is [%s] nM; %s" % (_format_ladder(w.ladder_nM), exc))

    if individual_references:
        for w in wells.values():
            w.display_name = w.sample
            if w.sample:
                w.sample = w.name
    common = _most_common_kinetics(
        [w for w in wells.values() if w.role == "sample"] if individual_references
        else wells.values())

    # Whole-export mode shares one reference per plate. Analyte-specific runs
    # keep all candidates for per-sensor matching.
    references = [w for w in wells.values() if w.role == "reference"]
    by_plate: dict[str, list[Well]] = {}
    for w in references:
        by_plate.setdefault(_plate_of(w.name), []).append(w)
    chosen: dict[str, Well] = {}
    if not individual_references:
        for plate_name, group in by_plate.items():
            picked = _choose_reference(group, common, plate_name, problems)
            if picked is not None:
                chosen[plate_name] = picked
        # References of one name on several plates ("ntc" on each) are samples of
        # one name to everything keyed by it, so each takes its plate's name.
        named = Counter(c.sample for c in chosen.values())
        for plate_name, c in chosen.items():
            if named[c.sample] > 1:
                findings.add(NOTE, c.name, None, "reference '%s' is on more than one plate; it "
                             "is named '%s_%s' in the analysis"
                             % (c.sample, c.sample, plate_name or "unnamed"))
                c.sample = "%s_%s" % (c.sample, plate_name or "unnamed")
        # A plate whose reference was loaded but never measured stops, on one
        # plate or several alike: it has a reference, which cannot be subtracted.
        measured_plates = {_plate_of(w.name) for w in wells.values()
                           if w.role == "sample" and w.kinetic_run is not None}
        for plate_name, group in by_plate.items():
            if plate_name not in chosen and plate_name not in measured_plates:
                findings.add(NOTE, [w.name for w in group], None,
                             "reference measured in no kinetic run, and no sample of its plate "
                             "is either; not used")
            elif plate_name not in chosen:
                problems.append(Problem(STOP, "%sno reference can be subtracted: %s %s loaded "
                                        "but measured in no kinetic run. Add the reference's "
                                        "kinetic run to the export, or re-run the reference."
                                        % ("plate %s: " % plate_name if plate_name else "",
                                           ", ".join("%s ('%s')" % (w.name, w.sample)
                                                     for w in group),
                                           "was" if len(group) == 1 else "were")))
    if not references and wells:
        message = ("no reference well: references explicitly selects none"
                   if explicit_references else "no reference well: no sample name has %s as a word"
                   % " or ".join(phases.REFERENCE_KEYWORDS))
        problems.append(Problem(NOTE, message))

    # One sample on several wells: a repeat after a failed attempt, which
    # leaves an incomplete well behind. The complete one is used and the rest
    # are left out. Several complete ones are replicates, which need names of
    # their own, and none complete gives nothing to choose by: both stop.
    by_sample: dict[str, list[Well]] = {}
    for w in wells.values():
        if w.role == "sample" and w.kinetic_run is not None:
            by_sample.setdefault(w.sample, []).append(w)
    for sample, group in by_sample.items():
        if len(group) < 2:
            continue
        why_not = {w.name: _incomplete(w, common) for w in group}
        complete = [w for w in group if why_not[w.name] is None]
        listing = ", ".join("%s%s" % (w.name, "" if why_not[w.name] is None
                                      else " (incomplete: %s)" % why_not[w.name])
                            for w in group)
        if len(complete) == 1:
            for w in group:
                if w is not complete[0]:
                    w.role = UNUSED_REPEAT
            problems.append(Problem(NOTE, "sample '%s' is on %d wells: %s. Taking the "
                                    "incomplete ones for failed attempts: using %s, the only "
                                    "complete one, and leaving %s out." % (
                                        sample, len(group), listing, complete[0].name,
                                        ", ".join(w.name for w in group
                                                  if w is not complete[0]))))
        else:
            problems.append(Problem(STOP, "sample '%s' is on %d wells: %s. %s Give each "
                                    "well its own name under the config's sensors: (%s_1, "
                                    "%s_2, ...), or remove a failed attempt's files from "
                                    "the export." % (
                                        sample, len(group), listing,
                                        "%d of them are complete, so they look like "
                                        "replicates, which need their own names."
                                        % len(complete) if complete else
                                        "None of them is complete, so there is nothing to "
                                        "choose by.", sample, sample)))

    # A well whose run stopped before the plate's last association, and was
    # not repeated elsewhere, is left out and the rest analysed. A reference
    # that stopped early stops the analysis on every plate alike: its missing
    # phases are its samples' too, and a reference on another plate is never
    # used instead (the chosen reference is already the plate's complete one
    # if there is any).
    early = [w for w in wells.values()
             if w.role in USED_ROLES and w.kinetic_run is not None and _cut_short(w, common)]
    plates_with_samples = {_plate_of(w.name) for w in wells.values()
                           if w.role == "sample" and w.kinetic_run is not None
                           and not _cut_short(w, common)}
    for w in early:
        if w.role == "reference" and (individual_references or _plate_of(w.name) not in plates_with_samples):
            # No sample of its plate is analysed, so nothing would be subtracted.
            w.role = UNUSED_REFERENCE
            chosen.pop(_plate_of(w.name), None)
            findings.add(NOTE, w.name, w.kinetic_run,
                         "reference stopped after %d of the plate's %d associations; no "
                         "sample of its plate is analysed, so it is not used"
                         % (len(w.ladder_nM), len(common[1])))
        elif w.role == "reference":
            problems.append(Problem(STOP, "the reference %s ('%s') stopped after %d of "
                                    "the plate's %d associations and no complete "
                                    "reference is on %s, so the samples' later phases "
                                    "have nothing to be subtracted from (a reference on "
                                    "another plate is never used). Re-run the reference."
                                    % (w.name, w.sample, len(w.ladder_nM), len(common[1]),
                                       "plate %s" % _plate_of(w.name) if _plate_of(w.name)
                                       else "the plate")))
        else:
            w.role = STOPPED_EARLY
            findings.add(NOTE, w.name, w.kinetic_run,
                         "stopped after %d of the plate's %d associations (or its run was "
                         "planned with fewer) and not re-run on another well; left out of "
                         "the analysis"
                         % (len(w.ladder_nM), len(common[1])))

    # Every well is measured with one ladder of one analyte, on every plate.
    # Two among the wells means a concentration or unit typed wrongly in the
    # Octet software, or unrelated runs in one export; a person has to say
    # which, so it stops here rather than when the analysis starts. A well
    # left out by the rules above still counts, unless it only stopped early:
    # a different ladder on it is a conflict all the same.
    groups: dict[tuple, list[str]] = {}
    for w in wells.values():
        if w.kinetic_run is None or w.role not in USED_ROLES + (UNUSED_REFERENCE,
                                                                  UNUSED_REPEAT):
            continue
        if individual_references and w.role != "sample":
            continue
        if not _cut_short(w, common):     # those are the stopped-early rules' to judge
            groups.setdefault((w.analyte, tuple(w.ladder_nM)), []).append(w.name)
    if len(groups) > 1:
        problems.append(Problem(STOP, "the wells were not all measured against one analyte "
                                "at one ladder: %s. A plate is measured with one ladder, so "
                                "either the concentration or unit of some associations was "
                                "entered wrongly in the Octet software (check those wells), "
                                "or these runs are two plates, which go in two exports."
                                % "; ".join("wells %s: %r at [%s] nM"
                                            % (", ".join(names), analyte, _format_ladder(ladder))
                                            for (analyte, ladder), names in groups.items())))

    # Each well used, and the reference of its own plate it is subtracted
    # against. A well on a plate without one has no entry.
    reference_of: dict[str, str] = {}
    unsubtracted: dict[str, list[str]] = {}
    if individual_references:
        from .references import apply_assignments

        reference_of = apply_assignments(wells, reference_assignments)
    else:
        for w in wells.values():
            if w.role not in USED_ROLES or w.kinetic_run is None:
                continue
            own = chosen.get(_plate_of(w.name))
            if own is not None:
                reference_of[w.name] = own.name
            elif w.role == "sample":
                unsubtracted.setdefault(_plate_of(w.name), []).append(w.name)
    # Said only where another plate has one: a one-plate export without a
    # reference already gets the "no reference well" note.
    plates_used = {_plate_of(w.name) for w in wells.values()
                   if w.role in USED_ROLES and w.kinetic_run is not None}
    if len(plates_used) > 1:
        for plate_name, names in unsubtracted.items():
            findings.add(NOTE, names, None, "plate %s has no reference of its own, so its "
                         "wells are not reference-subtracted (a reference on another plate "
                         "is never used)" % (plate_name or "unnamed"))

    # The reference and the samples should run the same steps for the same
    # time. Nothing downstream needs this -- a phase the reference does not
    # fully cover leaves a gap in the subtracted trace, which costs those
    # points -- but it is not how the experiment is meant to be run, so it is
    # said here, before anything is fitted.
    for w in wells.values():
        if w.role != "sample" or w.name not in reference_of:
            continue
        reference = wells[reference_of[w.name]]
        expected, got = _fitted_steps(reference), _fitted_steps(w)
        if got == expected:
            continue
        if [kind for kind, _ in got] != [kind for kind, _ in expected]:
            detail = ("%d association/dissociation steps against the reference's %d"
                      % (len(got), len(expected)))
        else:
            detail = ", ".join(
                "%s %g s (reference %g s)" % (label, mine[1], theirs[1])
                for label, mine, theirs in zip(_step_labels(expected), got, expected,
                                               strict=True)
                if mine[1] != theirs[1])
        findings.add(NOTE, w.name, None,
                     "step times differ from the reference %s (%s): %s. The reference "
                     "and the samples should run the same steps for the same time; "
                     "where the reference's phase is shorter, a reference-subtracted fit "
                     "leaves out the part it does not cover"
                     % (reference.name, reference.sample, detail))

    problems.extend(findings.problems())
    return OctetPlate(source=source, runs=runs, wells=wells, reagents=reagents,
                      problems=sorted(problems, key=lambda p: p.severity != STOP),
                      reference_of=reference_of)


# --------------------------------------------------------------------------
# spybli assemble


def _default_output(path: str) -> str:
    path = os.path.abspath(path).rstrip(os.sep)
    stem = os.path.splitext(os.path.basename(path))[0] if not os.path.isdir(path) \
        else os.path.basename(path)
    return os.path.join(os.path.dirname(path), stem + "_assembled")


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Define the ``assemble`` arguments."""
    parser.add_argument("export", help="the Octet export: a .zip, or the folder it unpacks to")
    parser.add_argument("--config", metavar="YAML", default=None,
                        help="the experiment.yaml to check the export with -- its sensors: "
                             "renames, keys_to_fit and ladder (default: experiment.yaml in "
                             "the output folder, written there if absent)")
    parser.add_argument("--output", metavar="DIR", default=None,
                        help="where to write wells.csv, report.txt and experiment.yaml "
                             "(default: <export>_assembled next to the export)")
    return parser


def _starting_config(source: str, output: str) -> str:
    """Write a starting experiment.yaml in ``output`` unless one is there."""
    import yaml

    experiment = os.path.join(output, "experiment.yaml")
    if os.path.exists(experiment):
        return "read %s, which exists already" % experiment
    try:
        pointer = os.path.relpath(source, os.path.abspath(output))
    except ValueError:      # another drive, on Windows
        pointer = source
    if pointer.startswith(os.path.join(os.pardir, os.pardir)):
        pointer = source    # far away: an absolute path reads better
    with open(experiment, "w") as handle:
        handle.write("# Generated by spybli assemble. A relative octet_export is relative "
                     "to this file.\n")
        yaml.safe_dump({"name": os.path.splitext(os.path.basename(source))[0],
                        "octet_export": pointer}, handle, sort_keys=False)
        # Written as text: yaml.safe_dump writes no comments. Empty, they load
        # as null, and prepare() stops naming them until they are filled in.
        handle.write("binder:            # vhh, scfv, or the binder construct's MW in kDa\n"
                     "analyte_mw_kDa:    # required: the analyte's MW in kDa\n")
    return "wrote %s" % experiment


def run(args: argparse.Namespace) -> int:
    """Run ``assemble``: check the export as the analysis will, and report.

    The plate is read and checked; then, unless that already stops, the
    analysis's own preparation runs on it -- the phases split, the samples
    built, the config's renames, ladder and keys_to_fit applied -- so every
    problem the analysis would meet before fitting is in one report. The
    config is ``--config``, or the experiment.yaml in the output folder.
    Writes wells.csv and report.txt; exits 1 on a stop.
    """
    import contextlib
    import io
    import tempfile
    import warnings

    from . import workflow
    from .config import ExperimentConfig

    source = os.path.abspath(args.export).rstrip(os.sep)
    if not os.path.exists(source):
        print("no such file or folder: %s" % args.export, file=sys.stderr)
        return 1
    if not os.path.isdir(source) and not zipfile.is_zipfile(source):
        print("%s is neither a folder nor a zip archive" % args.export, file=sys.stderr)
        return 1
    output = args.output or _default_output(args.export)
    os.makedirs(output, exist_ok=True)
    started = "" if args.config else _starting_config(source, output)
    config_path = args.config or os.path.join(output, "experiment.yaml")
    try:
        import yaml
        with open(config_path) as handle:
            data = yaml.safe_load(handle) or {}
        if isinstance(data, dict) and data.get("time_interpolated_file") is not None:
            print("%s is a config for the CSV input; assemble checks an Octet export"
                  % config_path, file=sys.stderr)
            return 1
        given = data.get("octet_export") if isinstance(data, dict) else None
        if isinstance(data, dict):
            data["octet_export"] = source       # the export named on the command line
        config = ExperimentConfig.from_dict(
            data, base_dir=os.path.dirname(os.path.abspath(config_path)))
    except Exception as exc:
        print("could not read the config %s: %s" % (config_path, exc), file=sys.stderr)
        return 1
    if given is not None and os.path.abspath(os.path.join(
            os.path.dirname(os.path.abspath(config_path)), given)).rstrip(os.sep) != source:
        print("note: the config names octet_export %s; checking %s, the export given here"
              % (given, args.export), file=sys.stderr)

    try:
        plate = read_octet_export(source, sensors=config.sensors, references=config.references,
                                 analyte=config.analyte,
                                 reference_assignments=config.reference_assignments)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    report, stopped = plate.report(), bool(plate.stops)
    if not stopped:
        # The preparation prints the plate report again and warns what its
        # notes already hold, so both are kept out of the terminal here.
        # Its own copy of the report goes to a scratch folder: report.txt
        # below holds all of it, and a check should leave nothing else behind.
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), \
                tempfile.TemporaryDirectory() as scratch:
            warnings.simplefilter("ignore")
            config.output_dir = scratch
            try:
                notes = workflow._prepare_octet(config, plate=plate).notes
            except Exception as exc:  # the report is the point: say what stopped it
                notes, stopped = ["STOP " + str(exc).strip()], True
        report += ("\nAnalysis checks, with %s\n%s\nResult: %s\n" % (
            config_path, "".join("  %s\n" % note for note in notes) or "  none\n",
            "STOP -- the analysis cannot start; see above." if stopped
            else "OK -- the analysis can start."))

    with open(os.path.join(output, "report.txt"), "w") as handle:
        handle.write(report)
    plate.table().to_csv(os.path.join(output, "wells.csv"), index=False)
    print(report, end="")
    print("\nWrote %s and %s%s." % (os.path.join(output, "wells.csv"),
                                    os.path.join(output, "report.txt"),
                                    "; " + started if started else ""))
    return 1 if stopped else 0
