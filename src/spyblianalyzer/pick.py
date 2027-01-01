"""Select a pipeline from a manual sweep and record it in the experiment YAML.

    spybli pick experiment.yaml --sensor Nb24
    python -m spyblianalyzer.pick experiment.yaml --sensor Nb24

Candidates are ranked by R2. Check parameter uncertainty and fit flags
before choosing. No candidate is selected by default. Pass ``--choose N``
for a non-interactive choice or ``--no-write`` to leave the YAML unchanged.

:func:`load_quality` reuses a cached sweep only if its saved fingerprint
matches the current inputs.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from . import octet, workflow
from .config import ExperimentConfig, pipeline_to_entry, update_champion_combo
from .sweep import IDENTIFIABILITY_CHECKS, Pipeline

__all__ = [
    "Candidate", "PickAborted", "FLAG_CHECKS", "candidates", "format_table",
    "choose", "cache_path", "stale_cache_reason", "load_quality", "pick",
    "main",
]

#: Printed where a value is absent, and in the reserved ``flags`` column.
EMPTY = "\u2014"


class PickAborted(Exception):
    """The user declined to choose, so nothing was written."""


@dataclass(frozen=True)
class Candidate:
    """One fit from the sweep, as offered to the user.

    ``rank`` is its position in the R2 ordering and carries no other meaning;
    ``n_parameters`` is shown beside it so the cost of a higher R2 is visible.
    """

    rank: int
    combo: str
    pipeline: Pipeline
    model: str
    n_parameters: int
    R2: float
    RMSE_over_range_percent: float
    KD: float | None
    flags: tuple[str, ...] = ()
    #: Condition number of the fit's covariance, None when the sweep table did
    #: not carry one. Comparative within one model only; see the module
    #: docstring.
    condition_number: float | None = None


#: A flag check: given the sweep row a candidate was built from, return zero
#: or more short strings to show in the ``flags`` column.
FlagCheck = Callable[[Mapping[str, Any]], Sequence[str]]

#: Checks marking a candidate as not to be trusted.
#:
#: The check this column exists for is identifiability -- a fit with a standard
#: error larger than the parameter it belongs to has determined nothing,
#: whatever its R2 -- and it is now implemented, in
#: :data:`spyblianalyzer.sweep.IDENTIFIABILITY_CHECKS`. It lives there because
#: the diagnostics it reads are produced there, as columns of
#: :meth:`SweepResult.quality`; importing them here rather than restating them
#: keeps the flags in the printed table and the flags in
#: ``<name>_fit_quality.csv`` from drifting apart.
#:
#: Each check takes one row and returns short strings. A check must work from
#: the row alone, because the row has usually been read back out of a CSV by
#: :func:`load_quality` rather than built from a live sweep. A row from an older
#: sweep, written before the diagnostic columns existed, raises no flags rather
#: than failing: the checks read absence as "not measured", never as "failed".
FLAG_CHECKS: tuple[FlagCheck, ...] = IDENTIFIABILITY_CHECKS


def _flags(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Run every check in :data:`FLAG_CHECKS` over one sweep row."""
    found: list[str] = []
    for check in FLAG_CHECKS:
        found.extend(check(row))
    return tuple(found)


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN reads as absent


def options_summary(pipeline: Pipeline) -> str:
    """The pre-processing options of a pipeline, short enough for a column."""
    parts = []
    if pipeline.align_on_smoothed:
        parts.append("align-smoothed")
    if pipeline.subtract_reference:
        parts.append("sub-ref")
    if pipeline.association_begins_at_zero:
        parts.append("assoc@0")
    if pipeline.all_merged:
        parts.append("merged")
    if pipeline.fit_smoothed:
        parts.append("fit-smoothed")
    parts.append("stick=%g nM" % pipeline.stick_correction_nM)
    return ", ".join(parts)


def candidates(quality: pd.DataFrame, sensor: str) -> list[Candidate]:
    """Every successful fit for ``sensor``, ranked by R2, best first.

    Ranked, not chosen. The ordering exists so the list is readable; rank 1 is
    where the eye lands, which is precisely why ``n_parameters`` is carried
    alongside it.
    """
    required = {"protein", "combo", "fit_model", "n_parameters", "R2",
                "RMSE/range (%)"}
    missing = required - set(quality.columns)
    if missing:
        raise ValueError("fit quality table is missing column(s) %s; it should "
                         "be SweepResult.quality() or the CSV written from it"
                         % sorted(missing))

    rows = quality[quality["protein"] == sensor]
    if rows.empty:
        raise ValueError("no fits for sensor %r in the sweep; it has %s"
                         % (sensor, sorted(quality["protein"].unique())))

    rows = rows.sort_values("R2", ascending=False)
    out: list[Candidate] = []
    for rank, (_, row) in enumerate(rows.iterrows(), start=1):
        record = dict(row)
        combo = str(record["combo"])
        out.append(Candidate(
            rank=rank,
            combo=combo,
            pipeline=Pipeline.from_combo_string(combo),
            model=str(record["fit_model"]),
            n_parameters=int(record["n_parameters"]),
            R2=float(record["R2"]),
            RMSE_over_range_percent=float(record["RMSE/range (%)"]),
            KD=_maybe_float(record.get("KD (M)")),
            flags=_flags(record),
            condition_number=_maybe_float(record.get("condition_number")),
        ))
    return out


_HEADERS = ("#", "model", "params", "R2", "RMSE/range", "KD (M)", "cond",
            "flags", "pipeline")
#: Right-align the numeric columns so they can be compared down the page.
_RIGHT = (True, False, True, True, True, True, True, False, False)


def _cells(candidate: Candidate) -> tuple[str, ...]:
    return (
        str(candidate.rank),
        candidate.model,
        str(candidate.n_parameters),
        "%.4f" % candidate.R2,
        "%.2f%%" % candidate.RMSE_over_range_percent,
        EMPTY if candidate.KD is None else "%.3e" % candidate.KD,
        EMPTY if candidate.condition_number is None
        else "%.1e" % candidate.condition_number,
        ", ".join(candidate.flags) if candidate.flags else EMPTY,
        options_summary(candidate.pipeline),
    )


def format_table(candidates: Sequence[Candidate], top: int | None = None) -> str:
    """The candidates as a plain-text table, best-ranked first.

    ``top`` limits how many rows are shown; the ranks are still those of the
    full list, so ``--choose`` can name a row that was not printed.
    """
    shown = list(candidates) if top is None else list(candidates)[:top]
    rows = [_HEADERS] + [_cells(c) for c in shown]
    widths = [max(len(row[i]) for row in rows) for i in range(len(_HEADERS))]

    lines = []
    for index, row in enumerate(rows):
        cells = [cell.rjust(widths[i]) if _RIGHT[i] else cell.ljust(widths[i])
                 for i, cell in enumerate(row)]
        lines.append("  ".join(cells).rstrip())
        if index == 0:
            lines.append("  ".join("-" * widths[i] for i in range(len(_HEADERS))))
    if top is not None and len(candidates) > len(shown):
        lines.append("  ... %d more, ranked below these (--top to show them)"
                     % (len(candidates) - len(shown)))
    return "\n".join(lines)


def choose(candidates: Sequence[Candidate], choice: int | None = None, *,
           stdin=None, stdout=None) -> Candidate:
    """Return the chosen candidate; ``choice`` is a rank, ``None`` asks.

    There is deliberately no default. Offering the top-ranked candidate as
    the default would mean auto-selecting on R2 alone while presenting it as
    the user's decision, which is the one behaviour this command must not
    have. An empty line re-asks; ``q`` aborts without writing anything.
    """
    if not candidates:
        raise ValueError("no candidates to choose from")
    ranks = {c.rank: c for c in candidates}

    if choice is not None:
        if choice not in ranks:
            raise ValueError("no candidate ranked %d; the ranks are 1-%d"
                             % (choice, len(candidates)))
        return ranks[choice]

    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    prompt = ("Pipeline to record (1-%d), or q to abort -- nothing is "
              "pre-selected: " % len(candidates))
    while True:
        stdout.write(prompt)
        stdout.flush()
        line = stdin.readline()
        if not line:
            raise PickAborted("no choice given (end of input); nothing written")
        answer = line.strip()
        if answer.lower() in {"q", "quit", "abort"}:
            raise PickAborted("aborted; nothing written")
        if not answer:
            stdout.write("Type the number of the pipeline you want.\n")
            continue
        try:
            rank = int(answer)
        except ValueError:
            stdout.write("Not a number: %r\n" % answer)
            continue
        if rank not in ranks:
            stdout.write("No candidate ranked %d.\n" % rank)
            continue
        return ranks[rank]


def read_cached_sweep(path: str) -> pd.DataFrame:
    """The cached fit-quality CSV, with the sample names and combos as text.

    Read plainly, a sample called "007" comes back as 7 and one called "NA"
    as NaN, and no fit matches the name any more.
    """
    table = pd.read_csv(path)
    labels = [column for column in ("protein", "combo") if column in table]
    if labels:
        table[labels] = pd.read_csv(path, usecols=labels, dtype=str, keep_default_na=False)[labels]
    return table


def cache_path(config: ExperimentConfig) -> str:
    """The cached fit-quality CSV this command reads, written by ``run_sweep``."""
    return os.path.join(config.output_path, "%s_fit_quality.csv" % config.name)


def stale_cache_reason(config: ExperimentConfig, refresh: bool = False
                       ) -> str | None:
    """Why the cached sweep must not be reused, or ``None`` to reuse it.

    The returned string is a complete sentence naming the reason, because the
    user is about to wait minutes for a sweep and is owed the reason they are
    waiting. Every answer other than ``None`` means recompute: there is no
    outcome here that refuses to proceed. The cache is a convenience, the
    inputs are on disk, and what the user asked for is a correct
    recommendation -- so a missing fingerprint, a corrupt one and a mismatched
    one all lead to the same place, differing only in what is printed.
    """
    cache = cache_path(config)
    if refresh:
        return "--refresh given, so the cached sweep is ignored."
    if not os.path.exists(cache):
        return "No cached sweep at %s." % cache
    recorded = workflow.read_input_fingerprint(config)
    if recorded is None:
        return ("%s has no usable input fingerprint beside it (%s), so there "
                "is nothing to show it came from this experiment's current "
                "inputs -- it predates the check, or was made by hand."
                % (cache, workflow.fingerprint_path(config)))
    differences = workflow.fingerprint_differences(
        recorded, workflow.input_fingerprint(config))
    if differences:
        return ("%s was computed from different inputs -- %s."
                % (cache, ", ".join(differences)))
    return None


def load_quality(config: ExperimentConfig, refresh: bool = False,
                 stdout=None) -> pd.DataFrame:
    """The sweep's fit-quality table, from the last run or by running it.

    A sweep is minutes of fitting, and choosing a pipeline usually takes more
    than one look at the table, so the CSV that :func:`workflow.run_sweep`
    already writes is reused -- but only when the fingerprint saved with it
    matches the current config, input files and analysis version. See
    :func:`stale_cache_reason`; ``refresh`` recomputes regardless.
    """
    stdout = sys.stdout if stdout is None else stdout
    reason = stale_cache_reason(config, refresh=refresh)
    if reason is None:
        stdout.write("Reading the last sweep from %s; the inputs recorded with "
                     "it match this experiment (--refresh re-runs it anyway).\n"
                     % cache_path(config))
        return read_cached_sweep(cache_path(config))
    stdout.write("%s\nRunning the sweep. This takes a few minutes.\n" % reason)
    prepared = workflow.prepare(config)
    return workflow.run_sweep(prepared).quality()


def _fit_targets(config: ExperimentConfig,
                 quality: pd.DataFrame | None = None) -> list[str]:
    """The samples this experiment fits, from wherever their names come from.

    For an Octet export the names are in the files, and ``sensors:`` holds at
    most a few renamed wells -- so the config alone would name only those, and
    with one rename would make that one well the default. Read the export.

    With a sweep's quality table, only the samples it has fits for: prepare()
    leaves out a sample with an empty phase, and the export and the config
    still name it, so it would be listed -- or made the default -- with no
    pipeline to offer.
    """
    if config.octet_export is None:
        targets = config.fit_targets
    else:
        plate = octet.read_octet_export(config.octet_export_path, sensors=config.sensors,
                                       references=config.references, analyte=config.analyte,
                                       reference_assignments=config.reference_assignments)
        if config.keys_to_fit is not None:
            targets = plate.select_samples(config.keys_to_fit)
        else:
            targets = [w.sample for w in plate.wells.values()
                       if w.role == "sample" and w.kinetic_run is not None]
    if quality is not None and "protein" in quality.columns:
        fitted = set(quality["protein"].astype(str))
        targets = [name for name in targets if name in fitted]
    return targets


def _default_sensor(config: ExperimentConfig,
                    quality: pd.DataFrame | None = None) -> str:
    targets = _fit_targets(config, quality)
    if len(targets) == 1:
        return targets[0]
    raise ValueError("this experiment fits %s; say which with --sensor"
                     % targets)


def pick(config_path: str, sensor: str | None = None, choice: int | None = None,
         top: int | None = 15, refresh: bool = False, write: bool = True,
         quality: pd.DataFrame | None = None, stdin=None, stdout=None
         ) -> Candidate:
    """Show the candidates for one sensor, take a choice, record it.

    Returns the chosen candidate. ``write=False`` shows and chooses without
    touching the config, and ``quality`` supplies a table instead of loading
    or running a sweep.
    """
    stdout = sys.stdout if stdout is None else stdout
    config = ExperimentConfig.from_yaml(config_path)
    if sensor is None and quality is None and stale_cache_reason(config, refresh) is None:
        # A saved sweep that can be reused names the samples it fitted, so
        # read it before choosing the default. A stale one is not read here:
        # the choice is made first, so a sweep of minutes is not run only to
        # be told to name a sensor.
        quality = load_quality(config, refresh=refresh, stdout=stdout)
    sensor = sensor or _default_sensor(config, quality)

    if quality is None:
        quality = load_quality(config, refresh=refresh, stdout=stdout)
    offered = candidates(quality, sensor)

    stdout.write("\n%d candidate pipelines for %r, ranked by R2.\n"
                 % (len(offered), sensor))
    stdout.write("More free parameters fit better almost by construction: read "
                 "R2 next to 'params',\nand prefer the simplest model that "
                 "describes the data. Nothing is pre-selected.\n")
    stdout.write("A non-empty 'flags' means read that row before taking it. "
                 "Most say the data did not\ndetermine a parameter, whatever "
                 "the R2; 'KD to order of magnitude' and 'R2 below' do\nnot -- "
                 "the first is a coarse but real result, the second is about "
                 "the shape of the\nfit. 'cond' is the covariance condition "
                 "number -- comparable between fits of one\nmodel, not against "
                 "any cut-off.\n\n")
    stdout.write(format_table(offered, top=top) + "\n\n")

    flagged = [c for c in offered if c.flags]
    if flagged:
        stdout.write("%d of these %d fits are flagged, including %d of the top "
                     "5 by R2.\n\n"
                     % (len(flagged), len(offered),
                        sum(1 for c in offered[:5] if c.flags)))

    if choice is None and not _is_interactive(stdin):
        raise PickAborted("stdin is not a terminal and no --choose was given; "
                          "pass --choose N to select rank N")
    chosen = choose(offered, choice, stdin=stdin, stdout=stdout)

    stdout.write("\nChosen (rank %d): %s, %d parameters, R2 = %.4f\n"
                 % (chosen.rank, chosen.model, chosen.n_parameters, chosen.R2))
    if chosen.flags:
        # Recorded anyway: the choice is the user's, and a pipeline is
        # sometimes wanted for a reference trace or for comparison with an
        # earlier analysis. But it is not recorded quietly.
        stdout.write("CAUTION: this fit is flagged -- %s. The constants it "
                     "produces are not\nsupported by the data; the final figure "
                     "will withhold them and say why.\n"
                     % ", ".join(chosen.flags))
    if write:
        update_champion_combo(config_path, sensor, chosen.pipeline)
        stdout.write("Recorded under champion_combos[%r] in %s:\n"
                     % (sensor, config_path))
        for name, value in pipeline_to_entry(chosen.pipeline).items():
            stdout.write("    %s: %s\n" % (name, value))
    return chosen


def _is_interactive(stdin) -> bool:
    stream = sys.stdin if stdin is None else stdin
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Define the ``pick`` arguments, shared by ``spybli`` and ``-m``."""
    parser.add_argument("config", help="the experiment YAML file to record into")
    parser.add_argument("--sensor", help="sample name to choose a pipeline for; "
                        "optional when the experiment fits exactly one")
    parser.add_argument("--choose", type=int, metavar="N", default=None,
                        help="take rank N instead of asking (for scripts)")
    parser.add_argument("--top", type=int, default=15, metavar="N",
                        help="show the N best-ranked candidates (0 for all)")
    parser.add_argument("--refresh", action="store_true",
                        help="re-run the sweep instead of reading the last one")
    parser.add_argument("--no-write", dest="write", action="store_false",
                        help="show and choose without editing the config")
    return parser


def run(args: argparse.Namespace) -> int:
    """Run ``pick`` from parsed arguments, turning aborts into exit codes."""
    try:
        pick(args.config, sensor=args.sensor, choice=args.choose,
             top=None if not args.top else args.top,
             refresh=args.refresh, write=args.write)
    except PickAborted as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m spyblianalyzer.pick``."""
    parser = argparse.ArgumentParser(
        prog="python -m spyblianalyzer.pick",
        description=("Show the sweep's pipelines for one sensor and record the "
                     "one you choose in the experiment config."))
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
