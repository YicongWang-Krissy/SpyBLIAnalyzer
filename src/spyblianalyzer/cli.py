"""The ``spybli`` command, a thin front for the modules that do the work.

Most of the analysis is called from a notebook or a script, where having the
objects to hand matters. The exceptions are the two steps that end in a file
rather than in objects, where a terminal removes a hand-copying step:

    spybli assemble plate.zip        # read the instrument's .frd files
    spybli pick experiment.yaml --sensor Nb24

``assemble`` (:mod:`spyblianalyzer.octet`) reads an Octet export and writes
what it found -- a per-well table, a report of every problem, and a starting
``experiment.yaml`` -- exiting non-zero when a problem must stop the analysis.
``pick`` records the pipeline you choose after a sweep.

``spybli`` is installed by ``pip install -e .`` (and by the conda
environment). The ``pick`` subcommand is also available via
``python -m spyblianalyzer.pick``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import octet
from . import pick as pick_module

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spybli",
        description="Analysis of BLI single-cycle kinetics.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    pick_parser = subcommands.add_parser(
        "pick",
        help="choose a pre-processing pipeline from the sweep and record it",
        description=("Show the sweep's pipelines for one sensor, ranked by R2 "
                     "with their parameter counts, and write the one you "
                     "choose into the experiment config. Nothing is "
                     "pre-selected."))
    pick_module.add_arguments(pick_parser)
    pick_parser.set_defaults(handler=pick_module.run)
    assemble_parser = subcommands.add_parser(
        "assemble",
        help="read an Octet export's .frd files and report what they hold",
        description=("Read every .frd file in an Octet export (a .zip or its "
                     "folder), group the sensors into runs and wells, and "
                     "write wells.csv, report.txt and a starting "
                     "experiment.yaml. Exits 1 if a problem must stop the "
                     "analysis; the report says which."))
    octet.add_arguments(assemble_parser)
    assemble_parser.set_defaults(handler=octet.run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
