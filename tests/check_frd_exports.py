"""Verify that splitting an Octet export preserves each sensor's measurements.

Run ``python tests/check_frd_exports.py plate.zip --compare unpacked/``.
Either input can be a ZIP or a folder. Omit --compare to check one export.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spyblianalyzer import octet, phases


def check_export(path, analyte):
    plate = octet.read_octet_export(path, analyte=analyte)
    plate.raise_if_stopped()
    count = 0
    for run in plate.runs:
        _, blocks = phases.separate_into_phases(
            run.raw_data, run.assay_steps, add_smoothed=False, verbose=False)
        for sensor in run.files:
            # A trailing step with no recorded samples produces no phase.
            expected = [step.index for step in sensor.steps if len(step.times)]
            assert list(blocks) == expected, f"{run.label}, {sensor.well}: step mismatch"
            for step in sensor.steps:
                if not len(step.times):
                    continue
                block = blocks[step.index]
                label = f"{run.label}, {sensor.well}, step {step.index}"
                np.testing.assert_array_equal(block["Times"], step.times, err_msg=label)
                np.testing.assert_array_equal(block[sensor.well], step.signal, err_msg=label)
                count += len(step.times)
    print(f"{path}: {len(plate.runs)} runs, {len(plate.wells)} wells, {count:,} readings checked.")
    return plate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", nargs="?", default=os.getenv("SPYBLI_FRD"),
                        help="Octet ZIP or folder (default: SPYBLI_FRD)")
    parser.add_argument("--analyte", help="Select one analyte by its FRD name.")
    parser.add_argument("--compare", help="A second copy of the same export.")
    args = parser.parse_args()
    if not args.export:
        parser.error("Provide an export or set SPYBLI_FRD.")

    plate = check_export(args.export, args.analyte)
    if args.compare:
        other = check_export(args.compare, args.analyte)
        digest = octet.export_digest(args.export)
        assert digest and digest == octet.export_digest(args.compare), "FRD contents differ"
        assert plate.reference_of == other.reference_of, "Reference assignments differ"
        # Run labels include the folder name, which may change after extraction.
        labels = ["loading run", "kinetic run"]
        pd.testing.assert_frame_equal(plate.table().drop(columns=labels),
                                      other.table().drop(columns=labels))
        print("FRD contents, well assignments and references match.")


if __name__ == "__main__":
    main()
