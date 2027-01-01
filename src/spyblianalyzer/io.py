"""Readers for the files exported by the Octet BLI analysis software.

The CSV workflow reads two files:

* a *time-interpolated data* table: one time column, then one column per
  sensor, holding the binding signal in nm;
* an *assay step* table copied out of the Excel report, giving the duration
  of each step so the trace can be cut into phases.

Both come out of the instrument software in several shapes depending on its
version, so the readers are lenient about headers, separators and stray
leading lines.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

__all__ = [
    "read_time_interpolated_data",
    "read_assay_steps",
]

_TIME_COLUMN = "Time (s)"


def read_time_interpolated_data(path: str, time_column_name: str = _TIME_COLUMN) -> pd.DataFrame:
    """Read a time-interpolated data export into a DataFrame indexed by time.

    The export carries a few free-text lines before the table (file paths,
    alignment settings), and the header row is not always first, so rows are
    classified by whether they start with a digit rather than by position.
    Blank cells become NaN. Duplicate times trigger a warning and keep the last row.

    Returns a frame whose index is the time in seconds and whose columns are
    the sensor names (``A1``, ``B1``, ...) in file order.
    """
    header: list[str] | None = None
    times: list[float] = []
    rows: list[list[float]] = []

    with open(path) as handle:
        for line_no, line in enumerate(handle):
            if len(line) < 2:
                continue
            if "X Values" in line or line_no == 0 or line.lower().startswith("time"):
                if header:
                    print("**WARNING** replacing an earlier header row")
                if "," in line:
                    header = [h.strip() for h in line.strip().strip(",").split(",")[1:]]
                else:
                    header = line.split()[1:]
                continue
            if not line[0].isdigit():
                # Preamble line: instrument path, alignment note, etc.
                continue
            try:
                if "," in line:
                    cells = [float(x) if x not in ("", " ") else np.nan
                             for x in line.strip().strip(",").split(",")]
                else:
                    cells = [float(x) for x in line.split()]
            except ValueError:
                sys.stderr.write("\nCould not parse line %d of %s\n\n" % (line_no + 1, path))
                raise
            if cells[0] in times:
                print(("**WARNING** duplicate time, overwriting", cells[0], "line", line_no))
                rows[times.index(cells[0])] = cells[1:]
                continue
            times.append(cells[0])
            rows.append(cells[1:])

    if header is None:
        raise ValueError("no header row found in %s" % path)

    width = max(len(r) for r in rows) if rows else 0
    if width > len(header):
        # Trailing separators can create unnamed columns; name them so the
        # frame is still usable, and let the caller drop them.
        header = header + ["unnamed_%d" % i for i in range(len(header), width)]
    padded = [r + [np.nan] * (width - len(r)) for r in rows]

    frame = pd.DataFrame(padded, columns=header[:width], index=pd.Index(times, name=time_column_name))
    frame.attrs["source_file"] = path
    return frame


def read_assay_steps(path: str) -> pd.DataFrame:
    """Read the assay step table and add absolute start/end times.

    The table is pasted out of Excel, so it is tab- or comma-separated with a
    header row. Rows with a blank ``Step Time`` are dropped: trailing empty
    rows come across in the paste and would otherwise break the running total.

    Adds ``Step Begins`` and ``Step Ends`` columns, in seconds from the start
    of the run, by accumulating ``Step Time``.
    """
    with open(path) as handle:
        first = handle.readline()
    separator = "\t" if "\t" in first else ("," if "," in first else r"\s\s+")

    steps = pd.read_csv(path, sep=separator, engine="python")
    steps.columns = [str(c).strip() for c in steps.columns]

    if "Step Time" not in steps.columns:
        raise ValueError(
            "no 'Step Time' column in %s - columns found: %s" % (path, list(steps.columns)))

    step_time = pd.to_numeric(steps["Step Time"], errors="coerce")
    steps = steps[step_time.notna()].copy()
    steps["Step Time"] = step_time[step_time.notna()].astype(float)
    steps = steps.reset_index(drop=True)

    # Accumulated in a plain loop rather than with cumsum: pandas sums
    # pairwise, which differs from sequential addition in the last bits
    # (120.0000031 becomes 120.00000309999999). These values become the phase
    # boundaries, so keeping the arithmetic sequential keeps the phase
    # assignment identical to the original.
    begins, ends = [], []
    running = 0.0
    for duration in steps["Step Time"]:
        begins.append(running)
        running += float(duration)
        ends.append(running)
    steps["Step Begins"] = begins
    steps["Step Ends"] = ends
    steps.attrs["source_file"] = path
    return steps
