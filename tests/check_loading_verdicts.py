"""Count loading verdicts and flags for locally supplied CSV exports.

Set ``SPYBLI_DATA`` to the directory containing ``data/<experiment>/`` and
``nbparams.json``. Set ``SPYBLI_PARAMS`` if the parameters are elsewhere.
"""
import json
import os
import sys
import warnings
from collections import Counter, OrderedDict

DATA = os.environ.get("SPYBLI_DATA")
if not DATA:
    raise SystemExit("Set SPYBLI_DATA to the directory containing your CSV datasets.")
_here = os.path.dirname(os.path.abspath(__file__))
_src = os.path.realpath(os.path.join(_here, "..", "src"))
sys.path.insert(0, _src)
warnings.filterwarnings("ignore")

import spyblianalyzer
from spyblianalyzer import io as bio
from spyblianalyzer import loading, phases

# Check the local checkout even if an editable copy is installed elsewhere.
assert _src in os.path.realpath(spyblianalyzer.__file__), spyblianalyzer.__file__

PARAMS = json.load(open(os.environ.get(
    "SPYBLI_PARAMS", os.path.join(DATA, "nbparams.json"))))

totals: Counter = Counter()
n_sensors = 0

for exp in sorted(PARAMS):
    cfg = PARAMS[exp]
    if not cfg.get("tif") or not cfg.get("steps"):
        continue
    tif = os.path.join(DATA, "data", exp, cfg["tif"])
    stp = os.path.join(DATA, "data", exp, cfg["steps"])
    if not (os.path.exists(tif) and os.path.exists(stp)):
        continue

    sensors = OrderedDict(cfg["sensors"])
    loading_index = int(cfg["loading"])

    raw = bio.read_time_interpolated_data(tif)
    steps = bio.read_assay_steps(stp)
    _by_phase, by_sensor = phases.separate_into_phases(
        raw, steps, add_smoothed=True, window_length=111, polyorder=2, verbose=False)
    present = by_sensor[list(by_sensor.keys())[loading_index]]

    aligned = {}
    for position, sample in sensors.items():
        if position not in present:
            continue
        series = loading.build_loading_series(by_sensor, position, loading_index,
                                              include_spycatcher_loading=True)
        aligned[sample] = phases.align(series, association_start_time_to_zero=True,
                                       all_merged=False, association_begins_at_zero=False)
    if not aligned:
        continue

    # The same rule as workflow.analyse_loading: the shared plateau is
    # estimated from the samples, never from a reference control.
    samples = [name for name in aligned if not phases.looks_like_reference(name)]
    Rmax_center = (loading.estimate_global_Rmax(aligned, sensors=samples)[0]
                   if samples else None)
    fits = loading.fit_loading(aligned, Rmax_center=Rmax_center)
    table = loading.loading_table(fits)

    counts: Counter = Counter()
    for _index, row in table.iterrows():
        code = str(row["verdict"]).split(":")[0]
        counts[code] += 1
        totals[code] += 1
        if row["flags"]:
            for flag in str(row["flags"]).split(", "):
                counts["flag " + flag] += 1
                totals["flag " + flag] += 1
    n_sensors += len(table)

    print("\n%-42s %d sensors" % (exp, len(table)))
    for key in sorted(counts):
        print("    %-38s %3d" % (key, counts[key]))
    for _index, row in table.iterrows():
        print("      %-40s %-36s R2 = %9.4g  proxy = %11.4g nM"
              % (row["Sample"][:40], row["verdict"][:36], row["R2"],
                 row["Concentration Proxy (nM)"]))

print("\n%-42s %d sensors" % ("TOTAL", n_sensors))
for key in sorted(totals):
    print("    %-38s %3d" % (key, totals[key]))
