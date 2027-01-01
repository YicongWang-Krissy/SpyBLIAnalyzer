"""Count kinetic QC flags for locally supplied CSV exports.

Set ``SPYBLI_DATA`` to the directory containing ``data/<experiment>/`` and
``nbparams.json``. Set ``SPYBLI_PARAMS`` if the parameters are elsewhere.
"""
import ast
import json
import os
import sys
import warnings
from collections import OrderedDict

import pandas as pd

DATA = os.environ.get("SPYBLI_DATA")
if not DATA:
    raise SystemExit("Set SPYBLI_DATA to the directory containing your CSV datasets.")
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "src"))
warnings.filterwarnings("ignore")

from spyblianalyzer import io as bio
from spyblianalyzer import phases
from spyblianalyzer import sweep as sw

PARAMS = json.load(open(os.environ.get(
    "SPYBLI_PARAMS", os.path.join(DATA, "nbparams.json"))))
per_dataset = []

for exp in sorted(PARAMS):
    cfg = PARAMS[exp]
    if not cfg.get("tif") or not cfg.get("steps"):
        continue
    tif = os.path.join(DATA, "data", exp, cfg["tif"])
    stp = os.path.join(DATA, "data", exp, cfg["steps"])
    if not (os.path.exists(tif) and os.path.exists(stp)):
        continue

    sensors = OrderedDict(cfg["sensors"])
    baseline_ind = int(cfg["baseline"])
    concs = ast.literal_eval(cfg["concs"])
    guess = ast.literal_eval(cfg["guess"])

    raw = bio.read_time_interpolated_data(tif)
    steps = bio.read_assay_steps(stp)
    bp, bps = phases.separate_into_phases(raw, steps, add_smoothed=True,
                                         window_length=111, polyorder=2, verbose=False)
    keys = list(bps.keys())
    series, smoothed = {}, {}
    for col in list(bps[keys[baseline_ind]].keys()):
        if col == "Times":
            continue
        pos = col.replace("Smoothed", "").strip()
        if pos not in sensors:
            continue
        name = sensors[pos]
        pd_ = phases.build_phase_series(bps, col, keys[baseline_ind])
        al = phases.align(pd_, association_start_time_to_zero=True,
                          all_merged=False, association_begins_at_zero=False)
        (smoothed if "Smoothed" in col else series)[name] = al

    targets = [s for s in series if not phases.looks_like_reference(s)]
    if not targets:
        continue
    try:
        res = sw.sweep(series, smoothed, concentrations_nM=concs,
                       keys_to_fit=targets, kass_kdiss_guess=tuple(guess),
                       subtract_reference_options=(False,), progress=False)
        q = res.quality()
    except Exception as exc:
        print("FAIL %-42s %s: %s" % (exp, type(exc).__name__, str(exc)[:60]))
        continue

    # Missing and blank flag fields both mean no flags.
    flag = q["flags"].fillna("").astype(str).str.strip()
    is_flagged = (flag != "") & (flag != "nan") & (flag != "None")
    good = q["R2"] >= 0.90
    sing = ~q["covariance_available"].astype(bool)
    per_dataset.append(dict(
        dataset=exp, sensors=len(targets), fits=len(q),
        flagged=int(is_flagged.sum()),
        pct=100.0 * is_flagged.sum() / max(len(q), 1),
        good_R2=int(good.sum()),
        good_flagged=int((good & is_flagged).sum()),
        singular=int(sing.sum()),
        singular_flagged=int((sing & is_flagged).sum()),
        not_conv=int((~q["converged"].astype(bool)).sum()),
    ))

t = pd.DataFrame(per_dataset)
pd.set_option("display.width", 220)
print()
print(t.to_string(index=False, float_format=lambda v: "%.0f" % v))
print()
print("TOTALS across %d datasets" % len(t))
print("  fits                         %d" % t["fits"].sum())
print("  flagged                      %d (%.0f%%)"
      % (t["flagged"].sum(), 100.0 * t["flagged"].sum() / t["fits"].sum()))
print("  fits with R2 >= 0.90         %d" % t["good_R2"].sum())
print("    of those, flagged          %d  <- what R2 alone would have passed"
      % t["good_flagged"].sum())
print("  singular covariance          %d" % t["singular"].sum())
print("    of those, flagged          %d" % t["singular_flagged"].sum())
print("  did not converge             %d" % t["not_conv"].sum())
