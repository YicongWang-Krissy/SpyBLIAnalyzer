"""Regression tests against the original implementation.

The baselines in ``tests/baseline/`` were produced by running the original
``bli_one_sensor_multi_concentration`` code on the worked example, under the
environment it was written for (Python 3.10, NumPy 1.22, SciPy 1.9). They
record the parsed data, every phase, the aligned traces, and the parameters of
all 96 fits in the default sweep.

These tests are the contract for the rewrite. They come in two tiers:

**Exact.** Reading the files, cutting the trace into phases, and aligning the
un-smoothed trace are deterministic arithmetic and must match bit for bit.

**Within tolerance.** Anything downstream of ``scipy.signal.savgol_filter`` or
``scipy.optimize.leastsq`` is compared at ``FIT_TOLERANCE``. Those two changed
their internal arithmetic between the SciPy the original ran on (1.9) and
current releases, in the last bits: smoothed values move by around 1e-17
absolute, which the solver amplifies to about 1e-7 relative in the fitted
constants. Measured on this example, the largest resulting shift in a fitted
KD is 3.7e-15 M on a KD of 7.7e-8 M -- five parts per billion of a percent,
and some ten orders of magnitude below what a BLI experiment can resolve. Fit
quality measures (R2, RMSE, sum of squared residuals) still agree to 1e-12.

``STRICT`` turns the tolerances off. It passes on the stack the baselines
were generated with (Linux, Python 3.10 / NumPy 1.22 / SciPy 1.9); elsewhere
the tolerances above apply.

For a stronger check than these baselines, run
``tests/compare_with_original.py``, which runs this package and
the original side by side on real datasets.

If one of these fails by more than the tolerance, the analysis has changed.
That may be intended -- but results from this version would then not be
comparable with earlier ones, and the baseline should only be regenerated
deliberately.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest

from spyblianalyzer import io, phases, sweep

#: Set SPYBLI_STRICT_REGRESSION=1 to demand bit-exact agreement, which holds
#: only on the original's pinned SciPy. See the module docstring.
STRICT = os.environ.get("SPYBLI_STRICT_REGRESSION") == "1"

#: Relative tolerance for fitted parameter values.
#: Measured worst case across all 96 fits on NumPy 2.5 / SciPy 1.18: 2.0e-7.
FIT_TOLERANCE = 0.0 if STRICT else 1e-6

#: Fit quality measures are far less sensitive than the parameters, because
#: they depend on the residuals rather than on where exactly the solver
#: stopped. Measured worst case: 1.0e-11.
QUALITY_TOLERANCE = 0.0 if STRICT else 1e-9

#: Standard errors need a much looser bound. They come from the covariance
#: matrix evaluated at the solution, so they amplify a small shift in the
#: converged parameters, and for the poorly-conditioned combinations in the
#: sweep -- the ones whose model does not suit the data -- that amplification
#: is large. Measured worst case: 8.1e-4, median 2.1e-8. An error bar that
#: moves by under a percent is not a scientific difference: the largest one
#: here is 683.267 against 683.266, on a kass of 1.7e5.
ERROR_TOLERANCE = 0.0 if STRICT else 1e-2

QUALITY_NAMES = ("R2", "RMSE", "RMSE/range (%)", "sum_of_squared_residuals")

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_DIR = os.path.join(HERE, "baseline")
EXAMPLE_DIR = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m", "raw_data")

RAW_FILE = os.path.join(EXAMPLE_DIR, "Time Interpolated Data_nb24_vs_b2m.csv")
STEPS_FILE = os.path.join(EXAMPLE_DIR, "assay_steps.txt")

SENSOR_NAMES = {"A1": "Nb24", "B1": "Ref non specific"}
BASELINE_STEP_POSITION = 7
CONCENTRATIONS_NM = [25, 50, 100, 200, 400]


def summarise(values) -> dict:
    """The fingerprint the baselines store for an array."""
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "sha": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16],
        "first5": [None if np.isnan(v) else float(v) for v in a.ravel()[:5]],
        "last5": [None if np.isnan(v) else float(v) for v in a.ravel()[-5:]],
        "sum": None if np.isnan(a.sum()) else float(a.sum()),
        "min": None if a.size == 0 or np.isnan(np.nanmin(a)) else float(np.nanmin(a)),
        "max": None if a.size == 0 or np.isnan(np.nanmax(a)) else float(np.nanmax(a)),
    }


@pytest.fixture(scope="session")
def stage1():
    with open(os.path.join(BASELINE_DIR, "stage1_preprocessing.json")) as handle:
        return json.load(handle)


@pytest.fixture(scope="session")
def stage2():
    with open(os.path.join(BASELINE_DIR, "stage2_fits.json")) as handle:
        return json.load(handle)


@pytest.fixture(scope="session")
def parsed():
    raw = io.read_time_interpolated_data(RAW_FILE)
    steps = io.read_assay_steps(STEPS_FILE)
    return raw, steps


@pytest.fixture(scope="session")
def separated(parsed):
    raw, steps = parsed
    return phases.separate_into_phases(
        raw, steps, add_smoothed=True, window_length=111, polyorder=2, verbose=False)


@pytest.fixture(scope="session")
def corrected(separated):
    """Baseline-aligned traces per sample, raw and smoothed."""
    _, by_sensor = separated
    baseline_index = list(by_sensor.keys())[BASELINE_STEP_POSITION]
    sensors, smoothed = {}, {}
    for column in by_sensor[baseline_index]:
        if column == "Times":
            continue
        series = phases.build_phase_series(by_sensor, column, baseline_index)
        aligned = phases.align(series, association_start_time_to_zero=True,
                               all_merged=False, association_begins_at_zero=False)
        if "Smoothed" in column:
            smoothed[SENSOR_NAMES[column.replace("Smoothed", "").strip()]] = aligned
        else:
            sensors[SENSOR_NAMES[column]] = aligned
    return sensors, smoothed


def test_raw_data_matches_baseline(parsed, stage1):
    raw, _ = parsed
    assert list(raw.columns) == stage1["rawdata"]["HD"]
    assert len(raw) == stage1["rawdata"]["nrows"]
    for column in stage1["rawdata"]["HD"]:
        assert summarise(raw[column].to_numpy()) == stage1["rawdata"]["cols"][column]


def test_assay_steps_match_baseline(parsed, stage1):
    _, steps = parsed
    expected = stage1["assay_steps"]["rows"]
    assert len(steps) == len(expected)
    for index, row in steps.iterrows():
        # Exact equality: these become the phase boundaries, and the phase
        # assignment rounds them, so a last-bit difference can move a point.
        assert row["Step Begins"] == float(expected[str(index)][6])
        assert row["Step Ends"] == float(expected[str(index)][7])


def test_phase_separation_is_exact_for_measured_data(separated, stage1):
    """Times and measured signal must be cut into phases bit-identically."""
    _, by_sensor = separated
    assert len(by_sensor) == stage1["n_phases"]
    for position, key in enumerate(by_sensor):
        expected = stage1["phases"][str(position)]
        assert set(by_sensor[key]) == set(expected)
        for column, fingerprint in expected.items():
            if column.startswith("Smoothed "):
                continue
            assert summarise(by_sensor[key][column]) == fingerprint, \
                "phase %s column %s" % (position, column)


def test_smoothed_phases_match_baseline_within_tolerance(separated, stage1):
    """Smoothed values, which carry the savgol_filter difference."""
    _, by_sensor = separated
    for position, key in enumerate(by_sensor):
        expected = stage1["phases"][str(position)]
        for column, fingerprint in expected.items():
            if not column.startswith("Smoothed "):
                continue
            produced = np.asarray(by_sensor[key][column], dtype=float)
            assert produced.size == fingerprint["n"]
            for label in ("first5", "last5"):
                reference = np.array(fingerprint[label], dtype=float)
                sample = produced[:5] if label == "first5" else produced[-5:]
                assert sample == pytest.approx(reference, rel=FIT_TOLERANCE, abs=1e-15), \
                    "phase %s column %s %s" % (position, column, label)


def test_phase_series_matches_baseline(separated, stage1):
    """Phase naming and ordering, and the measured values within each phase."""
    _, by_sensor = separated
    baseline_index = list(by_sensor.keys())[BASELINE_STEP_POSITION]
    for sensor, expected in stage1["all_phase_dict"].items():
        series = phases.build_phase_series(by_sensor, sensor, baseline_index)
        assert list(series) == list(expected), "phase names for %s" % sensor
        for phase, fingerprints in expected.items():
            assert summarise(series[phase][0]) == fingerprints["t"], \
                "%s %s times" % (sensor, phase)
            if sensor.startswith("Smoothed "):
                produced = np.asarray(series[phase][1], dtype=float)
                assert produced[:5] == pytest.approx(
                    np.array(fingerprints["y"]["first5"], dtype=float),
                    rel=FIT_TOLERANCE, abs=1e-15), "%s %s signal" % (sensor, phase)
            else:
                assert summarise(series[phase][1]) == fingerprints["y"], \
                    "%s %s signal" % (sensor, phase)


def test_alignment_of_measured_data_is_exact(corrected, stage1):
    """Baseline alignment of the measured trace involves no smoothing."""
    sensors, _ = corrected
    for sensor, per_phase in stage1["baseline_al"].items():
        for phase, fingerprints in per_phase.items():
            assert summarise(sensors[sensor][phase][0]) == fingerprints["t"], \
                "%s %s times" % (sensor, phase)
            assert summarise(sensors[sensor][phase][1]) == fingerprints["y"], \
                "%s %s signal" % (sensor, phase)


def test_alignment_of_smoothed_data_matches_within_tolerance(corrected, stage1):
    _, smoothed = corrected
    for sensor, per_phase in stage1["baseline_al_smoothed"].items():
        for phase, fingerprints in per_phase.items():
            assert summarise(smoothed[sensor][phase][0]) == fingerprints["t"], \
                "%s %s times" % (sensor, phase)
            produced = np.asarray(smoothed[sensor][phase][1], dtype=float)
            assert produced[:5] == pytest.approx(
                np.array(fingerprints["y"]["first5"], dtype=float),
                rel=FIT_TOLERANCE, abs=1e-15), "%s %s signal" % (sensor, phase)


def test_reference_assignment_matches_baseline(stage1):
    mapping, _ = phases.assign_references({v: k for k, v in SENSOR_NAMES.items()})
    assert {str(k): str(v) for k, v in mapping.items()} == stage1["reference_map"]


@pytest.fixture(scope="session")
def sweep_result(corrected):
    sensors, smoothed = corrected
    reference_map, _ = phases.assign_references({v: k for k, v in SENSOR_NAMES.items()})
    return sweep.sweep(
        sensors, smoothed, concentrations_nM=CONCENTRATIONS_NM,
        reference_map=reference_map, keys_to_fit=["Nb24"],
        models=("standard", "Yinf", "YinfLin"),
        subtract_reference_options=(True, False),
        align_on_smoothed_options=(True, False),
        association_begins_at_zero_options=(True, False),
        all_merged_options=(True, False),
        fit_smoothed_options=(False,),
        stick_corrections_nM=(0, 2),
        kass_kdiss_guess=(250000.0, 0.01), Rmax_guess=None, progress=False)


def test_sweep_covers_the_same_combinations(sweep_result, stage2):
    assert len(sweep_result.fits) == stage2["n_fits"]
    produced = {"%s %s" % (sensor, combo) for sensor, combo in sweep_result.fits}
    assert produced == set(stage2["results"])


def test_fitted_parameters_match_baseline(sweep_result, stage2):
    """Every fitted quantity in all 96 fits, against the original."""
    compared = 0
    for (sensor, combo), fit in sweep_result.fits.items():
        expected = stage2["results"]["%s %s" % (sensor, combo)]["params"]
        produced = fit.parameters()
        assert set(produced) == set(expected), "parameter names differ for %s" % combo
        for name, (value, error) in produced.items():
            # Baseline rows are [variant, parameter, value, standard error].
            tolerance = QUALITY_TOLERANCE if name in QUALITY_NAMES else FIT_TOLERANCE
            assert value == pytest.approx(float(expected[name][2]), rel=tolerance), \
                "%s :: %s value" % (combo, name)
            compared += 1
            if expected[name][3] not in ("", None) and error is not None:
                assert error == pytest.approx(float(expected[name][3]),
                                              rel=ERROR_TOLERANCE), \
                    "%s :: %s standard error" % (combo, name)
                compared += 1
    # 96 fits, each contributing its parameters plus the four quality measures.
    assert compared > 1500, "expected to compare far more numbers than this"


def test_combo_strings_round_trip(sweep_result):
    """A pipeline must survive being written to a table and read back."""
    for _, combo in sweep_result.fits:
        assert sweep.Pipeline.from_combo_string(combo).to_combo_string() == combo
