"""The loading diagnostics that need no fit: amounts, occupancy, and the Rmax bound.

What is pinned here:

* ``binder`` and ``analyte_mw_kDa`` in the config: what they accept, that the
  CSV input may leave them out, and that an Octet export may not -- refused by
  ``prepare()``, naming both, rather than when the config is read;
* the window mean and its noise uncertainty, whose effective sample size
  follows the lag-1 autocorrelation (checked on AR(1) series);
* on a synthetic plate: the steps between baselines, the ntc correction, the
  occupancy and its first-order uncertainty, and each flag;
* the Rmax bound ``U``, ``E`` and ``r``, and its flags and warnings;
* the loading verdict in the loading figure's legend, and the warning for a
  sample whose loading fit is not a result;
* the rate constant behind the concentration proxy, unchanged at 44,805.
"""

from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402
from test_octet import standard_plate, write_export  # noqa: E402

from spyblianalyzer import ExperimentConfig, loading, plotting, workflow  # noqa: E402
from spyblianalyzer.config import (  # noqa: E402
    BINDER_MW_PRESETS_KDA,
    SPYCATCHER003_MW_KDA,
    SPYCATCHER003_MW_UNCERTAINTY_KDA,
)
from spyblianalyzer.phases import PhaseSeries  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CONFIG = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m", "experiment.yaml")

STEP_S = 0.2        # the Octet's 5 Hz
NOISE_NM = 1e-4


# --------------------------------------------------------------------------
# The config


def test_the_binder_is_a_preset_in_any_case_or_a_number_in_kDa():
    for written in ("vhh", "VHH", " scFv "):
        config = ExperimentConfig(name="x", octet_export="run.zip", binder=written)
        assert config.binder_mw_kDa == BINDER_MW_PRESETS_KDA[written.strip().lower()]
    assert BINDER_MW_PRESETS_KDA == {"vhh": (16.7, 1.0), "scfv": (28.7, 1.5)}
    # A number given by the user is taken as known: no MW uncertainty.
    assert ExperimentConfig(name="x", octet_export="run.zip",
                            binder=17.5).binder_mw_kDa == (17.5, 0.0)
    assert ExperimentConfig(name="x", octet_export="run.zip").binder_mw_kDa is None
    assert (SPYCATCHER003_MW_KDA, SPYCATCHER003_MW_UNCERTAINTY_KDA) == (13.30, 0.1)


@pytest.mark.parametrize("binder", ["nanobody", "17.5", 0, -3, True, float("nan"),
                                    float("inf"), [16.7]])
def test_a_binder_that_is_not_a_molecular_weight_is_refused(binder):
    with pytest.raises(ValueError, match="binder must be vhh, scfv, or the binder "
                                         "construct's molecular weight in kDa"):
        ExperimentConfig(name="x", octet_export="run.zip", binder=binder)


@pytest.mark.parametrize("value", ["11.9", 0, -1, True, float("nan")])
def test_an_analyte_mw_that_is_not_a_positive_number_is_refused(value):
    with pytest.raises(ValueError, match="analyte_mw_kDa must be the analyte's molecular "
                                         "weight in kDa"):
        ExperimentConfig(name="x", octet_export="run.zip", analyte_mw_kDa=value)


@pytest.mark.parametrize("field, value", [("binder", 16700), ("analyte_mw_kDa", 11900)])
def test_a_molecular_weight_in_Da_is_refused(field, value):
    with pytest.raises(ValueError, match="up to 2000"):
        ExperimentConfig(name="x", octet_export="x.zip", **{field: value})


def test_the_molecular_weights_are_optional_for_the_csv_input():
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    assert config.binder is None and config.analyte_mw_kDa is None
    assert config.missing_molecular_weights() is None


def test_an_export_config_loads_without_them_and_prepare_refuses_it(tmp_path):
    """Loaded, so that spybli assemble can read and report it; refused by prepare()."""
    config = ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip",
                                         "binder": None, "analyte_mw_kDa": None})
    message = config.missing_molecular_weights()
    assert "does not give binder and analyte_mw_kDa" in message
    assert "binder: vhh" in message and "analyte_mw_kDa: 11.9" in message
    only_one = ExperimentConfig(name="x", octet_export="run.zip", binder="vhh")
    assert "does not give analyte_mw_kDa," in only_one.missing_molecular_weights()
    given = ExperimentConfig(name="x", octet_export="run.zip", binder="vhh",
                             analyte_mw_kDa=11.9)
    assert given.missing_molecular_weights() is None


def test_prepare_refuses_an_export_without_them(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({"name": "plate", "output_dir": "out", "octet_export":
                                    write_export(tmp_path, standard_plate())}))
    config = ExperimentConfig.from_yaml(str(path))
    with warnings.catch_warnings(), pytest.raises(ValueError) as error:
        warnings.simplefilter("ignore")
        workflow.prepare(config)
    assert "does not give binder and analyte_mw_kDa" in str(error.value)
    with open(os.path.join(config.output_path, "plate_octet_report.txt")) as handle:
        assert "STOP the config does not give binder and analyte_mw_kDa" in handle.read()


def test_the_molecular_weights_do_not_enter_the_sweep_fingerprint():
    """They cannot change a fit, so filling them in keeps a saved sweep."""
    assert {"binder", "analyte_mw_kDa"} <= workflow.NON_FITTING_CONFIG_FIELDS


# --------------------------------------------------------------------------
# The window mean


def ar1(n, phi, rng, sigma=1.0):
    values = np.empty(n)
    values[0] = rng.normal(scale=sigma / np.sqrt(1 - phi ** 2))
    for i in range(1, n):
        values[i] = phi * values[i - 1] + rng.normal(scale=sigma)
    return values


def test_the_window_is_the_last_30_s_or_the_whole_phase():
    times = np.arange(0, 60, STEP_S)
    signal = np.where(times > times[-1] - 30.0, 1.0, 0.0)
    assert loading.window_mean(times, signal)[0] == 1.0
    assert loading.window_mean(times[:50], np.full(50, 2.0))[0] == 2.0   # a 10 s phase
    # A gap is left out, not averaged as a number.
    signal[-50:-40] = np.nan
    assert loading.window_mean(times, signal)[0] == 1.0


def test_the_uncertainty_follows_the_lag1_autocorrelation():
    rng = np.random.default_rng(7)
    n, phi = 150, 0.8
    times = STEP_S * np.arange(n)
    series = [ar1(n, phi, rng) for _ in range(2000)]
    spread = np.std([np.mean(y) for y in series], ddof=1)
    uncertainties = [loading.window_mean(times, y)[1] for y in series]
    naive = np.median([np.std(y, ddof=1) / np.sqrt(n) for y in series])
    # n_eff = n (1 - rho) / (1 + rho) recovers the true spread of the mean
    # of an AR(1) series; s / sqrt(n) is three times too small at phi = 0.8.
    assert np.median(uncertainties) == pytest.approx(spread, rel=0.2)
    assert naive < 0.5 * spread


def test_the_uncertainty_is_s_over_sqrt_n_eff_exactly():
    rng = np.random.default_rng(3)
    y = ar1(150, 0.5, rng)
    times = STEP_S * np.arange(150)
    d = y - y.mean()
    rho = np.sum(d[:-1] * d[1:]) / np.sum(d * d)
    n_eff = 150 * (1 - rho) / (1 + rho)
    assert loading.window_mean(times, y)[1] == pytest.approx(np.std(y, ddof=1) / np.sqrt(n_eff))
    # rho <= 0 counts every point: an alternating series is s / sqrt(n).
    alternating = np.tile([1.0, -1.0], 75)
    assert loading.window_mean(times, alternating)[1] == pytest.approx(
        np.std(alternating, ddof=1) / np.sqrt(150))
    # rho is capped below 1, so a pure ramp still has a finite uncertainty.
    assert np.isfinite(loading.window_mean(times, times)[1])
    assert np.isnan(loading.window_mean(times[:2], y[:2])[1])


# --------------------------------------------------------------------------
# A synthetic plate: baseline, SpyCatcher, baseline, binder, baseline


def plate(sensors, binder_s=120.0, baseline_s=60.0):
    """``by_phase_by_sensor`` for sensors given as ``name -> settings``.

    Settings: ``sc`` and ``binder`` (the two steps, nm), ``shape`` of the
    binder loading (``"linear"`` or ``"saturating"``) and ``drift`` of the
    baseline after it (nm/min). White noise of :data:`NOISE_NM` on every point.
    """
    durations = [baseline_s, 60.0, baseline_s, binder_s, baseline_s]
    by_sensor, start = {}, 0.0
    for index, duration in enumerate(durations):
        times = start + STEP_S * np.arange(int(round(duration / STEP_S)))
        by_sensor[index] = {"Times": times}
        start = times[-1] + STEP_S
    for seed, (name, settings) in enumerate(sensors.items()):
        rng = np.random.default_rng(seed)
        sc, binder = settings.get("sc", 0.15), settings.get("binder", 0.2)
        levels = []
        for index, t in ((k, v["Times"]) for k, v in by_sensor.items()):
            x = (t - t[0]) / (t[-1] - t[0])
            if index == 0:
                y = np.zeros_like(t)
            elif index == 1:
                y = sc * x
            elif index == 2:
                y = np.full_like(t, sc)
            elif index == 3:
                rise = (1 - np.exp(-0.1 * (t - t[0]))) if settings.get("shape") == "saturating" \
                    else x
                y = sc + binder * rise
            else:
                y = sc + binder + settings.get("drift", 0.0) / 60.0 * (t - t[0])
            levels.append(y + rng.normal(scale=NOISE_NM, size=len(t)))
        for index, y in zip(by_sensor, levels, strict=True):
            by_sensor[index][name] = y
    return by_sensor


def amounts(sensors, references=None, binder_mw=BINDER_MW_PRESETS_KDA["vhh"], **kwargs):
    by_sensor = plate(sensors, **kwargs)
    table = loading.loading_amounts({name: (by_sensor, name, 3) for name in sensors},
                                    references or {}, binder_mw)
    return table.set_index("sample")


def test_the_steps_are_read_between_buffer_baselines():
    table = amounts({"b1": {"sc": 0.15, "binder": 0.25}})
    row = table.loc["b1"]
    assert list(table.reset_index().columns) == list(loading.LOADING_AMOUNT_COLUMNS)
    assert row["delta_SpyCatcher_nm"] == pytest.approx(0.15, abs=1e-4)
    assert row["delta_binder_raw_nm"] == pytest.approx(0.25, abs=1e-4)
    assert 0 < row["u_delta_SpyCatcher_nm"] < 1e-4 and 0 < row["u_delta_binder_raw_nm"] < 1e-4


def test_the_ntc_correction_subtracts_the_samples_own_reference():
    table = amounts({"ntc": {"binder": 0.05}, "b1": {"binder": 0.25}},
                    references={"ntc": "ntc", "b1": "ntc"})
    b1, ntc = table.loc["b1"], table.loc["ntc"]
    assert b1["reference"] == "ntc"
    assert b1["delta_binder_ntc_corrected_nm"] == pytest.approx(
        b1["delta_binder_raw_nm"] - ntc["delta_binder_raw_nm"], abs=1e-15)
    assert b1["delta_binder_ntc_corrected_nm"] == pytest.approx(0.20, abs=2e-4)
    assert b1["u_delta_binder_ntc_corrected_nm"] == pytest.approx(
        np.hypot(b1["u_delta_binder_raw_nm"], ntc["u_delta_binder_raw_nm"]))
    assert "one reference (ntc)" in b1["note"] and "not estimated" in b1["note"]
    # The reference itself is the correction, not corrected, and has no occupancy.
    assert np.isnan(ntc["delta_binder_ntc_corrected_nm"]) and np.isnan(ntc["occupancy"])
    assert "reference" in ntc["note"]


def test_the_occupancy_and_its_first_order_uncertainty():
    table = amounts({"ntc": {"binder": 0.05}, "b1": {"sc": 0.15, "binder": 0.25}},
                    references={"ntc": "ntc", "b1": "ntc"})
    row = table.loc["b1"]
    mw_b, u_mw_b = BINDER_MW_PRESETS_KDA["vhh"]
    delta_b, u_b = row["delta_binder_ntc_corrected_nm"], row["u_delta_binder_ntc_corrected_nm"]
    delta_sc, u_sc = row["delta_SpyCatcher_nm"], row["u_delta_SpyCatcher_nm"]
    theta = (delta_b / mw_b) / (delta_sc / SPYCATCHER003_MW_KDA)
    assert row["occupancy"] == pytest.approx(theta, rel=1e-12)
    assert row["occupancy"] == pytest.approx((0.20 / 16.7) / (0.15 / 13.30), rel=2e-3)
    expected = theta * np.sqrt((u_b / delta_b) ** 2 + (u_sc / delta_sc) ** 2
                               + (u_mw_b / mw_b) ** 2
                               + (SPYCATCHER003_MW_UNCERTAINTY_KDA / SPYCATCHER003_MW_KDA) ** 2)
    assert row["u_occupancy"] == pytest.approx(expected, rel=1e-12)
    # A binder MW written as a number carries no MW uncertainty.
    exact = amounts({"b1": {"sc": 0.15, "binder": 0.25}}, binder_mw=(16.7, 0.0)).loc["b1"]
    assert exact["u_occupancy"] < 0.2 * row["u_occupancy"]


def test_without_a_reference_or_a_binder_mw_it_says_what_it_did_not_do():
    row = amounts({"b1": {}}).loc["b1"]
    assert np.isnan(row["delta_binder_ntc_corrected_nm"])
    assert "no reference" in row["note"] and "occupancy from the raw binder step" in row["note"]
    assert row["occupancy"] == pytest.approx((0.2 / 16.7) / (0.15 / 13.30), rel=2e-3)
    row = amounts({"b1": {}}, binder_mw=None).loc["b1"]
    assert np.isnan(row["occupancy"]) and "binder MW not in the config" in row["note"]


def test_a_spycatcher_step_of_zero_gives_no_occupancy_rather_than_an_error():
    """A sensor that took up no SpyCatcher: no capacity to divide by."""
    row = amounts({"b1": {"sc": 0.0}}).loc["b1"]
    assert abs(row["delta_SpyCatcher_nm"]) < 1e-3
    assert np.isnan(row["occupancy"]) and np.isnan(row["u_occupancy"])
    assert "SpyCatcher step is" in row["note"] and "no capacity, no occupancy" in row["note"]
    assert not loading.spycatcher_measured(0.0, 1e-4)
    assert not loading.spycatcher_measured(2e-4, 1e-4)
    assert not loading.spycatcher_measured(float("nan"), 1e-4)
    assert loading.spycatcher_measured(0.15, 1e-4)
    # With no occupancy the Rmax bound gives no r, and says why, rather than dividing by zero.
    table = loading.rmax_plausibility({"b1": fit(0.1)},
                                      amounts({"b1": {"sc": 0.0}}).reset_index(), 11.9)
    assert np.isnan(table.iloc[0]["r"]) and table.iloc[0]["flag"] == ""
    assert "no occupancy (see the loading table), so no r" in table.iloc[0]["note"]


def test_no_baseline_before_the_spycatcher_step_means_no_spycatcher_amount():
    by_sensor = plate({"b1": {}})
    del by_sensor[0]
    row = loading.loading_amounts({"b1": (by_sensor, "b1", 3)}, {}, (16.7, 1.0)).iloc[0]
    assert np.isnan(row["delta_SpyCatcher_nm"]) and np.isnan(row["occupancy"])
    assert "no baseline before the SpyCatcher step" in row["note"]


def flags(row):
    return [flag for flag in row["flags"].split(", ") if flag]


def test_a_binder_step_that_levelled_off_is_saturated():
    assert flags(amounts({"b1": {"shape": "saturating"}}).loc["b1"]) == ["saturated"]
    assert flags(amounts({"b1": {"shape": "linear"}}).loc["b1"]) == []
    # Under 90 s there is no last minute to compare with: not judged.
    assert flags(amounts({"b1": {"shape": "saturating"}}, binder_s=60.0).loc["b1"]) == []


def test_a_drifting_baseline_is_not_settled():
    """Flagged when the drift a step may hold is over 10% of it (and 5 pm)."""
    row = amounts({"b1": {"drift": 0.03}}).loc["b1"]      # 0.03 nm of 0.2 nm: 15%
    assert flags(row) == ["baseline not settled"]
    assert "binder step: up to 0.03" in row["note"] and "after +0.030 nm/min" in row["note"]
    # The same estimate is a column of its own, and is reported, not subtracted.
    assert row["drift_binder_nm"] == pytest.approx(0.03, abs=0.005)
    assert row["drift_SpyCatcher_nm"] < 0.005
    # Not subtracted: the step keeps the drift up to its window's centre (45 s).
    assert row["delta_binder_raw_nm"] == pytest.approx(0.2 + 0.03 * 45 / 60, abs=0.005)
    # 0.01 nm/min on a 0.2 nm step is 5%: a drift of that size is ordinary.
    assert flags(amounts({"b1": {"drift": 0.01}}).loc["b1"]) == []


def test_spycatcher_outside_the_flagged_range():
    assert flags(amounts({"b1": {"sc": 0.35, "binder": 0.5}}).loc["b1"]) == [
        "SpyCatcher outside 0.1-0.3 nm"]
    assert flags(amounts({"b1": {"sc": 0.08, "binder": 0.1}}).loc["b1"]) == [
        "SpyCatcher outside 0.1-0.3 nm"]
    # The accepted range includes the SpyBLI paper's 0.1–0.2 nm range.
    assert flags(amounts({"b1": {"sc": 0.25, "binder": 0.4}}).loc["b1"]) == []
    assert flags(amounts({"b1": {"sc": 0.12, "binder": 0.15}}).loc["b1"]) == []


def test_more_binder_than_spycatcher_sites():
    row = amounts({"b1": {"sc": 0.15, "binder": 0.5}}).loc["b1"]
    assert row["occupancy"] > 1.3
    assert flags(row) == ["occupancy above 1.3 (excess deposition or wrong MW)"]


# --------------------------------------------------------------------------
# The Rmax bound


def fit(Rmax, model="standard", names=("kass (1/Ms)", "kdiss (1/s)", "Rmax"),
        verdict="usable", undetermined=()):
    values = [1e5, 1e-3] + (list(Rmax) if np.ndim(Rmax) else [Rmax])
    return SimpleNamespace(model=model, verdict=lambda: verdict,
                           unidentifiable_parameters=list(undetermined),
                           result=SimpleNamespace(parameter_names=list(names),
                                                  parameters=np.asarray(values)))


def table_of(occupancy, delta_sc=0.15):
    return pd.DataFrame([{"sample": "b1", "delta_SpyCatcher_nm": delta_sc,
                          "occupancy": occupancy}])


def test_U_E_and_r():
    upper = 0.15 * 11.9 / 13.30
    for occupancy, expected in ((0.8, 0.8 * upper), (1.2, upper)):
        row = loading.rmax_plausibility({"b1": fit(expected)}, table_of(occupancy), 11.9).iloc[0]
        assert row["U_nm"] == pytest.approx(upper) and row["E_nm"] == pytest.approx(expected)
        assert row["r"] == pytest.approx(1.0) and row["flag"] == ""
    columns = loading.rmax_plausibility({"b1": fit(1.0)}, table_of(1.0), 11.9).columns
    assert list(columns) == list(loading.RMAX_PLAUSIBILITY_COLUMNS)


def test_the_rmax_flags():
    upper = 0.15 * 11.9 / 13.30
    above = loading.rmax_plausibility({"b1": fit(1.5 * upper)}, table_of(1.0), 11.9).iloc[0]
    assert above["flag"] == "above the 1:1 bound: non-specific binding, aggregation or wrong MW"
    below = loading.rmax_plausibility({"b1": fit(0.1 * upper)}, table_of(1.0), 11.9).iloc[0]
    assert below["flag"] == "mostly inactive or weak binder"
    none = loading.rmax_plausibility({"b1": fit(1.0)}, table_of(-0.1), 11.9).iloc[0]
    assert np.isnan(none["r"]) and "no binder captured" in none["note"]


def test_local_rmax_uses_the_largest_and_an_unfitted_model_is_skipped():
    local = fit([0.1, 0.3, 0.2], model="localRmax",
                names=("kass (1/Ms)", "kdiss (1/s)", "Rmax25", "Rmax50", "Rmax100"))
    unfitted = SimpleNamespace(model="None", result=None)
    table = loading.rmax_plausibility({"b1": local, "b2": unfitted}, table_of(1.0), 11.9)
    assert list(table["sample"]) == ["b1"]
    assert table.iloc[0]["Rmax_nm"] == 0.3
    assert "largest of 3 per-concentration Rmax" in table.iloc[0]["note"]


def test_no_r_for_an_rmax_the_fit_did_not_determine():
    """An undetermined Rmax cannot support an activity assessment."""
    cases = {"b1": fit(1e-8, verdict="not determined: kass (1/Ms), kdiss (1/s), Rmax",
                       undetermined=("kass (1/Ms)", "kdiss (1/s)", "Rmax")),
             "b2": fit(0.1, verdict="did not converge"),
             "b3": fit(0.1, verdict="not determined: kdiss (1/s)", undetermined=("kdiss (1/s)",))}
    amounts_table = pd.DataFrame([{"sample": s, "delta_SpyCatcher_nm": 0.15, "occupancy": 1.0}
                                  for s in cases])
    table = loading.rmax_plausibility(cases, amounts_table, 11.9).set_index("sample")
    assert np.isnan(table.loc["b1", "r"]) and table.loc["b1", "flag"] == ""
    assert "the data did not determine Rmax, so no r" in table.loc["b1", "note"]
    assert np.isnan(table.loc["b2", "r"]) and "did not converge" in table.loc["b2", "note"]
    # Rmax itself determined (only kdiss not): r stands.
    assert np.isfinite(table.loc["b3", "r"])
    assert table.loc["b1", "verdict"].startswith("not determined")


def test_every_fitted_sample_gets_a_row_with_the_reason():
    table = loading.rmax_plausibility({"b1": fit(0.1), "b9": fit(0.1)}, table_of(float("nan")),
                                      11.9).set_index("sample")
    assert list(table.index) == ["b1", "b9"]
    assert "no occupancy" in table.loc["b1", "note"]
    assert "no loading amounts for it" in table.loc["b9", "note"]


def test_a_tiny_ratio_is_not_printed_as_zero():
    prepared = synthetic_prepared(binder="vhh", analyte_mw_kDa=11.9)
    with pytest.warns(UserWarning, match=r"is \d\.\d+e-07 times"):
        workflow.rmax_plausibility(prepared, {"b1": fit(1e-6 * 0.0747)})


def synthetic_prepared(**config):
    by_sensor = plate({"ntc": {"binder": 0.05}, "b1": {"binder": 0.25}})
    run = SimpleNamespace(by_sensor=by_sensor, instrument_by_sensor=None)
    return SimpleNamespace(
        config=ExperimentConfig(name="x", octet_export="x.zip", **config),
        wells={name: workflow.WellSource(name, run, 0, run, 3) for name in ("ntc", "b1")},
        reference_map={"ntc": "ntc", "b1": "ntc"})


def test_finalise_warns_about_a_flagged_rmax():
    prepared = synthetic_prepared(binder="vhh", analyte_mw_kDa=11.9)
    with pytest.warns(UserWarning, match="sample 'b1'.*above the 1:1 bound"):
        table = workflow.rmax_plausibility(prepared, {"b1": fit(1.0)})
    assert list(table["sample"]) == ["b1"] and table.iloc[0]["r"] > 1.3
    # Either MW missing: no table at all, and nothing to warn about.
    for config in ({"binder": "vhh"}, {"analyte_mw_kDa": 11.9}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert workflow.rmax_plausibility(synthetic_prepared(**config),
                                              {"b1": fit(1.0)}) is None


# --------------------------------------------------------------------------
# On the worked example (CSV input, no molecular weights)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = workflow.prepare(config)
    config.output_dir = str(tmp_path_factory.mktemp("example_output"))
    return prepared


def test_the_example_has_amounts_but_no_occupancy_without_a_binder_mw(example):
    table = workflow.loading_amounts(example).set_index("sample")
    assert list(table.index) == ["Nb24", "Ref non specific"]
    nb24 = table.loc["Nb24"]
    assert nb24["well"] == "A1" and nb24["reference"] == "Ref non specific"
    assert np.isfinite(nb24["delta_SpyCatcher_nm"])
    assert np.isfinite(nb24["delta_binder_ntc_corrected_nm"])
    assert np.isnan(nb24["occupancy"]) and "binder MW not in the config" in nb24["note"]
    assert workflow.rmax_plausibility(example, {}) is None


def test_analyse_loading_writes_the_amounts_in_the_loading_table(example):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        workflow.analyse_loading(example, save=True)
    output = example.config.output_path
    assert not os.path.exists(os.path.join(output, "Nb24_vs_b2m_loading_amounts.csv"))
    table = pd.read_csv(os.path.join(output, "Nb24_vs_b2m_loading.csv")).set_index("sample")
    amounts = workflow.loading_amounts(example).set_index("sample")
    for column in ("delta_SpyCatcher_nm", "delta_binder_raw_nm", "delta_binder_ntc_corrected_nm"):
        assert table.loc["Nb24", column] == pytest.approx(amounts.loc["Nb24", column])
    plt.close("all")


def test_a_sample_whose_loading_fit_is_not_a_result_is_warned_about(example, monkeypatch):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        workflow.analyse_loading(example, save=False)
    assert not [w for w in caught if "loading fit for sample" in str(w.message)]
    monkeypatch.setattr(loading.LoadingFit, "not_a_result", lambda self: True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        workflow.analyse_loading(example, save=False)
    messages = [str(w.message) for w in caught if "loading fit for sample" in str(w.message)]
    # The reference is expected not to load, and is not warned about.
    assert len(messages) == 1 and "'Nb24'" in messages[0]


def test_the_loading_legend_carries_each_verdict():
    aligned = {name: PhaseSeries() for name in ("b1", "ntc")}
    for series in aligned.values():
        series["association"] = [np.arange(5.0), np.arange(5.0)]
    fits = {"b1": SimpleNamespace(verdict=lambda: "usable", fit_times=np.arange(5.0),
                                  fit_signal=np.arange(5.0)),
            "ntc": SimpleNamespace(verdict=lambda: loading.VERDICT_REFERENCE_CONTROL,
                                   fit_times=np.arange(5.0), fit_signal=np.arange(5.0))}
    figure = plotting.plot_loading(aligned, fits=fits)
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels == ["b1: usable", "ntc: not applicable (reference control)"]
    plt.close(figure)


def test_the_proxy_rate_constant_is_unchanged():
    assert loading.SPYCATCHER003_SPYTAG003_KASS == 44805.0



def test_the_layout_around_the_binder_is_checked_before_reading_amounts(tmp_path):
    """Found in the V2 review: with another step between SpyCatcher and the
    binder, the SpyCatcher step itself was read as a baseline. Each side is
    checked on its own: here the binder still sits between two baselines."""
    from test_frd_input import _config, _prepare
    from test_octet import B, L, standard_plate, write_export

    extra = [B(), L("SC12.5nM"), B(), B(), L("b2"), B(), L("ST"), B()]
    spec = standard_plate(
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", extra),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", extra[:4] + [L("b3")] + extra[5:]))
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, spec)))
    table = workflow.loading_amounts(prepared).set_index("sample")
    assert np.isnan(table.loc["b2", "delta_SpyCatcher_nm"])
    assert "SpyCatcher amount not computed: the steps are loading, baseline, " \
           "baseline, not baseline, SpyCatcher loading, baseline" in table.loc["b2", "note"]
    assert np.isfinite(table.loc["b2", "delta_binder_raw_nm"])
    assert np.isfinite(table.loc["b1", "delta_SpyCatcher_nm"])      # the standard wells


@pytest.mark.parametrize("steps", [
    ["B", "SC", "B", "b2"],                       # the run ends at the binder step
    ["B", "SC", "b2", "B", "ST", "B"],            # no baseline before the binder
])
def test_a_well_whose_loading_step_cannot_be_read_is_left_out_with_a_warning(tmp_path, steps):
    """Found in the whole-branch review: nothing after the binder made
    analyse_loading and rank_loading raise IndexError for the whole experiment;
    no baseline before it had the fit align on the SpyCatcher step."""
    from test_frd_input import _config, _prepare
    from test_octet import B, L, standard_plate, write_export

    def run(binder):
        make = {"B": B, "SC": lambda: L("SC12.5nM"), "b2": lambda: L(binder),
                "ST": lambda: L("ST")}
        return ("loading", "RUN-B", "2020-01-01T13:00:00", [make[step]() for step in steps])

    spec = standard_plate(C11=run("b2"), D11=run("b3"))
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, spec)))
    if "b2" not in prepared.wells:
        pytest.skip("the assembler already left this well out")
    unreadable = r"sample 'b[23]': its loading step cannot be read"
    # The other two synthetic wells have only five points per step.
    undetermined = r"loading fit for sample 'b[14]' is not determined"
    with pytest.warns(UserWarning, match=f"{unreadable}|{undetermined}") as caught:
        fits, _ = workflow.analyse_loading(prepared, save=False)
    assert len(caught) == 4
    for sample in ("b1", "b2", "b3", "b4"):
        assert any(f"sample '{sample}'" in str(w.message) for w in caught)
    assert "b1" in fits and not {"b2", "b3"}.intersection(fits)
    with pytest.warns(UserWarning, match=unreadable) as caught:
        table = workflow.rank_loading(prepared, save=False).table
    assert len(caught) == 2
    assert not {"b2", "b3"}.intersection(table["sample"])


def test_amounts_are_read_with_the_binder_typed_association(tmp_path):
    """SpyCatcher and SpyTag LOADING, binder and analyte ASSOC: check both step types."""
    from test_frd_input import _config, _prepare
    from test_octet import binder_as_association, standard_plate, write_export

    spec = standard_plate(
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", binder_as_association("b2")),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", binder_as_association("b3")))
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, spec)))
    table = workflow.loading_amounts(prepared).set_index("sample")
    assert np.isfinite(table.loc["b2", "delta_SpyCatcher_nm"])
    assert np.isfinite(table.loc["b2", "delta_binder_raw_nm"])
    assert "not computed" not in table.loc["b2", "note"]


def test_a_bad_step_on_the_spycatcher_side_leaves_the_binder_amount_and_the_ntc_correction():
    """Found in the whole-branch review: one wrong step type on the ntc's
    SpyCatcher side dropped its binder amount too, so every sample's occupancy
    fell back to the raw step while its curve stayed ntc-subtracted."""
    by_sensor = plate({"ntc": {"binder": 0.05}, "b1": {"binder": 0.25}})
    steps = {0: "Baseline", 1: "Loading", 2: "Baseline", 3: "Loading", 4: "Baseline"}
    odd = {**steps, 0: "Dissociation"}
    table = loading.loading_amounts(
        {name: (by_sensor, name, 3) for name in ("ntc", "b1")}, {"ntc": "ntc", "b1": "ntc"},
        BINDER_MW_PRESETS_KDA["vhh"], step_types={"ntc": odd, "b1": steps}).set_index("sample")
    assert np.isnan(table.loc["ntc", "delta_SpyCatcher_nm"])
    assert table.loc["ntc", "delta_binder_raw_nm"] == pytest.approx(0.05, abs=2e-4)
    assert table.loc["b1", "delta_binder_ntc_corrected_nm"] == pytest.approx(0.20, abs=3e-4)
    assert "occupancy from the raw binder step" not in table.loc["b1", "note"]


def test_the_ntc_correction_is_not_claimed_when_the_ntc_has_no_binder_amount():
    by_sensor = plate({"ntc": {"binder": 0.05}, "b1": {"binder": 0.25}})
    steps = {0: "Baseline", 1: "Loading", 2: "Baseline", 3: "Loading", 4: "Baseline"}
    table = loading.loading_amounts(
        {name: (by_sensor, name, 3) for name in ("ntc", "b1")}, {"ntc": "ntc", "b1": "ntc"},
        BINDER_MW_PRESETS_KDA["vhh"],
        step_types={"ntc": {**steps, 4: "Dissociation"}, "b1": steps}).set_index("sample")
    note = table.loc["b1", "note"]
    assert "ntc-corrected with one reference" not in note
    assert "the reference 'ntc' has no binder amount" in note
    assert "occupancy from the raw binder step" in note


def test_a_loading_index_that_is_not_a_phase_gives_a_note_not_an_error():
    """Found in the whole-branch review: a CSV config's loading_index that is
    not a phase made finalise raise after every fit had run."""
    by_sensor = plate({"b1": {}})
    row = loading.loading_amounts({"b1": (by_sensor, "b1", 99)}, {}, (16.7, 1.0)).iloc[0]
    assert np.isnan(row["delta_SpyCatcher_nm"]) and np.isnan(row["occupancy"])
    assert "the loading step 99 is not one of the phases" in row["note"]


def test_a_step_of_exactly_zero_with_drift_does_not_divide_by_zero():
    by_sensor = plate({"b1": {"binder": 0.0}})
    t = by_sensor[2]["Times"]
    by_sensor[2]["b1"] = 0.15 + 0.02 * (t - t[-1]) / 60     # a drifting baseline
    by_sensor[4]["b1"] = by_sensor[2]["b1"].copy()           # the same values after: 0 nm
    row = loading.loading_amounts({"b1": (by_sensor, "b1", 3)}, {}, (16.7, 1.0)).iloc[0]
    assert "the step is 0 nm" in row["note"]
