"""Checks for the automatic notebook path, including historical choices."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_reference_review import plate_config

from spyblianalyzer import ExperimentConfig, screening
from spyblianalyzer.phases import PhaseSeries


@pytest.mark.parametrize("target", ["two", "C7"])
@pytest.mark.parametrize("ntc", [None, "A8"])
def test_override_source_uses_resolved_sensor(tmp_path, target, ntc):
    config = plate_config(tmp_path, [
        ("A7", "ntc", "p1A4", "B2M", "12"), ("A8", "ntc", "p1A5", "B2M", "13"),
        ("B7", "one", "p1B4", "B2M", "12"), ("C7", "two", "p1C4", "B2M", "12")])
    result = screening.screen(screening.prepare_screen(config, {target: ntc}))
    rows = result.summary.set_index("sensor")
    assert rows.reference.to_dict() == {"B7": "A7", "C7": ntc or ""}
    assert rows.reference_source.to_dict() == {"B7": "Automatic", "C7": "Manual"}


def test_unmatched_and_manual_opt_out_are_distinct_in_all_exports(tmp_path):
    config = plate_config(tmp_path, [
        ("B7", "one", "p1B4", "B2M", "12"), ("C7", "two", "p1C4", "B2M", "12")])
    with pytest.raises(ValueError, match="C7 is assigned twice"):
        screening.prepare_screen(config, {"two": None, "C7": None})
    with pytest.warns(UserWarning, match="loading fit for sample .* is not determined"):
        result = screening.run(config, reference_overrides={"two": None})
    assert result.summary.KD_nM.isna().all()
    summary = pd.read_csv(config.output_file("screening_summary.csv")).set_index("sensor")
    assert summary.reference_source.to_dict() == {"B7": "Unmatched", "C7": "Manual"}
    html = Path(config.output_file("report.html")).read_text()
    assert "Unmatched" in html and "Manual" in html
    log = Path(config.output_file("diagnostics/analysis.log")).read_text()
    quality = pd.read_csv(config.output_file("diagnostics/kinetic_fit_quality.csv")).set_index("Variant")
    for sensor, reason in (("B7", "unmatched"), ("C7", "confirmed")):
        status = f"not reference-subtracted ({reason})"
        assert quality.loc[sensor, "reference_status"] == status
        assert f"{sensor}: {status}" in log

    saved = result.review_config()
    replay = screening.prepare_screen(config, review=saved)
    assert "B7: not reference-subtracted (unmatched)" in replay.notes
    assert "C7: not reference-subtracted (confirmed)" in replay.notes
    old = screening.prepare_screen(config, review=saved.updated(reference_origins={}))
    assert "B7: not reference-subtracted (saved, confirmation unknown)" in old.notes


def test_replay_checks_original_acquisition_before_reusing_any_choices(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "ntc", "p1A4", "B2M", "12"), ("B7", "one", "p1B4", "B2M", "12"),
        ("C7", "two", "p1C4", "B2M", "12")])
    first = screening.screen(screening.prepare_screen(config, {"two": None}), {"C7": "YinfFrac"})
    saved = first.review_config()
    replay = screening.screen(screening.prepare_screen(config, review=saved))
    rows = replay.summary.set_index("sensor")
    assert rows.reference_source.to_dict() == {"B7": "Saved (automatic)", "C7": "Saved (manual)"}
    assert rows.loc["C7", "selection"] == "Saved model selection"
    assert replay.review_config().champion_combos == saved.champion_combos
    edited = screening.screen(screening.prepare_screen(config, {"one": None}, review=saved),
                              {"C7": "standard"})
    assert edited.prepared.config.reference_assignments == {"B7": None, "C7": None}
    assert edited.summary.reference_source.tolist() == ["Manual", "Saved (manual)"]
    assert edited.selected["C7"].model == "standard"

    with pytest.raises(ValueError, match="lacks measurement identities"):
        screening.prepare_screen(config, review=saved.updated(reference_sources={}))
    changed = tmp_path / "export" / "C7.frd"
    changed.write_bytes(changed.read_bytes().replace(b"2020-01-01", b"2020-01-02"))
    with pytest.raises(ValueError, match="source C7 changed"):
        screening.prepare_screen(config, review=saved)
    assert screening.prepare_screen(config).reference_map["C7"] == "A7"


def test_frd_remaps_previously_shared_reference_and_honours_one_run(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "NTC", "p1A4", "B2M", "12"), ("B7", "one", "p1B4", "B2M", "12"),
        ("A8", "NTC", "p1A5", "B2M", "13"), ("B8", "two", "p1B5", "B2M", "13")],
        analyte="B2M", reference_assignments={"B7": "A7", "B8": "A7"})
    assert screening.prepare_screen(config).reference_map["B8"] == "A8"
    manual = screening.prepare_screen(config, {"B8": "A7"})
    assert manual.reference_map["B8"] == "A7"
    assert manual.plot_labels["B8"] == "two"
    assert manual.plot_labels["B7"] == "one"
    assert screening.prepare_screen(config).reference_map["B8"] == "A8"


def test_automatic_choice_and_one_run_override(tmp_path):
    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    old = ExperimentConfig.from_yaml(str(path)).updated(output_dir=str(tmp_path))
    original = old.champion_combos.copy()
    first = screening.screen(screening.prepare_screen(old))
    fresh = screening.screen(screening.prepare_screen(old.updated(champion_combos={})))
    pd.testing.assert_frame_equal(first.summary, fresh.summary)
    assert first.summary.reference.item() == "Ref non specific"
    assert first.summary.model.item() == "YinfFrac"
    assert first.summary.KD_model_fold.item() > 1
    manual = screening.screen(first.prepared, {"Nb24": "standard"})
    assert manual.summary.model.item() == "standard"
    saved = tmp_path / "reviewed.yaml"
    manual.review_config().to_yaml(saved)
    assert ExperimentConfig.from_yaml(str(saved)).champion_pipeline("Nb24").model == "standard"
    assert old.champion_combos == original
    pd.testing.assert_frame_equal(first.summary, screening.screen(first.prepared).summary)


def test_weak_last_dose_and_flat_steps_are_not_quantitative_hits():
    t = np.arange(60.)
    noise = .001 * np.sin(t)
    trace = PhaseSeries(baseline=(t, noise), association=(t, noise),
                        dissociation=(t, noise), association1=(t, noise))
    def call():
        return screening.response_evidence(trace, .1, .001, True)[0]
    assert call() == screening.NEGATIVE
    assert screening.response_evidence(trace, 0, .001, True)[0] == screening.UNCLEAR
    trace["association1"] = t, noise + .02 * t / t[-1]
    assert call() == screening.WEAK
    trace["association"] = trace["association1"] = t, noise + .02
    assert call() != screening.DETECTED
    trace["association"] = t, noise + .02 * t / t[-1]
    assert call() == screening.DETECTED
    assert screening.response_evidence(trace, -.002, .001, True)[0] == screening.UNCLEAR
    assert screening.response_evidence(trace, .1, .001, False)[0] == screening.UNCLEAR


def test_missing_compatible_reference_does_not_create_a_quantitative_fit(tmp_path):
    config = plate_config(tmp_path, [
        ("A11", "ntc", "p1A4", "B2M", "12", [250, 750]),
        ("B11", "binder", "p1B4", "B2M", "12")])
    result = screening.screen(screening.prepare_screen(config))
    assert result.summary.binding.item() == screening.UNCLEAR
    assert result.summary.KD_nM.isna().all()
    assert not result.summary.reference.item()


def test_nested_model_must_reduce_both_rmse_and_dissociation_bias():
    def candidate(rmse, bias):
        return dict(RMSE_nm=rmse, diss_bias_nm=bias, issues="")
    stats = {"standard": candidate(.01, .002), "YinfFrac": candidate(.008, .003),
             "YinfLin": candidate(.02, .001)}
    assert screening._choose(stats, None)[0] == "standard"
    assert "Worse" in stats["YinfLin"]["issues"]
    stats["YinfFrac"] = candidate(.008, .001)
    assert screening._choose(stats, None)[0] == "YinfFrac"



def test_window_respects_baseline_steps_missing_points_and_time_gaps():
    from scipy.signal import savgol_filter

    config = ExperimentConfig.from_yaml(str(Path(__file__).parents[1] /
                                             "examples/Nb24_vs_b2m/experiment.yaml"))
    assert config.screening_smoothing and config.screening_window_points == 11
    t = np.arange(45, dtype=float)
    t[22:] += 10
    y = np.sin(t)
    y[33] = np.nan
    trace = PhaseSeries(baseline=(t, y), association1=(t, y), dissociation1=(t[:7], y[:7]))
    assert screening._trend(trace, config.updated(screening_smoothing=False)) is trace
    for window in (11, 9):
        filtered = screening._trend(trace, config.updated(screening_window_points=window))
        np.testing.assert_array_equal(filtered["baseline"][1], y)
        np.testing.assert_array_equal(filtered["dissociation1"][1], y[:7])
        times, actual = filtered["association1"]
        np.testing.assert_array_equal(times, t)
        assert np.isnan(actual[33])
        for segment in (slice(22), slice(22, 33), slice(34, None)):
            np.testing.assert_allclose(actual[segment], savgol_filter(y[segment], window, 2))


def test_sg_and_jump_switches_are_independent(tmp_path):
    import matplotlib.pyplot as plt

    from spyblianalyzer.report import plot_inputs

    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    base = ExperimentConfig.from_yaml(str(path)).updated(output_dir=str(tmp_path))
    for jump in ("off", "full"):
        results = []
        for enabled in (True, False):
            config = base.updated(inter_step_correction=jump, screening_smoothing=enabled)
            prepared = screening.prepare_screen(config)
            assert not prepared.smoothed
            result = screening.screen(prepared)
            results.append(result)
            observed = result.observed["Nb24"]
            expected = screening._trend(observed, config).concatenated()
            for fit in result.candidates.fits.values():
                np.testing.assert_array_equal(fit.times, expected[0])
                np.testing.assert_array_equal(fit.signal, expected[1])
            fig = plot_inputs(result)
            lines = [line for line in fig.axes[0].lines if line.get_linestyle() == "-"]
            np.testing.assert_array_equal(np.concatenate([line.get_ydata() for line in lines]), expected[1])
            plt.close(fig)
        on, off = results
        assert not np.array_equal(on.selected["Nb24"].signal, off.selected["Nb24"].signal)
        fields = ["reference", "background_nm", "retained_nm", "occupancy"]
        pd.testing.assert_frame_equal(on.summary[fields], off.summary[fields])
