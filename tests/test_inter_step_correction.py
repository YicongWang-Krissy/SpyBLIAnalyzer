import base64
import xml.etree.ElementTree as ET
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_frd_input import _config, _prepare, full_plate, split_plate
from test_octet import write_export

from spyblianalyzer import ExperimentConfig, phases, plotting, workflow
from spyblianalyzer.analysis import ConcentrationSeriesFit
from spyblianalyzer.config import pipeline_to_entry
from spyblianalyzer.sweep import Pipeline


def test_loading_plot_preserves_input_fit_and_crossing():
    series = phases.PhaseSeries({
        "SpyCatcherLoading": (np.arange(-6, -3), np.array([0.2, 0.4, np.nan])),
        "baseline": (np.arange(-3, 0), np.array([0.5, 0.7, 1.2])),
        "association": (np.arange(3), np.array([0.1, 0.4, 0.8])),
        "dissociation": (np.arange(3, 6), np.array([0.2, 0.1, 0.0])),
    })
    fit = SimpleNamespace(fit_times=np.arange(3), fit_signal=np.array([0.12, 0.42, 0.82]),
                          verdict=lambda: "usable")
    fig = plotting.plot_loading({"sample": series}, fits={"sample": fit},
                                marks={"sample": (0.4, 1)})
    ax = fig.axes[0]
    catcher, baseline, binder, wash = [line.get_xydata() for line in ax.lines
                                      if line.get_zorder() == 2]
    assert np.isnan(catcher[-1, 1])
    for plotted, expected in zip((catcher, baseline, binder, wash), series.values(), strict=True):
        np.testing.assert_array_equal(plotted, np.column_stack(expected))
    model = next(line for line in ax.lines if line.get_zorder() == 3)
    np.testing.assert_allclose(model.get_ydata() - binder[:, 1], 0.02)
    mark = next(line for line in ax.lines if line.get_zorder() == 4)
    np.testing.assert_allclose(mark.get_xydata(), [[1, 0.4]])
    np.testing.assert_array_equal(series["association"][1], [0.1, 0.4, 0.8])
    plt.close(fig)


def test_kinetic_plot_preserves_data_model_and_gaps():
    t = np.array([0., 1., 2., 3., 4., 5., 8., 9., 10.])
    measured = np.array([0., 0.1, 0.2, 0.6, 0.5, 0.4, 0.7, 0.8, 0.9])
    fit = ConcentrationSeriesFit(label="sample", model="standard", times=t,
                                 signal=measured, phase_breaks=[2., 5., 10.],
                                 concentrations_nM=np.array([100]), result=None,
                                 fit_times=t, fit_signal=measured + 0.025)
    fig = plotting.plot_fit(fit)
    measured_lines = [line.get_xydata() for line in fig.axes[0].lines
                      if line.get_zorder() == 2 and len(line.get_xdata())]
    model_lines = [line.get_xydata() for line in fig.axes[0].lines if line.get_zorder() == 3]
    assert len(measured_lines) == 2
    np.testing.assert_array_equal(np.vstack(measured_lines), np.column_stack((t, measured)))
    np.testing.assert_array_equal(measured_lines[1][0], [8., 0.7])
    for data, model in zip(measured_lines, model_lines, strict=True):
        np.testing.assert_allclose(model[:, 1] - data[-len(model):, 1], 0.025)
    np.testing.assert_array_equal(fit.signal, measured)
    plt.close(fig)


def test_full_carries_offsets_across_entry_and_return_without_rewriting_samples():
    # Rounded C10 entry and return, and E2's sustained change at 4000 nM.
    entry = np.array([.019737, .020007, .021591, .021264, .021509, .022334])
    fall = np.array([-.014892, -.040103, -.063627, -.079428, -.088521, -.094314])
    tail = np.array([.000023, .000268, -.000603, -.000261, -.000224, 0])
    t = np.arange(18) / 5
    raw = pd.DataFrame({"C10": np.r_[tail, entry, entry[-1] - .023255 + tail - tail[0]],
                        "E2": np.r_[tail, fall, np.full(6, fall[-1])]}, index=t)
    steps = pd.DataFrame({"Step Begins": [0, 1.2, 2.4], "Step Ends": [1.2, 2.4, 3.6]})
    rows = []
    blocks, _ = phases.separate_into_phases(
        raw, steps, inter_step_offsets=rows, window_length=5, verbose=False)
    enter, falling, leave, _ = rows
    assert all(row["status"] == "corrected" for row in rows)
    assert enter["offset_nm"] == pytest.approx(tail[-3:].mean() - entry[0])
    assert leave["cumulative_offset_nm"] == pytest.approx(enter["offset_nm"] + leave["offset_nm"])
    assert falling["residual_jump_nm"] == pytest.approx(tail[-3:].mean() - tail[-1])
    for left, right in pairwise(blocks.values()):
        for well in raw:
            assert right[well].iloc[0] == pytest.approx(left[well].iloc[-3:].mean())
    np.testing.assert_allclose(np.diff(blocks[1].C10), np.diff(entry), atol=1e-14)
    np.testing.assert_allclose(np.diff(blocks[1].E2), np.diff(fall), atol=1e-14)
    np.testing.assert_array_equal(raw.C10.iloc[6:12], entry)


@pytest.mark.parametrize("missing", [9, 10, 11, 12])
def test_missing_anchor_restarts_chain(missing):
    y = np.repeat([0., .2, .3, .4], 6)
    y[missing] = np.nan
    raw = pd.DataFrame({"A": y}, index=np.arange(24) / 5)
    steps = pd.DataFrame({"Step Begins": [0, 1.2, 2.4, 3.6], "Step Ends": [1.2, 2.4, 3.6, 4.8]})
    rows = []
    blocks, _ = phases.separate_into_phases(
        raw, steps, inter_step_offsets=rows, verbose=False, add_smoothed=False)
    assert rows[1]["status"] == "skipped"
    np.testing.assert_array_equal(blocks[2].A, y[12:18])
    np.testing.assert_allclose(blocks[3].A, .3)


@pytest.mark.parametrize("times", [[0, 1], [0, 1, 2, 4, 5], [0, 1, 2, 3, 4]])
def test_incomplete_tail_or_missing_timestamp_breaks_chain(times):
    raw = pd.DataFrame({"A": [0.] * len(times) + [.3, .4, .5]}, index=times + [6, 7, 8])
    steps = pd.DataFrame({"Step Begins": [0, 6], "Step Ends": [6, 9]})
    rows = []
    blocks, _ = phases.separate_into_phases(
        raw, steps, inter_step_offsets=rows, verbose=False, add_smoothed=False)
    assert rows[0]["status"] == "skipped"
    np.testing.assert_array_equal(blocks[1].A, [.3, .4, .5])


def test_old_threshold_warns_instead_of_becoming_a_boundary_cutoff():
    with pytest.warns(UserWarning, match="obsolete"):
        config = ExperimentConfig.from_dict(dict(name="sample", octet_export="x.zip",
                                                 inter_step_sharp_jump_threshold_nm=0.02))
    assert config.inter_step_correction == "off"


def test_full_skips_nonadjacent_instrument_steps():
    t = np.arange(25) / 5
    spike = np.zeros(len(t))
    spike[4] = -0.1
    raw = pd.DataFrame({"A1": np.r_[np.zeros(len(t)), 0.3 + spike]}, index=np.r_[t, t + 6])
    steps = pd.DataFrame({"Step Begins": [0, 6], "Step Ends": [5, 11]})
    offsets = []
    _, after = phases.separate_into_phases(
        raw, steps, add_smoothed=False, verbose=False, inter_step_offsets=offsets)

    np.testing.assert_array_equal(after[1]["A1"], 0.3 + spike)
    assert offsets[0]["reason"] == "non-adjacent step times"


def _drawn_overview(figure, sensor):
    ax = figure.axes[0]
    colors = {name.get_text(): line.get_color() for name, line in
              zip(ax.get_legend().get_texts(), ax.get_legend().get_lines(), strict=True)}
    lines = [line.get_xydata() for line in ax.lines if line.get_color() == colors[sensor]]
    return {x: y for line in lines for x, y in line if np.isfinite(x) and np.isfinite(y)}


def _assert_overview_matches_input(figure, run, well):
    sample = run.sensor_names[well]
    points = _drawn_overview(figure, sample)
    for frame in run.by_phase.values():
        np.testing.assert_allclose([points[t] for t in frame.index], frame[well])


def test_matched_exchange_window_corrects_sample_on_its_instrument_scale():
    t = np.arange(90) / 5
    local = t[:30]
    binding = 0.3 * (1 - np.exp(-local))
    dip = -0.25 * np.maximum(0, 1 - abs(local - 0.8) / 0.8)
    blank = 0.01 * local
    sample = np.r_[np.zeros(30), 0.1 + binding + dip + blank, np.full(30, 0.2)]
    ntc = np.r_[np.zeros(30), 2 + dip + blank, np.full(30, 0.1)]
    raw = pd.DataFrame({"A1": sample, "A2": ntc, "B1": sample}, index=t)
    steps = pd.DataFrame({"Step Begins": [0, 6, 12], "Step Ends": [6, 12, 18]})
    saved = raw.copy()
    _, generic = phases.separate_into_phases(raw, steps, verbose=False, inter_step_offsets=[])
    alternate = {}
    _, processed = phases.separate_into_phases(
        raw, steps, verbose=False, inter_step_offsets=[], transient_windows_s={1: 2},
        transient_references={"A1": "A2", "A2": "A2"}, boundary_by_sensor=alternate)

    pd.testing.assert_frame_equal(raw, saved)
    np.testing.assert_allclose(processed[1]["A1"], binding + blank, atol=1e-12)
    assert processed[0]["A1"][-1] == 0
    assert processed[1]["A1"][0] == 0
    np.testing.assert_array_equal(processed[1]["B1"], generic[1]["B1"])
    for column in ("A1", "Smoothed A1", "A2", "Smoothed A2"):
        np.testing.assert_array_equal(alternate[1][column], generic[1][column])

    _, protected = phases.separate_into_phases(
        raw, steps, verbose=False, inter_step_offsets=[], transient_windows_s={1: 2},
        transient_references={"A1": "A2"}, protected_baseline_steps={1})
    np.testing.assert_array_equal(protected[1]["A1"], generic[1]["A1"])


def test_csv_matched_window_keeps_separate_input_for_whole_reference(tmp_path):
    labels = ["Baseline", "Loading", "Baseline", "Loading", "Baseline",
              "Loading", "Baseline", "Baseline", "Association", "Dissociation"]
    data_path = tmp_path / "curves.csv"
    step_path = tmp_path / "steps.csv"
    points_per_step = 160
    step_numbers = np.repeat(np.arange(len(labels)), points_per_step)
    sample = 0.05 * step_numbers
    ref = 0.01 * step_numbers
    sample[2 * points_per_step + 10] -= 0.12  # This falls inside the 30 s quantification window.
    sample[3 * points_per_step + 4] -= 0.12
    ref[3 * points_per_step + 4] -= 0.05
    curves = pd.DataFrame({"X Values": np.arange(len(sample)) / 5, "A1": sample, "B1": ref})
    steps = pd.DataFrame({"Step Name": labels, "Step Time": points_per_step / 5})
    curves.to_csv(data_path, index=False)
    steps.to_csv(step_path, index=False)
    off_config = ExperimentConfig(
        name="csv", time_interpolated_file=str(data_path), assay_step_file=str(step_path),
        output_dir=str(tmp_path), sensors={"A1": "binder", "B1": "ntc"}, loading_index=3,
        baseline_index=7, analyte_concentrations_nM=[250.0], binder="vhh", smoothing_window_length=11)
    off = _prepare(off_config)
    cfg = replace(off_config, inter_step_correction="full")
    generic = _prepare(cfg)
    full_fingerprint = workflow.input_fingerprint(cfg)
    assert full_fingerprint != workflow.input_fingerprint(off_config)
    pd.testing.assert_frame_equal(off.raw_data, generic.raw_data)
    # A flat offset changes the level, never the shape within a baseline.
    for step in (2, 3):
        np.testing.assert_allclose(np.diff(off.runs[0].by_sensor[step]["A1"]),
                                   np.diff(generic.runs[0].by_sensor[step]["A1"]), atol=1e-12)
    times, raw = workflow._aligned_loading(off)["binder"]["association"]
    processed_times, processed = workflow._aligned_loading(generic)["binder"]["association"]
    np.testing.assert_array_equal(times, processed_times)
    np.testing.assert_allclose(np.diff(processed), np.diff(raw), atol=1e-12)

    matched = _prepare(replace(cfg, inter_step_transient_windows_s={"run1": {3: 2.0}}))
    for prepared in (generic, matched):
        pd.testing.assert_frame_equal(workflow.loading_amounts(prepared), workflow.loading_amounts(off))
    matched_signal = workflow._aligned_loading(matched)["binder"]["association"][1]
    assert matched_signal[4] > processed[4]
    expected = workflow.rank_loading(generic, save=False).net["binder"]["association"]
    actual = workflow.rank_loading(matched, save=False).net["binder"]["association"]
    np.testing.assert_array_equal(actual, expected)


def test_frd_correction_reaches_overview_sweep_and_finalise(tmp_path):
    spec = {well: (folder, run, start, [dict(step, n=40) for step in steps])
            for well, (folder, run, start, steps) in full_plate().items()}
    export = write_export(tmp_path, spec)
    for path in (Path(export) / "full").glob("*.frd"):
        tree = ET.parse(path)
        steps = tree.findall("./KineticsData/Step")
        node = steps[8].find("AssayYData")
        values = np.frombuffer(base64.b64decode(node.text), dtype="<f4").copy()
        well = tree.findtext("./ExperimentInfo/SensorName")
        values[4] -= 0.06 if well == "A11" else 0.12
        node.text = base64.b64encode(values.tobytes()).decode()
        # Keep the rapid rise within this step when aligning its first point.
        node = steps[10].find("AssayYData")
        values = np.frombuffer(base64.b64decode(node.text), dtype="<f4").copy()
        values[:6] += np.linspace(-.90, 0, 6)
        node.text = base64.b64encode(values.tobytes()).decode()
        tree.write(path)

    cfg = _config(tmp_path, export, inter_step_correction="full")
    generic = _prepare(cfg)
    sample = generic.fit_targets[0]
    step_index = generic.wells[sample].baseline_index + 1
    cfg.inter_step_transient_windows_s = {"run1": {step_index: 2.0}}
    matched = _prepare(cfg)
    assert generic.reference_map == matched.reference_map
    assert generic.ladder_nM == matched.ladder_nM
    assert Path(cfg.output_path).name == "inter_step_full"
    offsets = pd.read_csv(Path(cfg.output_path) / "plate_inter_step_offsets.csv")
    boundary = offsets.loc[(offsets.step == step_index) & (offsets.sensor == "B11")].iloc[0]
    assert boundary.transient_status == "corrected"
    assert boundary.status == "corrected"
    blocks = generic.runs[0].by_sensor
    tail = blocks[step_index - 1]["B11"][-3:]
    assert blocks[step_index]["B11"][0] == pytest.approx(tail.mean())
    assert boundary.residual_jump_nm == pytest.approx(tail.mean() - tail[-1])
    report = (Path(cfg.output_path) / "plate_octet_report.txt").read_text()
    assert "Step correction: full." in report
    assert "mean of the previous three" in report
    assert f"Inter-step jumps: {(offsets.status == 'corrected').sum()} corrected" in report
    assert (Path(cfg.output_path) / "plate_ntc_boundary_residuals.csv").is_file()
    figures = workflow.plot_overviews(matched)
    try:
        assert set(figures) == {"01_overview_run1.png", "01_overview_run1_raw.png"}
        _assert_overview_matches_input(figures["01_overview_run1.png"], matched.runs[0], "B11")
    finally:
        for figure in figures.values():
            plt.close(figure)

    for col in ("B11", "Smoothed B11"):
        expected = generic.runs[0].by_sensor[step_index][col]
        paired = matched.runs[0].boundary_by_sensor[step_index][col]
        np.testing.assert_array_equal(paired, expected)
        assert not np.array_equal(matched.runs[0].by_sensor[step_index][col], expected)

    options = dict(save=False, models=("None",), fit_smoothed_options=(False, True),
                   all_merged_options=(True,),
                   association_begins_at_zero_options=(True,), stick_corrections_nM=(0,),
                   progress=False)
    old = workflow.run_sweep(generic, **options).fits
    new = workflow.run_sweep(matched, **options).fits
    off = _prepare(_config(tmp_path, export, inter_step_correction="off"))
    pd.testing.assert_frame_equal(workflow.loading_amounts(matched), workflow.loading_amounts(off))
    raw = workflow.run_sweep(off, **dict(options, association_begins_at_zero_options=(False,))).fits
    assert old and set(old) == set(new) == set(raw)
    assert {Pipeline.from_combo_string(combo).fit_smoothed for _, combo in new} == {False, True}
    for (name, combo), fit in old.items():
        pipeline = Pipeline.from_combo_string(combo)
        assert not pipeline.all_merged
        assert not pipeline.association_begins_at_zero
        cfg.champion_combos = {name: {**pipeline_to_entry(pipeline),
                                     "all_merged": True, "association_begins_at_zero": True}}
        cfg.keys_to_fit = [name]
        final = workflow.finalise(matched, save=False)[name]
        np.testing.assert_array_equal(final.signal, new[name, combo].signal)
        original = raw[name, combo]
        np.testing.assert_array_equal(final.times, original.times)
        off.config.champion_combos = {name: {**pipeline_to_entry(pipeline), "all_merged": True}}
        assert not off.config.champion_pipeline(name).all_merged
        off_final = workflow.finalise(off, save=False)[name]
        np.testing.assert_array_equal(off_final.signal, original.signal)
        if not pipeline.fit_smoothed and not pipeline.subtract_reference:
            np.testing.assert_allclose(np.diff(original.signal),
                                       np.diff(off.sensors[name].concatenated()[1]), atol=1e-12)
            assert not np.allclose(original.signal, final.signal)
        if pipeline.subtract_reference:
            np.testing.assert_array_equal(final.signal, fit.signal)
        else:
            assert not np.array_equal(final.signal, fit.signal)


def test_full_frd_overview_keeps_loading_and_kinetic_acquisitions_separate(tmp_path):
    export = write_export(tmp_path, split_plate())
    prepared = _prepare(_config(tmp_path, export, inter_step_correction="full"))
    source = prepared.wells["b3"]
    figures = workflow.plot_overviews(prepared)

    try:
        for run in (source.loading_run, source.kinetic_run):
            number = next(i for i, candidate in enumerate(prepared.runs, 1) if candidate is run)
            figure = figures[f"01_overview_run{number}.png"]
            _assert_overview_matches_input(figure, run, source.well)
            points = _drawn_overview(figure, "b3")
            assert points[0] == run.raw_data.at[0, source.well]
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_config_rejects_additional_correction_modes(tmp_path):
    with pytest.raises(ValueError, match="inter_step_correction"):
        _config(tmp_path, tmp_path / "input", inter_step_correction="local")


def test_off_ignores_blank_windows_and_stale_merge_settings(tmp_path):
    cfg = _config(tmp_path, write_export(tmp_path, full_plate()))
    assert cfg.inter_step_correction == "off"
    prepared = _prepare(cfg.updated(inter_step_transient_windows_s={"run1": {3: 1.}}))
    assert prepared.reference_inputs is None
    report = (Path(cfg.output_path) / "plate_octet_report.txt").read_text()
    assert "Step correction: off." in report
    assert "Inter-step jumps:" not in report
    assert not list(Path(cfg.output_path).glob("*_inter_step_offsets.csv"))
    result = workflow.run_sweep(prepared, save=False, progress=False, models=("None",))
    assert result.fits
    for _, combo in result.fits:
        pipeline = Pipeline.from_combo_string(combo)
        assert not pipeline.all_merged and not pipeline.fit_smoothed
