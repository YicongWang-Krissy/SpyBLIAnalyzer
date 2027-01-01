"""Screening report content and placement of kinetic dose labels."""
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_reference_review import plate_config

from spyblianalyzer import ExperimentConfig, plotting, report, screening, workflow


def footer(fig):
    text, = [t for t in fig.texts if t.get_gid() == "processing"]
    return text.get_text()


def test_processing_uses_the_displayed_binders_and_actual_filtering():
    config = SimpleNamespace(inter_step_correction="off", screening_window_points=9)
    result = SimpleNamespace(prepared=SimpleNamespace(config=config), smoothed_samples={"B9"})
    rows = pd.DataFrame({"sensor": [f"B{i}" for i in range(1, 11)],
                         "reference": ["A1"] * 8 + ["", "A2"]})
    group = rows.iloc[plotting.binder_slice("fits_binders_09-10.png")]
    assert report.kinetic_processing(result, group) == (
        "Step alignment off · NTC subtracted (1/2) · SG smoothing (9 points) on 1/2 samples")
    assert "No NTC subtraction (0/1)" in report.kinetic_processing(result, group.iloc[:1])
    assert "No smoothing" in report.kinetic_processing(result, group.iloc[1:])
    assert "NTC subtracted (9/10)" in report.kinetic_processing(result, rows)


def test_overview_counts_only_displayed_boundaries_and_local_blanks():
    prepared = SimpleNamespace(step_corrections=[
        dict(overview_run="run1", sensor="A1", status="skipped"),
        dict(overview_run="run1", sensor="B1", status="corrected", transient_status="corrected"),
        dict(overview_run="run2", sensor="B1", status="skipped")])
    both = workflow._overview_processing(prepared, 1, ["A1", "B1"], False)
    assert "Skipped boundaries 1/2" in both and "Local blank correction only" in both
    assert "Local blank" not in workflow._overview_processing(prepared, 1, ["A1"], False)
    assert "Local blank" not in workflow._overview_processing(prepared, 1, ["B1"], True)


def test_report_marks_unpaired_wells_and_skipped_smoothing(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "NTC", "p1A4", "HSA", "12"), ("B7", "one", "p1B4", "HSA", "12"),
        ("C7", "two", "p1C4", "HSA", "12")],
        analyte="HSA", screening_window_points=1001)
    with pytest.warns(UserWarning, match="loading fit for sample"):
        result = screening.run(config, reference_overrides={"C7": None}, export=False)
    assert not result.smoothed_samples
    html = screening.export_report(result).read_text()
    assert "NTC subtracted (1/2)" in html
    assert "No NTC subtraction for C7." in html
    assert "No smoothing" in html and "Grey points" not in html
    single = report.plot_models(result, "C7")
    assert "no NTC" in single.axes[0].get_title(loc="left")
    assert "No NTC subtraction (0/1)" in footer(single)
    plt.close(single)


def test_well_ranges_preserve_gaps_and_column_boundaries():
    assert plotting.well_span(["A7", "B7", "D7", "E7", "F8"]) == "A7–B7, D7–E7, F8"


def test_binder_numbers_stay_with_the_sample_after_subtraction():
    binders = list("abcdefghij")
    paired = set(binders) - {"c", "i"}
    figures = {f"test{suffix}.png": plt.figure() for suffix, _ in plotting.binder_groups(binders)}
    for fig in figures.values():
        fig.subplots()
    plotting.title_binder_figures(figures, "B2m", "Binder loading after NTC subtraction",
                                  binders, paired=paired)
    for fig, scope in zip(figures.values(), ["8 binders", "Binders 01–02, 04–08", "Binder 10"], strict=True):
        assert fig.axes[0].get_title() == f"Analyte B2m · Binder loading after NTC subtraction · {scope}"
        plt.close(fig)


@pytest.mark.parametrize("gap_pt", [9.76, 0.5])
def test_short_step_labels_share_a_baseline_and_do_not_overlap(gap_pt):
    fig, ax = plt.subplots()
    # Run 03 has 9.76 pt between step centres. The tighter case requires spreading.
    ax.set_xlim(0, ax.bbox.width * 72 / fig.dpi)
    centers = [100 - gap_pt, 100, 100 + gap_pt, 200]
    names = ["4 · Baseline", "5 · LoadingST", "6 · Baseline", "7 · Baseline120"]
    plotting._label_steps(ax, list(zip(centers, names, strict=True)))
    fig.set_dpi(140)
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    assert len(boxes) == 4
    assert np.ptp([box.y0 for box in boxes]) < .01
    assert all(a.x1 < b.x0 for a, b in pairwise(boxes))
    assert max(box.y1 for box in boxes) < fig.bbox.y1
    assert ax.texts[-1].get_position()[0] == 0
    if gap_pt == 9.76:
        assert all(t.get_position()[0] == 0 for t in ax.texts)
    plt.close(fig)


def test_overview_doses_follow_selected_target_and_exclude_loading(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "NTC", "p1A4", "HSA", "12"), ("B7", "one", "p1B4", "HSA", "12"),
        ("A8", "NTC", "p1A5", "B2M", "13"), ("B8", "two", "p1B5", "B2M", "13")],
        analyte="HSA", inter_step_correction="full")
    prepared = screening.prepare_screen(config)
    assert prepared.analyte == "HSA"
    figures = workflow.plot_overviews(prepared, screen=True)
    assert len(figures) == 2
    for filename, fig in figures.items():
        stage = "Raw" if filename.endswith("_raw.png") else "Step-corrected"
        assert fig._suptitle.get_text() == f"Analyte HSA · Run 01 · Wells A7–B7 · {stage} sensor traces"
        assert footer(fig).startswith("Steps unaligned" if stage == "Raw" else "Step alignment (full)")
        assert footer(fig).endswith("No NTC subtraction · No smoothing")
        texts = [t.get_text() for t in fig.axes[0].texts if "Assoc ·" in t.get_text()]
        assert texts == ["8 · Assoc · 250 nM", "10 · Assoc · 500 nM"]
        plt.close(fig)


@pytest.mark.parametrize("mode", ["full", "off"])
def test_paired_views_and_dose_labels_do_not_require_separate_group_files(tmp_path, mode):
    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    config = ExperimentConfig.from_yaml(str(path)).updated(
        output_dir=str(tmp_path), inter_step_correction=mode, screening_smoothing=mode == "full")
    result = screening.run(config, export=False)
    output = Path(config.output_path)
    with patch("spyblianalyzer.loading.fit_loading_onset", side_effect=AssertionError("refit")):
        html = screening.export_report(result).read_text()
    assert "Kinetic fit inputs" in html and "NTC subtracted (1/1)" in html
    assert ("Grey points" in html) == (mode == "full")
    assert ("Savitzky–Golay smoothing (11 points)" in html) == (mode == "full")
    assert html.index("unshifted baseline windows") < html.index("Loading measurements")
    assert "loading_before_ntc.png" in html and "loading_after_ntc.png" in html
    assert "screening_inputs.png" in html and "loading_net.png" not in html
    assert {p.name for p in output.iterdir()} == {
        "report.html", "screening_summary.csv", "kinetic_parameters.csv",
        "loading_results.csv", "figures", "diagnostics"}
    assert len(list((output / "figures").glob("*.png"))) == (5 if mode == "full" else 4)
    assert (output / "figures" / f"{config.name}_run_01_raw.png").exists()
    assert (output / "diagnostics/kinetic_model_comparison.csv").exists()
    assert (output / "diagnostics/analysis.log").exists()
    fit = result.selected["Nb24"]
    grids = (report.plot_models(result), report.plot_inputs(result))
    for fig in (*grids, plotting.plot_fit(fit)):
        if fig in grids:
            assert "NTC subtracted (1/1)" in footer(fig)
            assert footer(fig).endswith("SG smoothing (11 points)" if mode == "full" else "No smoothing")
        labels = fig.axes[0].texts
        assert [t.get_text().split()[0] for t in labels] == [f"{v:g}" for v in config.analyte_concentrations_nM]
        for t, end in zip(labels, fit.phase_breaks[::2], strict=True):
            assert t.get_position()[0] < end
        plt.close(fig)


def test_reference_is_drawn_once_per_group_and_dashes_are_only_fits():
    names = [f"B{i}" for i in range(10)]
    t = np.arange(5.)
    values = {name: {"association": (t, t)} for name in names + ["A1", "A2"]}
    refs = {name: "A1" if i < 7 else "A2" for i, name in enumerate(names)}
    fits = {name: (t, t) for name in names}

    def draw(group, labels, colors):
        return plotting.plot_loading(group, sample_names=labels, colors=colors,
                                     onset_curves=fits, references=["A1", "A2"])

    figures = plotting.grouped("before", values, {}, ["A1", "A2"], draw, refs)
    for fig, count, controls in zip(figures.values(), [10, 8, 2], [2, 2, 1], strict=True):
        fig.canvas.draw()
        ax = fig.axes[0]
        assert not ax.title.get_window_extent().overlaps(ax.texts[0].get_window_extent())
        lines = ax.lines
        assert sum(line.get_zorder() == 2.25 for line in lines) == controls
        assert sum(line.get_linestyle() == "--" for line in lines) == count
        assert all(line.get_linestyle() == "-" for line in lines if line.get_zorder() == 2)
        plt.close(fig)


def test_loading_views_share_similar_scales_within_each_group():
    figures = {}
    for side, peak in [("before", 10), ("after", 9)]:
        for suffix, scale in [("", 1), ("_binders_09-10", .1)]:
            fig, ax = plt.subplots()
            ax.set_ylim(0, peak * scale)
            figures[f"{side}{suffix}.png"] = fig
    plotting.match_loading_axes(figures)
    for name, fig in figures.items():
        assert fig.axes[0].get_ylim() == (0, 1 if "binders" in name else 10)
        plt.close(fig)


def test_unpaired_sample_appears_only_before_subtraction(tmp_path):
    from test_frd_input import _config, _prepare
    from test_octet import two_plates, write_export

    prepared = _prepare(_config(tmp_path, write_export(tmp_path, two_plates())))
    Path(prepared.config.output_path).mkdir(parents=True, exist_ok=True)
    # The short synthetic steps cannot determine loading rates.
    with pytest.warns(UserWarning, match="loading fit for sample"):
        table, figures = workflow.screen_loading(prepared, workflow.loading_amounts(prepared))
    assert not table.set_index("sample").at["b7", "ntc_subtracted"]
    before, after = (fig.axes[0] for fig in figures.values())
    assert any("no NTC" in t.get_text() for t in before.get_legend().texts)
    assert all("no NTC" not in t.get_text() for t in after.get_legend().texts)
    # Plate 1 has four paired binders and one NTC. Plate 2 adds two unpaired binders.
    assert footer(before.figure).endswith("No NTC subtraction · Unsmoothed traces")
    assert footer(after.figure).endswith("NTC subtracted (4 binders) · Unsmoothed traces")
    assert "before NTC subtraction · 6 binders" in before.get_title()
    assert "after NTC subtraction · 4 binders" in after.get_title()
    assert before.get_xlim() == after.get_xlim()
    assert np.ptp(after.get_ylim()) < np.ptp(before.get_ylim()) / 2
    for fig in figures.values():
        plt.close(fig)
