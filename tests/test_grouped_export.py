"""Report export should only change presentation."""

from base64 import b64encode
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from test_recommendation import DETERMINED, make_fit, make_result
from test_reference_review import plate_config

from spyblianalyzer import ExperimentConfig, octet, plotting, screening, sweep, workflow


@pytest.mark.parametrize("n,groups", [
    (1, []), (8, []), (9, ["01-08", "09-09"]), (12, ["01-08", "09-12"]),
    (25, ["01-08", "09-16", "17-24", "25-25"]),
])
def test_groups_follow_the_overview_and_skip_controls(n, groups):
    names = ["NTC"] + [f"B{i}" for i in range(n)]
    panels = list(plotting.binder_groups(names, ["NTC"]))
    assert panels[0] == ("", names)
    assert [tag for tag, _ in panels[1:]] == ["_binders_" + span for span in groups]
    if groups:
        assert [key for _, keys in panels[1:] for key in keys] == names[1:]


def test_groups_share_time_and_colors_but_rescale_weak_responses():
    t = np.arange(10)
    data = {str(i): {"association": (t, t * (0.5 if i == 9 else i))} for i in range(10)}
    labels = {name: "Long repeated binder name " * 2 + name for name in data}

    def draw(group, names, colors):
        return plotting.plot_loading(group, colors=colors, sample_names=names)

    figures = plotting.grouped("X", data, labels, ["0"], draw, {"9": "0"})
    overview = figures["X.png"].axes[0]
    last = figures["X_binders_09-09.png"].axes[0]
    assert last.get_xlim() == overview.get_xlim()
    assert figures["X_binders_01-08.png"].axes[0].get_ylim() == overview.get_ylim()
    low, high = last.get_ylim()
    assert low <= 0 < 4.5 <= high < overview.get_ylim()[1] * .2
    assert last.lines[0].get_color() == overview.lines[9].get_color()
    assert last.lines[0].get_label().startswith("09 ")
    assert len(last.get_legend().get_texts()) == 2
    for fig in figures.values():
        fig.canvas.draw()
        ax = fig.axes[0]
        assert not ax.get_legend().get_window_extent().overlaps(ax.get_window_extent())
        plt.close(fig)


def test_screen_verdict_survives_withholding():
    fits = [make_fit("A", "standard", make_result(*DETERMINED, R2=.99)),
            make_fit("B", "None", None), make_fit("C", "None", None)]
    labels = {"A": "Quantitative", "B": "Order of magnitude", "C": "Withheld"}
    fig = plotting.plot_final_figure(fits, columns=("KD (M)", "verdict"), verdicts=labels)
    cells = fig.axes[1].tables[0].get_celld()
    assert [cells[i, 2].get_text().get_text() for i in range(1, 4)] == list(labels.values())
    assert all(cells[i, 1].get_text().get_text() == "n/a" for i in (2, 3))
    plt.close(fig)


def test_export_toggle_uses_saved_fits_and_current_groups(tmp_path):
    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    config = ExperimentConfig.from_yaml(str(path)).updated(output_dir=str(tmp_path))
    result = screening.run(config, export=False)
    output = Path(config.output_path)
    tables = {p: p.read_bytes() for p in output.rglob("*.csv")}
    image = output / "figures" / f"{config.name}_kinetic_fits.png"
    stale = output / "figures" / f"{config.name}_kinetic_fits_binders_09-16.png"
    stale.write_bytes(b"outdated group")
    with patch.object(screening, "_fit_candidates", side_effect=AssertionError("refit")):
        report = screening.export_report(result)
        first = image.read_bytes()
        assert b64encode(first) in report.read_bytes()
        screening.export_report(result, show_verdict=False)
    assert b64encode(image.read_bytes()) in report.read_bytes()
    assert first != image.read_bytes()
    assert stale.name not in report.read_text()
    assert tables and all(p.read_bytes() == data for p, data in tables.items())
    plt.close("all")


def test_screen_reads_one_export_before_applying_overrides(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "NTC", "p1A4", "B2M", "12"), ("B7", "one", "p1B4", "B2M", "12"),
        ("A8", "NTC", "p1A5", "B2M", "13"), ("B8", "two", "p1B5", "B2M", "13")])
    with patch.object(octet, "_read_files", wraps=octet._read_files) as read:
        prepared = screening.prepare_screen(config, {"B8": "A7"})
    assert read.call_count == 1
    assert prepared.reference_map["B8"] == "A7"


def test_sweep_reuses_traces_across_trials(tmp_path):
    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    config = ExperimentConfig.from_yaml(str(path)).updated(output_dir=str(tmp_path))
    prepared = workflow.prepare(config)
    with patch.object(sweep, "apply_pipeline", wraps=sweep.apply_pipeline) as apply:
        result = workflow.run_sweep(prepared, save=False, progress=False,
                                    models=("None",), stick_corrections_nM=(0, 1))
    assert len(result.fits) == 2 * apply.call_count > 0


def test_interrupted_run_and_report_refresh_leave_last_good_results(tmp_path):
    path = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"
    config = ExperimentConfig.from_yaml(path).updated(output_dir=str(tmp_path))
    result = screening.run(config)
    assert Path(result.prepared.config.output_path) == tmp_path

    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with patch("spyblianalyzer.report.write_report", side_effect=OSError("failed export")):
        with pytest.raises(OSError, match="failed export"):
            screening.run(config.updated(screening_smoothing=False))
        assert snapshot() == before
        with pytest.raises(OSError, match="failed export"):
            screening.export_report(result, show_verdict=False)
    assert snapshot() == before


def test_replacing_one_mode_removes_only_its_generated_files(tmp_path):
    config = ExperimentConfig(name="plate", octet_export="plate.zip", output_dir=str(tmp_path))
    keep = ["screen_settings.yaml", "figures/notes.png", "diagnostics/user.csv",
            "inter_step_full/report.html", "review/report.html"]
    stale = ["loading_results.csv", "figures/plate_run_02_raw.png",
             "figures/plate_loading_before_ntc_binders_09-12.png",
             "figures/plate_fits_by_sample.png", "diagnostics/loading_fit_results.csv"]
    for name in keep + stale + ["report.html"]:
        Path(config.output_file(name)).write_text("before")
    with screening._staged_output(config) as staged:
        Path(staged.output_file("report.html")).write_text("after")
    assert (tmp_path / "report.html").read_text() == "after"
    assert all((tmp_path / name).read_text() == "before" for name in keep)
    assert not any((tmp_path / name).exists() for name in stale)
