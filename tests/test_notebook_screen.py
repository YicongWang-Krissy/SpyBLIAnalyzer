"""Notebook settings, model comparison and presentation-only review hints."""
import shutil
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from test_reference_review import plate_config

from spyblianalyzer import ExperimentConfig, __version__, notebook, report, screening

EXAMPLE = Path(__file__).parents[1] / "examples/Nb24_vs_b2m/experiment.yaml"


def _finish_without_fitting(config, *, on_success, **options):
    on_success()


def test_select_before_mw_and_restore_only_this_target(tmp_path):
    raw = plate_config(tmp_path, [
        ("A1", "ntc", "p1A4", "HSA", "12"),
        ("B1", "hit", "p1B4", "HSA", "12"),
        ("C1", "other", "p1C4", "CD16b", "12"),
        ("D1", "extra", "p1D4", "A/B", "12")]).octet_export_path
    ex = notebook.Experiment(raw)
    assert ex.analytes == ["A/B", "CD16b", "HSA"]
    with pytest.raises(ValueError, match="Choose one analyte"):
        ex.settings()
    with pytest.raises(ValueError, match="analyte_mw_kDa"):
        ex.settings(analyte="HSA", binder="vhh")
    a = ex.settings(analyte="HSA", binder="vhh", analyte_mw_kDa=66.5,
                    inter_step_correction="full", screening_smoothing=False)
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(a)
    saved = notebook.settings_path(a)
    assert saved.exists()
    with pytest.raises(ValueError, match="analyte_mw_kDa"):
        ex.settings(analyte="CD16b")
    b = ex.settings(analyte="CD16b", binder="scfv", analyte_mw_kDa=63.)
    assert b.screening_smoothing and b.output_dir != a.output_dir
    other = ex.settings(analyte="A/B", binder="vhh", analyte_mw_kDa=30.)
    assert Path(other.output_dir).name == "analyte-A%2FB"
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(b)
    again = notebook.Experiment(raw).settings(analyte="HSA", screening_smoothing=None)
    assert not again.screening_smoothing and again.analyte_mw_kDa == 66.5
    assert again.inter_step_correction == "full"
    edited = ex.settings(analyte="HSA", screening_smoothing=True, inter_step_correction="off")
    assert notebook.settings_path(edited) == saved
    with patch.object(screening, "run", side_effect=ValueError("bad input")), pytest.raises(ValueError):
        notebook.analyse(edited)
    assert not ExperimentConfig.from_yaml(saved).screening_smoothing
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(edited)
    assert not ex.settings(analyte="HSA").screening_smoothing
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(edited, overwrite_yaml=True)
    assert ex.settings(analyte="HSA").screening_smoothing


def test_yaml_stays_intact_and_relative_files_reopen(tmp_path):
    source = tmp_path / "data" / "experiment.yaml"
    source.parent.mkdir()
    source.write_text("""# Keep this comment
name: example
binder: # construct mass
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
baseline_index: 2
sensors: {A1: one}
analyte_concentrations_nM: [10, 20]
""")
    original = source.read_bytes()
    config = notebook.Experiment(source).settings()
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(config)
    saved = notebook.settings_path(config)
    reopened = notebook.Experiment(saved).settings()
    assert Path(reopened.raw_data_path) == source.parent / "raw/data.csv"
    assert Path(reopened.assay_step_path) == source.parent / "raw/steps.txt"
    assert notebook.settings_path(reopened) == saved == source
    assert source.read_bytes() == original
    ex = notebook.Experiment(source)
    full = ex.settings(inter_step_correction="full")
    assert "Loaded from" in notebook.preview(full)
    assert "This run only" in notebook.preview(full)
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(full)
        assert source.read_bytes() == original
        with patch.object(Path, "replace", side_effect=OSError("write error")), pytest.raises(OSError):
            notebook.analyse(full, overwrite_yaml=True)
        assert source.read_bytes() == original
        notebook.analyse(full, overwrite_yaml=True)
        assert ex.settings().inter_step_correction == "full"
        assert source.read_bytes().startswith(original)
        notebook.analyse(ex.settings(inter_step_correction="off", binder="vhh"), overwrite_yaml=True)
    assert ex.settings().inter_step_correction == "off"
    assert "binder: vhh # construct mass" in source.read_text()
    assert "overwrite_yaml" not in source.read_text()
    assert list(tmp_path.rglob("*.yaml")) == [source]


def test_failed_settings_write_restores_previous_run(tmp_path):
    shutil.copytree(EXAMPLE.parent / "raw_data", tmp_path / "raw_data")
    source = Path(shutil.copy(EXAMPLE, tmp_path))
    ex = notebook.Experiment(source)
    config = ex.settings()
    notebook.analyse(config)
    output = Path(config.output_path)

    def snapshot():
        return {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}

    before, original = snapshot(), source.read_bytes()
    edited = ex.settings(screening_smoothing=False)
    with patch.object(notebook, "_save_settings", side_effect=OSError("write error")):
        with pytest.raises(OSError, match="write error"):
            notebook.analyse(edited, overwrite_yaml=True)
    assert snapshot() == before
    assert source.read_bytes() == original


def test_bundled_example_is_protected(capsys, tmp_path):
    alias = tmp_path / "local.yaml"
    alias.symlink_to(EXAMPLE)
    original = EXAMPLE.read_bytes()
    for path in (EXAMPLE, alias):
        config = notebook.Experiment(path).settings(inter_step_correction="full")
        assert "Copy the bundled example" in notebook.preview(config, overwrite_yaml=True)
        with patch.object(screening, "run", _finish_without_fitting):
            notebook.analyse(config, overwrite_yaml=True)
    assert "Bundled example unchanged" in capsys.readouterr().out
    assert EXAMPLE.read_bytes() == original


@pytest.mark.parametrize("zipped", [False, True])
def test_one_yaml_across_modes(tmp_path, zipped):
    plate = plate_config(tmp_path, [("B7", "one", "p1B4", "HSA", "12")])
    raw = Path(plate.octet_export_path)
    if zipped:
        raw = Path(shutil.make_archive(str(tmp_path / "plate"), "zip", raw))
    ex = notebook.Experiment(raw)
    first = ex.settings(binder="vhh", analyte_mw_kDa=66.5)
    path = notebook.settings_path(first)
    assert "Create on success" in notebook.preview(first)
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(first)
        original = path.read_bytes()
        assert path.name == "screen_settings.yaml"
        assert Path(notebook.Experiment(path).base.octet_export_path).resolve() == raw.resolve()
        path.with_name("reviewed.yaml").write_text("not a config")
        temporary = ex.settings(inter_step_correction="full")
        assert notebook.settings_path(temporary) == path
        assert Path(temporary.output_path) == path.parent / "inter_step_full"
    notebook.analyse(temporary)
    html = (Path(temporary.output_path) / "report.html").read_text()
    settings = html.split("<summary>Settings used</summary>")[1].split("</details>")[0]
    assert "screen_settings.yaml" in settings and "<td>full</td>" in settings
    assert ex.settings(inter_step_correction=None).inter_step_correction == "off"
    assert path.read_bytes() == original
    with patch.object(screening, "run", _finish_without_fitting):
        notebook.analyse(temporary, overwrite_yaml=True)
    assert ex.settings().inter_step_correction == "full"
    assert {p.name for p in path.parent.rglob("*.yaml")} == {"screen_settings.yaml", "reviewed.yaml"}


@pytest.mark.parametrize("frd", [False, True])
def test_report_and_explicit_review_survive_reopening(tmp_path, frd):
    if frd:
        plate_config(tmp_path, [("A7", "ntc", "p1A4", "HSA", "12"),
                                ("B7", "one", "p1B4", "HSA", "12")], analyte="HSA")
        sample = "B7"
    else:
        shutil.copytree(EXAMPLE.parent / "raw_data", tmp_path / "raw_data")
        shutil.copy(EXAMPLE, tmp_path)
        sample = "Nb24"
    source = tmp_path / "experiment.yaml"
    original = source.read_bytes()
    config = notebook.Experiment(source).settings(inter_step_correction="full", screening_smoothing=False)
    manual = config.updated(output_dir=str(Path(config.output_dir) / "review"))
    result = notebook.analyse(manual, model_overrides={sample: "standard"})
    assert list(tmp_path.rglob("*.yaml")) == [source]
    assert source.read_bytes() == original
    saved = notebook.save_review(result)
    source.unlink()
    html = screening.export_report(result).read_text()
    if not frd:
        assert "<h1>Nb24_vs_b2m · Analyte B2M</h1>" in html
    settings = html.split("<summary>Settings used</summary>")[1].split("</details>")[0]
    assert "SpyBLIAnalyzer version" in settings and f"<td>{__version__}</td>" in settings
    assert "experiment.yaml" in settings and "inter_step_correction" in settings
    assert "<td>full</td>" in settings and "<td>off</td>" in settings
    assert str(tmp_path) not in html
    review = notebook.Experiment(saved)
    replay = notebook.analyse(review.settings(), review=review.base)
    assert replay.summary.model.item() == "standard"
    assert replay.summary.selection.item().startswith("Saved")
    assert replay.summary.reference.item() == ("A7" if frd else "Ref non specific")
    assert list(tmp_path.rglob("*.yaml")) == [saved]


def test_review_hints_keep_weak_hits_separate_from_drift():
    def hint(levels, returns):
        metrics = dict(association_nm=levels, dissociation_nm=returns, background_nm=1.7)
        return screening._review_hint(screening.WEAK, "", metrics, False, [])[0]

    assert hint([1., 1.4, 4.5], [-.5, 1.18, 1.12]) == "Priority candidate"
    assert hint([3.6, 5.3, 12.], [5., 7.9, 18.4]) == "Check background"
    assert hint([3., 2., -1.], [1., 0., -4.]) == "Check background"
    assert hint([.1, .2, .3], [0, 0, 0]) == "Review"


def test_grid_and_diagnostics_do_not_publish_candidates_or_refit(tmp_path):
    config = notebook.Experiment(EXAMPLE).settings()
    assert Path(config.output_dir) == EXAMPLE.parent / "output/screen"
    config = config.updated(output_dir=str(tmp_path))
    result = screening.screen(screening.prepare_screen(config))
    saved = result.summary.copy()
    with patch.object(screening, "_fit_candidates", side_effect=AssertionError("refit")):
        plot = report.plot_models(result)
        image = Path(config.output_path) / "figures" / f"{config.name}_fits_by_sample.png"
        assert image.read_bytes().startswith(b"\x89PNG")
        assert plt.fignum_exists(plot.number)
        assert plot.legends[0].get_title().get_text() == "Analyte B2M · Kinetic fits by sample · 1 binder"
        with patch("matplotlib.figure.Figure.savefig", side_effect=AssertionError("overwrote grid")):
            single = report.plot_models(result, "Nb24")
        assert len(plot.axes) == len(single.axes) == 1
        assert "Nb24" in plot.axes[0].get_title(loc="left")
        assert not list(tmp_path.glob("*.png"))
        trials = report.model_table(result, "Nb24")
        assert trials.loc[trials.issues != "", "candidate_KD_nM"].isna().all()
        pd.testing.assert_frame_equal(saved, result.summary)
        plt.close(plot)
        plt.close(single)
