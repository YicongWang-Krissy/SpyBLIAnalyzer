"""Check how the picker displays candidates and records an explicit choice.

A high R² alone can hide undetermined parameters. A synthetic quality table
lets us check the displayed diagnostics without running a sweep.
"""

from __future__ import annotations

import io
import os

import pandas as pd
import pytest
import yaml

from spyblianalyzer import pick, sweep, workflow
from spyblianalyzer.config import ExperimentConfig
from spyblianalyzer.sweep import Pipeline

#: Three fits of one sensor, as the sweep scores them: the best R2 has the
#: most parameters, which is the situation the command has to present
#: honestly.
CANDIDATE_ROWS = [
    ("Yinf", 8, 0.9964, 1.32, 6.868e-08),
    ("YinfLin", 5, 0.9929, 1.85, 6.792e-08),
    ("standard", 3, 0.9012, 4.41, 5.500e-08),
]


def _quality_frame() -> pd.DataFrame:
    rows = []
    for model, n_parameters, r2, rmse, kd in CANDIDATE_ROWS:
        pipeline = Pipeline(model=model, stick_correction_nM=2)
        rows.append({
            "protein": "Nb24", "combo": pipeline.to_combo_string(),
            "fit_model": model, "n_parameters": n_parameters, "R2": r2,
            "RMSE/range (%)": rmse, "KD (M)": kd,
            "kass (1/Ms)": 1.7e5, "kdiss (1/s)": 0.0117,
        })
    # A second sensor, so filtering by sensor is actually exercised.
    other = Pipeline(model="standard")
    rows.append({
        "protein": "Ref non specific", "combo": other.to_combo_string(),
        "fit_model": "standard", "n_parameters": 3, "R2": 0.99,
        "RMSE/range (%)": 2.0, "KD (M)": 1e-6,
        "kass (1/Ms)": 1e4, "kdiss (1/s)": 0.01,
    })
    return pd.DataFrame(rows)


CONFIG_TEXT = """\
# A commented config, because real ones are.
name: demo
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
output_dir: output
baseline_index: 7
sensors:
  A1: Nb24
analyte_concentrations_nM: [25, 50]
keys_to_fit:
  - Nb24

# Filled in after reading the sweep.
champion_combos: {}
"""


@pytest.fixture
def experiment(tmp_path):
    """A config file with a cached sweep beside it, and the sweep's fingerprint.

    The two raw files exist but hold nothing a reader can parse: their bytes
    are hashed into the fingerprint, and never read otherwise. So if the picker
    went off and re-ran the sweep instead of reading the cache, these tests
    would fail loudly rather than quietly taking minutes.

    The fingerprint is written the way ``run_sweep`` writes it, because without
    it the picker would -- correctly -- refuse to trust the cached CSV and try
    to recompute. What a cache with no fingerprint does is
    ``tests/test_sweep_cache.py``'s subject, along with everything else about
    when the cache is reused.
    """
    path = tmp_path / "experiment.yaml"
    path.write_text(CONFIG_TEXT)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "data.csv").write_text("Time (s),A1\n0.0,0.001\n")
    (raw / "steps.txt").write_text("Step Name\tStep Time\nBaseline\t60\n")

    config = ExperimentConfig.from_yaml(str(path))
    _quality_frame().to_csv(config.output_file("demo_fit_quality.csv"),
                            index=False)
    workflow.write_input_fingerprint(config)
    return str(path)


def test_candidates_are_ranked_by_R2_for_the_named_sensor():
    """There has to be some order, and R2 is the one the sweep table uses."""
    offered = pick.candidates(_quality_frame(), "Nb24")
    assert [c.rank for c in offered] == [1, 2, 3]
    assert [c.model for c in offered] == ["Yinf", "YinfLin", "standard"]
    assert all(c.pipeline.stick_correction_nM == 2 for c in offered)


def test_a_sensor_with_no_fits_says_which_sensors_there_are():
    """A mistyped --sensor is otherwise an empty table with no explanation."""
    with pytest.raises(ValueError) as error:
        pick.candidates(_quality_frame(), "Design7")
    assert "Design7" in str(error.value)
    assert "Nb24" in str(error.value)


def test_the_table_shows_the_cost_of_a_higher_R2_next_to_the_benefit():
    """Parameter count, KD and RMSE must be visible beside R2.

    This is the whole safeguard against ranking by R2: the row with the best
    score is also the row that shows it bought that score with five extra
    parameters.
    """
    table = pick.format_table(pick.candidates(_quality_frame(), "Nb24"))
    header = table.splitlines()[0]
    for column in ("#", "model", "params", "R2", "RMSE/range", "KD (M)", "flags"):
        assert column in header
    top_row = table.splitlines()[2]
    assert "Yinf" in top_row and "8" in top_row and "0.9964" in top_row
    assert "6.868e-08" in top_row


def test_the_flags_column_is_filled_by_the_identifiability_checks():
    """The column is no longer reserved: the checks are registered.

    This test used to assert ``FLAG_CHECKS == ()`` and describe the checks as
    unwritten. They are written now, in ``sweep.IDENTIFIABILITY_CHECKS``, and
    ``pick`` takes them from there rather than restating them -- so the flags
    printed in this table and the flags written into
    ``<name>_fit_quality.csv`` cannot drift apart.
    """
    assert pick.FLAG_CHECKS == sweep.IDENTIFIABILITY_CHECKS
    assert pick.FLAG_CHECKS != ()


def test_a_sweep_table_without_the_diagnostic_columns_raises_no_flags():
    """An older cached sweep must read as "not measured", not as "passed".

    ``load_quality`` reuses whatever ``<name>_fit_quality.csv`` is already in
    ``output/``, and one written before the diagnostic columns existed has none
    of them. A check that treated a missing column as a failure would flag every
    row of it; one that crashed would make the command unusable. The column
    shows the empty marker instead, which is the honest reading -- and the rows
    below have no diagnostics on purpose.
    """
    offered = pick.candidates(_quality_frame(), "Nb24")
    assert all(c.flags == () for c in offered)
    assert all(c.condition_number is None for c in offered)
    assert pick.EMPTY in pick.format_table(offered)


def test_a_flag_check_added_later_reaches_the_table(monkeypatch):
    """The column is structured to be filled in, not redesigned.

    A check is a callable over the sweep row; adding one must show up in the
    table with no other change.
    """
    monkeypatch.setattr(
        pick, "FLAG_CHECKS",
        (lambda row: ["sterr>value"] if row["n_parameters"] > 5 else [],))
    offered = pick.candidates(_quality_frame(), "Nb24")
    assert offered[0].flags == ("sterr>value",)
    assert offered[1].flags == ()
    assert "sterr>value" in pick.format_table(offered)


def test_nothing_is_chosen_without_an_explicit_answer():
    """Pressing Enter must not accept the top of an R2 ranking.

    An empty line re-asks; end of input aborts. If this ever gained a
    default, the command would be auto-selecting the most over-parameterised
    model and labelling it the user's decision.
    """
    offered = pick.candidates(_quality_frame(), "Nb24")
    stdout = io.StringIO()
    with pytest.raises(pick.PickAborted):
        pick.choose(offered, stdin=io.StringIO("\n\n"), stdout=stdout)
    assert "Type the number" in stdout.getvalue()


def test_q_aborts_without_choosing():
    """Reading the table and deciding it needs more thought is a valid outcome."""
    offered = pick.candidates(_quality_frame(), "Nb24")
    with pytest.raises(pick.PickAborted):
        pick.choose(offered, stdin=io.StringIO("q\n"), stdout=io.StringIO())


def test_choose_n_selects_the_nth_ranked_candidate():
    """The non-interactive path, used by scripts and by these tests."""
    offered = pick.candidates(_quality_frame(), "Nb24")
    assert pick.choose(offered, 2).model == "YinfLin"
    assert pick.choose(offered, 1).model == "Yinf"


def test_choose_rejects_a_rank_that_is_not_on_offer():
    """Off-by-one in a script must not silently record a different pipeline."""
    offered = pick.candidates(_quality_frame(), "Nb24")
    with pytest.raises(ValueError) as error:
        pick.choose(offered, 99)
    assert "1-3" in str(error.value)


def test_pick_writes_the_chosen_pipeline_in_the_mapping_form(experiment):
    """End to end: the transcription step this command exists to remove.

    The choice is rank 2, the five-parameter YinfLin rather than the
    eight-parameter Yinf at the top -- the judgement the tool must leave to
    the user and then record faithfully.
    """
    stdout = io.StringIO()
    chosen = pick.pick(experiment, sensor="Nb24", choice=2, stdout=stdout)
    assert chosen.model == "YinfLin"

    written = yaml.safe_load(open(experiment).read())
    assert written["champion_combos"]["Nb24"] == {
        "align_on_smoothed": True,
        "subtract_reference": False,
        "association_begins_at_zero": True,
        "all_merged": False,
        "fit_smoothed": False,
        "stick_correction_nM": 2,
        "model": "YinfLin",
    }
    config = ExperimentConfig.from_yaml(experiment)
    assert config.champion_pipeline("Nb24") == chosen.pipeline
    assert "# A commented config, because real ones are." in open(experiment).read()


def test_pick_reads_the_cached_sweep_rather_than_re_running_it(experiment):
    """A sweep is minutes; choosing usually takes more than one look.

    Reused because the fingerprint saved with it matches this experiment --
    a CSV of the right name is no longer enough. See
    ``tests/test_sweep_cache.py``.
    """
    stdout = io.StringIO()
    pick.pick(experiment, sensor="Nb24", choice=1, write=False, stdout=stdout)
    assert "demo_fit_quality.csv" in stdout.getvalue()
    assert yaml.safe_load(open(experiment).read())["champion_combos"] == {}


def test_pick_defaults_to_the_only_sensor_being_fitted(experiment):
    """--sensor is noise when the experiment fits exactly one sample."""
    chosen = pick.pick(experiment, choice=1, write=False, stdout=io.StringIO())
    assert chosen.model == "Yinf"


def test_pick_refuses_to_guess_when_it_cannot_ask(experiment):
    """Non-interactive and no --choose must fail, not fall back to rank 1."""
    with pytest.raises(pick.PickAborted) as error:
        pick.pick(experiment, sensor="Nb24", stdin=io.StringIO(""),
                  stdout=io.StringIO())
    assert "--choose" in str(error.value)


def test_the_command_line_runs_the_picker(experiment):
    """The documented entry point, exercised the way a user types it."""
    from spyblianalyzer import cli

    assert cli.main(["pick", experiment, "--sensor", "Nb24", "--choose", "2"]) == 0
    config = ExperimentConfig.from_yaml(experiment)
    assert config.champion_pipeline("Nb24").model == "YinfLin"
    assert os.path.exists(experiment)


def test_pick_offers_only_the_samples_the_sweep_fitted(tmp_path):
    """A sample prepare() left out is still in the config, but has no fits.

    Listing it, or taking it into account when choosing the default, offered
    a sensor the sweep never fitted. The saved sweep names the ones it did.
    """
    path = tmp_path / "experiment.yaml"
    path.write_text(CONFIG_TEXT.replace("  A1: Nb24\n", "  A1: Nb24\n  B1: Nb99\n")
                    .replace("keys_to_fit:\n  - Nb24\n", ""))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "data.csv").write_text("Time (s),A1,B1\n0.0,0.001,0.002\n")
    (raw / "steps.txt").write_text("Step Name\tStep Time\nBaseline\t60\n")
    config = ExperimentConfig.from_yaml(str(path))
    _quality_frame().to_csv(config.output_file("demo_fit_quality.csv"), index=False)
    workflow.write_input_fingerprint(config)

    # Without a sweep the config's names are all there is, as before.
    assert pick._fit_targets(config) == ["Nb24", "Nb99"]
    assert pick._fit_targets(config, _quality_frame()) == ["Nb24"]

    chosen = pick.pick(str(path), choice=1, write=False, stdout=io.StringIO())
    assert chosen.model == "Yinf"


def test_the_samples_of_an_export_are_filtered_by_the_sweep_too(tmp_path):
    from test_octet import standard_plate, write_export

    export = write_export(tmp_path, standard_plate())
    config = ExperimentConfig.from_dict({"name": "plate", "octet_export": export})
    assert pick._fit_targets(config) == ["b1", "b2", "b3", "b4"]
    fitted = pd.DataFrame({"protein": ["b1", "b2", "b4", "ntc"]})
    assert pick._fit_targets(config, fitted) == ["b1", "b2", "b4"]


@pytest.mark.parametrize("name", ["007", "24", "NA"])
def test_a_sample_name_that_looks_like_a_number_is_found_in_the_cached_sweep(tmp_path, name):
    """Found in the whole-branch review: the cached sweep was read back with
    '007' as 7 and 'NA' as NaN, so pick found no fits for the sample."""
    path = tmp_path / "experiment.yaml"
    path.write_text(CONFIG_TEXT.replace("Nb24", '"%s"' % name))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "data.csv").write_text("Time (s),A1\n0.0,0.001\n")
    (raw / "steps.txt").write_text("Step Name\tStep Time\nBaseline\t60\n")
    config = ExperimentConfig.from_yaml(str(path))
    frame = _quality_frame()
    frame = frame[frame["protein"] == "Nb24"].assign(protein=name)   # every name numeric-looking
    frame.to_csv(config.output_file("demo_fit_quality.csv"), index=False)
    workflow.write_input_fingerprint(config)

    chosen = pick.pick(str(path), choice=1, write=False, stdout=io.StringIO())
    assert chosen.model == "Yinf"
    assert pick.pick(str(path), sensor=name, choice=2, write=False,
                     stdout=io.StringIO()).model == "YinfLin"


def test_cached_labels_are_literal_while_missing_numbers_stay_missing(tmp_path):
    path = tmp_path / "quality.csv"
    path.write_text("combo,protein,R2\nNA,007,\n001,NA,0.5\n24,24,NA\n")
    table = pick.read_cached_sweep(path)
    assert table.protein.tolist() == ["007", "NA", "24"]
    assert table.combo.tolist() == ["NA", "001", "24"]
    assert table.R2.isna().tolist() == [True, False, True]
    assert table.R2.iloc[1] == 0.5
