"""The sweep cache: what makes it reusable, and what must invalidate it.

``spybli pick`` reads ``output/<name>_fit_quality.csv`` instead of refitting,
and writes the pipeline chosen from it into the config. That is only safe if
the table is known to have been computed from the experiment in front of the
user. It was not: nothing in a CSV says what produced it, so correcting the
analyte concentrations, re-exporting the raw data or fixing a step index and
then running ``pick`` offered pipelines and fit statistics from the old inputs,
and recorded the chosen one as this experiment's decision -- indistinguishable
afterwards from a checked result.

So a saved sweep now carries ``output/<name>_sweep_inputs.json``, a
fingerprint of the config fields that can change a fit, the contents of the two
input files, and the analysis version. These tests are about the two halves of
that: everything that can change a fit invalidates the cache, and nothing that
cannot does -- a cache invalidated by ``pick``'s own write, or by a display
label, would be no cache at all.

The sweep itself is stubbed throughout. Whether a sweep is recomputed is the
entire subject here, so it is counted rather than run; the fits are the
business of the sweep's own tests.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os

import pandas as pd
import pytest
import yaml

import spyblianalyzer
from spyblianalyzer import pick, workflow
from spyblianalyzer.config import ExperimentConfig
from spyblianalyzer.sweep import Pipeline

CONFIG_TEXT = """\
name: demo
time_interpolated_file: raw/data.csv
assay_step_file: raw/steps.txt
output_dir: output
baseline_index: 7
loading_index: 3
sensors:
  A1: Nb24
analyte_concentrations_nM: [25, 50]
keys_to_fit:
  - Nb24
kass_kdiss_guess: [250000, 0.01]
smoothing_window_length: 111
smoothing_polyorder: 2
champion_combos: {}
"""

#: The raw files are hashed, never parsed, in these tests -- and deliberately
#: hold nothing parseable, so a stray real sweep fails loudly.
RAW_DATA_TEXT = "Time (s),A1\n0.0,0.001\n"
ASSAY_STEPS_TEXT = "Step Name\tStep Time\nBaseline\t60\n"

#: The cached sweep and a recomputed one have to be told apart in the config
#: that gets written, so they differ in a field that is recorded there.
STALE_STICK_NM = 2
FRESH_STICK_NM = 7


def _quality_frame(stick_correction_nM: float, model: str = "YinfLin",
                   R2: float = 0.9929) -> pd.DataFrame:
    pipeline = Pipeline(model=model, stick_correction_nM=stick_correction_nM)
    return pd.DataFrame([{
        "protein": "Nb24", "combo": pipeline.to_combo_string(),
        "fit_model": model, "n_parameters": 5, "R2": R2,
        "RMSE/range (%)": 1.85, "KD (M)": 6.792e-08,
    }])


class _FakeSweepResult:
    """Just enough of :class:`SweepResult` for ``run_sweep``'s save path."""

    fits = {}

    def quality(self) -> pd.DataFrame:
        return _quality_frame(FRESH_STICK_NM, model="standard", R2=0.5)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"protein": "Nb24", "R2": 0.5}])

    def mean_quality(self, *, quality) -> pd.DataFrame:
        pd.testing.assert_frame_equal(quality, self.quality())
        return pd.DataFrame([{"combo": "x", "R2": 0.5}])


def _write_experiment(tmp_path, config_text: str = CONFIG_TEXT, *,
                      raw_data: str = RAW_DATA_TEXT,
                      fingerprint: bool = True) -> str:
    """A config, its two input files, a cached sweep, and its fingerprint."""
    path = tmp_path / "experiment.yaml"
    path.write_text(config_text)
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    (raw / "data.csv").write_text(raw_data)
    (raw / "steps.txt").write_text(ASSAY_STEPS_TEXT)

    config = ExperimentConfig.from_yaml(str(path))
    _quality_frame(STALE_STICK_NM).to_csv(
        config.output_file("demo_fit_quality.csv"), index=False)
    if fingerprint:
        workflow.write_input_fingerprint(config)
    return str(path)


def _edit(path: str, old: str, new: str) -> None:
    text = open(path).read()
    assert old in text
    open(path, "w").write(text.replace(old, new))


@pytest.fixture
def recomputes(monkeypatch):
    """Count recomputes, and hand back a sweep distinguishable from the cache."""
    calls: list[str] = []

    def prepare(config):
        calls.append(config.name)
        return "prepared"

    def run_sweep(prepared, **kwargs):
        return _FakeSweepResult()

    monkeypatch.setattr(workflow, "prepare", prepare)
    monkeypatch.setattr(workflow, "run_sweep", run_sweep)
    return calls


def _pick(experiment, **kwargs):
    """Run the picker on rank 1 and return ``(chosen, printed)``."""
    stdout = io.StringIO()
    chosen = pick.pick(experiment, sensor="Nb24", choice=1, stdout=stdout,
                       **kwargs)
    return chosen, stdout.getvalue()


# ---------------------------------------------------------------------------
# What must invalidate the cache
# ---------------------------------------------------------------------------

def test_corrected_concentrations_are_not_analysed_with_the_old_sweep(
        tmp_path, recomputes):
    """The case this check exists for, end to end.

    Someone notices the concentrations were wrong, fixes them, and runs
    ``pick``. Before this change they were shown the old sweep's ranking and
    its KD values -- computed from the wrong concentrations, which is exactly
    what sets the rate constants -- and the pipeline they chose was written
    into the config as the decision for the corrected experiment.
    """
    experiment = _write_experiment(tmp_path)
    _edit(experiment, "analyte_concentrations_nM: [25, 50]",
          "analyte_concentrations_nM: [25, 50, 100]")

    chosen, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "analyte_concentrations_nM" in printed
    # Neither offered nor recorded: the stale table's pipeline must not reach
    # the user's eye or the config file.
    assert chosen.pipeline.stick_correction_nM == FRESH_STICK_NM
    assert chosen.model == "standard"
    assert "YinfLin" not in printed
    recorded = yaml.safe_load(open(experiment).read())["champion_combos"]["Nb24"]
    assert recorded["stick_correction_nM"] == FRESH_STICK_NM
    assert recorded["model"] == "standard"


def test_re_exported_raw_data_invalidates_the_cache(tmp_path, recomputes):
    """Content, not mtime: a re-export can keep the size and the timestamp."""
    experiment = _write_experiment(tmp_path)
    fingerprint = workflow.fingerprint_path(
        ExperimentConfig.from_yaml(experiment))
    before = os.stat(tmp_path / "raw" / "data.csv")

    (tmp_path / "raw" / "data.csv").write_text(
        RAW_DATA_TEXT.replace("0.001", "0.002"))
    os.utime(tmp_path / "raw" / "data.csv", (before.st_atime, before.st_mtime))

    _, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "time_interpolated_file (contents changed)" in printed
    assert os.path.exists(fingerprint)


def test_a_changed_assay_step_file_invalidates_the_cache(tmp_path, recomputes):
    """The step table sets the phase boundaries, so it sets every fit."""
    experiment = _write_experiment(tmp_path)
    (tmp_path / "raw" / "steps.txt").write_text(
        ASSAY_STEPS_TEXT + "Loading\t120\n")

    _, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "assay_step_file (contents changed)" in printed


def test_a_missing_input_file_invalidates_rather_than_raises(tmp_path):
    """A fingerprint must be computable even when an input has gone.

    Raising here would turn "your cache is stale" into a traceback from inside
    a hashing helper, and the honest reading is that the inputs are not what
    they were.
    """
    experiment = _write_experiment(tmp_path)
    os.remove(tmp_path / "raw" / "data.csv")
    config = ExperimentConfig.from_yaml(experiment)

    reason = pick.stale_cache_reason(config)
    assert reason is not None
    assert "time_interpolated_file (now missing)" in reason


def test_a_fixed_step_index_invalidates_the_cache(tmp_path, recomputes):
    """``baseline_index`` moves the baseline every trace is aligned to."""
    experiment = _write_experiment(tmp_path)
    _edit(experiment, "baseline_index: 7", "baseline_index: 5")

    _, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "baseline_index" in printed


@pytest.mark.parametrize("old, new", [
    ("loading_index: 3", "loading_index: 4"),
    ("  A1: Nb24", "  A2: Nb24"),
    ("kass_kdiss_guess: [250000, 0.01]", "kass_kdiss_guess: [1000, 0.5]"),
    ("smoothing_window_length: 111", "smoothing_window_length: 51"),
    ("smoothing_polyorder: 2", "smoothing_polyorder: 3"),
    # Not a second name: keys_to_fit may only name samples under sensors:.
    ("keys_to_fit:\n  - Nb24", "keys_to_fit: []"),
    ("baseline_index: 7", "baseline_index: 7\nRmax_guess: 1.5"),
])
def test_every_fitting_field_invalidates_the_cache(tmp_path, old, new):
    """Each field the task names, one at a time.

    Parametrised rather than written out because the point is coverage of the
    list, and because a field that stopped invalidating would otherwise be
    caught by no test at all.
    """
    experiment = _write_experiment(tmp_path)
    _edit(experiment, old, new)
    config = ExperimentConfig.from_yaml(experiment)
    assert pick.stale_cache_reason(config) is not None


def test_results_from_another_analysis_version_are_not_reused(
        tmp_path, recomputes, monkeypatch):
    """A fix to the fitting code does not change the config or the data."""
    experiment = _write_experiment(tmp_path)
    monkeypatch.setattr(spyblianalyzer, "__version__", "99.0.0")

    _, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "analysis version" in printed


def test_a_sweep_with_no_fingerprint_is_recomputed_with_a_reason(
        tmp_path, recomputes):
    """Recompute and explain a cache miss when the fingerprint is absent."""
    experiment = _write_experiment(tmp_path, fingerprint=False)

    chosen, printed = _pick(experiment)

    assert recomputes == ["demo"]
    assert "no usable input fingerprint" in printed
    assert "demo_sweep_inputs.json" in printed
    assert chosen.pipeline.stick_correction_nM == FRESH_STICK_NM


def test_a_corrupt_fingerprint_reads_as_no_fingerprint(tmp_path, recomputes):
    """Half-written JSON is not evidence of anything, so it is not trusted."""
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)
    open(workflow.fingerprint_path(config), "w").write("{not json")

    assert workflow.read_input_fingerprint(config) is None
    _, printed = _pick(experiment)
    assert recomputes == ["demo"]
    assert "no usable input fingerprint" in printed


def test_a_fingerprint_in_an_older_format_reads_as_incomparable(tmp_path):
    """Comparing across layouts would report changes in fields, not the layout."""
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)
    recorded = workflow.read_input_fingerprint(config)
    recorded["fingerprint_format"] = workflow.FINGERPRINT_FORMAT - 1
    with open(workflow.fingerprint_path(config), "w") as handle:
        json.dump(recorded, handle)

    reason = pick.stale_cache_reason(config)
    assert reason is not None and "format" in reason


def test_refresh_recomputes_even_when_the_fingerprint_matches(
        tmp_path, recomputes):
    """``--refresh`` is the override, and outranks a matching fingerprint."""
    experiment = _write_experiment(tmp_path)
    assert pick.stale_cache_reason(ExperimentConfig.from_yaml(experiment)) is None

    chosen, printed = _pick(experiment, refresh=True)

    assert recomputes == ["demo"]
    assert "--refresh" in printed
    assert chosen.pipeline.stick_correction_nM == FRESH_STICK_NM


# ---------------------------------------------------------------------------
# What must not invalidate the cache
# ---------------------------------------------------------------------------

def test_an_unchanged_experiment_reuses_the_cached_sweep(tmp_path, recomputes):
    """Without this the check would have made the cache pointless.

    A sweep is minutes, and choosing a pipeline takes more than one look at the
    table, so a fingerprint that never matched would simply have removed the
    cache -- while looking like a safety feature.
    """
    experiment = _write_experiment(tmp_path)

    chosen, printed = _pick(experiment)

    assert recomputes == []
    assert "demo_fit_quality.csv" in printed
    assert "match this experiment" in printed
    assert chosen.pipeline.stick_correction_nM == STALE_STICK_NM


@pytest.mark.parametrize("addition", [
    'pretty_labels:\n  Nb24: "Nb24 (clone 3)"\n',
    'notes: "re-ran on 2020-01-03"\n',
])
def test_fields_that_cannot_change_a_fit_keep_the_cache(tmp_path, recomputes,
                                                        addition):
    """Display text does not change a number."""
    experiment = _write_experiment(tmp_path)
    open(experiment, "a").write(addition)

    _, printed = _pick(experiment)

    assert recomputes == []
    assert "match this experiment" in printed


def test_picking_twice_in_a_row_does_not_invalidate_its_own_cache(
        tmp_path, recomputes):
    """The specific case that made ``champion_combos`` an exclusion.

    ``pick`` writes ``champion_combos`` into the config. If the fingerprint
    covered it, the second of two picks -- or a pick after any earlier one --
    would recompute the sweep it had just read, every time.
    """
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)
    fingerprint_before = open(workflow.fingerprint_path(config)).read()

    first, _ = _pick(experiment)
    written = yaml.safe_load(open(experiment).read())["champion_combos"]
    assert written["Nb24"]["stick_correction_nM"] == STALE_STICK_NM

    second, printed = _pick(experiment)

    assert recomputes == []
    assert "match this experiment" in printed
    assert second.pipeline == first.pipeline
    assert open(workflow.fingerprint_path(config)).read() == fingerprint_before


def test_a_config_rewritten_with_no_change_keeps_the_cache(tmp_path, recomputes):
    """Comments, key order and whitespace are not inputs to a fit.

    The fingerprint is built from the loaded config's values, not from the
    file's bytes, so reformatting the YAML or adding a comment above a field
    does not cost a sweep.
    """
    experiment = _write_experiment(tmp_path)
    _edit(experiment, "baseline_index: 7",
          "# read off figure 1\nbaseline_index:   7")

    _pick(experiment)
    assert recomputes == []


# ---------------------------------------------------------------------------
# The fingerprint itself
# ---------------------------------------------------------------------------

def test_every_config_field_is_fingerprinted_or_deliberately_excluded(tmp_path):
    """The anti-drift check: a field added later cannot be forgotten.

    The included fields are read off the dataclass minus a named exclusion
    list, so a new field is covered by default. This test fails if a field is
    added without a decision being made about it either way -- which is the
    only way it can be both automatic and deliberate.
    """
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)
    declared = {f.name for f in dataclasses.fields(ExperimentConfig)}
    included = set(workflow.fitting_config_fields(config))

    assert included | set(workflow.NON_FITTING_CONFIG_FIELDS) == declared
    assert not included & workflow.NON_FITTING_CONFIG_FIELDS
    for name in ("analyte_concentrations_nM", "baseline_index", "loading_index",
                 "sensors", "kass_kdiss_guess", "Rmax_guess", "keys_to_fit",
                 "smoothing_window_length", "smoothing_polyorder"):
        assert name in included
    for name in ("champion_combos", "pretty_labels", "notes", "output_dir"):
        assert name not in included


def test_the_fingerprint_hashes_the_input_files_rather_than_naming_them(tmp_path):
    """Checking out or copying a file changes its mtime, not its bytes."""
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)
    recorded = workflow.input_fingerprint(config)
    expected = hashlib.sha256(RAW_DATA_TEXT.encode()).hexdigest()
    assert recorded["input_files"]["time_interpolated_file"] == expected
    assert recorded["analysis_version"] == spyblianalyzer.__version__

    os.utime(tmp_path / "raw" / "data.csv", (0, 0))
    assert workflow.input_fingerprint(config) == recorded


def test_the_fingerprint_survives_its_own_json_round_trip(tmp_path):
    """A tuple written as a JSON array must not read back as a change."""
    experiment = _write_experiment(tmp_path)
    config = ExperimentConfig.from_yaml(experiment)

    assert workflow.fingerprint_differences(
        workflow.read_input_fingerprint(config),
        workflow.input_fingerprint(config)) == []


def test_run_sweep_writes_the_fingerprint_beside_the_tables(tmp_path,
                                                           monkeypatch):
    """One writer for the sweep and its fingerprint, so they cannot disagree.

    Also the compatibility check: the fingerprint is a separate file, so the
    three CSVs every other reader opens -- ``finalise``, the notebook, the
    diagnostics readers -- are byte for byte what they were.
    """
    experiment = _write_experiment(tmp_path, fingerprint=False)
    config = ExperimentConfig.from_yaml(experiment)
    monkeypatch.setattr(workflow, "sweep", lambda *a, **k: _FakeSweepResult())
    prepared = workflow.PreparedExperiment(
        config=config, raw_data=pd.DataFrame(), assay_steps=pd.DataFrame(),
        by_phase={}, by_sensor={}, sensors={}, smoothed={}, reference_map={})

    workflow.run_sweep(prepared)

    written = sorted(os.listdir(config.output_path))
    assert written == ["demo_all_fits.csv", "demo_fit_quality.csv",
                       "demo_fit_quality_mean.csv", "demo_sweep_inputs.json"]
    assert pick.stale_cache_reason(config) is None
    # The sidecar is JSON, not a CSV: no reader of output/*.csv sees it.
    assert workflow.read_input_fingerprint(config)["analysis_version"] == \
        spyblianalyzer.__version__


def test_a_sweep_run_with_overridden_options_is_not_reused_for_one_without(
        tmp_path, monkeypatch):
    """``run_sweep`` takes keywords that override what the config says.

    Those are not in the config, so the config alone cannot tell such a sweep
    from an ordinary one. The overrides are recorded; ``progress``, which only
    prints, is not, so the bundled example's ``progress=False`` does not make
    every cache it writes unreadable.
    """
    experiment = _write_experiment(tmp_path, fingerprint=False)
    config = ExperimentConfig.from_yaml(experiment)
    monkeypatch.setattr(workflow, "sweep", lambda *a, **k: _FakeSweepResult())
    prepared = workflow.PreparedExperiment(
        config=config, raw_data=pd.DataFrame(), assay_steps=pd.DataFrame(),
        by_phase={}, by_sensor={}, sensors={}, smoothed={}, reference_map={})

    workflow.run_sweep(prepared, progress=False)
    assert pick.stale_cache_reason(config) is None

    workflow.run_sweep(prepared, concentrations_nM=[1, 2, 3])
    reason = pick.stale_cache_reason(config)
    assert reason is not None and "sweep option concentrations_nM" in reason
