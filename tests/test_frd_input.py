"""The analysis reading an Octet export (``octet_export``) instead of the CSV pair.

The synthetic export in ``test_octet.py`` includes one full run, pairs of
loading and kinetic runs, and a well without a sample.

What is pinned here:

* the config takes exactly one input form, and every existing config loads as
  it did;
* the config's ``sensors:`` renames wells *before* the one-reference rule, so
  renaming one of two ``ntc`` wells is how that stop is resolved;
* the ladder comes from the ``.frd``; a different one in the config is
  reported, not used;
* ``prepare`` builds each well from its own run, with that run's indices, by
  the same calls the CSV path makes; ``analyse_loading`` likewise;
* reference subtraction across runs: equal times are the old element-wise
  subtraction exactly, unequal times are interpolated relative to the start of
  the phase, and a shorter reference leaves a gap and says so;
* the sweep fingerprint follows the ``.frd`` contents, not the archive.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import warnings
import zipfile

import numpy as np
import pytest
import yaml
from test_octet import (
    KINETIC,
    A,
    B,
    D,
    full_steps,
    loading_steps,
    standard_plate,
    write_export,
)

from spyblianalyzer import ExperimentConfig, octet, phases, sweep, workflow
from spyblianalyzer.config import pipeline_to_entry
from spyblianalyzer.phases import PhaseSeries

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CONFIG = os.path.join(HERE, os.pardir, "examples", "Nb24_vs_b2m", "experiment.yaml")


#: The two fields an Octet export requires (prepare() stops without them); the
#: synthetic plate's analyte is beta2m.
MOLECULAR_WEIGHTS = {"binder": "vhh", "analyte_mw_kDa": 11.9}


def _config(tmp_path, export, **fields) -> ExperimentConfig:
    data = {"name": "plate", "octet_export": os.path.relpath(export, str(tmp_path)),
            "output_dir": "out", **MOLECULAR_WEIGHTS}
    data.update(fields)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(data))
    return ExperimentConfig.from_yaml(str(path))


def _prepare(config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow.prepare(config)


def _analyse_loading(prepared):
    """analyse_loading() without saving; the 5-point synthetic loading fits
    determine nothing, which it warns about, and that is not what is tested."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow.analyse_loading(prepared, save=False)


def split_plate():
    """Split wells only: C11 is the reference, E11 has no sample."""
    return standard_plate(A11=None, B11=None,
                          C11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("ntc")))


def full_plate():
    """One full run: A11 the reference, B11 the sample."""
    return {key: value for key, value in standard_plate().items() if key in ("A11", "B11")}


# --------------------------------------------------------------------------
# The config: one input form


def test_an_octet_export_alone_is_a_complete_config(tmp_path):
    config = ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip"},
                                        base_dir=str(tmp_path))
    assert config.octet_export_path == os.path.join(str(tmp_path), "run.zip")
    assert config.sensors is None and config.analyte_concentrations_nM is None
    assert config.baseline_index is None and config.fit_targets == []


def test_both_inputs_is_an_error_naming_both(tmp_path):
    with pytest.raises(ValueError) as error:
        ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip",
                                    "time_interpolated_file": "data.csv"})
    message = str(error.value)
    assert "octet_export" in message and "time_interpolated_file" in message
    assert "'run.zip'" in message and "'data.csv'" in message


def test_step_indices_with_an_octet_export_are_refused():
    with pytest.raises(ValueError, match="baseline_index"):
        ExperimentConfig(name="x", octet_export="run.zip", baseline_index=7)


def test_without_an_octet_export_the_csv_fields_are_required_as_before():
    with pytest.raises(TypeError) as error:
        ExperimentConfig(name="x", time_interpolated_file="d.csv", assay_step_file="s.txt",
                         baseline_index=7, analyte_concentrations_nM=[25, 50])
    assert "sensors" in str(error.value) and "octet_export" in str(error.value)


def test_a_given_ladder_is_still_checked_and_unknown_keys_still_refused():
    with pytest.raises(ValueError, match="strictly increasing"):
        ExperimentConfig(name="x", octet_export="run.zip", analyte_concentrations_nM=[50, 25])
    with pytest.raises(ValueError, match="unknown config keys"):
        ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip", "sensor": {}})
    with pytest.raises(ValueError, match="model"):
        ExperimentConfig.from_dict({"name": "x", "octet_export": "run.zip",
                                    "champion_combos": {"b1": "fit-model:nonsense"}})


def test_the_bundled_example_loads_exactly_as_before():
    with open(EXAMPLE_CONFIG) as handle:
        raw = yaml.safe_load(handle)
    config = ExperimentConfig.from_yaml(EXAMPLE_CONFIG)
    assert config.octet_export is None
    for name, value in raw.items():
        assert getattr(config, name) == value, name
    assert config.fit_targets == ["Nb24"]
    assert config.reference_sensors == ["Ref non specific"]


# --------------------------------------------------------------------------
# Sample names: the .frd, renamed by the config before the reference rule


def test_two_ntc_wells_use_the_first_and_the_report_says_so(tmp_path):
    """The owner's rule: use the first, and tell the user so they can judge.

    B11 is left out of the analysis entirely -- not fitted and not used as a
    reference -- which is also what keeps two wells named ``ntc`` from being
    two samples with one name.
    """
    spec = standard_plate(B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("ntc")))
    config = _config(tmp_path, write_export(tmp_path, spec))
    prepared = _prepare(config)
    assert set(prepared.reference_map.values()) == {"ntc"}
    assert prepared.wells["ntc"].well == "A11"
    assert "B11" not in [w.well for w in prepared.wells.values()]
    assert prepared.plate.wells["B11"].role == octet.UNUSED_REFERENCE
    report = os.path.join(config.output_path, "plate_octet_report.txt")
    assert "2 reference wells" in open(report).read()


def test_renaming_the_second_ntc_well_fits_it_as_a_sample(tmp_path):
    spec = standard_plate(B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("ntc")))
    config = _config(tmp_path, write_export(tmp_path, spec), sensors={"B11": "spare_B11"})
    prepared = _prepare(config)
    assert list(prepared.sensors) == ["ntc", "spare_B11", "b2", "b3", "b4"]
    assert set(prepared.reference_map.values()) == {"ntc"}
    assert prepared.fit_targets == ["spare_B11", "b2", "b3", "b4"]
    assert prepared.plate.wells["B11"].role == "sample"
    assert any("B11" in n and "'ntc' in the .frd, named 'spare_B11'" in n
               for n in (p.message for p in prepared.plate.notes))


def test_an_override_is_applied_before_the_reference_rule_in_assemble(tmp_path):
    root = write_export(tmp_path, standard_plate())
    plate = octet.read_octet_export(root, sensors={"B11": "reference2"})
    assert plate.references == ["A11"]
    assert plate.wells["B11"].role == octet.UNUSED_REFERENCE
    assert any("2 reference wells" in p.message for p in plate.notes)
    assert not plate.stops
    plate = octet.read_octet_export(root, sensors={"A11": "blank", "C11": "b2"})
    assert plate.references == [] and not plate.stops
    assert sum("named" in p.message for p in plate.notes) == 1     # C11 unchanged


def test_an_override_of_a_well_the_export_lacks_is_a_stop(tmp_path):
    plate = octet.read_octet_export(write_export(tmp_path, standard_plate()),
                                    sensors={"H12": "b9"})
    [stop] = plate.stops
    assert stop.message.startswith("well H12") and "not in this export" in stop.message


def test_two_complete_wells_with_one_sample_name_stop_as_replicates(tmp_path):
    spec = standard_plate(D11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b2")))
    config = _config(tmp_path, write_export(tmp_path, spec))
    with pytest.raises(octet.OctetExportError) as error:
        _prepare(config)
    assert "sample 'b2' is on 2 wells: C11, D11" in str(error.value)
    assert "look like replicates, which need their own names" in str(error.value)
    config = _config(tmp_path, write_export(tmp_path / "again", spec), sensors={"D11": "b2_D11"})
    assert list(_prepare(config).sensors) == ["ntc", "b1", "b2", "b2_D11", "b4"]


# --------------------------------------------------------------------------
# The ladder: the .frd's, reported when the config's differs


def test_a_sample_repeated_after_a_failed_attempt_uses_the_complete_well(tmp_path):
    """G11 repeats b2 after C11's kinetics were cut short; G11 is analysed."""
    cut = [B(), A(250), D(), A(500), D(actual=0.4)]
    spec = standard_plate(
        C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", cut),
        D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", cut),
        G11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b2")),
        H11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b3")),
        G11k=("kinetic3", "RUN-F", "2020-01-01T16:30:00", KINETIC),
        H11k=("kinetic3", "RUN-F", "2020-01-01T16:30:00", KINETIC))
    config = _config(tmp_path, write_export(tmp_path, spec))
    prepared = _prepare(config)
    assert prepared.wells["b2"].well == "G11" and prepared.wells["b3"].well == "H11"
    assert prepared.plate.wells["C11"].role == octet.UNUSED_REPEAT
    notes = [p.message for p in prepared.plate.notes]
    assert any("sample 'b2' is on 2 wells: C11 (incomplete: truncated kinetic step 4 "
               "DISASSOC: 0.4 of 1 s), G11" in n and "using G11" in n for n in notes)


def test_a_sample_with_all_of_one_phase_blank_is_left_out(tmp_path, monkeypatch):
    """Nothing recorded for a whole phase: the sample goes, the others stay."""
    spec = standard_plate()
    config = _config(tmp_path, write_export(tmp_path, spec))
    real = phases.separate_into_phases

    def blank_b3(raw_data, assay_steps, **kwargs):
        if "D11" in raw_data.columns and "ASSOC" in set(assay_steps["Step Type"]):
            second = assay_steps.index[assay_steps["Step Type"] == "ASSOC"][1]
            row = assay_steps.loc[second]
            inside = (raw_data.index >= row["Step Begins"]) & (raw_data.index < row["Step Ends"])
            raw_data = raw_data.copy()
            raw_data.loc[inside, "D11"] = np.nan
        return real(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(phases, "separate_into_phases", blank_b3)
    with pytest.warns(UserWarning, match="sample 'b3' has no measured point in phase"):
        prepared = workflow.prepare(config)
    assert "b3" not in prepared.sensors and "b3" not in prepared.wells
    assert prepared.dropped == ["b3"] and "b3" not in prepared.fit_targets
    # b2 was measured in the same run and keeps every phase, correctly named.
    assert list(prepared.sensors["b2"]) == list(prepared.sensors["b4"])
    assert list(prepared.sensors["b2"])[-2:] == ["association1", "dissociation1"]
    report = os.path.join(config.output_path, "plate_octet_report.txt")
    assert "sample 'b3' has no measured point" in open(report).read()


def test_a_sample_with_an_empty_loading_step_is_left_out(tmp_path, monkeypatch):
    """The loading analysis fits that step; an empty one stopped it for all."""
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    real = phases.separate_into_phases

    def blank_b3_loading(raw_data, assay_steps, **kwargs):
        if "D11" in raw_data.columns and "LOADING" in set(assay_steps["Step Type"]):
            row = assay_steps.loc[3]
            inside = (raw_data.index >= row["Step Begins"]) & (raw_data.index < row["Step Ends"])
            raw_data = raw_data.copy()
            raw_data.loc[inside, "D11"] = np.nan
        return real(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(phases, "separate_into_phases", blank_b3_loading)
    with pytest.warns(UserWarning, match="sample 'b3' has no measured point in binder loading"):
        prepared = workflow.prepare(config)
    assert prepared.dropped == ["b3"]
    fits, table = _analyse_loading(prepared)
    assert "b3" not in fits and set(fits) == {"ntc", "b1", "b2", "b4"}


def _blank(monkeypatch, well, step_type, step):
    """Blank ``well`` at ``step`` in the runs that have a ``step_type`` step."""
    real = phases.separate_into_phases

    def blanked(raw_data, assay_steps, **kwargs):
        if well in raw_data.columns and step_type in set(assay_steps["Step Type"]):
            row = assay_steps.loc[step]
            inside = (raw_data.index >= row["Step Begins"]) & (raw_data.index < row["Step Ends"])
            raw_data = raw_data.copy()
            raw_data.loc[inside, well] = np.nan
        return real(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(phases, "separate_into_phases", blanked)


def test_an_empty_baseline_is_named_as_the_empty_phase(tmp_path, monkeypatch):
    """Checked before alignment, which would spread it over every phase."""
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _blank(monkeypatch, "D11", "ASSOC", 0)
    with pytest.warns(UserWarning) as caught:
        prepared = workflow.prepare(config)
    [message] = [str(w.message) for w in caught if "no measured point" in str(w.message)]
    assert "sample 'b3' has no measured point in phase baseline;" in message
    assert prepared.dropped == ["b3"]


def test_an_empty_baseline_before_the_binder_leaves_the_sample_out(tmp_path, monkeypatch):
    """The loading analysis aligns on it; empty, it stopped the analysis for all."""
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _blank(monkeypatch, "D11", "LOADING", 2)
    with pytest.warns(UserWarning, match="baseline before the binder loading"):
        prepared = workflow.prepare(config)
    fits, _ = _analyse_loading(prepared)
    assert prepared.dropped == ["b3"] and set(fits) == {"ntc", "b1", "b2", "b4"}


def test_a_reference_with_an_empty_loading_step_is_still_subtracted(tmp_path, monkeypatch):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _blank(monkeypatch, "A11", "LOADING", 3)
    with pytest.warns(UserWarning, match="the reference 'ntc' has no measured point in its "
                                         "binder loading; it is subtracted as usual"):
        prepared = workflow.prepare(config)
    assert prepared.dropped == [] and set(prepared.reference_map.values()) == {"ntc"}
    assert prepared.wells["ntc"].loading_index is None
    fits, _ = _analyse_loading(prepared)
    assert set(fits) == {"b1", "b2", "b3", "b4"}


def test_an_empty_kinetic_phase_on_the_reference_stops(tmp_path, monkeypatch):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _blank(monkeypatch, "A11", "ASSOC", 10)
    with pytest.raises(ValueError, match="the reference 'ntc' has no measured point in phase "
                                         "association1"):
        _prepare(config)


def test_every_sample_left_out_stops(tmp_path, monkeypatch):
    spec = {key: value for key, value in standard_plate().items() if key in ("A11", "B11")}
    config = _config(tmp_path, write_export(tmp_path, spec))
    _blank(monkeypatch, "B11", "ASSOC", 10)
    with pytest.raises(ValueError, match="every sample was left out.*b1"):
        _prepare(config)


def test_each_plate_subtracts_its_own_reference(tmp_path):
    from test_octet import two_plates
    config = _config(tmp_path, write_export(tmp_path, two_plates(second_reference=True)))
    prepared = _prepare(config)
    assert prepared.reference_map["b7"] == "ntc_200102"
    assert prepared.reference_map["b2"] == "ntc_200101"
    assert prepared.wells["b7"].well == "200102/C11"
    assert set(prepared.fit_targets) == {"b1", "b2", "b3", "b4", "b7", "b8", "b9"}


def _mixed_plates_sweep(prepared):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow.run_sweep(prepared, save=False, progress=False, models=("standard",),
                                  align_on_smoothed_options=(False,),
                                  association_begins_at_zero_options=(True,),
                                  all_merged_options=(False,), stick_corrections_nM=(0,))


def test_a_plate_without_a_reference_is_not_subtracted_end_to_end(tmp_path):
    """One export, plate 1 with an ntc and plate 2 without: plate 2's samples
    get no reference, the sweep runs only unsubtracted pipelines for them, and a
    champion asking to subtract one is refused before anything is fitted."""
    from test_octet import two_plates
    export = write_export(tmp_path, two_plates())
    prepared = _prepare(_config(tmp_path, export))
    assert prepared.reference_map["b2"] == "ntc"
    assert "b7" not in prepared.reference_map and "b8" not in prepared.reference_map
    result = _mixed_plates_sweep(prepared)
    subtracts = {(sensor, "subtract-refe:True" in combo) for sensor, combo in result.fits}
    assert ("b2", True) in subtracts and ("b2", False) in subtracts
    assert ("b7", False) in subtracts and ("b7", True) not in subtracts
    # Pipelines are averaged over different samples: the counts say how many.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quality = result.mean_quality()
    counted = quality["n_sensors"] + quality["n_degenerate_excluded"]
    with_reference = [name for name in prepared.fit_targets if name in prepared.reference_map]
    subtracting = quality["combo"].str.contains("subtract-refe:True")
    assert set(counted[subtracting]) == {len(with_reference)}
    assert set(counted[~subtracting]) == {len(prepared.fit_targets)}

    entry = pipeline_to_entry(sweep.Pipeline(model="None", subtract_reference=True))
    config = _config(tmp_path, export, keys_to_fit=["b2", "b7"],
                     champion_combos={"b2": entry, "b7": entry})
    with pytest.raises(ValueError, match="gives 'b7' subtract_reference: true, but no "
                                         "reference is assigned to it"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            workflow.finalise(_prepare(config), save=False)


def test_a_sweep_that_only_subtracts_refuses_a_sample_without_a_reference(tmp_path):
    from test_octet import two_plates
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, two_plates())))
    with pytest.raises(ValueError, match="every pipeline asked for subtracts a reference, and "
                                         "'b7', 'b8' have none"):
        workflow.run_sweep(prepared, save=False, progress=False, models=("standard",),
                           subtract_reference_options=(True,))


def test_the_champion_refusal_comes_before_any_fit(tmp_path, monkeypatch):
    from test_octet import two_plates

    def no_fit(*args, **kwargs):
        raise AssertionError("a fit ran before the refusal")

    entry = pipeline_to_entry(sweep.Pipeline(model="None", subtract_reference=True))
    config = _config(tmp_path, write_export(tmp_path, two_plates()), keys_to_fit=["b2", "b7"],
                     champion_combos={"b2": entry, "b7": entry})
    prepared = _prepare(config)
    monkeypatch.setattr(workflow, "fit_concentration_series", no_fit)
    with pytest.raises(ValueError, match="no reference is assigned to it"):
        workflow.finalise(prepared, save=False)


def test_an_unknown_sample_is_named_as_such_before_the_reference_check(tmp_path):
    """Found in the whole-branch review: a typo in keys_to_fit with a
    subtract-only grid was explained as a missing reference."""
    from test_octet import two_plates
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, two_plates())))
    with pytest.raises(KeyError, match="sensor 'b42' not among"):
        sweep.sweep(prepared.sensors, prepared.smoothed, prepared.ladder_nM,
                    reference_map=prepared.reference_map, keys_to_fit=["b42"],
                    subtract_reference_options=(True,), progress=False)


def test_an_unusable_champion_stick_correction_names_the_sample_before_any_fit(
        tmp_path, monkeypatch):
    def no_fit(*args, **kwargs):
        raise AssertionError("a fit ran before the refusal")

    good = pipeline_to_entry(sweep.Pipeline(model="None"))
    bad = dict(good, stick_correction_nM=-2)
    config = _config(tmp_path, write_export(tmp_path, standard_plate()),
                     keys_to_fit=["b1", "b2"], champion_combos={"b1": good, "b2": bad})
    prepared = _prepare(config)
    monkeypatch.setattr(workflow, "fit_concentration_series", no_fit)
    with pytest.raises(ValueError, match="champion_combos for 'b2': stick_correction_nM is -2"):
        workflow.finalise(prepared, save=False)


@pytest.mark.parametrize("fields, error", [
    ({"keys_to_fit": "b1"}, "keys_to_fit must be a list of sample names"),
    ({"sensors": {"D11": "  "}}, "sensors: D11 has no sample name"),
    ({"smoothing_window_length": 2}, "must be larger than smoothing_polyorder"),
    ({"smoothing_polyorder": -1}, "must be larger than smoothing_polyorder"),
    ({"smoothing_window_length": "11"}, "must be a whole number"),
    ({"smoothing_window_length": 11.5}, "must be a whole number"),
])
def test_config_values_the_export_path_cannot_use_are_refused_when_read(fields, error):
    """Found in the whole-branch review: each of these was accepted and failed
    later, or was quietly misread."""
    with pytest.raises((TypeError, ValueError), match=error):
        ExperimentConfig.from_dict(dict({"name": "plate", "octet_export": "x.zip"}, **fields))


def test_keys_to_fit_naming_a_sample_left_out_says_why(tmp_path):
    early = [B(), A(250), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early))
    config = _config(tmp_path, write_export(tmp_path, spec), keys_to_fit=["b4"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="keys_to_fit names 'b4' \\(stopped early\\)"):
            workflow.prepare(config)


def test_assemble_with_a_config_that_names_no_export(tmp_path, capsys):
    """Found in the whole-branch review: the export on the command line was
    ignored for validation, so a config without octet_export failed with the
    CSV input's message."""
    from spyblianalyzer import cli
    export = write_export(tmp_path, standard_plate())
    path = tmp_path / "experiment.yaml"
    path.write_text("name: plate\nbinder: vhh\nanalyte_mw_kDa: 11.9\n")
    assert cli.main(["assemble", export, "--output", str(tmp_path / "out"),
                     "--config", str(path)]) == 0
    assert "Without octet_export these are required" not in capsys.readouterr().err


def test_two_plates_each_with_a_reference_end_to_end(tmp_path):
    from test_octet import two_plates
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, two_plates(second_reference=True))))
    result = _mixed_plates_sweep(prepared)
    assert {sensor for sensor, combo in result.fits if "subtract-refe:True" in combo} \
        == set(prepared.fit_targets)
    assert prepared.reference_map["b7"] == "ntc_200102"


def test_a_final_dissociation_with_no_data_is_fitted_with_the_rest(tmp_path):
    """The run stopped as the last dissociation began: the phases that exist
    are fitted, and the cut is reported as a truncation."""
    ended = [B(), A(250), D(), A(500), D(n=0, planned=1.0, actual=0)]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", ended),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", ended))
    config = _config(tmp_path, write_export(tmp_path, spec))
    prepared = _prepare(config)
    assert list(prepared.sensors["b4"])[-1] == "association1"
    assert any("truncated step 4" in p.message for p in prepared.plate.notes)
    assert not prepared.plate.stops


def test_keys_to_fit_naming_only_a_dropped_sample_stops(tmp_path, monkeypatch):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()), keys_to_fit=["b3"])
    _blank(monkeypatch, "D11", "ASSOC", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="keys_to_fit names 'b3', and it was left out"):
            workflow.prepare(config)


def test_an_empty_keys_to_fit_is_not_taken_for_dropped_samples(tmp_path, monkeypatch):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()), keys_to_fit=[])
    _blank(monkeypatch, "D11", "ASSOC", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = workflow.prepare(config)
    assert prepared.dropped == ["b3"] and prepared.fit_targets == []


def test_a_config_ladder_equal_up_to_rounding_is_not_reported(tmp_path):
    """700 pM converts to 0.7000000000000001 nM; that is not a difference."""
    config = _config(tmp_path, write_export(tmp_path, standard_plate()),
                     analyte_concentrations_nM=[250 * (1 + 1e-12), 500])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepared = workflow.prepare(config)
    assert not any("differs from the ladder" in str(w.message) for w in caught)
    assert prepared.ladder_nM == [250.0, 500.0]


def test_a_different_config_ladder_is_reported_and_the_frd_one_used(tmp_path):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()),
                     analyte_concentrations_nM=[31.25, 62.5])
    with pytest.warns(UserWarning) as caught:
        prepared = workflow.prepare(config)
    [message] = [str(w.message) for w in caught if "differs" in str(w.message)]
    assert "[31.25, 62.5]" in message and "[250, 500] nM" in message
    assert prepared.ladder_nM == [250.0, 500.0]
    report = open(os.path.join(config.output_path, "plate_octet_report.txt")).read()
    assert "WARNING the config's analyte_concentrations_nM [31.25, 62.5]" in report


def test_the_same_ladder_in_the_config_is_not_reported(tmp_path):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()),
                     analyte_concentrations_nM=[250, 500])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        prepared = workflow.prepare(config)
    assert not [n for n in prepared.notes if "differs" in n]


def test_wells_with_different_ladders_stop_naming_them(tmp_path):
    steps = [B(), A(1, units="uM"), D(), A(2, units="uM"), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    with pytest.raises(ValueError) as error:
        _prepare(_config(tmp_path, write_export(tmp_path, spec)))
    message = str(error.value)
    assert "wells F11: 'beta2m' at [1000, 2000] nM" in message
    assert "wells A11, B11, C11, D11: 'beta2m' at [250, 500] nM" in message


# --------------------------------------------------------------------------
# prepare: each well from its own run, by the CSV path's own calls


def _expected(run, well, baseline_index):
    """What the CSV path does to one sensor of one run's two tables."""
    _, by_sensor = phases.separate_into_phases(run.raw_data, run.assay_steps, add_smoothed=True,
                                               window_length=111, polyorder=2, verbose=False)
    return [phases.align(phases.build_phase_series(by_sensor, column, baseline_index),
                         association_start_time_to_zero=True, all_merged=False,
                         association_begins_at_zero=False)
            for column in (well, "Smoothed " + well)]


def _assert_same_series(got, expected):
    assert list(got) == list(expected)
    for name in got:
        np.testing.assert_array_equal(got[name][0], expected[name][0])
        np.testing.assert_array_equal(got[name][1], expected[name][1])


def test_prepare_a_split_plate(tmp_path):
    config = _config(tmp_path, write_export(tmp_path, split_plate()))
    prepared = _prepare(config)
    plate = prepared.plate
    assert list(prepared.sensors) == ["ntc", "b3", "b4"]         # E11: no sample, left out
    assert prepared.fit_targets == ["b3", "b4"] and prepared.reference_sensors == ["ntc"]
    assert prepared.reference_map == {"ntc": "ntc", "b3": "ntc", "b4": "ntc"}
    assert prepared.raw_data is None and prepared.by_sensor is None
    assert [r.label for r in prepared.runs] == [r.label for r in plate.runs]
    for sample, well in (("ntc", "C11"), ("b3", "D11"), ("b4", "F11")):
        source, w = prepared.wells[sample], plate.wells[well]
        assert source.well == well
        assert source.kinetic_run.label == w.kinetic_run.label
        assert source.loading_run.label == w.loading_run.label
        assert (source.baseline_index, source.loading_index) == (0, 3)
        raw, smoothed = _expected(w.kinetic_run, well, 0)
        _assert_same_series(prepared.sensors[sample], raw)
        _assert_same_series(prepared.smoothed[sample], smoothed)
    assert list(prepared.sensors["b4"]) == ["baseline", "association", "dissociation0",
                                            "association1", "dissociation1"]
    # F11 is referenced against C11, measured in another run an hour earlier.
    [note] = [n for n in prepared.notes if n.startswith("reference from another run")]
    assert "F11 (b4)" in note and "60 min after the reference C11 (ntc)" in note


def test_prepare_a_full_assay_plate(tmp_path):
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, full_plate())))
    assert list(prepared.sensors) == ["ntc", "b1"]
    run = prepared.plate.runs[0]
    for sample, well in (("ntc", "A11"), ("b1", "B11")):
        source = prepared.wells[sample]
        assert source.kinetic_run is source.loading_run
        assert (source.baseline_index, source.loading_index) == (7, 3)
        raw, smoothed = _expected(run, well, 7)
        _assert_same_series(prepared.sensors[sample], raw)
        _assert_same_series(prepared.smoothed[sample], smoothed)
    assert not [n for n in prepared.notes if "another run" in n]
    assert list(workflow.plot_overviews(prepared)) == ["01_overview_run1.png"]


def test_one_overview_per_run(tmp_path):
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, standard_plate())))
    figures = workflow.plot_overviews(prepared)
    assert list(figures) == ["01_overview_run%d.png" % k for k in range(1, 6)]
    first = figures["01_overview_run1.png"]
    assert first.axes[0].get_legend().get_title().get_text() == prepared.runs[0].label


def test_loading_comes_from_each_wells_own_loading_run(tmp_path, monkeypatch):
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, standard_plate())))
    calls = []
    original = workflow.loading.build_loading_series

    def spy(by_sensor, sensor, index, **kwargs):
        calls.append((id(by_sensor), sensor, index))
        return original(by_sensor, sensor, index, **kwargs)

    monkeypatch.setattr(workflow.loading, "build_loading_series", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits, table = workflow.analyse_loading(prepared, save=False)
    assert list(table["Sample"]) == ["ntc", "b1", "b2", "b3", "b4"]
    runs = {r.label: id(r.by_sensor) for r in prepared.runs}
    plate = prepared.plate
    assert calls == [(runs[plate.wells[w].loading_run.label], w, 3)
                     for w in ("A11", "B11", "C11", "D11", "F11")]


def test_a_short_reference_phase_is_reported_once_per_run(tmp_path):
    longer = [B(), A(250), D(n=10), A(500), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", longer),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", longer))
    prepared = _prepare(_config(tmp_path, write_export(tmp_path, spec)))
    notes = "\n".join(prepared.notes)
    assert notes.count("reference from another run") == 2      # C11/D11's run, F11's
    assert ("phase dissociation0: the reference's lasts 0.8 s, theirs 1.8 s" in notes)


def test_a_small_sweep_and_finalise_run_on_an_export(tmp_path):
    entry = pipeline_to_entry(sweep.Pipeline(model="None", subtract_reference=True))
    combos = {sample: entry for sample in ("b1", "b2", "b3", "b4")}
    config = _config(tmp_path, write_export(tmp_path, standard_plate()),
                     champion_combos=combos)
    prepared = _prepare(config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = workflow.run_sweep(prepared, progress=False, models=("standard",),
                                    align_on_smoothed_options=(False,),
                                    association_begins_at_zero_options=(True,),
                                    all_merged_options=(False,), stick_corrections_nM=(0,))
        fits = workflow.finalise(prepared)
    assert sorted({sensor for sensor, _ in result.fits}) == ["b1", "b2", "b3", "b4"]
    assert list(fits) == ["b1", "b2", "b3", "b4"]
    assert os.path.exists(os.path.join(config.output_path, "plate_final_fit_diagnostics.csv"))
    # Both MWs given: the Rmax bound is written too (no rows: no model fitted).
    assert os.path.exists(os.path.join(config.output_path, "plate_rmax_plausibility.csv"))


# --------------------------------------------------------------------------
# Reference subtraction across runs


def _series(start, n, values, step=0.2, jitter=0.0):
    times = start + step * np.arange(n) + jitter
    return [times, np.asarray(values(times - times[0]) if callable(values) else values,
                              dtype=float)]


def test_equal_times_give_exactly_the_old_subtraction():
    rng = np.random.default_rng(1)
    sample, ref, ns = PhaseSeries(), PhaseSeries(), PhaseSeries()
    for k, name in enumerate(("baseline", "association", "dissociation0")):
        t = 10.0 * k + 0.2 * np.arange(50)
        sample[name] = [t, rng.normal(size=50)]
        ref[name] = [t.copy(), rng.normal(size=50)]
        ns[name] = [t.copy(), rng.normal(size=50)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = phases.subtract_reference(sample, ref)
        out2 = phases.subtract_reference(sample, ref, ns, ref)
    for name in sample:
        assert np.array_equal(out[name][1], sample[name][1] - ref[name][1])
        assert np.array_equal(out2[name][1],
                              sample[name][1] - ref[name][1] - (ns[name][1] - ref[name][1]))


def test_unequal_times_are_interpolated_relative_to_the_phase_start():
    line = lambda rel: 0.5 + 0.1 * rel      # noqa: E731
    sample, ref = PhaseSeries(), PhaseSeries()
    sample["association"] = _series(100.0, 51, lambda rel: 2.0 * np.ones_like(rel))
    # Another run: a different start, and the stamps a few ms late.
    ref["association"] = _series(40.0, 61, line, jitter=0.004)
    ref["association"][0][1:] += 0.003 * np.sin(np.arange(60))
    ref["association"][1] = line(ref["association"][0] - ref["association"][0][0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = phases.subtract_reference(sample, ref)
    t, y = out["association"]
    np.testing.assert_array_equal(t, sample["association"][0])
    np.testing.assert_allclose(y, 2.0 - line(t - t[0]), atol=1e-12)


def test_a_shorter_reference_leaves_a_gap_and_warns():
    sample, ref = PhaseSeries(), PhaseSeries()
    sample["dissociation0"] = _series(300.0, 51, lambda rel: np.ones_like(rel))   # 10 s
    ref["dissociation0"] = _series(80.0, 31, lambda rel: np.zeros_like(rel))      # 6 s
    with pytest.warns(UserWarning, match="dissociation0.*6.0 s.*10.0 s.*last 20 samples"):
        out = phases.subtract_reference(sample, ref)
    t, y = out["dissociation0"]
    assert len(t) == 51                      # the phase keeps its time stamps
    assert np.all(y[:31] == 1.0) and np.all(np.isnan(y[31:]))
    assert phases.reference_coverage(sample, ref) == [
        ("dissociation0", pytest.approx(10.0), pytest.approx(6.0))]


def test_a_few_ms_of_jitter_at_the_end_is_not_a_shorter_reference():
    sample, ref = PhaseSeries(), PhaseSeries()
    sample["association"] = _series(0.0, 51, lambda rel: np.ones_like(rel), jitter=0.0)
    sample["association"][0][-1] += 0.006
    ref["association"] = _series(500.0, 51, lambda rel: np.zeros_like(rel))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = phases.subtract_reference(sample, ref)
    assert not np.isnan(out["association"][1]).any()
    assert phases.reference_coverage(sample, ref) == []


def test_a_gap_left_by_a_short_reference_does_not_spread_through_merging():
    sample, ref = PhaseSeries(), PhaseSeries()
    for name, start, n_sample, n_ref in (("baseline", 0.0, 20, 20),
                                         ("association", 4.0, 30, 30),
                                         ("dissociation0", 10.0, 30, 15),
                                         ("association1", 16.0, 30, 30)):
        sample[name] = _series(start, n_sample, lambda rel: 1.0 + rel)
        ref[name] = _series(start + 1000.0, n_ref, lambda rel: 0.1 * rel)
    pipeline = sweep.Pipeline(align_on_smoothed=True, subtract_reference=True,
                              all_merged=True, association_begins_at_zero=True)
    with pytest.warns(UserWarning, match="dissociation0"):
        aligned, aligned_smoothed = sweep.apply_pipeline(pipeline, sample, sample, ref, ref)
    for series in (aligned, aligned_smoothed):
        assert np.isnan(series["dissociation0"][1][15:]).all()
        for name in ("association", "association1"):
            assert not np.isnan(series[name][1]).any(), name


# --------------------------------------------------------------------------
# The sweep fingerprint: the .frd contents, not the archive


def _zip(root, archive, top, compression):
    names = []
    for directory, _, files in os.walk(root):
        names += [os.path.join(directory, f) for f in files]
    with zipfile.ZipFile(archive, "w", compression=compression) as out:
        for full in sorted(names, reverse=compression == zipfile.ZIP_STORED):
            out.write(full, os.path.join(top, os.path.relpath(full, root)))
    return archive


def test_the_fingerprint_follows_the_frd_contents_not_the_zip(tmp_path):
    root = write_export(tmp_path, standard_plate())
    first = _zip(root, str(tmp_path / "a.zip"), "20200101", zipfile.ZIP_DEFLATED)
    again = _zip(root, str(tmp_path / "b.zip"), "renamed", zipfile.ZIP_STORED)
    with open(first, "rb") as one, open(again, "rb") as two:
        assert one.read() != two.read()
    digest = octet.export_digest(first)
    assert digest == octet.export_digest(again) == octet.export_digest(root)

    config = _config(tmp_path, first)
    recorded = workflow.input_fingerprint(config)
    assert recorded["input_files"] == {"octet_export": digest}
    assert workflow.fingerprint_differences(
        recorded, workflow.input_fingerprint(dataclasses.replace(config, octet_export=again))
    ) == []

    # One file's content changes: a different run of the same wells.
    changed = str(tmp_path / "changed")
    shutil.copytree(root, changed)
    spec = standard_plate(D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00",
                                [B(), A(250), D(), A(500), D(n=6)]))
    other = write_export(tmp_path / "other", spec)
    shutil.copy(os.path.join(other, "kinetic1", "002.frd"),
                os.path.join(changed, "kinetic1", "002.frd"))
    moved = workflow.input_fingerprint(dataclasses.replace(config, octet_export=changed))
    assert workflow.fingerprint_differences(recorded, moved) == [
        "octet_export (contents changed)"]


def test_octet_export_is_classified_as_a_path_whose_contents_are_hashed():
    assert "octet_export" in workflow.NON_FITTING_CONFIG_FIELDS
    assert octet.export_digest("/no/such/export.zip") is None


def test_pick_takes_the_sample_names_from_the_export_not_the_overrides(tmp_path):
    """One renamed well under sensors: must not become pick's default sample.

    The config then names that well only, so ``config.fit_targets`` alone would
    offer it as the only sample and pick would choose it without asking.
    """
    from spyblianalyzer import pick

    export = write_export(tmp_path, standard_plate())
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("name: demo\noctet_export: %s\nsensors:\n  B11: renamed_b1\n"
                           % export)
    config = ExperimentConfig.from_yaml(str(config_path))
    targets = pick._fit_targets(config)
    assert "renamed_b1" in targets and len(targets) > 1
    with pytest.raises(ValueError, match="say which with --sensor"):
        pick._default_sensor(config)



def _thin(monkeypatch, well, step_type, step, keep=2):
    """Leave ``well`` only its first ``keep`` points at ``step``."""
    real = phases.separate_into_phases

    def thinned(raw_data, assay_steps, **kwargs):
        if well in raw_data.columns and step_type in set(assay_steps["Step Type"]):
            row = assay_steps.loc[step]
            inside = np.flatnonzero((raw_data.index >= row["Step Begins"])
                                    & (raw_data.index < row["Step Ends"]))
            raw_data = raw_data.copy()
            raw_data.iloc[inside[keep:], raw_data.columns.get_loc(well)] = np.nan
        return real(raw_data, assay_steps, **kwargs)

    monkeypatch.setattr(phases, "separate_into_phases", thinned)


def test_a_sample_with_a_phase_too_short_to_smooth_is_left_out(tmp_path, monkeypatch):
    """It raised for the whole run; now it costs that sample, like an empty phase."""
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _thin(monkeypatch, "D11", "ASSOC", 3)
    with pytest.warns(UserWarning, match="sample 'b3' has only 2 measured points in phase "
                                         "association1, too few to smooth; it is left out"):
        prepared = workflow.prepare(config)
    assert prepared.dropped == ["b3"] and "b3" not in prepared.fit_targets
    # b2 was measured in the same run and keeps every phase.
    assert list(prepared.sensors["b2"]) == list(prepared.sensors["b4"])
    assert np.isfinite(prepared.smoothed["b2"]["association1"][1]).all()


def test_a_reference_phase_too_short_to_smooth_stops(tmp_path, monkeypatch):
    config = _config(tmp_path, write_export(tmp_path, standard_plate()))
    _thin(monkeypatch, "A11", "ASSOC", 10)
    with pytest.raises(ValueError, match="the reference 'ntc' has only 2 measured points in "
                                         "phase association1, too few to smooth"):
        _prepare(config)
