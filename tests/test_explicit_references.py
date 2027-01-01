"""Explicit roles and well aliases must agree across kinetics and loading."""

import warnings
from dataclasses import replace
from pathlib import Path

import pytest
from test_frd_input import _config, _prepare, full_plate
from test_octet import two_plates, write_export

from spyblianalyzer import ExperimentConfig, cli, octet, pick, workflow
from spyblianalyzer.selection import resolve_samples


@pytest.mark.parametrize("selector", ["A11", "blank_control"])
@pytest.mark.parametrize("target", ["B11", "target_ref"])
def test_explicit_frd_roles_propagate_to_loading_and_pick(tmp_path, selector, target):
    export = write_export(tmp_path, full_plate())
    config = _config(tmp_path, export, sensors={"A11": "blank_control", "B11": "target_ref"},
                     references=[selector], keys_to_fit=[target])
    prepared = _prepare(config)
    assert prepared.reference_sensors == ["blank_control"]
    assert prepared.reference_map["target_ref"] == "blank_control"
    assert prepared.fit_targets == ["target_ref"]
    assert pick._fit_targets(config) == ["target_ref"]
    assert config.keys_to_fit == [target]  # preserve the user's configuration
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits, _ = workflow.analyse_loading(prepared, save=False)
        ranked = workflow.rank_loading(prepared, save=False)
    assert fits["blank_control"].is_reference
    assert not fits["target_ref"].is_reference
    states = ranked.table.set_index("sample")["state"]
    assert states["blank_control"] == "reference"
    assert states["target_ref"] != "reference"
    amounts = workflow.loading_amounts(prepared).set_index("sample")
    assert "reference:" in amounts.loc["blank_control", "note"]
    assert "reference:" not in amounts.loc["target_ref", "note"]


def test_empty_explicit_list_disables_name_detection(tmp_path):
    export = write_export(tmp_path, full_plate())
    prepared = _prepare(_config(tmp_path, export, references=[]))
    assert prepared.reference_sensors == []
    assert prepared.reference_map == {}
    assert set(prepared.fit_targets) == {"ntc", "b1"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits, _ = workflow.analyse_loading(prepared, save=False)
    assert not fits["ntc"].is_reference


def test_omitted_list_retains_legacy_reference_detection(tmp_path):
    export = write_export(tmp_path, full_plate())
    prepared = _prepare(_config(tmp_path, export))
    assert prepared.reference_sensors == ["ntc"]
    assert prepared.fit_targets == ["b1"]


def test_csv_uses_explicit_roles_even_for_sample_named_ref(tmp_path):
    path = Path(__file__).parent.parent / 'examples/Nb24_vs_b2m/experiment.yaml'
    original = ExperimentConfig.from_yaml(str(path))
    wells = list(original.sensors)
    config = replace(original, sensors={wells[0]: 'target_ref', wells[1]: 'blank'},
                     references=[wells[1]], keys_to_fit=[wells[0]], output_dir=str(tmp_path),
                     time_interpolated_file=original.raw_data_path,
                     assay_step_file=original.assay_step_path)
    prepared = _prepare(config)
    assert prepared.reference_sensors == ['blank']
    assert prepared.reference_map['target_ref'] == 'blank'
    assert prepared.fit_targets == ['target_ref']
    assert config.fit_targets == ['target_ref']


@pytest.mark.parametrize('field', ['references', 'keys_to_fit'])
def test_unknown_selector_fails_before_fitting(tmp_path, field):
    export = write_export(tmp_path, full_plate())
    with pytest.raises(ValueError, match=field):
        _prepare(_config(tmp_path, export, **{field: ['Z99']}))


def test_name_colliding_with_another_well_is_ambiguous():
    with pytest.raises(ValueError, match='ambiguous'):
        resolve_samples(['A1'], {'A1': 'sample1', 'B1': 'A1'}, 'keys_to_fit')


def test_same_sample_selected_by_both_aliases_is_rejected():
    with pytest.raises(ValueError, match='same well twice'):
        resolve_samples(['A1', 'sample1'], {'A1': 'sample1'}, 'keys_to_fit')


def test_repeated_sample_name_requires_a_unique_well():
    wells = {'plate1/A1': 'blank', 'plate2/A1': 'blank'}
    with pytest.raises(ValueError, match='ambiguous'):
        resolve_samples(['blank'], wells, 'references')
    assert resolve_samples(['plate1/A1'], wells, 'references') == ['blank']


def test_multiple_explicit_references_on_one_plate_are_rejected(tmp_path):
    export = write_export(tmp_path, full_plate())
    with pytest.raises(ValueError, match='one reference per plate'):
        octet.read_octet_export(export, references=['A11', 'B11'])


def test_each_plate_keeps_its_explicit_reference(tmp_path):
    export = write_export(tmp_path, two_plates(second_reference=True))
    prepared = _prepare(_config(tmp_path, export,
                               sensors={'200101/A11': 'blank_one',
                                        '200102/E11': 'blank_two'},
                               references=['200101/A11', 'blank_two']))
    assert prepared.reference_map['b1'] == 'blank_one'
    assert prepared.reference_map['b7'] == 'blank_two'
    assert set(prepared.reference_sensors) == {'blank_one', 'blank_two'}


def test_assemble_cli_reads_explicit_reference_and_well_target(tmp_path):
    export = write_export(tmp_path, full_plate())
    _config(tmp_path, export, sensors={'A11': 'blank'}, references=['blank'],
            keys_to_fit=['B11'])
    output = tmp_path / 'report'
    assert cli.main(['assemble', export, '--config', str(tmp_path / 'experiment.yaml'),
                     '--output', str(output)]) == 0
    assert 'explicit references: A11' in (output / 'report.txt').read_text()


def test_assemble_cli_reports_unknown_reference_without_traceback(tmp_path, capsys):
    export = write_export(tmp_path, full_plate())
    _config(tmp_path, export, references=['Z99'])
    assert cli.main(['assemble', export, '--config', str(tmp_path / 'experiment.yaml')]) == 1
    assert 'Z99' in capsys.readouterr().err


@pytest.mark.parametrize('value', ['A1', [1], [''], {}])
def test_malformed_explicit_references_are_rejected(value):
    with pytest.raises(TypeError, match='references'):
        ExperimentConfig(name='bad', octet_export='data.zip', references=value)


def test_reference_choice_changes_sweep_fingerprint(tmp_path):
    export = write_export(tmp_path, full_plate())
    config = _config(tmp_path, export)
    assert workflow.fitting_config_fields(config) != workflow.fitting_config_fields(
        replace(config, references=[]))
