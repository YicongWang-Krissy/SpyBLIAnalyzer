"""Reference choices for real plate layouts, including repeated NTC labels."""

import os
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import pytest
import yaml
from test_frd_input import _config, _prepare
from test_octet import A, B, D, frd_bytes, full_steps, loading_steps

from spyblianalyzer import ExperimentConfig, octet, workflow
from spyblianalyzer.config import pipeline_to_entry
from spyblianalyzer.references import binder_location
from spyblianalyzer.sweep import Pipeline


def plate_config(tmp_path, rows, **settings):
    """Rows: sensor, binder label, binder well, analyte, batch hour, optional ladder."""
    export = tmp_path / "export"
    export.mkdir()
    for sensor, binder, location, analyte, hour, *ladder in rows:
        steps = full_steps(binder)
        for index, step in enumerate(s for s in steps if s["type"] == "ASSOC"):
            step["sample"] = analyte
            if ladder:
                step["conc"] = ladder[0][index]
        root = ET.fromstring(frd_bytes(sensor, "R", f"2020-01-01T{hour}:00:00", steps, "plate1"))
        common = root.findall("KineticsData/Step")[3].find("CommonData")
        common.find("SamplePlate").text = location[1]
        common.find("SampleRow").text = location[2]
        common.find("SampleLocation").text = location[3:]
        (export / f"{sensor}.frd").write_bytes(ET.tostring(root))
    return _config(tmp_path, str(export), smoothing_window_length=3, smoothing_polyorder=1,
                   **settings)


@pytest.mark.parametrize("rows,expected", [
    ([('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'b1', 'p1B4', 'B2M', '12'),
      ('C11', 'ntc', 'p1A5', 'B2M', '13'), ('D11', 'b2', 'p1B5', 'B2M', '13')],
     {'B11': 'A11', 'D11': 'C11'}),
    ([('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'b1', 'p1B5', 'B2M', '13'),
      ('C11', 'b2', 'p1B6', 'B2M', '14')], {'B11': 'A11', 'C11': 'A11'}),
    ([('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'b1', 'p1B4', 'B2M', '12'),
      ('C11', 'ntc', 'p1E4', 'HSA', '13'), ('D11', 'b2', 'p1F4', 'HSA', '13')],
     {'B11': 'A11'}),
])
def test_recommendations_follow_binder_columns_and_selected_analyte(tmp_path, rows, expected):
    config = plate_config(tmp_path, rows, analyte="B2M")
    review = workflow.review_references(config)
    assert review.assignments == expected
    assert set(review.table.sensor) == set(expected)
    assert set(review.candidates.analyte) == {"B2M"}
    assert review.table.binder_well.str.startswith("p1").all()
    saved = workflow.confirm_references(review, {})
    assert saved.output_dir == os.path.join('out', 'B2M')
    prepared = _prepare(saved)
    assert prepared.fit_targets == list(expected)
    for sample, reference in expected.items():
        assert prepared.reference_map[sample] == reference


def test_same_column_prefers_same_batch_then_nearest_time(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'b1', 'p1B4', 'B2M', '14'),
        ('C11', 'ntc', 'p1C4', 'B2M', '14'), ('D11', 'b2', 'p1D4', 'B2M', '15')])
    review = workflow.review_references(config)
    assert review.assignments == {'B11': 'C11', 'D11': 'C11'}


def test_fallback_is_column_first_then_row_not_sensor_order(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1H4', 'B2M', '12'), ('B11', 'b1', 'p1B6', 'B2M', '14'),
        ('C11', 'ntc', 'p1A5', 'B2M', '14')])
    assert workflow.review_references(config).assignments == {'B11': 'A11'}
    path = tmp_path / "export" / "C11.frd"
    root = ET.fromstring(path.read_bytes())
    root.findall("KineticsData/Step")[3].find("CommonData/SampleLocation").text = '4'
    path.write_bytes(ET.tostring(root))
    assert workflow.review_references(config).assignments == {'B11': 'C11'}


def test_duplicate_ntc_labels_are_distinct_and_manual_override_is_saved(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12'),
        ('C11', 'ntc', 'p1A5', 'B2M', '13')])
    review = workflow.review_references(config)
    assert review.candidates['sample'].tolist() == ['ntc', 'ntc']
    assert review.candidates.sensor.tolist() == ['A11', 'C11']
    with pytest.raises(ValueError, match="ambiguous"):
        workflow.confirm_references(review, {'binder': 'ntc'})
    saved = workflow.confirm_references(review, {'binder': 'C11'})
    assert saved.reference_assignments == {'B11': 'C11'}
    assert workflow.review_references(saved).assignments == {'B11': 'C11'}
    prepared = _prepare(saved.updated(keys_to_fit=['binder']))
    assert prepared.fit_targets == ['B11']
    assert set(prepared.sensors) == {'A11', 'B11', 'C11'}
    assert prepared.reference_map['B11'] == 'C11'


def test_unassigned_requires_explicit_none_and_results_say_so(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12', [250, 750]),
        ('B11', 'binder', 'p1B4', 'B2M', '12')])
    review = workflow.review_references(config)
    assert review.assignments == {}
    assert review.table.compatible_ntcs.tolist() == [[]]
    with pytest.raises(ValueError, match="Missing.*B11"):
        workflow.confirm_references(review, {})
    saved = workflow.confirm_references(review, {'B11': None})
    prepared = _prepare(saved)
    assert prepared.reference_map == {}
    assert any('not reference-subtracted (confirmed)' in note for note in prepared.notes)
    with pytest.warns(UserWarning, match="every one of the 1 fits in this sweep is degenerate"):
        result = workflow.run_sweep(prepared, models=('standard',), stick_corrections_nM=(0,),
                                    align_on_smoothed_options=(False,), all_merged_options=(False,),
                                    association_begins_at_zero_options=(False,), progress=False)
    assert not any(Pipeline.from_combo_string(combo).subtract_reference
                   for _, combo in result.fits)
    quality = pd.read_csv(saved.output_file('plate_fit_quality.csv'))
    assert set(quality.reference_status) == {'not reference-subtracted (confirmed)'}
    assert set(quality.sample_name) == {'binder'}
    prepared.config = saved.updated(champion_combos={'B11': pipeline_to_entry(Pipeline(model='standard'))})
    with pytest.warns(UserWarning, match="final fit for sample 'B11' is not determined"):
        workflow.finalise(prepared)
    diagnostics = pd.read_csv(saved.output_file('plate_final_fit_diagnostics.csv'))
    assert set(diagnostics.reference_status) == {'not reference-subtracted (confirmed)'}


def test_direct_assignments_by_name_export_resolved_sensors(tmp_path):
    config = plate_config(tmp_path, [
        ("A7", "ntc", "p1A4", "B2M", "12"), ("B7", "one", "p1B4", "B2M", "12"),
        ("C7", "two", "p1C4", "B2M", "12")], analyte="B2M",
        reference_assignments={"one": "ntc", "two": None})
    prepared = _prepare(config)
    assert "C7: not reference-subtracted (confirmed)" in prepared.notes
    with pytest.warns(UserWarning, match="every one of the 3 fits in this sweep is degenerate"):
        workflow.run_sweep(prepared, models=("standard",), stick_corrections_nM=(0,),
                           align_on_smoothed_options=(False,), association_begins_at_zero_options=(False,),
                           progress=False)
    quality = pd.read_csv(config.output_file("plate_fit_quality.csv"))
    assert set(quality.loc[quality.protein == "B7", "reference_sensor"]) == {"A7"}
    assert set(quality.loc[quality.protein == "C7", "reference_status"]) == {
        "not reference-subtracted (confirmed)"}
    assert workflow.read_input_fingerprint(config)["config"] == workflow.fitting_config_fields(config)


def test_manual_reference_role_and_no_reference_with_available_ntc(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'buffer', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12')],
        references=['A11'])
    review = workflow.review_references(config)
    assert review.assignments == {'B11': 'A11'}
    saved = workflow.confirm_references(review, {'B11': None})
    prepared = _prepare(saved)
    assert prepared.reference_sensors == ['A11']
    assert 'B11' not in prepared.reference_map


def test_confirming_references_drops_the_obsolete_jump_threshold(tmp_path):
    with pytest.warns(UserWarning, match="obsolete"):
        config = plate_config(tmp_path, [
            ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12')],
            inter_step_sharp_jump_threshold_nm=0.02)
    path = tmp_path / 'B2M.yaml'
    workflow.confirm_references(workflow.review_references(config), {}, path)
    assert 'inter_step_sharp_jump_threshold_nm' not in yaml.safe_load(path.read_text())


def test_saved_sources_paths_fields_and_fingerprints_survive_reload(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12')],
        pretty_labels={'B11': 'My binder'})
    saved = workflow.confirm_references(workflow.review_references(config), {},
                                        tmp_path / 'configs' / 'B2M.yaml')
    assert saved.octet_export_path == str(tmp_path / 'configs' / '..' / 'export')
    assert os.path.normpath(saved.resolve(saved.output_dir)) == str(tmp_path / 'out' / 'B2M')
    assert saved.pretty_labels == {'B11': 'My binder'}
    raw = yaml.safe_load((tmp_path / 'configs' / 'B2M.yaml').read_text())
    assert raw['reference_sources']['A11']['binder_well'] == 'p1A4'
    assert raw['reference_sources']['B11']['sample'] == 'binder'
    assert len(raw) < 18
    assert workflow.review_references(saved).assignments == saved.reference_assignments
    original = workflow.input_fingerprint(saved)
    assert original != workflow.input_fingerprint(saved.updated(reference_assignments={'B11': None}))
    assert original != workflow.input_fingerprint(saved.updated(analyte='HSA'))
    path = tmp_path / 'export' / 'A11.frd'
    path.write_bytes(path.read_bytes().replace(b'2020-01-01T12:00:00', b'2020-01-01T13:00:00'))
    with pytest.raises(ValueError, match='source A11 changed'):
        workflow.review_references(saved)
    with pytest.raises(ValueError, match='source A11 changed'):
        _prepare(saved)


def test_mixed_zip_is_filtered_before_validation_and_keeps_split_loading(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12'),
        ('C11', 'ntc', 'p1E4', 'HSA', '13'), ('D11', 'other', 'p1F4', 'HSA', '13')])
    export = tmp_path / 'export'
    (export / 'D11.frd').write_bytes((export / 'D11.frd').read_bytes().replace(b'nM', b'badunit'))
    for sensor, binder in [('A11', 'ntc'), ('B11', 'binder')]:
        (export / f'{sensor}.frd').unlink()
        (export / f'{sensor}_load.frd').write_bytes(frd_bytes(
            sensor, 'L', '2020-01-01T11:00:00', loading_steps(binder), 'plate1'))
        kinetic = [B(), A(250, sample='B2M'), D(), A(500, sample='B2M'), D()]
        (export / f'{sensor}_kin.frd').write_bytes(frd_bytes(
            sensor, 'K', '2020-01-01T12:00:00', kinetic, 'plate1'))
    archive_path = tmp_path / 'plate.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for path in export.glob('*.frd'):
            archive.write(path, path.name)
    config = config.updated(octet_export='plate.zip', analyte='B2M')
    assert octet.list_analytes(config.octet_export_path) == ['B2M', 'HSA']
    review = workflow.review_references(config)
    assert set(review.plate.wells) == {'A11', 'B11'}
    assert all(w.mode == 'split' for w in review.plate.wells.values())
    assert binder_location(review.plate.wells['B11']) == 'p1B4'
    prepared = _prepare(workflow.confirm_references(review, {}))
    assert prepared.fit_targets == ['B11']
    assert len(prepared.runs) == 2


def test_analyte_and_confirmation_are_explicit_and_saved_yamls_are_independent(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12'),
        ('C11', 'ntc', 'p1E4', 'HSA', '13'), ('D11', 'other', 'p1F4', 'HSA', '13')])
    with pytest.raises(ValueError, match='Choose one analyte'):
        workflow.review_references(config)
    with pytest.raises(ValueError, match='Review and confirm'):
        _prepare(config.updated(analyte='B2M'))
    b2m = workflow.confirm_references(workflow.review_references(config.updated(analyte='B2M')), {})
    hsa = workflow.confirm_references(workflow.review_references(
        config.updated(analyte='HSA', analyte_mw_kDa=66.5)), {})
    assert b2m.output_dir != hsa.output_dir
    assert b2m.reference_assignments == {'B11': 'A11'}
    assert hsa.reference_assignments == {'D11': 'C11'}
    assert ExperimentConfig.from_yaml(str(tmp_path / 'B2M.yaml')).analyte_mw_kDa == 11.9
    assert ExperimentConfig.from_yaml(str(tmp_path / 'HSA.yaml')).analyte_mw_kDa == 66.5


def test_repeated_binder_names_use_sensor_ids_and_reject_incompatible_override(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'replicate', 'p1B4', 'B2M', '12'),
        ('C11', 'ntc', 'p1A5', 'B2M', '13', [250, 750]),
        ('D11', 'replicate', 'p1C4', 'B2M', '14')])
    review = workflow.review_references(config)
    assert review.assignments == {'B11': 'A11', 'D11': 'A11'}
    with pytest.raises(ValueError, match='not a compatible NTC'):
        workflow.confirm_references(review, {'B11': 'C11'})
    saved = workflow.confirm_references(review, {})
    assert _prepare(saved.updated(keys_to_fit=['B11', 'D11'])).fit_targets == ['B11', 'D11']
    with pytest.raises(ValueError, match='ambiguous'):
        _prepare(saved.updated(keys_to_fit=['replicate']))


def test_reference_never_crosses_plate_and_ids_remain_qualified_after_selection(tmp_path):
    config = plate_config(tmp_path, [
        ('A11', 'ntc', 'p1A4', 'B2M', '12'), ('B11', 'binder', 'p1B4', 'B2M', '12')])
    export = tmp_path / 'export'
    for sensor in ['A11', 'B11']:
        root = ET.fromstring((export / f'{sensor}.frd').read_bytes())
        root.find('ExperimentInfo/PlateName').text = 'plate2'
        (export / f'plate2_{sensor}.frd').write_bytes(ET.tostring(root))
    review = workflow.review_references(config)
    assert review.assignments == {'plate1/B11': 'plate1/A11', 'plate2/B11': 'plate2/A11'}
    with pytest.raises(ValueError, match='not a compatible NTC'):
        workflow.confirm_references(review, {'plate1/B11': 'plate2/A11'})
    for path in export.glob('plate2_*.frd'):
        path.write_bytes(path.read_bytes().replace(b'B2M', b'HSA'))
    selected = workflow.review_references(config.updated(analyte='B2M'))
    assert selected.assignments == {'plate1/B11': 'plate1/A11'}
