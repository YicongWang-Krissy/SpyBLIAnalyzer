"""Reading the Octet's own .frd files: the reader, the assembly, the checks.

The generated sensor files use the Octet element hierarchy and synthetic
signals. The standard plate combines full and split runs.

    full run     A11 (ntc), B11 (b1)     B L B L B L B B A D A D
    loading run  C11 (b2), D11 (b3)      B L B L B L B
    loading run  E11 (none), F11 (b4)    B L B L B L B
    kinetic run  C11, D11                B A D A D
    kinetic run  E11, F11                B A D A D

with SpyCatcher (SC12.5nM) and SpyTag (ST) loaded on most wells.
"""

from __future__ import annotations

import base64
import os
import shutil
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import yaml

from spyblianalyzer import cli, io, octet, phases

EXAMPLE_STEPS = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "Nb24_vs_b2m",
                             "raw_data", "assay_steps.txt")


# --------------------------------------------------------------------------
# Building .frd files


def B(n=5, sample="", **kw):
    return dict(type="BASELINE", sample=sample, n=n, **kw)


def L(sample, n=5, **kw):
    return dict(type="LOADING", sample=sample, n=n, **kw)


def A(conc, n=5, units="nM", sample="beta2m", **kw):
    return dict(type="ASSOC", sample=sample, n=n, conc=conc, units=units, **kw)


def D(n=5, **kw):
    return dict(type="DISASSOC", sample="", n=n, **kw)


def _b64(values) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def frd_bytes(well, run_id, start, steps, plate="") -> bytes:
    """One sensor file, laid out as the instrument writes it.

    Times run on from 0 at 0.2 s; a step's ``offset`` shifts its stamps. The
    signal is distinct per well, step and sample, so a sample landing in the
    wrong phase shows.
    """
    root = ET.Element("ExperimentResults")
    info = ET.SubElement(root, "ExperimentInfo", Name="synthetic")
    for tag, text in (("RunID", run_id), ("StartDateTime", start), ("SensorName", well)):
        ET.SubElement(info, tag).text = text
    if plate:
        ET.SubElement(info, "PlateName").text = plate
    kinetics = ET.SubElement(root, "KineticsData")
    t = 0.0
    for index, spec in enumerate(steps):
        n = spec["n"]
        times = t + spec.get("offset", 0.0) + 0.2 * np.arange(n)
        t += 0.2 * n
        signal = 100 * (ord(well[0]) - 64) + int(well[1:]) + index + 0.001 * np.arange(n)
        planned = spec.get("planned", round(0.2 * n, 3))
        step = ET.SubElement(kinetics, "Step")
        common = ET.SubElement(step, "CommonData")
        for tag, text in (("SampleLocation", str(index + 1)), ("SampleID", spec["sample"]),
                          ("SampleRow", well[0]), ("SamplePlate", "1"),
                          ("MolarConcentration", str(spec.get("conc", -1))),
                          ("MolarConcUnits", spec.get("units", "nM")),
                          ("AssayTime", str(planned))):
            ET.SubElement(common, tag).text = text
        for tag, text in (("StepType", spec["type"]),
                          ("StepName", spec.get("name", spec["type"].title())),
                          ("StepStatus", "OK"), ("ActualTime", str(spec.get("actual", planned))),
                          ("CycleTime", "0.2")):
            ET.SubElement(step, tag).text = text
        ET.SubElement(step, "AssayXData", Points=str(n)).text = _b64(times)
        ET.SubElement(step, "AssayYData", Points=str(n)).text = _b64(signal)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def full_steps(binder):
    return [B(), L("SC12.5nM"), B(), L(binder), B(), L(""), B(), B(), A(250), D(), A(500), D()]


def loading_steps(binder, spytag="ST"):
    return [B(), L("SC12.5nM"), B(), L(binder), B(), L(spytag), B()]


KINETIC = [B(), A(250), D(), A(500), D()]
NO_SAMPLE = [B(), L("SC12.5nM"), B(sample="mix_on_a_baseline"), L("ST"), B(), L(""), B()]


def standard_plate(**replace):
    """(folder, file, well, run id, start, steps) for the standard plate."""
    spec = {
        "A11": ("full", "RUN-A", "2020-01-01T12:00:00", full_steps("ntc")),
        "B11": ("full", "RUN-A", "2020-01-01T12:00:00", full_steps("b1")),
        "C11": ("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b2")),
        "D11": ("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b3")),
        "E11": ("loading", "RUN-B", "2020-01-01T13:20:00", NO_SAMPLE),
        "F11": ("loading", "RUN-B", "2020-01-01T13:20:00", loading_steps("b4")),
        "C11k": ("kinetic1", "RUN-C", "2020-01-01T14:00:00", KINETIC),
        "D11k": ("kinetic1", "RUN-C", "2020-01-01T14:00:00", KINETIC),
        "E11k": ("kinetic2", "RUN-D", "2020-01-01T15:00:00", KINETIC),
        "F11k": ("kinetic2", "RUN-D", "2020-01-01T15:00:00", KINETIC),
    }
    spec.update(replace)
    return {key: value for key, value in spec.items() if value is not None}


def write_export(root, spec) -> str:
    """Write ``spec`` as .frd files; an optional fifth field is the PlateName."""
    counters = {}
    for key, (folder, run_id, start, steps, *plate) in spec.items():
        counters[folder] = counters.get(folder, 0) + 1
        directory = os.path.join(root, "export", folder)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "%03d.frd" % counters[folder]), "wb") as handle:
            handle.write(frd_bytes(key[:3], run_id, start, steps, *plate))
    return os.path.join(root, "export")


@pytest.fixture
def plate(tmp_path):
    return octet.read_octet_export(write_export(tmp_path, standard_plate()))


def messages(plate, severity):
    return [p.message for p in plate.problems if p.severity == severity]


# --------------------------------------------------------------------------
# The reader


def test_traces_are_base64_little_endian_float32(tmp_path):
    path = tmp_path / "one.frd"
    path.write_bytes(frd_bytes("C11", "R", "S", [B(n=3), A(250, n=4)]))
    frd = octet.read_frd(str(path))
    assert (frd.well, frd.run_id, frd.start) == ("C11", "R", "S")
    assert [s.type for s in frd.steps] == ["BASELINE", "ASSOC"]
    np.testing.assert_array_equal(frd.steps[0].times, [0.0, 0.2, 0.4])
    np.testing.assert_array_equal(frd.steps[1].times, [0.6, 0.8, 1.0, 1.2])
    expected = np.array([311 + 1 + 0.001 * k for k in range(4)], dtype="<f4")
    np.testing.assert_array_equal(frd.steps[1].signal, expected.astype(float))
    assert octet._decode(_b64([1.5, -2.25])).tolist() == [1.5, -2.25]


@pytest.mark.parametrize("value, units, nM", [
    (500, "pM", 0.5), (250, "nM", 250.0), (2, "µM", 2000.0), (2, "μM", 2000.0),
    (2, "uM", 2000.0), (1, "mM", 1e6), (1e-6, "M", 1000.0)])
def test_concentrations_are_converted_to_nM(tmp_path, value, units, nM):
    path = tmp_path / "one.frd"
    path.write_bytes(frd_bytes("C11", "R", "S", [B(), A(value, units=units)]))
    step = octet.read_frd(str(path)).steps[1]
    assert step.concentration_nM == pytest.approx(nM)
    assert step.units == units


def test_an_unknown_unit_is_a_stop_not_a_guess(tmp_path):
    path = tmp_path / "one.frd"
    path.write_bytes(frd_bytes("C11", "R", "S", [B(), A(250, units="mg/ml")]))
    frd = octet.read_frd(str(path))
    assert frd.steps[1].concentration_nM is None
    assert frd.steps[0].concentration_nM is None     # -1: none recorded, no problem
    # Judged once the plate says which ASSOC steps are analyte associations.
    steps = [B(), A(250, units="mg/ml"), D(), A(500), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any(m.startswith("wells E11, F11, run kinetic2") and "ASSOC step 1: concentration "
               "in an unrecognised unit ('mg/ml')" in m for m in messages(plate, octet.STOP))


def test_a_binder_association_in_mass_units_is_not_a_stop(tmp_path):
    loading = [B(), L("SC12.5nM"), B(), A(10, units="ug/ml", sample="b2"), B(), L("ST"), B()]
    spec = standard_plate(C11=("loading", "RUN-B", "2020-01-01T13:00:00", loading),
                          D11=("loading", "RUN-B", "2020-01-01T13:00:00",
                               loading[:3] + [A(10, units="ug/ml", sample="b3")] + loading[4:]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops and plate.wells["C11"].sample == "b2"


def test_spytag_typed_association_is_caught_by_its_name(tmp_path):
    """Found in review: read as the first analyte association, silently."""
    steps = [B(), L("SC12.5nM"), B(), L("b1"), B(), A(100, sample="ST"), D(), A(250), D(),
             A(500), D()]
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00",
                               steps[:3] + [L("ntc")] + steps[4:]),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("its associations carry 2 different SampleIDs ('ST', 'beta2m')" in m
               for m in messages(plate, octet.STOP))


# --------------------------------------------------------------------------
# Runs and wells


def test_runs_are_grouped_by_run_id_and_start_and_classified(plate):
    assert [(r.run_id, r.start, r.kind, r.wells) for r in plate.runs] == [
        ("RUN-A", "2020-01-01T12:00:00", "full", ["A11", "B11"]),
        ("RUN-B", "2020-01-01T13:00:00", "loading", ["C11", "D11"]),
        ("RUN-B", "2020-01-01T13:20:00", "loading", ["E11", "F11"]),
        ("RUN-C", "2020-01-01T14:00:00", "kinetic", ["C11", "D11"]),
        ("RUN-D", "2020-01-01T15:00:00", "kinetic", ["E11", "F11"]),
    ]


def test_wells_merge_a_loading_and_a_kinetic_source(plate):
    full, load1, load2, kin1, kin2 = plate.runs
    assert list(plate.wells) == ["A11", "B11", "C11", "D11", "E11", "F11"]
    assert plate.wells["A11"].loading_run is full and plate.wells["A11"].kinetic_run is full
    assert plate.wells["A11"].mode == "full"
    assert plate.wells["C11"].loading_run is load1 and plate.wells["C11"].kinetic_run is kin1
    assert plate.wells["F11"].loading_run is load2 and plate.wells["F11"].kinetic_run is kin2
    assert {w.mode for name, w in plate.wells.items() if name[0] > "B"} == {"split"}


def test_the_baseline_and_loading_indices(plate):
    full, load1, load2, kin1, kin2 = plate.runs
    assert (full.baseline_index, full.loading_index) == (7, 3)
    assert (load1.baseline_index, load1.loading_index) == (None, 3)
    assert (load2.baseline_index, load2.loading_index) == (None, 3)   # F11's; E11 has none
    assert (kin1.baseline_index, kin1.loading_index) == (0, None)
    assert plate.wells["C11"].baseline_index == 0 and plate.wells["C11"].loading_index == 3
    assert plate.wells["E11"].loading_index is None


def test_samples_are_the_loading_sample_ids_that_are_not_reagents(plate):
    assert plate.reagents == ["SC12.5nM", "ST"]
    assert plate.sensors == {"A11": "ntc", "B11": "b1", "C11": "b2", "D11": "b3", "F11": "b4"}
    assert plate.wells["E11"].role == "no sample"
    [note] = [m for m in messages(plate, octet.NOTE) if "no sample loaded" in m]
    assert note.startswith("well E11, run loading 2020-01-01T13:20:00")
    assert "'mix_on_a_baseline' on step 2 (BASELINE)" in note


def test_one_reference(plate):
    assert plate.references == ["A11"]
    assert plate.wells["A11"].role == "reference"
    assert plate.wells["B11"].role == "sample"
    assert not plate.stops


def test_two_references_use_the_first_and_are_noted(tmp_path):
    """Not a stop: the first in plate order is used, and the report says so."""
    spec = standard_plate(B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("ntc")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == ["A11"]
    assert plate.wells["B11"].role == octet.UNUSED_REFERENCE
    assert not plate.stops
    [note] = [m for m in messages(plate, octet.NOTE) if "reference wells" in m]
    assert "2 reference wells: A11 ('ntc'), B11 ('ntc')" in note
    assert "using A11 ('ntc', the first) and leaving B11 out" in note
    plate.raise_if_stopped()


@pytest.mark.parametrize("exact", ["reference", "ntc", "NTC"])
def test_a_reference_named_exactly_reference_or_ntc_is_used_over_the_first(tmp_path, exact):
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("C0_ntc")),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps(exact)))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == ["B11"]
    assert plate.wells["A11"].role == octet.UNUSED_REFERENCE
    assert any("named exactly '%s'" % exact.lower() in m for m in messages(plate, octet.NOTE))


def test_a_complete_reference_is_used_over_an_incomplete_one(tmp_path):
    """A reference re-run after a failed attempt: the complete one is used."""
    cut = full_steps("ntc")[:-1] + [D(actual=0.6)]
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", cut),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("ntc")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == ["B11"]
    assert plate.wells["A11"].role == octet.UNUSED_REFERENCE
    [note] = [m for m in messages(plate, octet.NOTE) if "reference wells" in m]
    assert "A11 ('ntc', incomplete: truncated full step 11 DISASSOC: 0.6 of 1 s)" in note
    assert "using B11 ('ntc', the only complete one) and leaving A11 out" in note


def test_with_no_complete_reference_the_first_is_used(tmp_path):
    cut = full_steps("ntc")[:-1] + [D(actual=0.6)]
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", cut),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", cut))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == ["A11"]
    assert any("using A11 ('ntc', the first)" in m for m in messages(plate, octet.NOTE))


def test_no_reference_is_a_note(tmp_path):
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("b0")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == [] and not plate.stops
    assert any("no reference well" in m for m in messages(plate, octet.NOTE))
    # One plate: the note about another plate's reference does not apply.
    assert not any("reference of its own" in m for m in messages(plate, octet.NOTE))
    plate.raise_if_stopped()


def test_ntc_is_a_reference_keyword_as_a_word():
    for name in ("ntc", "C0_ntc", "NTC 2", "reference"):
        assert phases.looks_like_reference(name), name
    for name in ("antc", "ntcase", "b3"):
        assert not phases.looks_like_reference(name), name


# --------------------------------------------------------------------------
# Cross-checks


def test_steps_that_do_not_alternate_after_the_baseline_stop(tmp_path):
    steps = [B(), A(250), A(500), D()]
    spec = standard_plate(C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", steps),
                          D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [stop] = messages(plate, octet.STOP)
    assert stop.startswith("wells C11, D11, run kinetic1 2020-01-01T14:00:00")
    assert "do not alternate" in stop and "B A A D" in stop


def test_no_baseline_before_the_first_association_stops(tmp_path):
    steps = [D(), A(250), D()]
    spec = standard_plate(C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", steps),
                          D11k=None)
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("no BASELINE step immediately before" in m and "C11" in m
               for m in messages(plate, octet.STOP))


def test_a_kinetic_well_with_no_loading_run_stops(tmp_path):
    spec = standard_plate(G11k=("kinetic2", "RUN-E", "2020-01-01T16:00:00", KINETIC))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [stop] = messages(plate, octet.STOP)
    assert stop.startswith("well G11") and "in no loading run" in stop


def test_a_well_in_two_kinetic_runs_stops(tmp_path):
    spec = standard_plate(C11x=("kinetic3", "RUN-E", "2020-01-01T16:00:00", KINETIC))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [stop] = messages(plate, octet.STOP)
    assert stop.startswith("well C11") and "2 kinetic runs" in stop


def test_a_ladder_that_is_not_increasing_stops(tmp_path):
    steps = [B(), A(500), D(), A(250), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    stops = messages(plate, octet.STOP)
    assert any(m.startswith("wells E11, F11, run kinetic2") and "[500, 250] nM" in m
               and "strictly increasing" in m for m in stops)
    # ...and, being different from the others, it stops as such too.
    assert any("wells F11: 'beta2m' at [500, 250] nM" in m for m in stops)


def test_a_different_ladder_stops_and_names_both_groups(tmp_path):
    """A plate has one ladder: two is a typing error or two plates."""
    steps = [B(), A(1, units="µM"), D(), A(2, units="µM"), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [stop] = messages(plate, octet.STOP)
    assert "wells A11, B11, C11, D11: 'beta2m' at [250, 500] nM" in stop
    assert "wells F11: 'beta2m' at [1000, 2000] nM" in stop
    assert "two plates, which go in two exports" in stop
    assert plate.ladder_nM == [250.0, 500.0] and plate.analyte == "beta2m"


def test_a_ladder_conflict_is_not_hidden_by_the_repeat_and_reference_rules(tmp_path):
    """Found in review: a different ladder counted as "incomplete", so wells
    carrying it could be left out as a failed repeat and the conflict pass."""
    other = [B(), A(2500), D(), A(5000), D()]
    spec = standard_plate(
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("ntc")),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b2")),
        E11=("loading", "RUN-B", "2020-01-01T13:20:00", loading_steps("ntc")),
        F11=("loading", "RUN-B", "2020-01-01T13:20:00", loading_steps("b2")),
        C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", other),
        D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", other))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    stops = messages(plate, octet.STOP)
    assert any("wells C11, D11: 'beta2m' at [2500, 5000] nM" in m for m in stops)
    assert any("sample 'b2' is on 2 wells: D11, F11" in m for m in stops)


def test_a_repeat_after_a_run_stopped_early_is_not_a_ladder_conflict(tmp_path):
    """C11/D11 stopped after the first association and were re-run on G11/H11."""
    early = [B(), A(250), D()]
    spec = standard_plate(
        C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", early),
        D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", early),
        G11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b2")),
        H11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b3")),
        G11k=("kinetic3", "RUN-F", "2020-01-01T16:30:00", KINETIC),
        H11k=("kinetic3", "RUN-F", "2020-01-01T16:30:00", KINETIC))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert plate.wells["C11"].role == plate.wells["D11"].role == octet.UNUSED_REPEAT
    assert any("C11 (incomplete: stopped after 1 of the plate's 2 associations), G11" in m
               for m in messages(plate, octet.NOTE))


def test_a_pair_stopped_early_and_not_re_run_is_left_out(tmp_path):
    """E11/F11 stopped after the first association; the rest is analysed."""
    early = [B(), A(250), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert plate.wells["F11"].role == octet.STOPPED_EARLY
    assert any(m.startswith("well F11, run kinetic2") and "stopped after 1 of the plate's 2 "
               "associations (or its run was planned with fewer) and not re-run" in m
               for m in messages(plate, octet.NOTE))


def test_a_reference_stopped_early_with_no_complete_one_stops(tmp_path):
    early = full_steps("ntc")[:-2]
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", early),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("b1")[:-2]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("the reference A11 ('ntc') stopped after 1 of the plate's 2 associations" in m
               for m in messages(plate, octet.STOP))


def two_plates(second_reference=False, second_name="200102"):
    """The standard plate as 200101, and a second plate reusing C11/D11.

    More binders than one plate holds: plate 2's samples b7, b8 sit on the
    same sensor positions as plate 1's b2, b3, loaded and measured on plate 2.
    With ``second_reference`` plate 2 carries an ntc of its own on E11.
    """
    spec = {key: value + ("200101",) for key, value in standard_plate().items()}
    later = "2020-01-01T17:00:00"
    spec["C11p2"] = ("p2_loading", "RUN-P", later, loading_steps("b7"), second_name)
    spec["D11p2"] = ("p2_loading", "RUN-P", later, loading_steps("b8"), second_name)
    spec["C11p2k"] = ("p2_kinetic", "RUN-Q", "2020-01-01T17:30:00", KINETIC, second_name)
    spec["D11p2k"] = ("p2_kinetic", "RUN-Q", "2020-01-01T17:30:00", KINETIC, second_name)
    if second_reference:
        spec["E11p2"] = ("p2_loading2", "RUN-P", "2020-01-01T17:10:00",
                         loading_steps("ntc"), second_name)
        spec["F11p2"] = ("p2_loading2", "RUN-P", "2020-01-01T17:10:00",
                         loading_steps("b9"), second_name)
        spec["E11p2k"] = ("p2_kinetic2", "RUN-Q", "2020-01-01T17:40:00", KINETIC, second_name)
        spec["F11p2k"] = ("p2_kinetic2", "RUN-Q", "2020-01-01T17:40:00", KINETIC, second_name)
    return spec


def test_a_second_plate_without_a_reference_is_not_subtracted(tmp_path):
    """Wells are plate/position, stitched within a plate; plate 2 has no
    reference and does not borrow plate 1's A11."""
    plate = octet.read_octet_export(write_export(tmp_path, two_plates()))
    assert not plate.stops
    assert plate.wells["200102/C11"].sample == "b7"
    assert plate.wells["200101/C11"].sample == "b2"
    assert plate.wells["200102/C11"].loading_run.plate == "200102"
    assert "200102/C11" not in plate.reference_of
    assert "200102/D11" not in plate.reference_of
    assert plate.reference_of["200101/C11"] == "200101/A11"
    assert any("plate 200102 has no reference of its own, so its wells are not "
               "reference-subtracted" in m for m in messages(plate, octet.NOTE))
    assert "Plates (wells are named plate/position)" in plate.report()


def test_each_plate_uses_its_own_reference(tmp_path):
    plate = octet.read_octet_export(write_export(tmp_path, two_plates(second_reference=True)))
    assert not plate.stops
    assert plate.references == ["200101/A11", "200102/E11"]
    assert plate.reference_of["200102/C11"] == "200102/E11"
    assert plate.reference_of["200101/C11"] == "200101/A11"
    assert plate.wells["200102/E11"].sample == "ntc_200102"
    assert plate.wells["200101/A11"].sample == "ntc_200101"


def test_a_reference_stopped_early_stops_on_any_plate(tmp_path):
    """Plate 2's own ntc stopped early: that stops, as on a one-plate export,
    whether or not plate 1 has a complete reference -- it is never borrowed."""
    spec = two_plates(second_reference=True)
    early = [B(), A(250), D()]
    spec["E11p2k"] = ("p2_kinetic2", "RUN-Q", "2020-01-01T17:40:00", early, "200102")
    spec["F11p2k"] = ("p2_kinetic2", "RUN-Q", "2020-01-01T17:40:00", early, "200102")
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("the reference 200102/E11 ('ntc_200102') stopped after 1 of the plate's 2 "
               "associations and no complete reference is on plate 200102" in m
               and "a reference on another plate is never used" in m
               for m in messages(plate, octet.STOP))
    assert not any("another plate's reference" in m for m in messages(plate, octet.NOTE))


def test_most_wells_stopped_early_is_not_taken_for_a_ladder_conflict(tmp_path):
    """Found in the whole-branch review: with more wells stopped early than
    complete, the short ladder won the vote and the complete wells looked like
    another ladder."""
    early = [B(), A(250), D()]
    spec = standard_plate(C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", early),
                          D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", early),
                          E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", early))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert {plate.wells[w].role for w in ("C11", "D11", "F11")} == {octet.STOPPED_EARLY}
    assert plate.reference_of["B11"] == "A11"


def test_a_reference_stopped_early_on_a_plate_with_no_sample_does_not_stop(tmp_path):
    """Found in the whole-branch review: plate 2 held only its ntc, cut short,
    and that stopped plate 1's analysis."""
    spec = {key: value + ("200101",) for key, value in standard_plate().items()}
    spec["A11p2"] = ("p2", "RUN-P", "2020-01-01T17:00:00", full_steps("ntc")[:-2], "200102")
    spec["B11p2"] = ("p2", "RUN-P", "2020-01-01T17:00:00",
                     [B(), L("SC12.5nM"), B(sample="x"), L("ST"), B(), L(""), B(), B(),
                      A(250), D()], "200102")
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert plate.wells["200102/A11"].role == octet.UNUSED_REFERENCE
    assert any("no sample of its plate is analysed, so it is not used" in m
               for m in messages(plate, octet.NOTE))


def test_a_plate_whose_reference_was_never_measured_stops_on_several_plates_too(tmp_path):
    """Found in the whole-branch review: one plate stopped, several only noted
    it (and called the plate one without a reference)."""
    spec = two_plates(second_reference=True)
    del spec["E11p2k"], spec["F11p2k"]
    spec["F11p2k"] = ("p2_kinetic2", "RUN-Q", "2020-01-01T17:40:00", KINETIC, "200102")
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any(m.startswith("plate 200102: no reference can be subtracted: 200102/E11")
               for m in messages(plate, octet.STOP))


def test_one_plate_name_on_two_plates_stops_with_a_hint(tmp_path):
    plate = octet.read_octet_export(write_export(tmp_path, two_plates(second_name="200101")))
    assert any("appears in 2 kinetic runs" in m and "give each its own PlateName" in m
               for m in messages(plate, octet.STOP))


def test_a_copied_sensor_file_is_named_as_a_copy(tmp_path):
    root = write_export(tmp_path, standard_plate())
    source = os.path.join(root, "kinetic2", "002.frd")
    os.makedirs(os.path.join(root, "copy"))
    shutil.copy(source, os.path.join(root, "copy", "002.frd"))
    plate = octet.read_octet_export(root)
    [stop] = plate.stops
    assert stop.message.startswith("well F11 of run kinetic2 2020-01-01T15:00:00 is in the "
                                   "export twice")
    assert "copy" in stop.message and "Remove the copy" in stop.message


def test_two_plates_never_share_a_run(tmp_path):
    """Found by the external audit: runs were keyed without the plate."""
    spec = {k: v + ("200101",) for k, v in standard_plate().items()}
    spec["G11"] = ("p2", "RUN-A", "2020-01-01T12:00:00", full_steps("b7"), "200102")
    spec["H11"] = ("p2", "RUN-A", "2020-01-01T12:00:00", full_steps("b8"), "200102")
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    same = [r for r in plate.runs if r.run_id == "RUN-A"]
    assert sorted((r.plate, tuple(r.wells)) for r in same) == [
        ("200101", ("200101/A11", "200101/B11")), ("200102", ("200102/G11", "200102/H11"))]


def test_an_association_that_recorded_nothing_means_the_run_stopped_early(tmp_path):
    """The run ended as the last association began: F11 is left out."""
    ended = [B(), A(250), D(), A(500, n=0, planned=1.0, actual=0)]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", ended),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", ended))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert plate.wells["F11"].ladder_nM == [250.0]
    assert plate.wells["F11"].role == octet.STOPPED_EARLY


def test_a_step_without_actual_time_is_noted(tmp_path):
    steps = [B(), A(250), D(actual=""), A(500), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any(m.startswith("wells E11, F11, run kinetic2") and "step 2 (DISASSOC 'Disassoc') has "
               "no ActualTime" in m for m in messages(plate, octet.NOTE))
    assert not plate.stops and plate.wells["F11"].role == "sample"


def test_a_corrupted_sensor_file_stops_naming_the_file(tmp_path):
    root = write_export(tmp_path, standard_plate())
    broken = os.path.join(root, "kinetic2", "002.frd")
    with open(broken, "rb") as handle:
        head = handle.read(500)
    with open(broken, "wb") as handle:
        handle.write(head)
    plate = octet.read_octet_export(root)
    [stop] = plate.stops
    assert stop.message.startswith("could not read ") and broken in stop.message


def binder_as_association(binder, spytag="ST"):
    """The loading part with the binder step typed ASSOC, as in mixed step layouts."""
    return [B(), L("SC12.5nM"), B(), A(-1, sample=binder), B(), L(spytag), B()]


def test_a_binder_step_typed_association_is_the_binder(tmp_path):
    """Split and full runs: the binder ASSOC is not an analyte association."""
    full = binder_as_association("ntc", spytag="") + [B(), A(250), D(), A(500), D()]
    spec = standard_plate(
        A11=("full", "RUN-A", "2020-01-01T12:00:00", full),
        B11=("full", "RUN-A", "2020-01-01T12:00:00",
             binder_as_association("b1", spytag="") + [B(), A(250), D(), A(500), D()]),
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", binder_as_association("b2")),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", binder_as_association("b3")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert [r.kind for r in plate.runs[:2]] == ["full", "loading"]
    assert plate.sensors == {"A11": "ntc", "B11": "b1", "C11": "b2", "D11": "b3", "F11": "b4"}
    assert plate.wells["C11"].loading_index == 3 and plate.wells["A11"].loading_index == 3
    assert plate.runs[0].baseline_index == 7
    assert plate.wells["A11"].ladder_nM == [250.0, 500.0]


def test_a_binder_association_without_spytag_cannot_be_told_apart(tmp_path):
    ambiguous = [B(), L("SC12.5nM"), B(), A(-1, sample="b1"), B(), A(250), D(), A(500), D()]
    spec = {"A11": ("full", "RUN-A", "2020-01-01T12:00:00", ambiguous),
            "B11": ("full", "RUN-A", "2020-01-01T12:00:00", ambiguous)}
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("the SpyTag LOADING step has to follow it" in m
               for m in messages(plate, octet.STOP))


def test_a_name_in_the_wrong_slot_costs_only_its_own_well(tmp_path):
    """Found in the final review: a binder name in one well's SpyCatcher slot
    made every well loaded with it look empty."""
    spec = standard_plate(E11=("loading", "RUN-B", "2020-01-01T13:20:00",
                               [B(), L("b4"), B(), L("ST"), B(), L(""), B()]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.wells["F11"].sample == "b4" and plate.wells["F11"].role == "sample"
    assert plate.wells["E11"].role == "no sample"
    assert any("'b4' where the protocol has SpyCatcher" in m
               for m in messages(plate, octet.NOTE))


def test_a_sole_reference_stopped_early_stops_once(tmp_path):
    early = full_steps("ntc")[:-2]
    spec = standard_plate(A11=("full", "RUN-A", "2020-01-01T12:00:00", early),
                          B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("b1")[:-2]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert [m for m in messages(plate, octet.STOP) if "ladder" in m or "reference" in m] == [
        m for m in messages(plate, octet.STOP) if "the reference A11 ('ntc') stopped" in m]


def test_an_export_with_no_sensor_file_stops(tmp_path):
    (tmp_path / "empty").mkdir()
    plate = octet.read_octet_export(str(tmp_path / "empty"))
    [stop] = plate.stops
    assert stop.message.startswith("no .frd sensor file in ")


def test_assemble_command_refuses_a_file_that_is_not_a_zip(tmp_path, capsys):
    bogus = tmp_path / "plate.zip"
    bogus.write_text("not a zip")
    assert cli.main(["assemble", str(bogus)]) == 1
    assert "neither a folder nor a zip" in capsys.readouterr().err
    assert not (tmp_path / "plate_assembled").exists()


def test_a_binder_step_named_like_spytag_loaded_no_sample(tmp_path):
    """Found in review: with every SpyTag step's SampleID empty, 'ST' in the
    binder step was not a known reagent and became a sample."""
    no_tag = [B(), L("SC12.5nM"), B(), L("b2"), B(), L(""), B()]
    spec = standard_plate(
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", no_tag),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", [B(), L("SC12.5nM"), B(), L("b3"),
                                                          B(), L(""), B()]),
        E11=("loading", "RUN-B", "2020-01-01T13:20:00",
             [B(), L("SC12.5nM"), B(sample="mix"), L("st "), B(), L(""), B()]),
        F11=("loading", "RUN-B", "2020-01-01T13:20:00", [B(), L("SC12.5nM"), B(), L("b4"),
                                                          B(), L(""), B()]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.wells["E11"].role == "no sample" and plate.wells["E11"].sample is None


def test_a_step_with_no_data_before_steps_with_data_stops(tmp_path):
    """Found in review: it vanished from the phases and shifted every later name."""
    skipped = [B(), A(250), D(n=0, actual=0), A(500), D()]
    spec = standard_plate(C11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", skipped),
                          D11k=("kinetic1", "RUN-C", "2020-01-01T14:00:00", skipped))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("step 2 (DISASSOC 'Disassoc') recorded no data point" in m
               for m in messages(plate, octet.STOP))


def test_a_renamed_no_sample_well_keeps_its_binder_step(tmp_path):
    plate = octet.read_octet_export(write_export(tmp_path, standard_plate()),
                                    sensors={"E11": "mix_E11"})
    assert plate.wells["E11"].role == "sample" and plate.wells["E11"].loading_index == 3


def test_the_note_says_measured_when_no_reference_is_complete(tmp_path):
    cut = full_steps("ntc")[:-1] + [D(actual=0.6)]
    spec = standard_plate(
        A11=("full", "RUN-A", "2020-01-01T12:00:00", cut),
        B11=("full", "RUN-A", "2020-01-01T12:00:00", cut[:3] + [L("ref2")] + cut[4:]),
        G11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("reference")),
        H11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b5")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [note] = [m for m in messages(plate, octet.NOTE) if "reference wells" in m]
    assert "using A11 ('ntc', named exactly 'ntc' among those measured in a kinetic run)" in note


def test_the_loading_steps_are_read_by_position_not_by_majority(tmp_path):
    """SpyCatcher, binder, SpyTag: the binder step names the sample.

    Before, a SampleID on most wells was a reagent, so unnumbered replicates
    became a reagent and a SpyTag spelled two ways became a sample.
    """
    spec = standard_plate(
        C11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b2", spytag="Tag3")),
        D11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b3", spytag="Tag3")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert not plate.stops
    assert plate.sensors == {"A11": "ntc", "B11": "b1", "C11": "b2", "D11": "b3", "F11": "b4"}
    assert plate.reagents == ["SC12.5nM", "ST", "Tag3"]
    [note] = [m for m in messages(plate, octet.NOTE) if "where the protocol has" in m]
    assert note.startswith("wells C11, D11") and "'Tag3' where the protocol has SpyTag" in note


def test_without_a_spytag_block_the_second_loading_is_the_binder(tmp_path):
    spec = standard_plate(E11=("loading", "RUN-B", "2020-01-01T13:40:00",
                               [B(), L("SC12.5nM"), B(), L("b9"), B()]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.wells["E11"].sample == "b9" and plate.wells["E11"].loading_index == 3
    assert not plate.stops


def test_a_well_with_four_loading_steps_stops(tmp_path):
    spec = standard_plate(E11=("loading", "RUN-B", "2020-01-01T13:40:00",
                               [B(), L("SC12.5nM"), L("b9"), L("b10"), L("ST"), B()]))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    [stop] = messages(plate, octet.STOP)
    assert stop.startswith("well E11") and "4 loading steps" in stop
    assert plate.wells["E11"].role == "unknown"


def test_a_reference_measured_in_no_kinetic_run_stops(tmp_path):
    spec = standard_plate(A11=("loading", "RUN-A", "2020-01-01T12:00:00", loading_steps("ntc")),
                          B11=("loading", "RUN-A", "2020-01-01T12:00:00", loading_steps("b1")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("no reference can be subtracted: A11 ('ntc') was loaded but measured in no "
               "kinetic run" in m for m in messages(plate, octet.STOP))


def test_a_reference_measured_in_no_kinetic_run_is_passed_over(tmp_path):
    cut = full_steps("ntc")[:-1] + [D(actual=0.6)]
    spec = standard_plate(
        A11=("full", "RUN-A", "2020-01-01T12:00:00", cut),
        B11=("full", "RUN-A", "2020-01-01T12:00:00", full_steps("b1")),
        G11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("reference")),
        H11=("loading", "RUN-E", "2020-01-01T16:00:00", loading_steps("b5")))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert plate.references == ["A11"]
    assert any("using A11 ('ntc', the only one measured in a kinetic run)" in m
               for m in messages(plate, octet.NOTE))


def test_truncated_steps_are_noted_and_rounding_is_not_truncation(tmp_path):
    steps = [B(), A(250), D(), A(500, n=3, planned=100, actual=0.6), D(planned=1.0, actual=0.999)]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", steps))
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    notes = [m for m in messages(plate, octet.NOTE) if "truncated" in m]
    assert notes == ["wells E11, F11, run kinetic2 2020-01-01T15:00:00: truncated step 3 "
                     "(ASSOC 'Assoc'): planned 100 s, ran 0.6 s"]
    assert plate.wells["E11"].truncated == ["kinetic step 3 ASSOC: 0.6 of 100 s"]
    assert "kinetic step 3" in plate.table().set_index("well").loc["F11", "truncated steps"]


def test_an_unreadable_file_is_a_stop(tmp_path):
    root = write_export(tmp_path, standard_plate())
    with open(os.path.join(root, "kinetic1", "broken.frd"), "w") as handle:
        handle.write("<ExperimentResults><not closed")
    plate = octet.read_octet_export(root)
    assert any("could not read" in m and "broken.frd" in m for m in messages(plate, octet.STOP))


# --------------------------------------------------------------------------
# The tables, and the round trip through the CSV path's own phase cutting


def test_the_tables_have_the_csv_paths_shape(plate):
    csv_columns = set(io.read_assay_steps(EXAMPLE_STEPS).columns)
    assert set(octet.ASSAY_STEP_COLUMNS) - {"Step Type"} == csv_columns
    for r in plate.runs:
        assert tuple(r.assay_steps.columns) == octet.ASSAY_STEP_COLUMNS
        assert r.raw_data.index.name == "Time (s)"
        assert list(r.raw_data.columns) == r.wells
        steps = r.assay_steps
        np.testing.assert_allclose(steps["Step Ends"], steps["Step Begins"] + steps["Step Time"])
        assert list(steps["Step Type"]) == [s.type for s in r.files[0].steps]
    assert list(plate.runs[3].assay_steps["Step Type Name"]) == [
        "Baseline", "Association", "Dissociation", "Association", "Dissociation"]
    assert list(plate.table().columns) == ["well", "sample", "role", "loading run",
                                           "kinetic run", "mode", "analyte", "ladder (nM)",
                                           "truncated steps"]


def _assert_round_trip(run):
    _, by_sensor = phases.separate_into_phases(run.raw_data, run.assay_steps,
                                               add_smoothed=False, verbose=False)
    assert list(by_sensor) == [s.index for s in run.files[0].steps]
    for f in run.files:
        for step in f.steps:
            np.testing.assert_array_equal(by_sensor[step.index]["Times"], step.times)
            np.testing.assert_array_equal(by_sensor[step.index][f.well], step.signal)


def test_round_trip_every_phase_is_exactly_its_step(plate):
    for r in plate.runs:
        _assert_round_trip(r)
    series = phases.build_phase_series(
        phases.separate_into_phases(plate.runs[0].raw_data, plate.runs[0].assay_steps,
                                    add_smoothed=False, verbose=False)[1],
        "A11", plate.runs[0].baseline_index)
    assert list(series) == ["baseline", "association", "dissociation0",
                            "association1", "dissociation1"]


def test_a_step_starting_on_half_a_hundredth_stays_in_its_step(tmp_path):
    # Real stamps drift: 1750.005 s rounds down in numpy and up in Python's
    # round(), which once moved the first sample of a step into the one before.
    steps = [B(n=8750), A(250, offset=0.005), D(offset=0.005), A(500, offset=0.005), D()]
    path = tmp_path / "drift.frd"
    path.write_bytes(frd_bytes("C11", "R", "S", steps))
    frd = octet.read_frd(str(path))
    assert frd.steps[1].times[0] == 1750.005
    _assert_round_trip(octet.assemble([frd]).runs[0])


def test_a_short_truncated_step_round_trips(tmp_path):
    steps = [B(), A(250), D(), A(500, n=2, planned=10, actual=0.4), D(n=1, planned=10, actual=0.2)]
    path = tmp_path / "short.frd"
    path.write_bytes(frd_bytes("G11", "R", "S", steps))
    _assert_round_trip(octet.assemble([octet.read_frd(str(path))]).runs[0])


# --------------------------------------------------------------------------
# Zip or folder, and the command


def test_a_zip_reads_like_its_folder_and_debris_is_ignored(tmp_path):
    root = write_export(tmp_path, standard_plate())
    junk = frd_bytes("Z99", "JUNK", "never", KINETIC)
    for relative in ("__MACOSX/kinetic1/._001.frd", "kinetic1/Results/001.frd",
                     "kinetic1/._001.frd", "kinetic1/.DS_Store", "kinetic1/HTSettings.efrd"):
        os.makedirs(os.path.dirname(os.path.join(root, relative)), exist_ok=True)
        with open(os.path.join(root, relative), "wb") as handle:
            handle.write(junk)
    archive = str(tmp_path / "export.zip")
    with zipfile.ZipFile(archive, "w") as out:
        for directory, _, names in os.walk(root):
            for name in names:
                full = os.path.join(directory, name)
                out.write(full, os.path.join("20200101", os.path.relpath(full, root)))
    from_folder = octet.read_octet_export(root)
    from_zip = octet.read_octet_export(archive)
    assert "Z99" not in from_folder.wells
    assert from_zip.table().equals(from_folder.table())
    assert [p.message for p in from_zip.problems] == [p.message for p in from_folder.problems]


def test_report_names_every_problem(plate):
    report = plate.report()
    for problem in plate.problems:
        assert problem.message in report
    assert "Result: OK" in report


#: The two lines the starting experiment.yaml leaves for the user to fill in.
MOLECULAR_WEIGHT_LINES = ("binder:            # vhh, scfv, or the binder construct's MW in kDa\n"
                          "analyte_mw_kDa:    # required: the analyte's MW in kDa\n")


def fill_in_molecular_weights(path):
    """What the user does with a starting experiment.yaml: fill in the two MWs."""
    with open(path) as handle:
        text = handle.read()
    assert MOLECULAR_WEIGHT_LINES in text
    with open(path, "w") as handle:
        handle.write(text.replace(MOLECULAR_WEIGHT_LINES,
                                  "binder: vhh\nanalyte_mw_kDa: 11.9\n"))


def test_assemble_command_writes_the_three_files(tmp_path, capsys):
    """The starting config names the two MWs, and stops until they are given."""
    root = write_export(tmp_path, standard_plate())
    out = str(tmp_path / "out")
    assert cli.main(["assemble", root, "--output", out]) == 1
    assert sorted(os.listdir(out)) == ["experiment.yaml", "report.txt", "wells.csv"]
    with open(os.path.join(out, "experiment.yaml")) as handle:
        config = yaml.safe_load(handle)
    assert config == {"name": "export", "octet_export": os.path.join(os.pardir, "export"),
                      "binder": None, "analyte_mw_kDa": None}
    printed = capsys.readouterr().out
    assert "Result: OK" in printed      # the plate itself
    assert ("STOP the config does not give binder and analyte_mw_kDa, which an Octet "
            "export needs" in printed)
    assert "STOP -- the analysis cannot start" in printed
    fill_in_molecular_weights(os.path.join(out, "experiment.yaml"))
    assert cli.main(["assemble", root, "--output", out]) == 0
    assert "OK -- the analysis can start" in capsys.readouterr().out


def test_assemble_command_exits_1_on_a_stop_after_writing_the_report(tmp_path):
    descending = [B(), A(500), D(), A(250), D()]
    spec = standard_plate(E11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", descending),
                          F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", descending))
    root = write_export(tmp_path, spec)
    assert cli.main(["assemble", root]) == 1
    out = os.path.join(str(tmp_path), "export_assembled")
    with open(os.path.join(out, "report.txt")) as handle:
        assert "ladder recorded on the instrument" in handle.read()
    # A second run leaves an experiment.yaml the user may have edited alone.
    with open(os.path.join(out, "experiment.yaml"), "a") as handle:
        handle.write("baseline_index: 7\n")
    assert cli.main(["assemble", root]) == 1
    with open(os.path.join(out, "experiment.yaml")) as handle:
        assert "baseline_index: 7" in handle.read()


def test_assemble_command_runs_the_analysis_checks(tmp_path, capsys):
    root = write_export(tmp_path, standard_plate())
    out = str(tmp_path / "out")
    assert cli.main(["assemble", root, "--output", out]) == 1
    fill_in_molecular_weights(os.path.join(out, "experiment.yaml"))
    assert cli.main(["assemble", root, "--output", out]) == 0
    with open(os.path.join(out, "report.txt")) as handle:
        report = handle.read()
    assert "Analysis checks, with " in report and "OK -- the analysis can start" in report
    assert "reference from another run" in report      # a prepare() note


def test_assemble_command_reads_the_renames_in_the_config(tmp_path):
    """The stop the report asks to fix in the config is gone once it is."""
    spec = standard_plate(D11=("loading", "RUN-B", "2020-01-01T13:00:00", loading_steps("b2")))
    root = write_export(tmp_path, spec)
    assert cli.main(["assemble", root]) == 1
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "plate", "octet_export": root,
                                      "binder": "vhh", "analyte_mw_kDa": 11.9,
                                      "sensors": {"D11": "b2_D11"}}))
    assert cli.main(["assemble", root, "--config", str(config)]) == 0


def test_assemble_command_reports_a_keys_to_fit_typo(tmp_path):
    root = write_export(tmp_path, standard_plate())
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({"name": "plate", "octet_export": root,
                                      "binder": "vhh", "analyte_mw_kDa": 11.9,
                                      "keys_to_fit": ["b1", "b 2"]}))
    assert cli.main(["assemble", root, "--config", str(config)]) == 1
    out = os.path.join(str(tmp_path), "export_assembled")
    with open(os.path.join(out, "report.txt")) as handle:
        report = handle.read()
    assert "keys_to_fit names 'b 2' (not a sample of it), which is not analysed in this " \
           "export" in report
    assert "STOP -- the analysis cannot start" in report


def test_assemble_command_reports_no_sample_to_fit(tmp_path):
    spec = {"A11": standard_plate()["A11"],
            "B11": ("full", "RUN-A", "2020-01-01T12:00:00",
                    [B(), L("SC12.5nM"), B(), L(""), B(), L("ST"), B(), B(),
                     A(250), D(), A(500), D()])}
    root = write_export(tmp_path, spec)
    assert cli.main(["assemble", root]) == 1
    with open(os.path.join(str(tmp_path), "export_assembled", "report.txt")) as handle:
        assert "no sample to fit: every well analysed is a reference (ntc)" in handle.read()


def test_assemble_command_on_a_missing_path(tmp_path, capsys):
    assert cli.main(["assemble", str(tmp_path / "nothing.zip")]) == 1
    assert "no such file" in capsys.readouterr().err


# --------------------------------------------------------------------------
# The reference and the samples should run the same step times


def test_step_times_that_differ_from_the_reference_are_noted(tmp_path):
    """Said up front, before anything is fitted; not a stop.

    The reference (A11, ntc) dissociates for the default time; F11's kinetic
    run dissociates twice as long after its first association.
    """
    longer = [B(), A(250), D(n=10, planned=2.0), A(500), D()]
    spec = standard_plate(F11k=("kinetic2", "RUN-D", "2020-01-01T15:00:00", longer),
                          E11k=None)
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    notes = [m for m in messages(plate, octet.NOTE) if "step times differ" in m]
    assert len(notes) == 1
    assert notes[0].startswith("well F11: step times differ from the reference A11 (ntc)")
    assert "dissociation 1 2 s (reference " in notes[0]
    assert not plate.stops


def test_the_standard_plate_has_no_step_time_note(plate):
    assert not [m for m in messages(plate, octet.NOTE) if "step times differ" in m]



def test_one_loading_step_then_associations_always_gives_the_spytag_hint(tmp_path):
    """Steps that happen to alternate stopped too, but without saying why."""
    alternating = [B(), L("SC12.5nM"), B(), A(-1, sample="b1"), D(), A(250), D(), A(500), D()]
    spec = {"A11": ("full", "RUN-A", "2020-01-01T12:00:00", alternating),
            "B11": ("full", "RUN-A", "2020-01-01T12:00:00", alternating)}
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("one LOADING step (step 1), then ASSOC steps" in m
               and "the SpyTag LOADING step has to follow it" in m
               for m in messages(plate, octet.STOP))


def test_a_plate_with_no_sample_loaded_anywhere_stops_in_the_report(tmp_path):
    """Said by assemble, not left to prepare() finding nothing to fit."""
    empty = [B(), L("SC12.5nM"), B(), L(""), B(), L("ST"), B(), B(), A(250), D(), A(500), D()]
    spec = {"A11": ("full", "RUN-A", "2020-01-01T12:00:00", empty),
            "B11": ("full", "RUN-A", "2020-01-01T12:00:00", empty)}
    plate = octet.read_octet_export(write_export(tmp_path, spec))
    assert any("no well has a sample loaded; check the plate follows SpyCatcher, binder, "
               "SpyTag -- see PROTOCOL.md" in m for m in messages(plate, octet.STOP))
    # One empty well among loaded ones is only that well's note, as before.
    assert not any("no well has a sample loaded" in m
                   for m in messages(octet.read_octet_export(
                       write_export(tmp_path / "standard", standard_plate())), octet.STOP))


def test_a_tie_between_ladders_prefers_the_complete_one_in_any_order():
    run = object()
    complete = octet.Well("A11", kinetic_run=run, analyte="beta2m", ladder_nM=[250.0, 500.0])
    early = octet.Well("B11", kinetic_run=run, analyte="beta2m", ladder_nM=[250.0])
    for wells in ([complete, early], [early, complete]):
        assert octet._most_common_kinetics(wells) == ("beta2m", (250.0, 500.0))
    # Wells stopped early vote for the ladder they began, so more of them do
    # not make it the plate's (the whole-branch review's case).
    again = octet.Well("C11", kinetic_run=run, analyte="beta2m", ladder_nM=[250.0])
    assert octet._most_common_kinetics([complete, early, again]) == ("beta2m", (250.0, 500.0))
    # A ladder that is not a continuation still loses to the majority.
    other = octet.Well("D11", kinetic_run=run, analyte="beta2m", ladder_nM=[100.0, 200.0])
    assert octet._most_common_kinetics([other, early, again]) == ("beta2m", (250.0,))
