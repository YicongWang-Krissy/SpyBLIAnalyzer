"""Review and save per-sensor references for one FRD analyte."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import octet
from .config import ExperimentConfig
from .selection import resolve_wells


def binder_location(well):
    """Reagent well used to load the binder, not the sensor tray position."""
    if well.loading_run is None or well.loading_index is None:
        return ""
    return well.loading_run.file(well.name).steps[well.loading_index].location


def _position(well):
    match = re.fullmatch(r"p(\d+)([A-Za-z]+)(\d+)", binder_location(well))
    return ((int(match[1]), int(match[3]), match[2].upper()) if match else None)


def compatible(sample, reference):
    """Same plate, analyte, concentrations and kinetic step types; times may differ."""
    if (sample.kinetic_run is None or reference.kinetic_run is None
            or sample.kinetic_run.plate != reference.kinetic_run.plate
            or sample.analyte != reference.analyte
            or len(sample.ladder_nM) != len(reference.ladder_nM)
            or None in sample.ladder_nM or None in reference.ladder_nM):
        return False
    return (np.allclose(sample.ladder_nM, reference.ladder_nM, rtol=1e-9, atol=0)
            and [kind for kind, _ in octet._fitted_steps(sample)]
            == [kind for kind, _ in octet._fitted_steps(reference)])


def _eligible(wells):
    return [w for w in wells.values() if w.role == "sample" and w.kinetic_run is not None]


def _resolve_assignments(wells, assignments):
    labels = {w.name: w.display_name or w.sample for w in wells.values() if w.sample}
    resolved = {}
    for sample, reference in assignments.items():
        sensor = resolve_wells([sample], labels, "reference_assignments")[0]
        if sensor in resolved:
            raise ValueError(f"reference_assignments: {sensor} is assigned twice")
        resolved[sensor] = (None if reference is None else
                            resolve_wells([reference], labels, "reference_assignments")[0])
    return resolved


def apply_assignments(wells, assignments):
    """Validate confirmed choices and build the map consumed by the workflow."""
    if assignments is None:
        return {}  # Inventory only: unassigned is not permission to skip subtraction.
    assignments = _resolve_assignments(wells, assignments)
    samples = _eligible(wells)
    missing = {w.name for w in samples} - assignments.keys()
    extra = assignments.keys() - {w.name for w in samples}
    if missing or extra:
        raise ValueError(f"Confirm every eligible sample's reference. Missing: {sorted(missing)}; "
                         f"not eligible: {sorted(extra)}. Use None explicitly for no subtraction.")
    result = {}
    for sample in samples:
        chosen = assignments[sample.name]
        if chosen is None:
            continue
        reference = wells[chosen]
        if reference.role != "reference" or not compatible(sample, reference):
            raise ValueError(f"{chosen} is not a compatible NTC for {sample.name}. "
                             "Set reference roles with references, then review again.")
        result[sample.name] = chosen
    for reference in wells.values():
        if reference.role != "reference":
            continue
        if any(compatible(sample, reference) for sample in samples):
            result[reference.name] = reference.name
        else:
            reference.role = octet.UNUSED_REFERENCE
    return result


def source_identity(well):
    """Metadata sufficient to detect reused sensor IDs after an export is replaced."""
    def run_identity(run):
        return None if run is None else {
            "plate": run.plate, "run_id": run.run_id, "start": run.start}

    return {
        "sensor": well.name, "sample": well.display_name or well.sample,
        "binder_well": binder_location(well), "analyte": well.analyte,
        "ladder_nM": well.ladder_nM,
        "loading": run_identity(well.loading_run),
        "kinetic": run_identity(well.kinetic_run),
    }


def validate_sources(config, plate):
    if not config.reference_sources:
        return
    for sensor, recorded in config.reference_sources.items():
        if sensor not in plate.wells or source_identity(plate.wells[sensor]) != recorded:
            raise ValueError(f"Saved reference source {sensor} changed. "
                             "Clear reference_assignments and reference_sources, then review again.")


def no_reference_status(config, sensor):
    """Only an explicit opt-out confirms that subtraction was intentionally skipped."""
    origin = config.reference_origins.get(sensor)
    if origin in ("Unmatched", "Saved (unmatched)"):
        return "not reference-subtracted (unmatched)"
    if origin == "Saved":
        return "not reference-subtracted (saved, confirmation unknown)"
    return "not reference-subtracted (confirmed)"


def table_config(config, plate):
    """Use resolved sensor IDs in tables, keeping the user's names in the sweep fingerprint."""
    if plate is None or config.reference_assignments is None:
        return config
    assignments = {w.name: plate.reference_of.get(w.name) for w in _eligible(plate.wells)}
    if assignments == config.reference_assignments and config.reference_sources:
        return config
    return config.updated(reference_assignments=assignments,
                          reference_sources={s: source_identity(w) for s, w in plate.wells.items()})


def _time_distance(sample, reference):
    try:
        return abs((datetime.fromisoformat(sample.kinetic_run.start)
                    - datetime.fromisoformat(reference.kinetic_run.start)).total_seconds())
    except ValueError:
        return float("inf")


def _suggest(sample, candidates):
    usable = [ref for ref in candidates if compatible(sample, ref)]
    position = _position(sample)
    same_column = [ref for ref in usable if position is not None and _position(ref) is not None
                   and _position(ref)[:2] == position[:2]]
    if same_column:
        chosen = min(same_column, key=lambda ref: (
            ref.kinetic_run is not sample.kinetic_run, _time_distance(sample, ref),
            _position(ref), ref.name))
        return chosen.name, "same binder column; same batch, then nearest time"
    located = [ref for ref in usable if _position(ref) is not None]
    if located:
        chosen = min(located, key=lambda ref: (_position(ref), ref.name))
        return chosen.name, "leftmost compatible NTC, then topmost"
    return None, "unassigned: choose a compatible NTC or explicitly enter None"


@dataclass
class ReferenceReview:
    config: ExperimentConfig
    plate: octet.OctetPlate
    assignments: dict[str, str | None]
    table: pd.DataFrame
    candidates: pd.DataFrame


def review_references(config: ExperimentConfig, *, _parsed=None) -> ReferenceReview:
    """Show suggestions without fitting, writing files, or accepting missing references."""
    if config.octet_export is None:
        raise ValueError("Reference review uses FRD input (octet_export)")
    if _parsed is None:
        _parsed = octet._read_files(config.octet_export_path)
    options = octet._analyte_names(*_parsed)
    analyte = config.analyte
    if analyte is None:
        if len(options) != 1:
            raise ValueError(f"Choose one analyte from {options} and set analyte in the config")
        analyte = options[0]
    config = config.updated(analyte=analyte)
    plate = octet.read_octet_export(config.octet_export_path, sensors=config.sensors,
                                   references=config.references, analyte=analyte, _parsed=_parsed)
    plate.raise_if_stopped()
    validate_sources(config, plate)
    candidates = [w for w in plate.wells.values() if w.role == "reference"]
    samples = _eligible(plate.wells)
    saved = config.reference_assignments
    if saved is not None:
        saved = _resolve_assignments(plate.wells, saved)
        apply_assignments(plate.wells, saved)
    assignments, rows = {}, []
    for sample in samples:
        if saved is None:
            reference, reason = _suggest(sample, candidates)
            if reference is not None:
                assignments[sample.name] = reference
        else:
            reference = saved[sample.name]
            assignments[sample.name] = reference
            reason = "saved assignment" if reference is not None else no_reference_status(config, sample.name)
        rows.append({
            "sensor": sample.name, "sample": sample.display_name,
            "binder_well": binder_location(sample), "batch": sample.kinetic_run.label,
            "recommended_ntc": reference,
            "compatible_ntcs": [ref.name for ref in candidates if compatible(sample, ref)],
            "reason": reason,
        })
    candidate_rows = [{
        "sensor": ref.name, "sample": ref.display_name, "binder_well": binder_location(ref),
        "batch": ref.kinetic_run.label, "analyte": ref.analyte, "ladder_nM": ref.ladder_nM,
    } for ref in candidates if ref.kinetic_run is not None]
    return ReferenceReview(config, plate, assignments, pd.DataFrame(rows),
                           pd.DataFrame(candidate_rows, columns=[
                               "sensor", "sample", "binder_well", "batch", "analyte", "ladder_nM"]))


def assigned_config(review: ReferenceReview, overrides: dict, *, screen=False) -> ExperimentConfig:
    """Resolve and validate assignments in memory, without overwriting the input."""
    config, plate = review.config, review.plate
    if not isinstance(overrides, dict):
        raise TypeError("overrides: use a dict or {} to accept suggestions")
    overrides = config.updated(reference_assignments=overrides).reference_assignments
    manual = _resolve_assignments(plate.wells, overrides)
    assignments = {**review.assignments, **manual}
    origins = {sensor: "Automatic" for sensor in review.assignments}
    if config.reference_assignments is not None:
        for sensor in review.assignments:
            origin = config.reference_origins.get(sensor, "Saved")
            origins[sensor] = origin if origin.startswith("Saved") else f"Saved ({origin.lower()})"
    origins.update(dict.fromkeys(manual, "Manual"))
    if screen:
        # Manual confirmation requires a complete map. The screen can show unmatched traces.
        for well in _eligible(plate.wells):
            sensor = well.name
            if sensor not in assignments:
                assignments[sensor] = None
                origins[sensor] = "Unmatched"
    apply_assignments(plate.wells, assignments)
    sources = set(assignments) | {value for value in assignments.values() if value is not None}
    return config.updated(
        references=config.references if screen else [
            w.name for w in plate.wells.values() if w.role in ("reference", octet.UNUSED_REFERENCE)],
        reference_assignments=assignments,
        reference_origins=origins,
        reference_sources={sensor: source_identity(plate.wells[sensor]) for sensor in sorted(sources)})


def confirm_references(review: ReferenceReview, overrides: dict, path=None) -> ExperimentConfig:
    """Accept the suggestions plus overrides, then save one analyte's complete choices."""
    config = assigned_config(review, overrides)
    # Keep the existing fields; add defaults only when the user changed them.
    original_path = getattr(config, "_yaml_path", None)
    data = yaml.safe_load(Path(original_path).read_text()) if original_path else {}
    data.pop("inter_step_sharp_jump_threshold_nm", None)
    original = ExperimentConfig.from_dict(data) if data else None
    original_values = asdict(original) if original is not None else {}
    for key, value in asdict(config).items():
        if key in data or value != original_values.get(key):
            data[key] = value
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", config.analyte).strip("._") or "analyte"
    path = Path(path or (Path(original_path).with_name(f"{slug}.yaml") if original_path
                         else Path(f"{slug}.yaml"))).resolve()
    if (original is None or original.reference_assignments is None
            or original.analyte != config.analyte):
        data["output_dir"] = os.path.join(config.output_dir, slug)
        # Pipelines from another analyte must be chosen again for these sensors.
        data["champion_combos"] = {}
    for key in ("octet_export", "time_interpolated_file", "assay_step_file", "output_dir"):
        if data.get(key):
            data[key] = os.path.relpath(config.resolve(data[key]), path.parent)
    if path.exists() and str(path) != original_path:
        raise ValueError(f"{path} already exists. Load that YAML to reuse or edit its assignments.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return ExperimentConfig.from_yaml(str(path))
