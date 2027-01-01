"""Resolve user-facing well positions or sample names without guessing."""

from collections.abc import Mapping


def check_selectors(selectors, field):
    if selectors is not None and (
        not isinstance(selectors, list)
        or any(not isinstance(value, str) or not value.strip() for value in selectors)
    ):
        raise TypeError(f"{field} must be a list of non-empty well positions or sample names")


def resolve_wells(selectors, well_to_sample: Mapping[str, str], field, allow_unknown=False):
    check_selectors(selectors, field)
    resolved = []
    for selector in selectors:
        matches = [well for well, sample in well_to_sample.items()
                   if selector == well or selector == sample]
        if not matches:
            if allow_unknown:
                resolved.append(selector)
                continue
            raise ValueError(
                f"{field}: {selector!r} is not a well position or sample name under sensors: "
                f"or in the export. Available wells and samples: {dict(well_to_sample)!r}")
        if len(matches) != 1:
            raise ValueError(
                f"{field}: {selector!r} is ambiguous; it matches wells {matches}. "
                "Use a unique well position (plate/position for multiple plates), "
                "or rename the samples with sensors:.")
        if matches[0] in resolved:
            raise ValueError(f"{field}: {selector!r} selects the same well twice: {matches[0]}")
        resolved.append(matches[0])
    return resolved


def resolve_samples(selectors, well_to_sample, field, allow_unknown=False):
    return [well_to_sample.get(well, well)
            for well in resolve_wells(selectors, well_to_sample, field, allow_unknown)]
