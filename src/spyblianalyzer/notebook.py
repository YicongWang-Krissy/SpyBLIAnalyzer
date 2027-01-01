"""Notebook input and persistence. Screening owns all analysis decisions."""
import os
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import matplotlib.pyplot as plt
import yaml

from . import octet, screening
from .config import ExperimentConfig


class Experiment:
    """Inspect a source before asking for the selected analyte's mass."""

    def __init__(self, source):
        self.path = Path(source).expanduser().absolute()
        self.yaml = self.path.is_file() and self.path.suffix.lower() in (".yaml", ".yml")
        self.base = (ExperimentConfig.from_yaml(self.path) if self.yaml else
                     ExperimentConfig(name=self.path.stem, octet_export=str(self.path)))
        export = self.base.octet_export_path
        self.analytes = octet.list_analytes(export) if export else []

    def settings(self, analyte=None, **overrides):
        """Blank fields inherit values. False, zero and empty lists are explicit."""
        if self.yaml:
            # Rerunning the settings cell should pick up a previous write-back.
            self.base = ExperimentConfig.from_yaml(self.path)
        base = self.base
        target = analyte or base.analyte
        if base.octet_export:
            if target is None and len(self.analytes) == 1:
                target = self.analytes[0]
            if target not in self.analytes:
                raise ValueError(f"Choose one analyte from {self.analytes} before setting its MW.")
            if base.analyte and target != base.analyte:
                raise ValueError(f"This YAML is for {base.analyte}. Open the export to switch analytes.")
        folder = "analyte-" + quote(target, safe="") if base.octet_export else ""
        if self.yaml:
            out = Path(base.resolve(base.output_dir)).absolute()
            if out.name != folder and out.name != "screen":
                out = out / "screen"
            if folder and out.name != folder:
                out = out / folder
            if len(self.analytes) > 1 and not base.analyte:
                # An unlabelled mass in a multi-target template is ambiguous.
                base = base.updated(analyte_mw_kDa=None)
        else:
            out = self.path.with_name(self.path.name + "_analysis") / folder
            saved = out / "screen_settings.yaml"
            if saved.exists():
                base = ExperimentConfig.from_yaml(saved).updated(octet_export=str(self.path))

        changes = {key: value for key, value in overrides.items() if value is not None}
        config = base.updated(analyte=target, output_dir=str(out), champion_combos={},
                              reference_assignments=None, reference_sources={}, reference_origins={},
                              **changes)
        if missing := config.missing_molecular_weights():
            raise ValueError(f"{target}: {missing}")
        if analyte is not None:
            changes["analyte"] = analyte
        config._setting_changes = {k: v for k, v in changes.items() if v != getattr(base, k)}
        return config


def settings_path(config):
    """The user's YAML, or the shared settings for this export and analyte."""
    return Path(config.yaml_path) if config.yaml_path else Path(config.output_dir) / "screen_settings.yaml"


def _bundled_example(path):
    path = path.resolve()
    root = path.parent.parent.parent
    example = root / "examples/Nb24_vs_b2m/experiment.yaml"
    return ((root / "src/spyblianalyzer").is_dir() and example.is_file()
            and path.is_file() and path.samefile(example))


def preview(config, *, overwrite_yaml=False):
    """Show the source, effective changes and destination before fitting."""
    path = settings_path(config)
    changes = getattr(config, "_setting_changes", {})
    source = f"Loaded from {path}" if config.yaml_path else f"New settings at {path}"
    action = "This run only"
    if not config.yaml_path:
        action = "Create on success"
    elif overwrite_yaml:
        action = ("This run only. Copy the bundled example to save edits."
                  if _bundled_example(path) else "Update on success")
    target = config.analyte or config.name
    if config.analyte_mw_kDa:
        target += f" ({config.analyte_mw_kDa:g} kDa)"
    if config.binder:
        binder = config.binder if isinstance(config.binder, str) else f"{config.binder:g} kDa"
        target += f" · binder {binder}"
    smoothing = f"SG {config.screening_window_points} points" if config.screening_smoothing else "off"
    values = ", ".join(changes) or "none"
    return (f"{source}\n{target} · steps {config.inter_step_correction} · smoothing {smoothing}\n"
            f"Changes: {values} · {action}\nResults: {config.output_path}")


def _edit_settings(text, changes):
    """Replace just the selected values, keeping comments and relative paths."""
    original = yaml.safe_load(text)
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    added = {k: v for k, v in changes.items() if k not in original}
    if added:
        if root.flow_style:
            return yaml.safe_dump(original | changes, sort_keys=False)
        end = root.end_mark.index
        text = text[:end].rstrip() + "\n" + yaml.safe_dump(added, sort_keys=False) + text[end:]
    # Work backwards so replacement lengths never shift the remaining marks.
    for key, node in reversed(root.value):
        if key.value in changes:
            start = node.start_mark.index
            end = start + len(text[start:node.end_mark.index].rstrip())
            value = yaml.safe_dump(changes[key.value], default_flow_style=True).removesuffix("...\n")
            space = " " if start == end else ""
            text = text[:start] + space + value.rstrip() + text[end:]
    if yaml.safe_load(text) != original | changes:
        raise ValueError("Cannot update only the selected settings. Edit the YAML directly.")
    return text


def _save_settings(config, overwrite_yaml):
    path = settings_path(config).resolve()
    changes = getattr(config, "_setting_changes", {})
    if path.exists() or config.yaml_path:
        if not overwrite_yaml:
            return
        if _bundled_example(path):
            print("Bundled example unchanged. Copy it to save edits.")
            return
        if not changes:
            return
        text = _edit_settings(path.read_text(encoding="utf-8"), changes)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(name=config.name, octet_export=os.path.relpath(config.octet_export_path, path.parent),
                    output_dir=".", analyte=config.analyte, binder=config.binder,
                    analyte_mw_kDa=config.analyte_mw_kDa,
                    inter_step_correction=config.inter_step_correction,
                    screening_smoothing=config.screening_smoothing,
                    screening_window_points=config.screening_window_points)
        text = yaml.safe_dump(data | changes, sort_keys=False)

    stream = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        ExperimentConfig.from_yaml(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print("Saved settings:", path)


def save_review(result):
    """Save reviewed choices only on request, relative to the review file."""
    config = result.review_config()
    path = Path(config.resolve(config.output_dir)) / "reviewed.yaml"
    files = {field: os.path.relpath(config.resolve(value), path.parent)
             for field in ("octet_export", "time_interpolated_file", "assay_step_file")
             if (value := getattr(config, field))}
    config.updated(**files, output_dir=".").to_yaml(path)
    return path


def analyse(config, *, overwrite_yaml=False, show_verdict=True, **overrides):
    """Run one analysis. Only successful ordinary runs can save settings."""
    def finish():
        if notes:
            with open(config.output_file("diagnostics/analysis.log"), "a") as stream:
                for note in notes:
                    print(note.message, file=stream)
        if not overrides and hasattr(config, "_setting_changes"):
            _save_settings(config, overwrite_yaml)

    before = set(plt.get_fignums())
    try:
        with warnings.catch_warnings(record=True) as notes:
            result = screening.run(config, show_verdict=show_verdict, on_success=finish, **overrides)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    print("Report:", Path(config.output_path) / "report.html")
    return result
