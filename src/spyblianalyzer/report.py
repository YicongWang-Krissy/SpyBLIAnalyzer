"""One portable report shared by the notebook and the output directory."""
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__
from .plotting import (
    _kinetic_title,
    _plot_trace,
    binder_count,
    binder_span,
    label_associations,
    processing_footer,
    screen_title,
    step_alignment,
)


def kinetic_processing(result, rows, *, detailed=False):
    """Describe only the samples shown, in processing order."""
    config = result.prepared.config
    total = len(rows)
    paired = rows.reference.ne("").sum()
    reference = (f"NTC subtracted ({paired}/{total})" if paired
                 else f"No NTC subtraction (0/{total})")
    smoothed = rows.sensor.isin(result.smoothed_samples).sum()
    if smoothed:
        method = "Quadratic Savitzky–Golay" if detailed else "SG"
        smoothing = f"{method} smoothing ({config.screening_window_points} points)"
        if smoothed < total:
            smoothing += f" on {smoothed}/{total} samples"
    else:
        smoothing = "No smoothing"
    separator = " → " if detailed else " · "
    return separator.join((step_alignment(config.inter_step_correction), reference, smoothing))


def _sample_title(row):
    name = row.sample if row.sample == row.well else f"{row.sample} · {row.well}"
    return name if row.reference else name + " · no NTC"


def plot_inputs(result):
    """Plot the actual kinetic inputs on the measured net response, one well per panel."""
    n = len(result.summary)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=(max(7, 3.5 * cols), max(3.5, 2.65 * rows)))
    fig.get_layout_engine().set(h_pad=0.14)
    for ax, row in zip(axes.flat, result.summary.itertuples(), strict=False):
        fit = result.selected[row.sensor]
        ax.set_title(_sample_title(row), fontsize=9, loc="left", pad=18)
        label_associations(ax, fit, compact=True)
        start = 0
        for phase, (t, measured) in result.observed[row.sensor].items():
            if phase == "baseline":
                continue
            signal = fit.signal[start:start + len(t)]
            start += len(t)
            if row.sensor in result.smoothed_samples:
                ax.plot(t, measured, ".", ms=1.4, color="#abb9c3")
            _plot_trace(ax, t, signal, lw=1, color="#006d71")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e0e7eb")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.remove()
    fig.suptitle(_kinetic_title("Kinetic inputs", result.prepared.analyte) + " · nM")
    fig.supxlabel("Time since first association (s)", fontsize=10)
    fig.supylabel("Response (nm)", fontsize=10)
    processing_footer(fig, kinetic_processing(result, result.summary))
    return fig


def render(figures, config=None, *, dpi=180):
    """Render once. Only primary figures also get standalone files."""
    images = {}
    for name, fig in figures.items():
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        images[name] = buffer.getvalue()
        if config and not binder_span(name):
            Path(config.output_file(f"figures/{name}")).write_bytes(images[name])
    return images


_MODEL_STYLES = {
    "standard": ("#006963", "-"),
    "YinfFrac": ("#bd4c14", "--"),
    "YinfLin": ("#615592", "-."),
    "Yinf": ("#23689e", "--"),
    "localRmax": ("#964a72", "-."),
}


def model_table(result, sensor):
    """Candidate estimates are diagnostic. Hide unresolved or unsupported values."""
    frame = result.diagnostics[result.diagnostics.sensor == sensor].copy()
    frame["candidate_KD_nM"] = frame.KD_nM.where(frame.issues == "")
    frame["RMSE_pm"] = frame.RMSE_nm * 1000
    return frame[["model", "selected", "candidate_KD_nM", "RMSE_pm", "R2", "issues"]]


def plot_models(result, sensor=None):
    """Save the full grid when drawn. Single-sensor reviews are display only."""
    rows = result.summary.set_index("sensor", drop=False)
    if sensor is not None:
        rows = rows.loc[[sensor]]
    cols = min(4, len(rows))
    height = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(height, cols, squeeze=False, layout="constrained",
                             figsize=(max(8, 4 * cols), 3.85 * height + 1.0))
    fig.get_layout_engine().set(h_pad=0.20)
    handles = {}
    fits = {(key, fit.model): fit for (key, _), fit in result.candidates.fits.items()}
    for ax, row in zip(axes.flat, rows.itertuples(), strict=False):
        fit = result.selected[row.sensor]
        label_associations(ax, fit, compact=True)
        _plot_trace(ax, fit.times, 1000 * fit.signal, color="#8595a8", lw=.85)
        handles.setdefault("Fit input", ax.lines[0])
        candidates = model_table(result, row.sensor)
        for trial in candidates.itertuples():
            if trial.issues and not trial.selected:
                continue
            curve = fits[row.sensor, trial.model]
            if curve.fit_signal is None:
                continue
            label = trial.model
            color, style = _MODEL_STYLES[label]
            if trial.issues:
                label, color, style = "Failed QC (diagnostic)", "#50445d", ":"
            _plot_trace(ax, curve.fit_times, 1000 * curve.fit_signal, color=color,
                        linestyle=style, lw=1.7)
            handles.setdefault(label, ax.lines[-1])

        ax.set_title(_sample_title(row), loc="left", fontsize=10, fontweight="medium", wrap=True, pad=18)
        status = f"{row.model} · R² {row.R2:.3f}"
        if np.isfinite(row.KD_nM):
            status += f" · KD {row.KD_nM:.3g} nM"
        elif np.isfinite(row.KD_scale_nM):
            status += f" · KD ~10^{int(np.log10(row.KD_scale_nM))} nM"
        else:
            status += " · KD withheld"
        detail = row.binding
        if "Comparable models disagree" in row.QC:
            values = candidates.candidate_KD_nM.dropna()
            detail = "Candidates (nM): " + " / ".join(f"{v:.3g}" for v in values)
        ax.set_xlabel(f"{status}\n{detail}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#dfe5ea", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    for unused in list(axes.flat)[len(rows):]:
        unused.remove()
    title = screen_title(result.prepared.analyte, "Kinetic fits by sample", binder_count(len(rows)))
    fig.legend(handles.values(), handles.keys(), loc="outside upper center",
               title=title, title_fontsize=13,
               ncol=min(len(handles), 5 if cols >= 3 else 3), frameon=False)
    fig.supylabel("Response (pm) · individual scales", fontsize=10)
    fig.supxlabel("Time from first association (s) · shaded association doses (nM)", fontsize=10)
    processing_footer(fig, kinetic_processing(result, rows))
    if sensor is None:
        config = result.prepared.config
        path = config.output_file(f"figures/{config.name}_fits_by_sample.png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


def _image(name, data):
    encoded = b64encode(data).decode("ascii")
    return f'<img alt="{escape(name)}" src="data:image/png;base64,{encoded}">'


def _panels(images):
    """Keep the paired loading views together, including inside each group."""
    groups = {}
    for name, data in images.items():
        groups.setdefault(binder_span(name), []).append(_image(name, data))
    for span, panels in groups.items():
        if span:
            yield f"<details><summary>Binders {span}</summary>"
        yield '<div class="plots">' + "".join(panels) + "</div>"
        if span:
            yield "</details>"


def _summary_table(summary):
    """One row per well. Fit precision and review advice are independent."""
    rows = []
    for row in summary.itertuples():
        kd = "—"
        if np.isfinite(row.KD_nM):
            kd = f"<strong>{row.KD_nM:.3g}</strong>"
        elif np.isfinite(row.KD_scale_nM):
            kd = f"~{row.KD_scale_nM:g}"
        status = "ok" if row.precision == "Quantitative" else "muted"
        review = escape(row.review_hint) or "—"
        if row.hint_reason:
            review = (f'<details><summary class="check">{review}</summary>'
                      f'{escape(row.hint_reason)}</details>')
        rows.append(f"""<tr><td>{escape(row.well)}</td><td>{escape(row.sample)}</td>
        <td>{escape(row.reference) or 'None'}</td><td>{row.last_net_nm * 1000:.3g}</td>
        <td>{escape(row.binding)}</td><td>{escape(row.model)}</td><td>{kd}</td>
        <td class="{status}">{escape(row.precision)}</td><td>{review}</td></tr>""")
    return """<div class="scroll"><table><thead><tr>
    <th>Well</th><th>Binder</th><th>Ref</th><th>Last net (pm)</th><th>Response</th>
    <th>Model</th><th>K<sub>D</sub> (nM)</th><th>Fit QC</th><th>Review</th>
    </tr></thead><tbody>""" + "".join(rows) + "</tbody></table></div>"


def _settings_used(prepared):
    """Use the analysed values, even when the source YAML has changed."""
    config = prepared.config
    changes = getattr(config, "_setting_changes", None)
    source = "New settings" if changes is not None else "Python"
    windows = config.inter_step_transient_windows_s if config.inter_step_correction == "full" else None
    values = {
        "SpyBLIAnalyzer version": __version__,
        "Settings source": Path(config.yaml_path).name if config.yaml_path else source,
        "Changed this run": ", ".join(changes) if changes else None,
        "Analyte": prepared.analyte,
        "Analyte MW (kDa)": config.analyte_mw_kDa,
        "Binder": config.binder if isinstance(config.binder, str) else None,
        "Binder MW (kDa)": config.binder_mw_kDa[0] if config.binder_mw_kDa else None,
        "Baseline step": config.baseline_index,
        "Loading step": config.loading_index,
        "Step alignment": config.inter_step_correction,
        "Local blank windows (s)": windows or None,
        "Kinetic filter": (f"Quadratic SG, {config.screening_window_points} points if available"
                           if config.screening_smoothing else "off"),
        "Initial ka and kd": config.kass_kdiss_guess,
        "Initial Rmax (nm)": config.Rmax_guess if config.Rmax_guess is not None else "From each trace",
    }
    return pd.DataFrame([(key, str(value)) for key, value in values.items() if value is not None],
                        columns=["Setting", "Value"])


def write_report(result, final_images, *, destination=None):
    prepared = result.prepared
    config = prepared.config
    output = Path(config.output_path)
    summary = result.summary
    title = escape(_kinetic_title(config.name, prepared.analyte))
    source = escape(Path(config.octet_export or config.time_interpolated_file).name)
    ladder = ", ".join(f"{c:g}" for c in prepared.ladder_nM)
    processing = kinetic_processing(result, summary, detailed=True)
    html = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{title} | SpyBLI</title>
    <style>
    .spybli{{font:15px/1.5 system-ui,sans-serif;color:#162f42;background:white;padding:18px;
    max-width:1280px;margin:auto}} .spybli h2{{margin:24px 0 8px;color:#126962}}
    .spybli .scroll{{overflow-x:auto}} .spybli table{{font-size:13px;border-collapse:collapse;width:100%}}
    .spybli td,.spybli th{{text-align:left;padding:7px;border-bottom:1px solid #d6e2e8}}
    .spybli th{{background:#e6f1f0;color:#163348;font-weight:500}}
    .spybli .plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,490px),1fr));gap:12px}}
    .spybli img{{width:100%;min-width:0}} .spybli details{{margin:12px 0}}
    .spybli summary{{cursor:pointer;font-weight:500}} .spybli td details{{margin:0}}
    .spybli .ok{{color:#00644f}} .spybli .check{{color:#924000;font-weight:400}}
    .spybli .muted,.spybli p{{color:#506475}} .spybli p{{font-size:14px}}
    </style><article class="spybli"><h1>{title}</h1>
    <p>{source} · {len(summary)} samples · {len(prepared.runs)} acquisitions · {ladder} nM
    · {int(summary.review.sum())} flagged by QC</p>
    <p><strong>Kinetic fit inputs</strong> · {escape(processing)}</p>"""]

    details = []
    if config.inter_step_correction == "full":
        offsets = prepared.step_corrections
        skipped = sum(row["status"] == "skipped" for row in offsets)
        matched = sum(row.get("transient_status") == "corrected" for row in offsets)
        details.append("Each eligible step is shifted so its first reading matches the mean of the previous three. "
                       f"Across all runs, {len(offsets) - skipped} sensor boundaries were aligned and {skipped} skipped.")
        if matched:
            details.append(f"Local blank correction used {matched} windows in the corrected overviews. "
                           "Full-trace NTC subtraction uses the traces before local correction.")
    if result.smoothed_samples:
        details.append("SG smoothing skips baselines and segments shorter than the window. "
                       "It never crosses gaps.")
    elif config.screening_smoothing:
        details.append(f"No continuous kinetic segment reached the {config.screening_window_points}-point SG window.")
    if details:
        html.append('<p class="muted">' + " ".join(details) + "</p>")

    def table(frame):
        html.append('<div class="scroll">' + frame.to_html(
            index=False, border=0, na_rep="–", float_format=lambda x: f"{x:.3g}") + "</div>")

    html.append("<details><summary>Settings used</summary>")
    table(_settings_used(prepared))
    html.append("</details>")

    if prepared.dropped:
        html.append("<p>Excluded: " + escape(", ".join(prepared.dropped)) + "</p>")
    unpaired = summary.loc[summary.reference == "", "well"]
    if len(unpaired):
        html.append(f"<p>No NTC subtraction for {escape(', '.join(unpaired))}.</p>")
    html.append("<h2>Final traces</h2>")
    html.append("<p>Check the y-axis when comparing groups. Weak responses may use a smaller scale.</p>")
    html.extend(_panels(final_images))
    html.append("<h2>Screening results</h2>")
    html.append(_summary_table(summary))
    html.append('<p><span class="ok">Quantitative</span> · ~ order of magnitude · — no quantitative estimate. '
                '<span class="check">Review</span> suggestions expand for details. '
                'Net response alone does not establish specificity.</p>')

    comparisons = []
    for row in summary.itertuples():
        if row.KD_model_fold > 1 and row.binding == "Net response detected":
            candidates = model_table(result, row.sensor).dropna(subset=["candidate_KD_nM"])
            comparisons.append(candidates.assign(well=row.well, fold=row.KD_model_fold))
    if comparisons:
        html.append("<details><summary>Model sensitivity · diagnostic estimates</summary>"
                    "<p>Compare supported fits to the same trace. Only the screening table reports final KD.</p>")
        table(pd.concat(comparisons)[["well", "model", "selected", "candidate_KD_nM", "RMSE_pm", "R2", "fold"]])
        html.append("</details>")

    if result.loading is not None:
        html.append("<h2>Loading and occupancy</h2>")
        html.append("<p>Loading and occupancy use the last 30 s of unshifted baseline windows. "
                    "Dashed fits are diagnostic only.</p>")
        html.extend(_panels(result.loading_images))
        html.append("<details><summary>Loading measurements</summary>")
        loading = result.loading.copy()
        loading["binder"] = loading["sample"].map(prepared.plot_labels)
        table(loading[["well", "binder", "delta_SpyCatcher_nm", "delta_binder_ntc_corrected_nm",
                       "occupancy", "k_half_per_s", "state"]])
        html.append("<p>Dashed fits start at the first shared measurement.</p></details>")

    html.append("<details><summary>Fit selection and QC</summary>")
    table(summary[["well", "reference_source", "background_nm", "RMSE_nm", "KD_rel_SE",
                   "selection", "evidence", "QC"]])
    plausibility = output / "diagnostics/rmax_plausibility.csv"
    if plausibility.exists():
        limits = pd.read_csv(plausibility, keep_default_na=False, dtype={"sample": str})
        flagged = limits[limits["flag"] != ""]
        if len(flagged):
            html.append("<p>Capacity flags depend on assumed masses and retained binder.</p>")
            table(flagged[["sample", "Rmax_nm", "E_nm", "r", "flag"]])
    html.append("<p>Background reflects noise and drift. Relative SE describes fit precision within this run. "
                "See diagnostics/kinetic_model_comparison.csv for individual trials.</p></details>")
    html.append("<details><summary>Kinetic inputs by well</summary>")
    html.extend(_panels(render({"screening_inputs.png": plot_inputs(result)}, dpi=125)))
    guide = "Shading marks association. Solid lines show the fit inputs."
    if result.smoothed_samples:
        guide += " Grey points show the measurements before smoothing."
    html.append(f"<p>{guide}</p></details>")
    html.append("<details><summary>Experiment overview</summary>")
    for name, data in result.overviews.items():
        html.extend(_panels({name: data}))
    html.append("</details></article></html>")
    path = Path(destination) if destination is not None else output / "report.html"
    path.write_text("\n".join(html), encoding="utf-8")
    return path
