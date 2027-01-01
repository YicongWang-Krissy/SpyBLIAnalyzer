"""One matched input per sensor. Screening labels are review aids, not a detection limit."""
import re
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import analysis, octet, phases, references, workflow
from .config import pipeline_to_entry
from .fitting import diagnostic_dissociation_constant_error_with_covariance
from .sweep import POOR_FIT_R2, Pipeline, SweepResult

# Provisional triage rules, fixed before the plate comparison. A sustained
# response matters more than a spike or a high score on a nearly flat trace.
BACKGROUND_MULTIPLE = 3.0
MIN_RMSE_GAIN = 0.10
DETECTED = "Net response detected"
WEAK = "Possible binding"
UNCLEAR = "Inconclusive"
NEGATIVE = "Not detected in range"


@dataclass
class Screen:
    prepared: workflow.PreparedExperiment
    summary: pd.DataFrame
    candidates: SweepResult
    selected: dict
    diagnostics: pd.DataFrame
    observed: dict[str, phases.PhaseSeries]
    final_fits: dict | None = None
    overviews: dict[str, bytes] = field(default_factory=dict)
    loading_images: dict[str, bytes] = field(default_factory=dict)
    loading: pd.DataFrame | None = None
    smoothed_samples: set[str] = field(default_factory=set)

    def review_config(self):
        """Keep reviewed models when resaving a review with a single edit."""
        combos = {row.sensor: pipeline_to_entry(_pipeline(row.reference, row.model))
                  for row in self.summary.itertuples() if row.selection.startswith(("Manual", "Saved"))}
        return self.prepared.config.updated(champion_combos=combos)


def _pipeline(reference, model="standard"):
    return Pipeline(model=model, align_on_smoothed=False, association_begins_at_zero=False,
                    subtract_reference=bool(reference))


def _net_series(prepared, sample, ref):
    """Subtract one matched reference before smoothing, bypassing short blank corrections."""
    traces = prepared.sensors
    if ref and prepared.reference_inputs is not None:
        traces = prepared.reference_inputs[0]
    series = phases.subtract_reference(traces[sample], traces[ref]) if ref else traces[sample]
    return phases.align(series, association_start_time_to_zero=True, all_merged=False,
                        association_begins_at_zero=False)


def _trend(series, config):
    """Return the input itself when no continuous segment was long enough to smooth."""
    if not config.screening_smoothing:
        return series
    window = config.screening_window_points
    trend = series
    for name, (t, y) in series.items():
        if name == "baseline" or len(t) < window:
            continue
        dt = np.diff(t)
        valid = np.isfinite(t) & np.isfinite(y)
        breaks = (~valid[:-1] | ~valid[1:] | (dt > 1.5 * np.nanmedian(dt)) | (dt <= 0))
        out = y.copy()
        for segment in np.split(out, np.flatnonzero(breaks) + 1):
            if segment.size >= window:
                if trend is series:
                    trend = series.copy()
                segment[:] = phases.smooth(segment, window, polyorder=2)
                trend[name] = (t, out)
    return trend


def _median(values):
    measured = np.asarray(values)[np.isfinite(values)]
    return float(np.median(measured)) if measured.size else np.nan


def response_evidence(series, retained, uncertainty, has_reference):
    """Use late phase medians and paired baseline scatter; keep high-dose leads."""
    t, y = series["baseline"]
    tail = y[t >= t[-1] - 30]
    center = _median(tail)
    halves = np.array_split(tail, 2)
    scatter = 1.4826 * _median(np.abs(tail - center))
    drift = abs(_median(halves[1]) - _median(halves[0]))
    background = max(BACKGROUND_MULTIPLE * scatter, drift, np.finfo(float).eps)
    levels, rises, growth, returns = [], [], [], []
    previous = center
    for name, (t, y) in series.items():
        if name == "baseline":
            continue
        late = _median(y[t >= t[-1] - min(10, (t[-1] - t[0]) / 3)])
        if name.startswith("association"):
            levels.append(late - center)
            rises.append(late - previous)
            # A constant step offset alone cannot establish binding.
            early = _median(y[t <= t[0] + (t[-1] - t[0]) / 3])
            growth.append(late - early)
        else:
            returns.append(late - center)
        previous = late
    levels, rises = np.array(levels), np.array(rises)
    usable = np.isfinite(levels) & np.isfinite(rises)
    peak = float(max(levels[usable])) if usable.any() else np.nan
    metrics = dict(peak_net_nm=peak, last_net_nm=levels[-1], background_nm=background,
                   association_nm=levels.tolist(), dissociation_nm=returns)
    if not np.isfinite(center + drift) or not usable.any():
        return UNCLEAR, "Missing baseline or association coverage", metrics
    if not has_reference:
        return UNCLEAR, "No matched reference; inspect unsubtracted trace", metrics
    if not np.isfinite(retained + uncertainty) or retained <= BACKGROUND_MULTIPLE * uncertainty:
        return UNCLEAR, "Insufficient evidence of retained binder", metrics
    strong = (levels > background) & (rises > background)
    # An early saturated series can stay above background without another rise.
    sustained = (levels > background) & usable
    if (strong & (np.asarray(growth) > scatter)).any() and sustained.sum() >= 2:
        reason = "Net growth and elevated levels at multiple doses"
        if np.any(levels < -background):
            reason = "Mixed positive and negative levels. Check subtraction and drift"
        return DETECTED, reason, metrics
    possible = (levels > scatter) & (rises > scatter) & usable
    if possible.any() or strong.any():
        reason = ("Weak response at highest dose only" if possible[-1] and possible.sum() == 1
                  else "Limited response above baseline scatter")
        return WEAK, reason, metrics
    if not usable.all():
        return UNCLEAR, "Incomplete phase coverage", metrics
    if np.min(levels) < -background:
        return UNCLEAR, "Negative response; check background subtraction", metrics
    return NEGATIVE, "No sustained net rise in tested range", metrics


def _review_hint(binding, evidence, metrics, quantitative, concerns):
    """Suggest what to inspect without changing evidence, review flags or KD."""
    if evidence == "Insufficient evidence of retained binder":
        return "Check loading", "Retained binder is uncertain"
    if binding == UNCLEAR:
        if evidence.startswith("Negative"):
            return "Check background", evidence
        return "Review", evidence

    level = np.asarray(metrics["association_nm"])
    wash = np.asarray(metrics["dissociation_nm"])
    background = metrics["background_nm"]
    if np.any(level < -background):
        return "Check background", "Negative late response"
    if len(wash) != len(level) or not np.isfinite(level + wash).all():
        return "Review", "Incomplete dose or buffer coverage"

    # A high endpoint can also arise when the signal keeps rising in buffer.
    if wash.size and wash[-1] < -background:
        return "Check background", "Final buffer response falls below background"
    if wash.size and wash[-1] - level[-1] > background:
        return "Check background", "Signal keeps rising in the final buffer step"
    if len(wash) >= 2 and np.all(wash > level) and np.any(wash - level > background):
        return "Check background", "Signal rises in every buffer step"
    if concerns:
        return "Review models", concerns[0]
    if quantitative or binding == NEGATIVE:
        return "", ""
    rise = level - np.r_[0., wash[:-1]]
    reversible = (rise > 0) & (wash < level)
    above = (level > background) & (rise > background)
    if (above & reversible).any() and (reversible.sum() >= 2 or (reversible[-1] and above[-1])):
        return "Priority candidate", "Rise above background followed by a fall in buffer"
    return "Review", evidence


def _fit_candidates(series, ladder, config, sample, models, rmax):
    """Try a second start for YinfFrac and YinfLin when the standard fit is usable."""
    def fit(model, start=None):
        return analysis.fit_concentration_series(
            series, ladder, model=model, label=sample, initial_parameters=start,
            kass_kdiss_guess=config.kass_kdiss_guess, Rmax_guess=rmax)

    standard = fit("standard")
    yield standard, {}
    ka, kd, capacity = standard.result.parameters
    for model in models:
        if model == "standard":
            continue
        trial = fit(model)
        starts = dict(default_KD_nM=trial.KD * 1e9, default_RMSE_nm=trial.result.RMSE)
        if standard.converged and min(ka, kd, capacity) > 0 and model in ("YinfFrac", "YinfLin"):
            if model == "YinfFrac":
                start = [ka, kd, capacity, 0.05]
            else:
                # The model uses molar concentrations. Scale the slope so m*C
                # starts at 1% of capacity at the top dose, in response units.
                start = [ka, kd, .01 * capacity / (max(ladder) * 1e-9), 0., capacity]
            warm = fit(model, start)
            starts.update(warm_KD_nM=warm.KD * 1e9, warm_RMSE_nm=warm.result.RMSE)
            if warm.converged and (not trial.converged or warm.result.RMSE < trial.result.RMSE):
                trial = warm
        yield trial, starts


def _assess(fit):
    r = fit.result
    error = diagnostic_dissociation_constant_error_with_covariance(
        fit.kass, fit.kdiss, r.covariance)
    rel = error / fit.KD if error is not None and fit.KD > 0 else np.nan
    conc = np.asarray(fit.concentrations_nM)
    model, _, _ = analysis._build_model(fit.model, conc * 1e-9, conc, fit.phase_breaks,
                                        (fit.kass, fit.kdiss), 0)
    residual = fit.signal - model(fit.times, r.parameters)
    phase_ends = np.searchsorted(fit.times, fit.phase_breaks[:-1], side="right")
    bias = [abs(_median(segment)) for segment in np.split(residual, phase_ends)]
    diss_bias = _median(bias[1::2])
    issues = []
    if not fit.converged:
        issues.append("Solver did not converge")
    if not np.isfinite(r.R2) or r.R2 < POOR_FIT_R2:
        issues.append("Poor trace fit")
    if fit.unidentifiable_parameters:
        issues.append("Unresolved " + ", ".join(fit.unidentifiable_parameters))
    if min(fit.kass, fit.kdiss) <= 0 or not np.isfinite(rel) or rel >= analysis.KD_NOT_DETERMINED_ERROR:
        issues.append("KD uncertainty too large or missing")
    if fit.model == "YinfFrac" and not 0 <= r.parameters[-1] <= .95:
        issues.append("Fraction exceeds published range")
    return dict(model=fit.model, ka_M_s=fit.kass, kd_s=fit.kdiss,
                fitted_parameters=dict(zip(r.parameter_names, map(float, r.parameters), strict=True)),
                phase_median_abs_bias_nm=bias, R2=r.R2, RMSE_nm=r.RMSE, diss_bias_nm=diss_bias,
                KD_nM=fit.KD * 1e9, KD_rel_SE=rel, independent_rel_SE=fit.KD_relative_error,
                issues="; ".join(issues))


def _choose(stats, override):
    base = stats["standard"]
    for name in ("YinfFrac", "YinfLin"):
        if name in stats and stats[name]["RMSE_nm"] > base["RMSE_nm"]:
            stats[name]["issues"] = "; ".join(filter(None, [
                stats[name]["issues"], "Worse than attainable zero-plateau fit"]))
    if override:
        return override, "Manual model selection"
    chosen = "standard"
    why = "Simplest supported fit" if not base["issues"] else "Standard diagnostic only"
    for name, candidate in stats.items():
        if name == "standard" or candidate["issues"]:
            continue
        current = stats[chosen]
        if (candidate["RMSE_nm"] < (1 - MIN_RMSE_GAIN) * current["RMSE_nm"]
                and candidate["diss_bias_nm"] < current["diss_bias_nm"]):
            chosen = name
            why = "Lower dissociation bias and RMSE"
    return chosen, why


def prepare_screen(config, reference_overrides=None, *, review=None):
    """Recalculate by default. Only an explicit review restores saved choices."""
    if review is not None and bool(review.octet_export) != bool(config.octet_export):
        raise ValueError("The saved review and the current input must both use FRD or both use CSV.")
    config = config.updated(champion_combos=review.champion_combos if review is not None else {})
    if config.octet_export is not None:
        if config.missing_molecular_weights():
            raise ValueError(config.missing_molecular_weights())
        # Parse once. Assemble again after the NTC assignments have changed.
        parsed = octet._read_files(config.octet_export_path)
        if review is None:
            config = config.updated(reference_assignments=None, reference_origins={},
                                    reference_sources=config.reference_sources if reference_overrides else {})
        else:
            assignments = review.reference_assignments or {}
            required = set(assignments) | {v for v in assignments.values() if v} | set(review.champion_combos)
            if not required or not required.issubset(review.reference_sources):
                raise ValueError("Saved FRD review lacks measurement identities. Review again.")
            config = config.updated(analyte=config.analyte or review.analyte,
                                    reference_assignments=review.reference_assignments,
                                    reference_sources=review.reference_sources,
                                    reference_origins=review.reference_origins)
        inventory = references.review_references(config, _parsed=parsed)
        config = references.assigned_config(inventory, reference_overrides or {}, screen=True)
        return workflow._prepare_octet(config, legacy_smoothing=False, parsed=parsed, screen=True)
    if reference_overrides:
        raise ValueError("CSV references are defined by the sensor mapping")
    return workflow.prepare(config, legacy_smoothing=False, screen=True)


def screen(prepared, model_overrides=None, *, amounts=None):
    """Fit each series on one baseline, retain controls and choose without refitting."""
    config = prepared.config
    overrides = model_overrides or {}
    unknown = set(overrides) - set(prepared.fit_targets)
    if unknown:
        raise ValueError(f"Unknown override targets: {sorted(unknown)}")
    if amounts is None:
        amounts = workflow.loading_amounts(prepared)
    loading = {} if amounts is None else amounts.set_index("sample").to_dict("index")
    rows, diagnostics = [], []
    candidates, selected, observed = {}, {}, {}
    smoothed_samples = set()
    for sample in prepared.fit_targets:
        source = prepared.wells[sample]
        ref = prepared.reference_map.get(sample)
        pipeline = _pipeline(ref)
        measured = observed[sample] = _net_series(prepared, sample, ref)
        series = _trend(measured, config)
        if series is not measured:
            smoothed_samples.add(sample)
        load = loading.get(sample, {})
        retained = load.get("delta_binder_ntc_corrected_nm", np.nan)
        uncertainty = load.get("u_delta_binder_ntc_corrected_nm", np.nan)
        binding, evidence, metrics = response_evidence(
            series, retained, uncertainty, bool(ref))
        override = overrides.get(sample)
        saved = sample not in overrides and sample in config.champion_combos
        if saved:
            override = config.champion_pipeline(sample).model
        models = ["standard", "YinfFrac", "YinfLin"]
        if override and override not in models:
            if override not in analysis.MODELS or override == "None":
                raise ValueError(f"Unsupported model for {sample}: {override}")
            models.append(override)
        fits, stats = {}, {}
        # Keep the initial capacity independent of the filter.
        rmax = config.Rmax_guess
        if rmax is None:
            rmax = 1.2 * np.nanmax(measured.concatenated()[1])
        for fit, starts in _fit_candidates(series, prepared.ladder_nM, config, sample, models, rmax):
            fits[fit.model] = fit
            stats[fit.model] = {**_assess(fit), **starts}
        model, choice = _choose(stats, override)
        if saved:
            choice = "Saved model selection"
        for name, fit in fits.items():
            combo = replace(pipeline, model=name).to_combo_string()
            candidates[sample, combo] = fit
            diagnostics.append(dict(sensor=sample, selected=name == model, **stats[name]))
        fit = selected[sample] = fits[model]
        info = stats[model]
        supported = [item for item in stats.values() if not item["issues"]]
        spread = (max(item["KD_nM"] for item in supported) /
                  min(item["KD_nM"] for item in supported)) if len(supported) > 1 else np.nan
        close_alternative = any(
            max(item["KD_nM"], info["KD_nM"]) > 2 * min(item["KD_nM"], info["KD_nM"])
            and item["RMSE_nm"] <= info["RMSE_nm"] / (1 - MIN_RMSE_GAIN)
            for item in supported)
        concerns = []
        if binding == DETECTED and close_alternative:
            concerns.append("Comparable models disagree on KD")
        precision = "Withheld"
        if binding == DETECTED and not info["issues"] and not concerns:
            precision = ("Quantitative" if info["KD_rel_SE"] < analysis.KD_ORDER_OF_MAGNITUDE_ERROR
                         else "Order of magnitude")
        quantitative = precision == "Quantitative"
        precision_shift = (quantitative and info["independent_rel_SE"] is not None and
                           info["independent_rel_SE"] >= analysis.KD_ORDER_OF_MAGNITUDE_ERROR)
        if precision_shift:
            concerns.append("Precision depends on rate covariance")
        coarse = precision == "Order of magnitude"
        priority, reason = _review_hint(binding, evidence, metrics, quantitative, concerns)
        rows.append(dict(
            sensor=sample, sample=config.reference_sources.get(sample, {}).get("sample", sample),
            well=source.well, batch=source.kinetic_run.label, reference=ref or "",
            retained_nm=retained, occupancy=load.get("occupancy", np.nan), **metrics,
            binding=binding, model=model, selection=choice, evidence=evidence,
            review_hint=priority, hint_reason=reason,
            KD_model_fold=spread, precision=precision,
            independent_rel_SE=info["independent_rel_SE"] if quantitative else np.nan,
            QC="; ".join(filter(None, [info["issues"], *concerns])) or precision,
            R2=info["R2"], RMSE_nm=info["RMSE_nm"],
            KD_nM=info["KD_nM"] if quantitative else np.nan,
            KD_scale_nM=10.**round(np.log10(info["KD_nM"])) if coarse else np.nan,
            KD_rel_SE=info["KD_rel_SE"] if quantitative or coarse else np.nan,
            ka_M_s=fit.kass if quantitative else np.nan, kd_s=fit.kdiss if quantitative else np.nan,
            review=precision_shift or binding in (WEAK, UNCLEAR)
            or (binding == DETECTED and not quantitative),
            reference_source=config.reference_origins.get(sample, "Automatic" if ref else "Unmatched")))
    prepared.label_fits(candidates.values(), prepared.ladder_nM)
    return Screen(prepared, pd.DataFrame(rows), SweepResult(candidates),
                  selected, pd.DataFrame(diagnostics), observed, smoothed_samples=smoothed_samples)


def _publish(result, amounts):
    """Keep diagnostic values out of the final constants and figure."""
    prepared = result.prepared
    config = prepared.config
    combos, final = {}, {}
    for row in result.summary.itertuples():
        fit = result.selected[row.sensor]
        if not np.isfinite(row.KD_nM):
            fit = replace(fit, model="None", result=None, KD=None, KD_error=None,
                          fit_signal=None, fit_times=None)
        else:
            fit = replace(fit, KD_error=fit.KD * row.KD_rel_SE)
        final[row.sensor] = fit
        combos[row.sensor] = pipeline_to_entry(_pipeline(row.reference, fit.model))
    chosen = replace(prepared, config=config.updated(champion_combos=combos))
    result.final_fits = workflow._finish_fits(chosen, final, save=True, amounts=amounts, screen=True)
    result.diagnostics.to_csv(config.output_file("diagnostics/kinetic_model_comparison.csv"), index=False)
    result.summary.to_csv(config.output_file("screening_summary.csv"), index=False)


def _previous_outputs(output, name, report_only):
    """Include optional files that may disappear when a plate or selection changes."""
    stems = "kinetic_fits"
    yield Path("report.html")
    if not report_only:
        stems += r"|fits_by_sample|loading_(before|after)_ntc|run_\d+_(raw|corrected)"
        yield Path("loading_results.csv")
        for stem in ("loading_fit_results", "loading_fits_before_after_ntc",
                     "step_corrections", "ntc_boundary_residuals", "rmax_plausibility"):
            yield Path(f"diagnostics/{stem}.csv")
    pattern = re.compile(rf"{re.escape(name)}_({stems})(_binders_\d+-\d+)?\.png")
    for image in (output / "figures").glob("*.png"):
        if pattern.fullmatch(image.name):
            yield image.relative_to(output)


@contextmanager
def _staged_output(config, *, report_only=False, on_success=None):
    """Finish rendering before replacing any files in this mode's results."""
    output = Path(config.output_path)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".spybli-") as tmp:
        staged = config.updated(output_dir=str(Path(tmp).resolve() / "new"))
        yield staged
        source = Path(staged.output_path)
        files = {p.relative_to(source) for p in source.rglob("*") if p.is_file()}
        previous = _previous_outputs(output, config.name, report_only)
        # Move only managed files. A failed rename restores the previous result.
        with ExitStack() as undo:
            for rel in sorted(files.union(previous), key=lambda p: p.name == "report.html"):
                target = output / rel
                if target.is_file():
                    backup = Path(tmp) / "old" / rel
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(backup)
                    undo.callback(backup.replace, target)
                if rel in files:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (source / rel).replace(target)
                    undo.callback(target.unlink)
            # A failed settings write must also roll back the report and tables.
            if on_success is not None:
                on_success()
            undo.pop_all()


def _render_report(result, destination, show_verdict):
    from . import plotting
    from .report import kinetic_processing, render, write_report

    precision = result.summary.set_index("sensor")["precision"].to_dict()
    figures = workflow.final_figures(result.prepared, result.final_fits,
                                     show_verdict=show_verdict, verdicts=precision, stem="kinetic_fits")
    plotting.title_binder_figures(figures, result.prepared.analyte, "Kinetic fit summary",
                                  list(result.final_fits))
    for name, fig in figures.items():
        rows = result.summary.iloc[plotting.binder_slice(name)]
        plotting.processing_footer(fig, kinetic_processing(result, rows))
    images = render(figures, destination)
    write_report(result, images, destination=destination.output_file("report.html"))


def export_report(result, *, show_verdict=True):
    """Refresh only the final images and report using the completed fits."""
    config = result.prepared.config
    with _staged_output(config, report_only=True) as staged:
        _render_report(result, staged, show_verdict)
    return Path(config.output_path) / "report.html"


def run(config, *, reference_overrides=None, model_overrides=None, review=None,
        export=True, show_verdict=True, on_success=None):
    """Publish a complete screen. Use export=False to defer the report."""
    with _staged_output(config, on_success=on_success) as staged:
        result = _run(staged, reference_overrides, model_overrides, review)
        if export:
            _render_report(result, staged, show_verdict)
    result.prepared.config.output_dir = config.output_dir
    return result


def _run(config, reference_overrides, model_overrides, review):
    from .report import render

    with open(config.output_file("diagnostics/analysis.log"), "w") as stream, redirect_stdout(stream):
        prepared = prepare_screen(config, reference_overrides, review=review)
        if prepared.plate is None:
            print(*prepared.notes, sep="\n")
    overviews = render(workflow.plot_overviews(prepared, screen=True), prepared.config, dpi=140)
    amounts = workflow.loading_amounts(prepared)
    loading, figures = workflow.screen_loading(prepared, amounts)
    result = screen(prepared, model_overrides, amounts=amounts)
    result.overviews = overviews
    result.loading = loading
    result.loading_images = render(figures, prepared.config)
    _publish(result, amounts)
    return result
