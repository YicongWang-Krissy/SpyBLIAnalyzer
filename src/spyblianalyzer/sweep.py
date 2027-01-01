"""Compare preprocessing pipelines and kinetic models in a manual sweep.

:class:`Pipeline` records one combination. :func:`apply_pipeline` applies
it to a trace and :func:`sweep` evaluates a grid of combinations.

A high ``R2`` can hide poorly determined parameters. :meth:`SweepResult.quality`
includes fit diagnostics. By default, :meth:`SweepResult.mean_quality` excludes
degenerate fits and :meth:`SweepResult.best` rejects a degenerate winner.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from .analysis import (
    KD_NOT_DETERMINED_ERROR,
    KD_ORDER_OF_MAGNITUDE_ERROR,
    ConcentrationSeriesFit,
    _canonical,
    fit_concentration_series,
    not_a_result,
)
from .phases import PhaseSeries, align, subtract_reference

__all__ = [
    "Pipeline", "apply_pipeline", "sweep", "SweepResult",
    "DIAGNOSTIC_COLUMNS", "IDENTIFIABILITY_CHECKS", "is_degenerate",
    "POOR_FIT_R2",
    "check_convergence", "check_identifiability", "check_KD_error",
    "check_fit_quality",
]

# Field order in the combo string, kept identical to the original so that
# combos recorded in existing notebooks and CSVs still parse.
_FIELDS = (
    ("align_on_smoothed", "sub-al-smooth"),
    ("subtract_reference", "subtract-refe"),
    ("association_begins_at_zero", "assoc-start-0"),
    ("all_merged", "all-phas-merg"),
    ("fit_smoothed", "fit-smooth-da"),
    ("stick_correction_nM", "stick-correct"),
    ("model", "fit-model"),
)


def _parse_bool(tag: str, raw: str) -> bool:
    """``True`` or ``False``, spelled exactly like that, and nothing else.

    Anything else is rejected rather than interpreted. A lowercase ``false``
    used to be kept as the string ``'false'``, which is truthy in Python, so
    a pipeline asking for the correction to be off ran with it on and said
    nothing about it.
    """
    if raw == "True":
        return True
    if raw == "False":
        return False
    raise ValueError(
        "combo string field %s: expected True or False, got %r. Only those two "
        "exact spellings are accepted -- true, false, TRUE, 1, 0 and yes are not."
        % (tag, raw))


def _parse_number(tag: str, raw: str) -> float:
    """A finite concentration in nM.

    ``int`` is tried before ``float`` so that a whole number written as ``2``
    is written back out as ``2`` rather than ``2.0``, keeping combo strings
    already recorded in results tables byte-identical after a round trip.

    ``float`` also accepts ``nan``, ``inf`` and ``-inf``. None of them is a
    concentration, and none of them raises anywhere downstream -- see
    :meth:`Pipeline.corrected_concentrations` -- so they are refused here.
    """
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            "combo string field %s: expected a number of nM, got %r. This is the "
            "concentration subtracted from every nominal concentration to account "
            "for analyte lost to the plate; write 0 for no correction."
            % (tag, raw)) from None
    if not math.isfinite(value):
        raise ValueError(
            "combo string field %s: expected a finite number of nM, got %r. Python "
            "reads nan, inf and -inf as numbers, but none of them is a concentration: "
            "subtracting one destroys every nominal concentration without raising "
            "anywhere, and the fit still returns a kass. Write 0 for no correction."
            % (tag, raw))
    return value


def _parse_model(tag: str, raw: str) -> str:
    """A model name, checked against the table in :mod:`.analysis`.

    The check is the one the fit itself makes, so the accepted spellings and
    aliases are the same and an unknown model is caught while the config is
    being read rather than after a sweep has run. The spelling given is kept
    as written, so a combo string recorded earlier round-trips unchanged.
    """
    try:
        _canonical(raw)
    except ValueError as exc:
        raise ValueError("combo string field %s: %s" % (tag, exc)) from exc
    return raw


# How each field's text is turned into a value. Every field is parsed
# strictly: combo strings are copied by hand out of results tables into
# experiment configs, and a value that is misread rather than rejected
# changes the analysis without changing anything visible in the output.
_PARSERS = {
    "sub-al-smooth": _parse_bool,
    "subtract-refe": _parse_bool,
    "assoc-start-0": _parse_bool,
    "all-phas-merg": _parse_bool,
    "fit-smooth-da": _parse_bool,
    "stick-correct": _parse_number,
    "fit-model": _parse_model,
}


@dataclass(frozen=True)
class Pipeline:
    """One pre-processing pipeline plus the model fitted after it.

    ``align_on_smoothed``
        Measure the alignment and subtraction offsets on the smoothed trace
        rather than the raw one. Offsets read off a single raw point are noisy.
    ``subtract_reference``
        Subtract the reference sensor.
    ``association_begins_at_zero``
        Zero at the first association's first point instead of the baseline
        mean. Better when the signal is small and association is fast.
    ``all_merged``
        Shift each phase to start where the previous ended, hiding the step
        that a slight buffer mismatch between wells produces.
    ``fit_smoothed``
        Fit the smoothed, decimated trace instead of the raw points.
    ``stick_correction_nM``
        Subtract this from every nominal concentration, for analyte lost to
        the plate. It matters most at the lowest concentrations.
    ``model``
        Which kinetic model to fit; see :mod:`spyblianalyzer.analysis`.
    """

    align_on_smoothed: bool = True
    subtract_reference: bool = False
    association_begins_at_zero: bool = True
    all_merged: bool = False
    fit_smoothed: bool = False
    stick_correction_nM: float = 0.0
    model: str = "standard"

    def to_combo_string(self) -> str:
        """The space-separated form used as a key in results tables."""
        return " ".join("%s:%s" % (tag, getattr(self, field)) for field, tag in _FIELDS)

    @classmethod
    def from_combo_string(cls, text: str) -> Pipeline:
        """Require each field once so a copied combo cannot silently change."""
        by_tag = {tag: field for field, tag in _FIELDS}
        values = {}
        for token in text.split():
            tag, separator, raw = token.partition(":")
            if not separator:
                raise ValueError(
                    "%r in combo string %r is not of the form field:value. "
                    "The fields are: %s"
                    % (token, text, " ".join(name for _, name in _FIELDS)))
            if tag not in by_tag:
                raise ValueError("unknown field %r in combo string %r" % (tag, text))
            field = by_tag[tag]
            if field in values:
                raise ValueError(
                    "field %r is given more than once in combo string %r; "
                    "each field must appear exactly once" % (tag, text))
            values[field] = _PARSERS[tag](tag, raw)
        missing = [name for field, name in _FIELDS if field not in values]
        if missing:
            raise ValueError(
                "combo string %r is missing %s: %s. All %d fields are required; "
                "copy the whole combo string from the results table rather than "
                "part of it. The full form is: %s"
                % (text, "a field" if len(missing) == 1 else "fields",
                   ", ".join(missing), len(_FIELDS),
                   " ".join("%s:<value>" % name for _, name in _FIELDS)))
        return cls(**values)

    def corrected_concentrations(self, concentrations_nM) -> np.ndarray:
        """Nominal concentrations with the sticking correction applied.

        A correction can push the *lowest* concentration to zero or below,
        which the model cannot use; that one falls back to a quarter of the
        smallest nominal concentration. That fallback is for the bottom of the
        series only.

        A correction large enough to floor more than one concentration is
        refused. Left alone it is silent and ruinous: the floor is the same
        value for every entry, so the titration collapses to a single repeated
        concentration, the fit converges on it, and a kass, kdiss and KD come
        back formatted exactly like real ones. A 400 nM correction on a
        25-400 nM series yields five copies of 6.25 nM. Nothing raises, and
        nothing in the output says the concentrations were not the ones in the
        config.

        This is the same failure the non-finite check above prevents -- ``nan``
        reached it because ``nan > 0`` is False, so every concentration took
        the floor -- and a plausible-looking finite number reaches it too.
        """
        # The config's own check, here too: a ladder handed straight to the
        # API (run_sweep(concentrations_nM=...), finalise, a script) is as
        # consequential as one in a config, and numpy would take a descending,
        # zero, nan or quoted one without a word.
        from .config import check_analyte_concentrations
        check_analyte_concentrations(
            concentrations_nM.tolist() if isinstance(concentrations_nM, np.ndarray)
            else concentrations_nM, where="concentrations_nM")
        nominal = np.asarray(concentrations_nM, dtype=float)
        corrected = nominal - self.stick_correction_nM
        floor = min(nominal) / 4

        # "Not usable" rather than "<= 0", for two reasons. A NaN correction
        # makes every comparison False, so it would slip past a `<= 0` test and
        # then fail `> 0` on the next line, taking the floor anyway; and a -inf
        # correction leaves every concentration at +inf, which passes `> 0`
        # while being just as useless. Both collapse the titration to one
        # repeated value, which is exactly what this guard exists to prevent,
        # so the test has to be one neither can pass.
        unusable = ~(corrected > 0) | ~np.isfinite(corrected)
        if unusable.sum() > 1:
            raise ValueError(
                "stick-correct is %g nM, which leaves %d of the %d analyte "
                "concentrations (%s) at or below zero, or not finite. The "
                "correction removes "
                "the analyte lost to the plate, so it should be small next to "
                "the concentrations themselves; this one leaves nothing of the "
                "titration -- every one of those would be replaced by the same "
                "fallback value, and the fit would converge on a series that no "
                "longer varies. Only the lowest concentration may be floored."
                % (self.stick_correction_nM, int(unusable.sum()), len(nominal),
                   ", ".join("%g" % c for c in nominal)))
        # The check above needs two concentrations to catch a nan or -inf
        # correction; with one, the floor quietly replaced it. A Pipeline built
        # in Python never passes through the combo string's parser, so this is
        # checked where the correction is applied. A negative correction would
        # add analyte that was never injected; the parser still reads one, so
        # it is refused here, when used.
        if not (math.isfinite(self.stick_correction_nM) and self.stick_correction_nM >= 0):
            raise ValueError(
                "stick_correction_nM is %r; it must be a finite number of nM, zero or "
                "more (0 for no correction)." % (self.stick_correction_nM,))
        if unusable.all():
            raise ValueError(
                "stick-correct is %g nM, at or above every analyte concentration (%s): "
                "the floor would replace the whole titration. Only the lowest "
                "concentration of several may be floored."
                % (self.stick_correction_nM, ", ".join("%g" % c for c in nominal)))
        return np.array([c if c > 0 else floor for c in corrected])


def apply_pipeline(
    pipeline: Pipeline,
    raw_phases: PhaseSeries,
    smoothed_phases: PhaseSeries,
    reference_phases: PhaseSeries | None = None,
    smoothed_reference_phases: PhaseSeries | None = None,
):
    """Run the corrections and return ``(phases_to_fit, smoothed_phases)``.

    The two returned series are the raw and smoothed traces after the same
    corrections; which one is fitted is decided by ``pipeline.fit_smoothed``.
    """
    if pipeline.subtract_reference:
        if reference_phases is None:
            raise ValueError("pipeline subtracts a reference but none was given")
        source = (smoothed_reference_phases if pipeline.align_on_smoothed
                  else reference_phases)
        subtracted = subtract_reference(raw_phases, source)
        subtracted_smoothed = subtract_reference(
            smoothed_phases, smoothed_reference_phases)
    else:
        subtracted, subtracted_smoothed = raw_phases, smoothed_phases

    smoothed_for_offsets = subtracted_smoothed if pipeline.align_on_smoothed else None
    aligned = align(
        subtracted, smoothed_phases=smoothed_for_offsets,
        association_start_time_to_zero=True, all_merged=pipeline.all_merged,
        association_begins_at_zero=pipeline.association_begins_at_zero)
    aligned_smoothed = align(
        subtracted_smoothed, smoothed_phases=None,
        association_start_time_to_zero=True, all_merged=pipeline.all_merged,
        association_begins_at_zero=pipeline.association_begins_at_zero)
    return aligned, aligned_smoothed


#: The identifiability columns :meth:`SweepResult.quality` adds beside ``R2``,
#: and the order they appear in. ``flags`` is derived from the others and is
#: listed last because it is the summary, not an input.
DIAGNOSTIC_COLUMNS = ("n_unidentifiable", "covariance_available", "converged",
                      "condition_number", "KD_rel_error", "flags")


def _as_bool(value: Any, default: bool) -> bool:
    """A boolean read out of a row, whether it came from Python or from a CSV.

    A quality table that has been through ``to_csv``/``read_csv`` hands back
    ``numpy.bool_``; an older table written before these columns existed hands
    back nothing at all. A missing value takes ``default``, which every caller
    sets to the benign answer: absence means "not measured", never "failed".
    """
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip()
        if text in ("True", "true", "1"):
            return True
        if text in ("False", "false", "0"):
            return False
        return default
    try:
        if value != value:  # NaN
            return default
    except TypeError:
        return default
    return bool(value)


def _as_float(value: Any) -> float:
    """A float read out of a row; NaN when it is missing or unparseable."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _as_int(value: Any, default: int) -> int:
    number = _as_float(value)
    return default if not np.isfinite(number) else int(number)


def check_convergence(row: Mapping[str, Any]) -> list[str]:
    """Flag a fit whose solver never converged, or never moved.

    ``FitResult.converged`` is False both when ``leastsq`` stopped without a
    convergence code and when it reported success while returning the initial
    guess unchanged -- which happens on real data, at the guess
    ``(2.5e+05, 0.01)``.
    """
    if _as_bool(row.get("converged"), True):
        return []
    return ["did not converge"]


def check_identifiability(row: Mapping[str, Any]) -> list[str]:
    """Flag a fit whose parameters the data did not determine.

    Two distinct failures, reported differently because they are different
    things. A singular covariance means ``leastsq`` could not invert the
    Jacobian and *nothing* was determined; the fitter records 0.0 for every
    standard error there, which any ``error >= value`` rule reads as perfect,
    so this case has to be caught by the flag rather than by the count.
    Otherwise the count is of parameters whose standard error reaches their own
    value, shown against the total so that "1 of 8" and "8 of 8" do not read
    the same.

    No check on ``condition_number`` on purpose. It is dominated by parameter
    scaling rather than by identifiability -- a good three-parameter fit already
    scores ~1e15 because ``kass`` ~1e5 sits beside ``kdiss`` ~1e-2 -- so there
    is no absolute cut-off to draw. It is carried as a column instead, to be
    compared between fits of one parameterisation.
    """
    if not _as_bool(row.get("covariance_available"), True):
        return ["singular covariance"]
    count = _as_int(row.get("n_unidentifiable"), 0)
    if count <= 0:
        return []
    total = _as_int(row.get("n_parameters"), 0)
    if total > 0:
        return ["%d/%d not determined" % (count, total)]
    return ["%d not determined" % count]


def check_KD_error(row: Mapping[str, Any]) -> list[str]:
    """Flag the propagated error on ``KD``, which no single parameter carries.

    ``KD = kdiss / kass``, so its relative error combines both rates in
    quadrature and can reach 1 while each rate individually stays under the
    line. This is the number a reader actually quotes, so it gets its own flag.

    The ``KD not determined`` half of this check and :func:`is_degenerate` draw
    the same line, at :data:`spyblianalyzer.analysis.KD_NOT_DETERMINED_ERROR`,
    because a flag saying the number was not determined beside a ranking that
    recommends it anyway is worse than either alone. ``KD to order of
    magnitude`` is a caveat rather than a rejection and is not part of that
    predicate.
    """
    relative = _as_float(row.get("KD_rel_error"))
    if not np.isfinite(relative):
        return []
    if relative >= KD_NOT_DETERMINED_ERROR:
        return ["KD not determined"]
    if relative >= KD_ORDER_OF_MAGNITUDE_ERROR:
        return ["KD to order of magnitude"]
    return []


#: A flag check: given one row of :meth:`SweepResult.quality`, return zero or
#: more short strings for the ``flags`` column.
FlagCheck = Callable[[Mapping[str, Any]], Sequence[str]]

#: The checks :data:`spyblianalyzer.pick.FLAG_CHECKS` is populated from.
#:
#: Every one reads the row and nothing else -- no reference to a
#: :class:`FitResult`, no lookup back into the sweep. That is deliberate: the
#: rows these run against have usually been through a CSV by the time anyone
#: looks at them (``pick.load_quality`` reads the cached
#: ``<name>_fit_quality.csv`` rather than re-running a sweep that takes
#: minutes), and a check that needed a live object would silently do nothing
#: there. Everything a check needs is therefore a column.
#: Below this, a fit does not describe the data well enough for its parameters
#: to mean anything, however well determined they are. It is a reporting
#: threshold, not a law: 0.5 is low enough that everything under it is clearly
#: wrong, rather than a boundary anyone should tune to taste.
POOR_FIT_R2 = 0.5


def check_fit_quality(row: Mapping[str, Any]) -> Sequence[str]:
    """Flag a fit whose curve does not follow the data.

    Separate from the identifiability checks and not a substitute for them:
    those ask whether the parameters were determined, this asks whether the
    model describes the data at all. A fit can be perfectly well determined
    and still be describing the wrong shape.
    """
    # Two cases that used to look the same. A row that records no R2 -- no
    # column, or None in it -- raises nothing. A row whose R2 was computed and
    # is not finite -- one gap in the measured trace is enough -- is a fit
    # whose quality was never measured, and that is a flag: before, it raised
    # none, and every other number on the row looked excellent.
    if row.get("R2") is None:
        return ()
    r2 = _as_float(row["R2"])
    if not np.isfinite(r2):
        return ("R2 not finite",)
    if r2 < POOR_FIT_R2:
        return ("R2 below %.2f" % POOR_FIT_R2,)
    return ()


IDENTIFIABILITY_CHECKS: tuple[FlagCheck, ...] = (
    check_convergence, check_identifiability, check_KD_error,
    check_fit_quality)


def run_checks(row: Mapping[str, Any],
               checks: Sequence[FlagCheck] = IDENTIFIABILITY_CHECKS) -> tuple[str, ...]:
    """Every flag the given checks raise for one row, in order."""
    found: list[str] = []
    for check in checks:
        found.extend(check(row))
    return tuple(found)


def is_degenerate(row: Mapping[str, Any]) -> bool:
    """Whether this fit cannot be used as a result, from one row of ``quality()``.

    The same predicate :meth:`spyblianalyzer.analysis.ConcentrationSeriesFit.
    not_a_result` applies to a live fit, evaluated from the columns instead --
    :func:`spyblianalyzer.analysis.not_a_result` is what decides, so this and
    the ``verdict`` printed beside the numbers cannot disagree.

    "Degenerate" is a claim with two halves, and both are exact. A fit is
    degenerate when the solver did not converge, or when something the analysis
    exports was not determined: a fitted parameter whose standard error reaches
    its own value, every parameter at once if the covariance was singular, or
    ``KD`` itself, whose error is propagated from both rates and can reach
    ``KD`` at :data:`spyblianalyzer.analysis.KD_NOT_DETERMINED_ERROR` while each
    rate individually stays under the line. That last case is the one this
    function used to miss, and it is the number the tool exists to produce.

    A ``KD`` between :data:`spyblianalyzer.analysis.
    KD_ORDER_OF_MAGNITUDE_ERROR` and
    :data:`spyblianalyzer.analysis.KD_NOT_DETERMINED_ERROR` is *not* degenerate
    -- it is a result, just a coarse one, and excluding it would throw away weak
    binders for being weak. It is flagged ``KD to order of magnitude`` and
    stays in the ranking.

    Absence still means "not measured": a cached CSV written before these
    columns existed has no ``KD_rel_error``, and a row without one raises no
    flag and is not degenerate, exactly as before.
    """
    n_undetermined = _as_int(row.get("n_unidentifiable"), 0)
    if not _as_bool(row.get("covariance_available"), True):
        # Nothing was determined, and n_unidentifiable cannot be relied on to
        # say so: the standard errors are all 0.0 there, which an
        # error >= value count reads as perfectly determined.
        n_undetermined = max(n_undetermined, 1)
    relative = _as_float(row.get("KD_rel_error"))
    return not_a_result(
        _as_bool(row.get("converged"), True), n_undetermined,
        None if not np.isfinite(relative) else relative,
        # None when the row records no R2 (no column, or None in it), so a
        # table that never recorded one stays silent; the value when it does,
        # so an R2 that was computed and is not finite is refused here exactly
        # as the live fit's verdict refuses it.
        R2=None if row.get("R2") is None else _as_float(row["R2"]),
        unjudged_KD_is_not_determined=False)


def _poor_fit_message(fit, fit_sensor, combo, sensor, min_R2) -> str:
    """Why a low-R2 fit is refused, and what to do about it.

    Deliberately not a suggestion to try more models. Reaching for a more
    flexible model is the wrong first move when the curve does not fit: the
    usual causes are that the phases being fitted are not the ones intended,
    or that there is no binding to fit, and both of those are made *harder*
    to see by a model with more freedom.
    """
    return (
        "the best fit%s only reaches R2 = %.4f, below the %.2f floor: %s with "
        "%d parameters (%r). Its parameters may well be determined -- that is a "
        "separate test -- but the curve does not follow the data, so they "
        "describe something other than this experiment.\n"
        "\nBefore trying a more flexible model, check in this order:\n"
        "  1. Is there binding at all? Compare the association amplitude with "
        "the noise. A flat trace fitted by any model returns numbers for "
        "nothing, and 'no binding' is a result rather than a fit failure.\n"
        "  2. Are the right phases being fitted? A baseline_index or "
        "loading_index off by one fits the wrong part of the trace and gives "
        "exactly this: low R2 at every pipeline and every model.\n"
        "  3. Does the residual have structure -- a systematic curve rather "
        "than noise? Structure says the model is the wrong shape; noise at "
        "this amplitude says the data are too noisy to constrain it.\n"
        "\nOnly then is the model the problem. If it is, the shapes a 1:1 "
        "model cannot make are avidity from a bivalent analyte and a spread "
        "of affinities from a heterogeneous surface; both need a model this "
        "package does not yet implement, and both are better confirmed by "
        "experiment -- a monovalent analyte, or lighter ligand loading -- than "
        "by fitting more parameters.\n"
        "\nPass min_R2=None to take this fit anyway."
        % ("" if sensor is None else " for sensor %r" % fit_sensor,
           fit.result.R2, min_R2, fit.model, len(fit.result.parameters), combo))


def _fit_is_degenerate(fit: ConcentrationSeriesFit) -> bool:
    """:func:`is_degenerate` for a live fit, by the same criterion.

    Delegated rather than repeated: this is
    :meth:`ConcentrationSeriesFit.not_a_result`, which is
    :meth:`ConcentrationSeriesFit.verdict` read through
    :data:`spyblianalyzer.analysis.UNUSABLE_VERDICTS`. A series that was never
    fitted is not degenerate -- nothing was computed for it -- which
    ``not_a_result`` already answers, so the explicit ``result is None`` guard
    is gone.
    """
    return fit.not_a_result()


@dataclass
class SweepResult:
    """Every fit from a sweep, with helpers for choosing among them."""

    fits: dict[tuple[str, str], ConcentrationSeriesFit]

    def to_frame(self) -> pd.DataFrame:
        """One row per fitted quantity per (sensor, pipeline)."""
        rows = []
        for (sensor, combo), fit in self.fits.items():
            pipeline = Pipeline.from_combo_string(combo)
            for name, (value, error) in fit.parameters().items():
                rows.append({
                    "protein": sensor, "parameter": name,
                    "value": value, "sterr": "" if error is None else error,
                    "fit_model": pipeline.model,
                    "stick_correction": pipeline.stick_correction_nM,
                    "fit_smoothed": pipeline.fit_smoothed,
                    "all_merged": pipeline.all_merged,
                    "association_begins_at_zero": pipeline.association_begins_at_zero,
                    "subtract_ref": pipeline.subtract_reference,
                    "sub_and_align_smoothed_data": pipeline.align_on_smoothed,
                    "combo": combo,
                })
        return pd.DataFrame(rows)

    def quality(self) -> pd.DataFrame:
        """Fit quality per (sensor, pipeline), best ``R2`` first.

        ``R2`` and ``RMSE/range (%)`` measure how well the curve follows the
        data, not whether the model is right, and not whether the data
        determined the parameters. So every row also carries the identifiability
        diagnostics listed in :data:`DIAGNOSTIC_COLUMNS`:

        ``n_unidentifiable``
            How many parameters have a standard error at least as large as
            themselves. Every parameter is counted when the covariance is
            unavailable, because then none of them was determined.
        ``covariance_available``
            False when ``leastsq`` returned no covariance. The standard errors
            are all recorded as 0.0 in that case, so this column is the only
            thing separating "determined to be zero" from "not determined".
        ``converged``
            False when the solver reported no convergence, or handed back the
            initial guess untouched.
        ``condition_number``
            Condition number of the covariance. **No absolute meaning:**
            parameter scaling alone (``kass`` ~1e5 beside ``kdiss`` ~1e-2) puts
            a good three-parameter fit at ~1e15. Read it as a comparison between
            fits of the same model, where the degeneracy is what is left after
            the scaling cancels -- ``localRmax`` fits here have a median ~1.5e19
            against ~2e15 for the others. It is carried because a fit can sit
            just under the ``error >= value`` line and still be degenerate, and
            this number moves far less with the noise realisation than the
            individual errors do.
        ``KD_rel_error``
            ``abs(KD_error / KD)``. NaN where it cannot be judged, including
            whenever the covariance was unavailable -- the 0.0 errors there
            would otherwise compute to a relative error of 0.0.
        ``flags``
            The short strings from :data:`IDENTIFIABILITY_CHECKS`, joined with
            commas; empty when nothing fired.

        The ordering is still ``R2``, because the ranks in ``spybli pick``, the
        cached CSVs and the worked example all read it. What changes is that the
        ranking can no longer be read without seeing which rows are degenerate.
        """
        rows = []
        for (sensor, combo), fit in self.fits.items():
            if fit.result is None:
                continue
            unidentifiable = fit.result.unidentifiable()
            condition_number = fit.result.condition_number
            relative_KD_error = fit.KD_relative_error
            row = {
                "protein": sensor, "combo": combo,
                "fit_model": fit.model,
                "n_parameters": len(fit.result.parameters),
                "R2": fit.result.R2,
                "RMSE/range (%)": fit.result.RMSE_over_range_percent,
                "KD (M)": fit.KD,
                "kass (1/Ms)": fit.kass,
                "kdiss (1/s)": fit.kdiss,
                "n_unidentifiable": len(unidentifiable),
                "covariance_available": bool(fit.result.covariance_available),
                "converged": bool(fit.result.converged),
                # None becomes NaN rather than travelling as an object: a
                # column of mixed None and float reads back from CSV as a
                # different dtype than one written from floats alone.
                "condition_number": (float("nan") if condition_number is None
                                     else float(condition_number)),
                "KD_rel_error": (float("nan") if relative_KD_error is None
                                 else float(relative_KD_error)),
            }
            row["flags"] = ", ".join(run_checks(row))
            rows.append(row)
        frame = pd.DataFrame(rows)
        return frame.sort_values("R2", ascending=False).reset_index(drop=True)

    def mean_quality(self, include_degenerate: bool = False, *, quality=None) -> pd.DataFrame:
        """Rank pipelines by mean R2 across sensors, optionally reusing a quality table.

        By default, exclude degenerate fits. A pipeline with no remaining fits
        has zero sensors and a missing mean. ``include_degenerate=True`` averages
        all fits. In both modes, ``n_degenerate_excluded`` counts flagged fits and
        ``n_sensors`` counts the R2 values actually averaged.
        """
        if quality is None:
            quality = self.quality()
        if quality.empty:
            return quality

        degenerate = quality.apply(is_degenerate, axis=1).astype(bool)
        excluded_per_combo = degenerate.groupby(quality["combo"]).sum()
        kept = quality if include_degenerate else quality[~degenerate]

        if kept.empty:
            warnings.warn(
                "every one of the %d fits in this sweep is degenerate -- no "
                "parameter was determined in any of them -- so mean_quality() "
                "has nothing to average. The rates guessed in kass_kdiss_guess "
                "are the usual cause; take them from whichever fit did work and "
                "re-run. Pass include_degenerate=True to average anyway."
                % len(quality), stacklevel=2)

        aggregated = kept.groupby("combo").agg(**{
            "fit_model": ("fit_model", "first"),
            "n_parameters": ("n_parameters", "first"),
            "Mean R2": ("R2", "mean"),
            "Std R2": ("R2", "std"),
            "n_sensors": ("R2", "count"),
            "Mean RMSE/range (%)": ("RMSE/range (%)", "mean"),
            "Mean KD_rel_error": ("KD_rel_error", "mean"),
            "Max condition number": ("condition_number", "max"),
        })
        # Keep pipelines with no usable fits visible in the ranking.
        aggregated = aggregated.reindex(excluded_per_combo.index)
        aggregated["n_sensors"] = aggregated["n_sensors"].fillna(0).astype(int)
        aggregated["n_degenerate_excluded"] = excluded_per_combo.astype(int)

        frame = aggregated.sort_values("Mean R2", ascending=False).reset_index()
        frame.attrs["n_fits"] = int(len(quality))
        frame.attrs["n_degenerate_excluded"] = int(degenerate.sum())
        frame.attrs["include_degenerate"] = bool(include_degenerate)
        return frame

    def best(self, sensor: str | None = None,
             allow_degenerate: bool = False,
             min_R2: float | None = POOR_FIT_R2) -> ConcentrationSeriesFit:
        """Return the highest-R2 fit, optionally restricted to one sensor.

        Raise if the winner is degenerate, naming a usable alternative when
        available. ``allow_degenerate=True`` skips this check. The separate
        quality floor still applies unless ``min_R2=None``.
        """
        candidates = [(k, f) for k, f in self.fits.items()
                      if f.result is not None and (sensor is None or k[0] == sensor)]
        if not candidates:
            raise ValueError("no successful fits%s"
                             % ("" if sensor is None else " for sensor %r" % sensor))

        ordered = sorted(candidates, key=lambda kv: kv[1].result.R2, reverse=True)
        (top_sensor, top_combo), top = ordered[0]
        if allow_degenerate or not _fit_is_degenerate(top):
            if min_R2 is not None and top.result.R2 < min_R2:
                raise ValueError(_poor_fit_message(top, top_sensor, top_combo,
                                                   sensor, min_R2))
            return top

        clean = [kv for kv in ordered if not _fit_is_degenerate(kv[1])]
        if clean and min_R2 is not None and clean[0][1].result.R2 < min_R2:
            # Every determined fit is also a poor one: the problem is not which
            # pipeline was picked, so say that instead of recommending one.
            raise ValueError(_poor_fit_message(clean[0][1], top_sensor,
                                               clean[0][0][1], sensor, min_R2))
        if clean:
            (_, clean_combo), clean_fit = clean[0]
            alternative = ("The best fit that determined everything it reports "
                           "is %s at R2 = %.4f (%d parameters): %r."
                           % (clean_fit.model, clean_fit.result.R2,
                              len(clean_fit.result.parameters), clean_combo))
        else:
            alternative = ("No fit in this sweep determined everything it "
                           "reports, so there is no better one to take.")

        undetermined = top.result.unidentifiable()
        if not top.result.converged:
            cause = "the solver did not converge"
        elif not top.result.covariance_available:
            cause = ("the covariance was singular, so none of its %d parameters "
                     "was determined (%s)"
                     % (len(top.result.parameters), ", ".join(undetermined)))
        elif undetermined:
            cause = ("the data did not determine %s -- each standard error is "
                     "at least as large as the parameter itself"
                     % ", ".join(undetermined))
        else:
            # Nothing among the fitted parameters, so it is KD itself: both
            # rates are determined and their errors combine in quadrature.
            relative = top.KD_relative_error
            cause = ("each rate constant is determined but KD = kdiss/kass is "
                     "not: %s, so the one number this analysis exists to report "
                     "is consistent with anything from about zero to about "
                     "twice it"
                     % ("its propagated error could not be evaluated"
                        if relative is None or not np.isfinite(relative)
                        else "the error propagated onto it is %.0f%% of KD "
                             "itself" % (100.0 * relative)))

        raise ValueError(
            "the highest-R2 fit%s is degenerate: %s at R2 = %.4f (%d "
            "parameters, %r) and %s. A high R2 can hide poorly determined "
            "parameters. %s Pass allow_degenerate=True "
            "to take the top fit anyway."
            % ("" if sensor is None else " for sensor %r" % top_sensor,
               top.model, top.result.R2, len(top.result.parameters), top_combo,
               cause, alternative))


def sweep(
    sensors: Mapping[str, PhaseSeries],
    smoothed_sensors: Mapping[str, PhaseSeries],
    concentrations_nM: Sequence[float],
    reference_map: Mapping[str, str] | None = None,
    keys_to_fit: Sequence[str] | None = None,
    models: Sequence[str] = ("standard", "Yinf", "YinfLin"),
    subtract_reference_options: Sequence[bool] = (True, False),
    align_on_smoothed_options: Sequence[bool] = (True, False),
    association_begins_at_zero_options: Sequence[bool] = (True, False),
    all_merged_options: Sequence[bool] = (True, False),
    fit_smoothed_options: Sequence[bool] = (False,),
    stick_corrections_nM: Sequence[float] = (0, 2),
    kass_kdiss_guess: Sequence[float] = (250000.0, 0.01),
    Rmax_guess: float | None = None,
    progress: bool = True,
    reference_inputs: tuple[Mapping[str, PhaseSeries], Mapping[str, PhaseSeries]] | None = None,
) -> SweepResult:
    """Fit every combination of pre-processing options and models.

    The low-level grid has 96 fits per sensor. The manual workflow disables
    merging, and full correction also fixes the baseline choice. Sensors
    without a reference skip the subtraction branch.

    If most fits come out poor, the guesses are likely the problem rather than
    the pipelines. Take ``kass``/``kdiss`` from whichever fit did work and
    re-run with those as ``kass_kdiss_guess``.

    A sensor that ``reference_map`` gives no reference -- one on a plate
    without a reference of its own, which never borrows another plate's --
    gets only the pipelines that do not subtract one, so a sweep of a mixed
    export runs fewer fits for it; if every pipeline asked for subtracts one,
    that sensor would get none, and that raises rather than leaving it out.
    With no ``reference_map`` at all, asking for reference subtraction is a
    caller error and raises.
    ``reference_inputs``, if supplied, gives the raw and smoothed traces
    for whole-reference subtraction, before short matched-blank subtraction.
    """
    keys = list(keys_to_fit) if keys_to_fit is not None else list(sensors)
    fits: dict[tuple[str, str], ConcentrationSeriesFit] = {}

    grid = list(itertools.product(
        align_on_smoothed_options, subtract_reference_options,
        association_begins_at_zero_options, all_merged_options))
    trials = list(itertools.product(fit_smoothed_options, stick_corrections_nM, models))

    def grid_for(sensor):
        if reference_map and sensor not in reference_map:
            return [combo for combo in grid if not combo[1]]
        return grid

    for sensor in keys:
        if sensor not in sensors:
            raise KeyError("sensor %r not among %s" % (sensor, list(sensors)))
    unfitted = [sensor for sensor in keys if grid and not grid_for(sensor)]
    if unfitted:
        raise ValueError(
            "every pipeline asked for subtracts a reference, and %s %s none (a plate "
            "without its own reference never uses another plate's); include "
            "subtract_reference_options False, or leave %s out of keys_to_fit"
            % (", ".join(repr(s) for s in unfitted), "has" if len(unfitted) == 1 else "have",
               "it" if len(unfitted) == 1 else "them"))
    total = len(trials) * sum(len(grid_for(sensor)) for sensor in keys)
    done = 0
    for sensor in keys:
        for on_smoothed, sub_ref, assoc_zero, merged in grid_for(sensor):
            pipeline = Pipeline(
                align_on_smoothed=on_smoothed, subtract_reference=sub_ref,
                association_begins_at_zero=assoc_zero, all_merged=merged)
            reference = smoothed_reference = None
            raw, smoothed = sensors, smoothed_sensors
            if sub_ref:
                if not reference_map or sensor not in reference_map:
                    raise KeyError(
                        "no reference assigned for sensor %r; pass reference_map or "
                        "set subtract_reference_options=(False,)" % sensor)
                reference_name = reference_map[sensor]
                raw, smoothed = reference_inputs or (raw, smoothed)
                reference = raw[reference_name]
                smoothed_reference = smoothed[reference_name]

            aligned, aligned_smoothed = apply_pipeline(
                pipeline, raw[sensor], smoothed[sensor],
                reference, smoothed_reference)

            for fit_smoothed, stick, model in trials:
                trial = replace(pipeline, fit_smoothed=fit_smoothed, stick_correction_nM=stick, model=model)
                combo = trial.to_combo_string()
                label = "%s %s" % (sensor, combo)
                fit = fit_concentration_series(
                    aligned_smoothed if fit_smoothed else aligned,
                    trial.corrected_concentrations(concentrations_nM),
                    model=model, kass_kdiss_guess=kass_kdiss_guess,
                    Rmax_guess=Rmax_guess, label=label, fit_smoothed=False)
                fits[(sensor, combo)] = fit
                done += 1
                if progress:
                    print("[%d/%d] %s" % (done, total, label), flush=True)

    return SweepResult(fits=fits)
