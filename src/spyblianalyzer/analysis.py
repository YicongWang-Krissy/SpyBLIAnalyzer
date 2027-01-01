"""Fit a single sensor's association and dissociation phases together.

All doses share the rate constants ``kass`` and ``kdiss``. The models differ
in how they describe the dissociation plateau and binding capacity:

* ``standard`` uses a zero plateau and a shared ``Rmax``.
* ``Yinf`` fits one plateau per dose.
* ``YinfLin`` models the plateau as a linear function of concentration.
* ``YinfFrac`` uses a shared fraction of each association's final response.
* ``localRmax`` fits a separate capacity per dose with a zero plateau.

Use ``model="None"`` to inspect the trace without fitting. For fitted series,
read :meth:`ConcentrationSeriesFit.verdict` alongside ``R2``. A close match
to the trace can still leave the rates or ``KD`` poorly determined.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import models
from .fitting import FitResult, dissociation_constant, fit_curve
from .phases import PhaseSeries, _window_for, smooth

__all__ = ["MODELS", "ConcentrationSeriesFit", "fit_concentration_series",
           "KD_ORDER_OF_MAGNITUDE_ERROR", "KD_NOT_DETERMINED_ERROR",
           "RESULT_COLUMNS",
           "FINAL_DIAGNOSTIC_COLUMNS", "QUALITY_MEASURE_NAMES",
           "NOT_APPLICABLE", "SINGULAR_CONDITION_NUMBER",
           "UNCOMPUTABLE_CONDITION_NUMBER", "UNIDENTIFIABLE_SEPARATOR",
           "VERDICT_USABLE", "VERDICT_ORDER_OF_MAGNITUDE",
           "VERDICT_NOT_DETERMINED", "VERDICT_DID_NOT_CONVERGE",
           "VERDICT_NOT_FITTED", "VERDICT_FIT_QUALITY_UNKNOWN",
           "UNUSABLE_VERDICTS", "verdict_code",
           "not_a_result"]

#: Relative error on ``KD`` above which the number is worth an order of
#: magnitude and no more. A 30% error already spans a factor of ~1.9 between
#: the low and high ends of one standard deviation, which is about where a
#: dissociation constant stops supporting a comparison between two binders and
#: only supports "nanomolar" versus "micromolar". At 1.0 the standard error
#: reaches the value itself and nothing is determined at all -- that line is
#: the one :meth:`FitResult.unidentifiable` draws, and it is definitional
#: rather than tunable.
KD_ORDER_OF_MAGNITUDE_ERROR = 0.3

#: Relative error on ``KD`` at which it stops being determined at all: the
#: propagated standard error reaches ``KD`` itself, so the data are consistent
#: with anything from about zero to about twice the fitted value. The same line
#: :meth:`FitResult.unidentifiable` draws for a fitted parameter, applied to the
#: one exported quantity that is *not* a fitted parameter -- ``KD`` is derived
#: from two of them, so its relative error can reach 1 while each rate
#: individually stays well under it. Definitional rather than tunable.
KD_NOT_DETERMINED_ERROR = 1.0

#: The verdicts a fit can earn, as codes. :meth:`ConcentrationSeriesFit.verdict`
#: returns one of these, with the names of what was not determined appended to
#: :data:`VERDICT_NOT_DETERMINED`; every gate in the package asks
#: :meth:`ConcentrationSeriesFit.verdict_code` and compares the answer with
#: :data:`UNUSABLE_VERDICTS` rather than re-deriving the criterion from the
#: standard errors.
VERDICT_USABLE = "usable"
VERDICT_ORDER_OF_MAGNITUDE = "order of magnitude only"
VERDICT_NOT_DETERMINED = "not determined"
VERDICT_DID_NOT_CONVERGE = "did not converge"
VERDICT_NOT_FITTED = "not fitted"

#: The verdict for a fit whose ``R2`` was computed and did not come back
#: finite. That is not a poor fit, it is no measurement of the fit at all:
#: ``R2`` is the only number saying whether the curve follows the data, and
#: without it well-determined parameters describe a shape nobody checked.
#:
#: :mod:`spyblianalyzer.fitting` produces a non-finite ``R2`` in two ways, and
#: both belong here. It sets NaN deliberately when the data have no variance,
#: where there is no total sum of squares to compare the residuals with. NaN
#: also arrives from a gap in the input: the residuals are taken over the
#: samples that exist, while the total sum of squares is taken over the trace as
#: supplied, so one missing sample makes ``R2`` NaN while every parameter and
#: its error come back looking excellent. Nothing objected to either, because
#: ``nan < POOR_FIT_R2`` is False and every other gate asks about the
#: parameters.
#:
#: What must stay silent is the third case, which is not this one: a row of a
#: cached quality table written before there was an ``R2`` column at all. That
#: is an absent diagnostic, and absence has always meant "not measured" rather
#: than "failed". The two are told apart by passing ``R2=None`` for absent and
#: the float itself for recorded -- never NaN for absent.
VERDICT_FIT_QUALITY_UNKNOWN = "fit quality not measured"

#: The codes that mean "not usable as a result". This is the one predicate
#: shared by every decision point -- :meth:`SweepResult.best` refusing to
#: recommend a fit, the degenerate exclusion in
#: :meth:`SweepResult.mean_quality`, and
#: :func:`spyblianalyzer.plotting.plot_final_figure` withholding the constants.
#: They used to test only convergence and the raw fitted parameters, which left
#: out the derived ``KD``: a fit whose ``KD`` carried a 100% error was named
#: ``not determined`` by the verdict and flagged ``KD not determined`` in the
#: quality table, and was recommended, averaged and printed anyway.
#:
#: :data:`VERDICT_ORDER_OF_MAGNITUDE` is deliberately absent. A ``KD`` good to
#: an order of magnitude is a result, just a coarse one, and excluding it would
#: throw away weak binders for being weak.
#:
#: :data:`VERDICT_NOT_FITTED` is absent for a different reason: nothing was
#: computed, so there is no result to refuse. A series fitted with
#: ``model: "None"`` is a trace shown for comparison.
UNUSABLE_VERDICTS = (VERDICT_DID_NOT_CONVERGE, VERDICT_NOT_DETERMINED,
                     VERDICT_FIT_QUALITY_UNKNOWN)

#: The names :meth:`FitResult.as_dict` appends that are not fitted parameters.
#: They are computed exactly from the residuals and have no standard error, so
#: "did the data determine this?" is not a question about them -- asking it
#: would turn "no error was estimated" into "the error is zero".
QUALITY_MEASURE_NAMES = ("sum_of_squared_residuals", "RMSE", "RMSE/range (%)", "R2")

#: Written wherever a diagnostic genuinely does not apply, in place of an
#: empty cell. A blank in a diagnostics column is read as "fine" or as
#: "nobody filled this in", and neither is what "no fit was attempted" means.
NOT_APPLICABLE = "n/a"

#: Written in place of a condition number when the covariance was singular.
#: :attr:`FitResult.condition_number` is ``None`` there, and ``None`` written
#: to CSV is an empty cell -- which in a column of otherwise large numbers
#: reads as the *best* case. It is the worst: a singular covariance means the
#: fit determined nothing at all. So it is spelled out rather than left blank.
SINGULAR_CONDITION_NUMBER = "singular (no covariance)"

#: Written when a covariance exists but its condition number did not come back
#: finite. Distinct from :data:`SINGULAR_CONDITION_NUMBER` because the causes
#: differ: one is a rank-deficient fit, the other a numerical failure to
#: measure one. Both are still not blank.
UNCOMPUTABLE_CONDITION_NUMBER = "not computable"

#: Columns of the long results table, in order. The first four are what every
#: earlier version of this file held, and stay where they were so an existing
#: reader of ``<name>_final_fit_results.csv`` keeps working.
RESULT_COLUMNS = ("Variant", "Parameter", "value", "sterr", "determined",
                  "verdict")

#: Columns of the per-sample diagnostics table, in order. ``verdict`` comes
#: early because it is the answer; the rest is the evidence for it.
FINAL_DIAGNOSTIC_COLUMNS = ("Variant", "fit_model", "verdict", "converged",
                            "covariance_available", "n_unidentifiable",
                            "unidentifiable", "condition_number")

#: Separator between parameter names in the ``unidentifiable`` cell. A
#: semicolon rather than a comma so the list survives being eyeballed, or
#: split, by someone who assumes commas separate CSV fields.
UNIDENTIFIABLE_SEPARATOR = "; "

MODELS = ("standard", "Yinf", "YinfLin", "YinfFrac", "localRmax", "None")

_ALIASES = {
    "standard": "standard",
    "yinf": "Yinf", "partial": "Yinf",
    "yinflin": "YinfLin", "partiallin": "YinfLin",
    "yinffrac": "YinfFrac", "yinf_frac": "YinfFrac",
    "local_rmax": "localRmax", "localrmax": "localRmax",
    "none": "None",
}


def _canonical(name: str) -> str:
    key = str(name).lower()
    if key not in _ALIASES:
        raise ValueError("unknown fit model %r; available: %s" % (name, list(MODELS)))
    return _ALIASES[key]


def verdict_code(converged: bool, n_undetermined_parameters: int,
                 KD_relative_error: float | None, *,
                 R2: float | None = None,
                 unjudged_KD_is_not_determined: bool = True) -> str:
    """Which verdict a fit earns, from the three facts the verdict turns on.

    The criterion itself, written once and with no reference to a
    :class:`FitResult`, so that :meth:`ConcentrationSeriesFit.verdict` -- the
    single source of truth for what a fit is worth -- and the gates in
    :mod:`spyblianalyzer.sweep` and :mod:`spyblianalyzer.plotting` agree by
    construction instead of by a second implementation. They did not: the gates
    tested convergence and the fitted parameters and nothing else, so the one
    case only the verdict knew about -- ``KD`` undetermined while both rates are
    fine -- passed every one of them.

    ``n_undetermined_parameters`` counts the *fitted* parameters whose standard
    error reaches their own value (:meth:`FitResult.unidentifiable`), which is
    every one of them when the covariance was singular. ``KD_relative_error`` is
    ``abs(KD_error / KD)``: the exported quantity that is not a fitted parameter
    and that no per-parameter check can see.

    ``unjudged_KD_is_not_determined`` decides the case where
    ``KD_relative_error`` is ``None`` or non-finite, which the callers mean
    differently. On a live fit it means nothing usable came back for ``KD``, so
    the default reports it as undetermined -- which is what
    :meth:`ConcentrationSeriesFit.verdict` has always done. On a row of
    :meth:`SweepResult.quality` read back from a CSV it usually means the column
    was never written, and absence of a diagnostic there has always meant "not
    measured" rather than "failed"; that caller passes ``False`` and consumes
    only :func:`not_a_result`, never the code itself.

    ``R2`` is the fit quality, and it follows the same absent/recorded rule as
    a separate argument rather than by overloading NaN: ``None`` means no
    ``R2`` was recorded, which stays silent, while a recorded ``R2`` that is not
    finite earns :data:`VERDICT_FIT_QUALITY_UNKNOWN`. A caller reading a row
    must therefore pass ``None`` when the column is missing and the float when
    it is there -- ``float("nan")`` means "computed, and not finite".

    It is asked last of the three, after the parameters and before ``KD``'s own
    error, so a fit that failed in a more specific way is still named by that
    failure: "the data did not determine kass" says more than "the fit quality
    was not measured", and both refuse the fit.
    """
    if not converged:
        return VERDICT_DID_NOT_CONVERGE
    if n_undetermined_parameters > 0:
        return VERDICT_NOT_DETERMINED
    if R2 is not None and not np.isfinite(R2):
        return VERDICT_FIT_QUALITY_UNKNOWN
    if KD_relative_error is None or not np.isfinite(KD_relative_error):
        return (VERDICT_NOT_DETERMINED if unjudged_KD_is_not_determined
                else VERDICT_USABLE)
    if KD_relative_error >= KD_NOT_DETERMINED_ERROR:
        return VERDICT_NOT_DETERMINED
    if KD_relative_error >= KD_ORDER_OF_MAGNITUDE_ERROR:
        return VERDICT_ORDER_OF_MAGNITUDE
    return VERDICT_USABLE


def not_a_result(converged: bool, n_undetermined_parameters: int,
                 KD_relative_error: float | None, *,
                 R2: float | None = None,
                 unjudged_KD_is_not_determined: bool = True) -> bool:
    """Whether a fit with these facts must not be used as a result.

    :func:`verdict_code` compared with :data:`UNUSABLE_VERDICTS`, for a caller
    holding the facts rather than the fit -- :func:`spyblianalyzer.sweep.
    is_degenerate`, which judges a row of a quality table that has usually been
    through a CSV. A caller holding the fit itself uses
    :meth:`ConcentrationSeriesFit.not_a_result`.
    """
    return verdict_code(
        converged, n_undetermined_parameters, KD_relative_error, R2=R2,
        unjudged_KD_is_not_determined=unjudged_KD_is_not_determined
    ) in UNUSABLE_VERDICTS


@dataclass
class ConcentrationSeriesFit:
    """A fitted concentration series, with the data it was fitted to."""

    label: str
    model: str
    times: np.ndarray
    signal: np.ndarray
    phase_breaks: list[float]
    concentrations_nM: np.ndarray
    result: FitResult | None
    KD: float | None = None
    KD_error: float | None = None
    fit_times: np.ndarray | None = None
    fit_signal: np.ndarray | None = None
    # Keep instrument labels separate from concentrations adjusted for a fit.
    analyte: str | None = None
    nominal_nM: tuple[float, ...] = ()

    @property
    def kass(self) -> float | None:
        return float(self.result.parameters[0]) if self.result is not None else None

    @property
    def kdiss(self) -> float | None:
        return float(self.result.parameters[1]) if self.result is not None else None

    @property
    def converged(self) -> bool:
        """Whether the solver converged *and* moved off its initial guess.

        Forwarded from :attr:`FitResult.converged` so that a caller holding a
        fit -- which is what :func:`spyblianalyzer.workflow.finalise` hands
        back -- can ask without reaching into ``fit.result``, which is ``None``
        for an unfitted series and would need guarding at every call site.

        ``False`` when nothing was fitted at all: no solver ran, so it did not
        converge. :meth:`verdict` is what distinguishes the two, reporting
        ``"not fitted"`` rather than ``"did not converge"``.
        """
        return bool(self.result.converged) if self.result is not None else False

    @property
    def covariance_available(self) -> bool:
        """Whether the solver produced a covariance; ``False`` if unfitted.

        The single most important bit in the whole diagnostic set: when this
        is ``False`` every standard error in the exported table is ``0.0``,
        and those zeros are not small errors, they are absent ones.
        """
        return (bool(self.result.covariance_available)
                if self.result is not None else False)

    @property
    def condition_number(self) -> float | None:
        """Condition number of the covariance, or ``None`` if there is none.

        ``None`` carries two different meanings -- no covariance at all, or one
        whose condition number did not come back finite -- which is why the
        exported table writes :data:`SINGULAR_CONDITION_NUMBER` or
        :data:`UNCOMPUTABLE_CONDITION_NUMBER` instead of an empty cell.
        """
        return self.result.condition_number if self.result is not None else None

    @property
    def unidentifiable_parameters(self) -> list[str]:
        """Names of the parameters the data did not pin down; ``[]`` if unfitted.

        Every parameter is named when the covariance was unavailable, because
        then none of them was determined -- see
        :meth:`FitResult.unidentifiable`.
        """
        return list(self.result.unidentifiable()) if self.result is not None else []

    @property
    def KD_relative_error(self) -> float | None:
        """``abs(KD_error / KD)``, or None when it cannot be judged.

        None rather than a number when the solver returned no covariance: the
        standard errors are all 0.0 in that case, so a ratio computed from them
        would come out as 0.0 and read as a perfectly determined ``KD`` --
        which is the exact inverse of the truth. None is also returned when
        either number is missing or non-finite. A ``KD`` fitted to exactly zero
        has no scale to be relative to and gives infinity.
        """
        if self.result is None or not self.result.covariance_available:
            return None
        if self.KD is None or self.KD_error is None:
            return None
        value, error = float(self.KD), float(self.KD_error)
        if not np.isfinite(value) or not np.isfinite(error):
            return None
        if value == 0.0:
            return float("inf")
        return abs(error / value)

    def verdict(self) -> str:
        """What this fit is good for, in one phrase.

        One of:

        ``"usable"``
            Every parameter was determined and ``KD`` carries a relative error
            below :data:`KD_ORDER_OF_MAGNITUDE_ERROR`.
        ``"order of magnitude only"``
            ``KD``'s relative error is between
            :data:`KD_ORDER_OF_MAGNITUDE_ERROR` and 1. The number places the
            binder on a scale; it does not support comparing it with another
            binder of the same scale.
        ``"not determined: <names>"``
            Those parameters have a standard error at least as large as
            themselves, so the data are consistent with anything from about
            zero to about twice the fitted value. When the covariance was
            singular every parameter is named, because then nothing was
            determined at all. ``KD (M)`` is named when the propagated error on
            ``KD`` reaches ``KD`` itself even though each rate constant
            individually stayed under the line.
        ``"did not converge"``
            The solver stopped without a convergence code, or handed the
            initial guess straight back (see :attr:`FitResult.converged`).
        ``"fit quality not measured: R2 = <value>"``
            ``R2`` was computed and is not finite, so nothing says whether the
            curve follows the data -- see
            :data:`VERDICT_FIT_QUALITY_UNKNOWN`. Reported after the parameter
            checks, so it is what is left when every parameter *was*
            determined.

        A series that was never fitted -- ``model: "None"``, used to plot a
        non-binder or a reference trace -- reports ``"not fitted"``, which is
        none of the four because no fit was attempted.

        The verdict comes from :attr:`FitResult.parameter_names` and
        :meth:`FitResult.unidentifiable`, never from the keys of
        :meth:`parameters`: that mapping also carries ``KD (M)`` and the four
        quality measures, which have no standard error, so counting its keys
        would silently mix "no error was estimated" with "the error is small".

        The choice between the five answers is made by :func:`verdict_code` and
        this method only names what it found, so that :meth:`not_a_result` --
        which is what ``best()``, the pipeline ranking and the publication
        figure gate on -- cannot come to a different conclusion than the
        sentence printed beside the numbers.
        """
        code = self.verdict_code()
        if code == VERDICT_FIT_QUALITY_UNKNOWN:
            # The value is quoted because "not measured" invites the question of
            # what came back instead, and the answer distinguishes a trace with
            # no variance from one with a gap in it.
            return "%s: R2 = %s" % (code, self.result.R2)
        if code != VERDICT_NOT_DETERMINED:
            return code
        # Nothing among the fitted parameters leaves only KD itself: each rate
        # stayed under the line and their errors combined in quadrature.
        undetermined = self.result.unidentifiable() or ["KD (M)"]
        return "%s: %s" % (code, ", ".join(undetermined))

    def verdict_code(self) -> str:
        """:meth:`verdict` without the parameter names: one of the codes.

        ``VERDICT_NOT_FITTED`` for a series that was never fitted, and
        otherwise :func:`verdict_code` applied to this fit's own convergence,
        count of undetermined parameters and :attr:`KD_relative_error`.
        """
        if self.result is None:
            return VERDICT_NOT_FITTED
        return verdict_code(bool(self.result.converged),
                            len(self.result.unidentifiable()),
                            self.KD_relative_error,
                            R2=self.result.R2)

    def not_a_result(self) -> bool:
        """Whether this fit must not be recommended, averaged or quoted.

        The shared predicate, and the only question the gates ask: whatever
        :meth:`verdict` calls ``not determined`` or ``did not converge`` is
        refused by :meth:`SweepResult.best`, left out of the average in
        :meth:`SweepResult.mean_quality` and withheld by
        :func:`spyblianalyzer.plotting.plot_final_figure`. That includes a
        ``KD`` whose propagated error reaches ``KD`` itself while both rate
        constants are individually determined, which is the case the gates used
        to let through -- ``KD`` is the number the experiment is done for.

        ``False`` for ``"order of magnitude only"``: a coarse result is still a
        result. ``False`` too for a series that was never fitted, where nothing
        was computed and so nothing is being refused; a caller that needs to
        tell those apart reads :meth:`verdict_code`.
        """
        return self.verdict_code() in UNUSABLE_VERDICTS

    def parameters(self) -> dict:
        """``name -> (value, standard_error)``, with ``KD (M)`` appended.

        Not a list of the fit's free parameters: ``KD (M)`` and the four
        quality measures are appended, and none of those has a standard error
        from the covariance. Read :attr:`FitResult.parameter_names` when you
        want the fitted parameters themselves.
        """
        if self.result is None:
            return {}
        out = self.result.as_dict()
        out["KD (M)"] = (self.KD, self.KD_error)
        return out

    def is_determined(self, name: str) -> bool | None:
        """Whether the data pinned down one exported quantity.

        ``name`` is a key of :meth:`parameters`. ``None`` means the question
        does not apply -- for the quality measures in
        :data:`QUALITY_MEASURE_NAMES`, which are exact functions of the
        residuals rather than estimated quantities, and for a series that was
        never fitted.

        ``KD (M)`` is judged on its own propagated relative error rather than
        on its name appearing in :meth:`FitResult.unidentifiable`, which only
        ever lists fitted parameters. ``kass`` and ``kdiss`` can each sit under
        the ``error >= value`` line while their errors combine in quadrature to
        put ``KD`` over it, and ``KD`` is the number the experiment was done
        for, so it is judged directly.

        A fit that did not converge determines nothing, whatever the
        covariance says about it: the standard errors are evaluated at a point
        the solver never argued was the solution.
        """
        if self.result is None:
            return None
        if name in QUALITY_MEASURE_NAMES:
            return None
        if not self.result.converged:
            return False
        if name == "KD (M)":
            relative = self.KD_relative_error
            return (relative is not None and np.isfinite(relative)
                    and relative < KD_NOT_DETERMINED_ERROR)
        return name not in self.result.unidentifiable()

    def to_frame(self) -> pd.DataFrame:
        """One row per fitted quantity, each carrying whether it can be used.

        Columns are ``Variant``, ``Parameter``, ``value``, ``sterr`` -- all
        unchanged, so a reader or script that knows the old file still finds
        what it knows -- plus two that say how much the number is worth:

        ``determined``
            ``yes``/``no`` for this row's own quantity, from
            :meth:`is_determined`, and :data:`NOT_APPLICABLE` for the quality
            measures, which have no standard error to judge. This is the
            column that is genuinely per row: in a long table the standard
            error sits next to the value it belongs to, and so should the
            answer to "is that error smaller than the value?", which is not a
            comparison a reader should have to do by eye across ten rows of
            exponents.
        ``verdict``
            :meth:`verdict` for the whole fit, repeated on every row of that
            fit. It is deliberately redundant. The alternative is to write it
            once elsewhere, and then the ``KD (M)`` row -- the one number that
            gets copied into a paper -- would not say beside itself that the
            fit it came from determined nothing. ``determined`` cannot replace
            it either: a ``KD`` whose relative error is 0.5 is "determined" by
            the ``error < value`` rule and still only good for an order of
            magnitude, which is the distinction
            :data:`KD_ORDER_OF_MAGNITUDE_ERROR` draws and only the verdict
            carries.

        A series that was never fitted has no quantities, so this is an empty
        frame -- with the columns still present, so concatenating it with
        fitted ones does not silently drop them. Those samples are still
        listed by :meth:`diagnostics`, which reports one row per sample rather
        than one per number.
        """
        verdict = self.verdict()
        rows = []
        for name, (value, error) in self.parameters().items():
            determined = self.is_determined(name)
            rows.append({
                "Variant": self.label, "Parameter": name,
                "value": value, "sterr": "" if error is None else error,
                "determined": (NOT_APPLICABLE if determined is None
                               else ("yes" if determined else "no")),
                "verdict": verdict,
            })
        return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))

    def diagnostics(self) -> dict:
        """One row's worth of "can this fit be trusted", as a plain mapping.

        Keyed by :data:`FINAL_DIAGNOSTIC_COLUMNS`. This is the per-fit detail
        that has no place on every row of :meth:`to_frame` -- the solver's
        convergence, whether a covariance existed, which parameters were
        undetermined, and the conditioning -- collected so
        :func:`spyblianalyzer.workflow.finalise` can write it beside the
        results and a caller can read it without unpacking
        :class:`FitResult`.

        Every cell is filled. Where a diagnostic does not apply the value is
        :data:`NOT_APPLICABLE` rather than an empty cell, and a condition
        number that does not exist is spelled out (see
        :data:`SINGULAR_CONDITION_NUMBER`): in a diagnostics table a blank is
        read as "nothing wrong", which is exactly backwards for a fit whose
        covariance was singular.
        """
        if self.result is None:
            return {
                "Variant": self.label, "fit_model": self.model,
                "verdict": self.verdict(),
                "converged": NOT_APPLICABLE,
                "covariance_available": NOT_APPLICABLE,
                "n_unidentifiable": NOT_APPLICABLE,
                # Empty rather than "n/a": there is no parameter list to be
                # missing, because no parameters were fitted.
                "unidentifiable": "",
                "condition_number": NOT_APPLICABLE,
            }

        unidentifiable = self.unidentifiable_parameters
        if not self.covariance_available:
            condition: float | str = SINGULAR_CONDITION_NUMBER
        elif self.condition_number is None:
            condition = UNCOMPUTABLE_CONDITION_NUMBER
        else:
            condition = float(self.condition_number)

        return {
            "Variant": self.label, "fit_model": self.model,
            "verdict": self.verdict(),
            "converged": bool(self.converged),
            "covariance_available": bool(self.covariance_available),
            "n_unidentifiable": len(unidentifiable),
            "unidentifiable": UNIDENTIFIABLE_SEPARATOR.join(unidentifiable),
            "condition_number": condition,
        }

    def source_data(self) -> pd.DataFrame:
        """The plotted trace and the fitted curve, as journals ask for."""
        block = {"%s Time (s)" % self.label: pd.Series(self.times),
                 "%s Binding (nm)" % self.label: pd.Series(self.signal)}
        if self.fit_times is not None:
            block["%s FIT Time (s)" % self.label] = pd.Series(self.fit_times)
            block["%s FIT Binding (nm)" % self.label] = pd.Series(self.fit_signal)
        return pd.DataFrame(block)

    def summary(self) -> str:
        """Report fitted constants, then the verdict and condition number.

        Parameter scaling affects the condition number. Compare it only across
        fits of the same model.
        """
        if self.result is None:
            return "%s: not fitted" % self.label
        head = ("%s: KD = %.4g M (kass %.4g 1/Ms, kdiss %.4g 1/s), "
                "R2 = %.4f, RMSE/range = %.2f%%"
                % (self.label, self.KD, self.kass, self.kdiss,
                   self.result.R2, self.result.RMSE_over_range_percent))
        condition = self.result.condition_number
        tail = "      verdict: %s" % self.verdict()
        if condition is not None:
            tail += ("  [covariance condition number %.1e, comparable only "
                     "between fits of one model]" % condition)
        return head + "\n" + tail


def _warn_about_window(message: str) -> None:
    """Warn when a requested smoothing window is too long for a phase."""
    warnings.warn(message.strip(), stacklevel=3)


def series_data(phases: PhaseSeries, window_length: int = 111,
                polyorder: int = 2, smoothing_stride: int = 20):
    """Flatten the phases for fitting.

    Returns ``(signal, times, smoothed_signal, smoothed_times, phase_breaks)``.
    The baseline is excluded: the fit starts at the first association.

    The smoothed copy is decimated by ``smoothing_stride`` and trimmed by one
    stride at each end, where the Savitzky-Golay window runs off the data.

    Short phases use the same window adjustment as during preparation.
    """
    times, signal, breaks = PhaseSeries(phases).concatenated()
    smooth_times, smooth_signals = [], []
    keep = slice(smoothing_stride, -smoothing_stride, smoothing_stride)
    for name, (t, y) in phases.items():
        if name == "baseline":
            continue
        n_measured = int(np.count_nonzero(~np.isnan(np.asarray(y, dtype=float))))
        window = _window_for(n_measured, window_length, name, polyorder=polyorder,
                             emit=_warn_about_window)
        smooth_times.append(t[keep])
        smooth_signals.append(smooth(y, window, polyorder)[keep])
    smoothed_times = np.hstack(smooth_times) if smooth_times else None
    smoothed_signal = np.hstack(smooth_signals) if smooth_signals else None
    return signal, times, smoothed_signal, smoothed_times, breaks


def _build_model(model: str, concentrations_M, concentrations_nM, breaks,
                 guesses, Rmax_guess):
    """Model callable, initial parameters and parameter names for one model.

    Per-concentration parameters are named from ``concentrations_nM`` as given,
    not from ``concentrations_M`` converted back: 25 nM round-tripped through
    molar comes back as 25.000000000000004, which would end up in the column
    headings of every exported table.
    """
    kass_guess, kdiss_guess = guesses
    names = ["kass (1/Ms)", "kdiss (1/s)", "Rmax"]
    n = len(concentrations_M)

    if model == "standard":
        def fun(t, p):
            return models.simulate_standard(t, p, analyte_conc=concentrations_M, Tbreak=breaks)
        return fun, [kass_guess, kdiss_guess, Rmax_guess], names

    if model == "Yinf":
        def fun(t, p):
            return models.simulate_partial_dissociation(
                t, p[0], p[1], Rmax_guess_or_list=p[2], Ytinf_guess_or_list=p[3:],
                analyte_conc=concentrations_M, Tbreak=breaks,
                constrain_multiple_Ytinf_to_maxPreviousOne=True)
        # Plateaus start slightly apart and increasing, so the ordering
        # constraint is satisfied by the initial guess.
        guess = [kass_guess, kdiss_guess, Rmax_guess] + [0.001 * j for j in range(n)]
        return fun, guess, names + ["Yinf%s" % c for c in _format_nM(concentrations_nM)]

    if model == "YinfFrac":
        def fun(t, p):
            return models.simulate_partial_dissociation(
                t, p[0], p[1], Rmax_guess_or_list=p[2], Ytinf_guess_or_list=p[3],
                Ytinf_guess_is_fraction_of_associationEnd=True,
                analyte_conc=concentrations_M, Tbreak=breaks,
                constrain_multiple_Ytinf_to_maxPreviousOne=True)
        return (fun, [kass_guess, kdiss_guess, Rmax_guess, 0.33],
                names + ["YinfFraction_of_associationEnd"])

    if model == "YinfLin":
        def fun(t, p):
            return models.simulate_partial_dissociation_linear_Yinf(
                t, p, analyte_conc=concentrations_M, Tbreak=breaks,
                constrain_multiple_Ytinf_to_maxPreviousOne=True)
        guess = [kass_guess, kdiss_guess, 0.1, 0.001, Rmax_guess]
        return fun, guess, names[:2] + ["Yinf_slope", "Yinf_intercept"] + names[2:]

    if model == "localRmax":
        def fun(t, p):
            return models.simulate_standard(
                t, p[:2], local_params=p[2:],
                analyte_conc=concentrations_M, Tbreak=breaks)
        guess = [kass_guess, kdiss_guess] + [Rmax_guess] * n
        return fun, guess, names[:2] + ["Rmax%s" % c for c in _format_nM(concentrations_nM)]

    raise ValueError("unhandled model %r" % model)


def _format_nM(concentrations_nM):
    """Concentrations as they appear in parameter names: 25.0 becomes 25."""
    out = []
    for c in concentrations_nM:
        c = float(c)
        out.append(int(c) if c.is_integer() else c)
    return out


def fit_concentration_series(
    phases: PhaseSeries,
    concentrations_nM: Sequence[float],
    model: str = "standard",
    kass_kdiss_guess: Sequence[float] = (30000.0, 0.1),
    Rmax_guess: float | None = None,
    label: str = "",
    fit_smoothed: bool = False,
    window_length: int = 111,
    polyorder: int = 2,
    smoothing_stride: int = 20,
    remove_last_n_points: int | None = None,
    fit_curve_points: int = 3000,
    initial_parameters: Sequence[float] | None = None,
) -> ConcentrationSeriesFit:
    """Fit one sensor's whole concentration series.

    ``phases`` must be corrected already (aligned, reference subtracted if
    wanted). ``concentrations_nM`` gives the analyte concentration of each
    association, in order.

    ``Rmax_guess`` defaults to 1.2x the largest signal -- slightly above the
    observed maximum, since the trace rarely reaches saturation.

    ``remove_last_n_points`` trims the end of the last dissociation, which is
    useful when the final phase drifts.
    """
    model = _canonical(model)
    # The config's own check, for a ladder that did not come through one.
    from .config import check_analyte_concentrations
    check_analyte_concentrations(
        concentrations_nM.tolist() if isinstance(concentrations_nM, np.ndarray)
        else concentrations_nM, where="concentrations_nM")
    concentrations_nM = np.asarray(concentrations_nM, dtype=float)
    concentrations_M = 1e-9 * concentrations_nM

    if remove_last_n_points == 0:
        remove_last_n_points = None
    elif remove_last_n_points is not None and remove_last_n_points > 0:
        remove_last_n_points = -remove_last_n_points

    # Workflow fits already receive the selected trace.
    if fit_smoothed and model != "None":
        signal, times, smoothed_signal, smoothed_times, breaks = series_data(
            phases, window_length=window_length, polyorder=polyorder,
            smoothing_stride=smoothing_stride)
    else:
        times, signal, breaks = PhaseSeries(phases).concatenated()
    signal = signal[:remove_last_n_points]
    times = times[:remove_last_n_points]

    if model == "None":
        return ConcentrationSeriesFit(
            label=label, model=model, times=times, signal=signal,
            phase_breaks=breaks, concentrations_nM=concentrations_nM, result=None)

    if Rmax_guess is None:
        # np.nanmax rather than max(): a gap in the trace makes the built-in
        # max return NaN whenever it happens to meet the gap first, and an
        # initial guess of NaN is a fit of nothing at all. Identical on a trace
        # with nothing missing.
        Rmax_guess = 1.2 * np.nanmax(signal)

    fun, guess, names = _build_model(
        model, concentrations_M, concentrations_nM, breaks,
        kass_kdiss_guess, Rmax_guess)

    x_fit = smoothed_times if fit_smoothed else times
    y_fit = smoothed_signal if fit_smoothed else signal
    if initial_parameters is not None:
        if len(initial_parameters) != len(names):
            raise ValueError(f"{model} needs starting values for {names}")
        guess = initial_parameters
    result = fit_curve(fun, x_fit, y_fit, guess, parameter_names=names)

    KD, KD_error = dissociation_constant(
        result.parameters[0], result.parameters[1],
        result.parameter_errors[0], result.parameter_errors[1])

    # The fitted curve must stay inside the measured range: the model keys
    # each phase off the boundary times, so extrapolating shifts the phases.
    fit_times, fit_signal = result.curve(
        times, fun, num_points=max(fit_curve_points, len(times)), extra_fraction=0.0)

    return ConcentrationSeriesFit(
        label=label, model=model, times=times, signal=signal,
        phase_breaks=breaks, concentrations_nM=concentrations_nM,
        result=result, KD=KD, KD_error=KD_error,
        fit_times=fit_times, fit_signal=fit_signal)
