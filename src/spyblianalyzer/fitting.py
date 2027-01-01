"""Fit curves with ``scipy.optimize.leastsq`` and return a :class:`FitResult`.

Bounds add a soft penalty to the residuals. R2 and RMSE use the fitted
points. When there are residual degrees of freedom, scale the covariance
by the reduced chi-square to estimate parameter errors.

Check ``covariance_available`` before interpreting those errors. If the
solver returns no covariance, the reported zeros are placeholders retained
for compatibility.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize

__all__ = ["FitResult", "fit_curve", "fit_curve_global", "propagate_error",
           "dissociation_constant",
           "diagnostic_dissociation_constant_error_with_covariance"]

# Stand-in for "no bound on this side". The original used this specific integer
# and compared against it by equality, so an actual bound of this value would
# be treated as absent.
UNBOUNDED = 9942515536

# Weight of the out-of-bounds penalty added to every residual.
_BOUND_PENALTY = 1e9

_MAXFEV = 100000


@dataclass
class FitResult:
    """Outcome of one least-squares fit.

    ``covariance`` is the covariance matrix of the fitted parameters, scaled by
    the reduced chi-square just as ``parameter_errors`` is, so its diagonal is
    the square of those errors. ``covariance_available`` records whether the
    solver produced a covariance at all: ``scipy.optimize.leastsq`` returns
    ``None`` for a singular Jacobian, which means the fit determined *nothing*.
    The historical behaviour stores a standard error of ``0.0`` in that case,
    which any ``error >= abs(value)`` rule reads as a perfectly determined
    parameter -- the exact inverse of the truth. ``parameter_errors`` keeps
    those zeros, because published numbers and the regression baselines depend
    on them; the flag is what tells the two situations apart, and
    :meth:`unidentifiable` uses it.

    ``parameter_guess`` is the initial parameter vector in the same order as
    ``parameters``, which is what lets a fit that never moved be recognised
    (see :attr:`converged`).
    """

    parameters: np.ndarray
    parameter_errors: np.ndarray
    sum_of_squared_residuals: float
    reduced_chi2: float | None
    R2: float
    RMSE: float
    RMSE_over_range_percent: float
    parameter_names: list[str] = field(default_factory=list)
    success: int | None = None
    n_function_evaluations: int | None = None
    message: str | None = None
    #: Covariance of the fitted parameters, scaled by ``reduced_chi2``.
    covariance: np.ndarray | None = None
    #: False when the solver returned no covariance (singular Jacobian).
    #: Constructed results default to False; the fitters set it explicitly.
    covariance_available: bool = False
    #: Initial parameter vector, ordered like ``parameters``.
    parameter_guess: np.ndarray | None = None

    def as_dict(self) -> dict:
        """Flat mapping of ``name -> (value, standard_error)`` plus fit quality."""
        out = {}
        for i, value in enumerate(self.parameters):
            name = self.parameter_names[i] if i < len(self.parameter_names) else "p%d" % i
            err = self.parameter_errors[i] if i < len(self.parameter_errors) else np.nan
            out[name] = (float(value), float(err))
        out["sum_of_squared_residuals"] = (float(self.sum_of_squared_residuals), None)
        out["RMSE"] = (float(self.RMSE), None)
        out["RMSE/range (%)"] = (float(self.RMSE_over_range_percent), None)
        out["R2"] = (float(self.R2), None)
        return out

    def _parameter_name(self, index: int) -> str:
        """Name of parameter ``index``, falling back to ``p0``, ``p1``, ... .

        ``parameter_names`` may be shorter than ``parameters``; the fallback is
        the one :meth:`as_dict` uses, so the diagnostics and the exported
        tables call a parameter by the same name.
        """
        if index < len(self.parameter_names):
            return self.parameter_names[index]
        return "p%d" % index

    def _parameter_error(self, index: int) -> float:
        """Standard error of parameter ``index``, NaN where none was recorded."""
        if index < len(self.parameter_errors):
            return float(self.parameter_errors[index])
        return float("nan")

    def unidentifiable(self, threshold: float = 1.0) -> list[str]:
        """Names of the parameters the data did not pin down.

        A parameter is reported when its standard error is at least
        ``threshold`` times the magnitude of its own fitted value. The default
        of 1.0 is definitional, not a tuning knob: an error as large as the
        value means the data are consistent with anything from about zero to
        about twice the fitted number, so the fit did not determine it. A
        smaller threshold flags borderline parameters, but 1.0 is the line that
        means something.

        When ``covariance_available`` is False, *every* parameter is reported.
        The Jacobian was singular, so nothing was determined -- and that is
        precisely the case ``parameter_errors`` cannot express, because it
        stores 0.0 there, which the comparison above would read as a perfectly
        determined parameter.

        A non-finite value or standard error also counts as unidentifiable:
        nothing usable came back for that parameter either.
        """
        names = [self._parameter_name(i) for i in range(len(self.parameters))]
        if not self.covariance_available:
            return names
        flagged = []
        for i, name in enumerate(names):
            value = float(self.parameters[i])
            error = self._parameter_error(i)
            if not np.isfinite(value) or not np.isfinite(error):
                flagged.append(name)
            elif abs(error) >= threshold * abs(value):
                flagged.append(name)
        return flagged

    @property
    def condition_number(self) -> float | None:
        """Condition number of ``covariance``, or None if there is none.

        This is the direct measure of a flat direction in parameter space: a
        large value means some combination of the parameters is barely
        constrained, so the fit can trade one against another without moving
        the residuals. It is ``None`` when no covariance is available -- a
        singular Jacobian, i.e. nothing determined at all -- and also when the
        computation does not come back finite.

        The number depends on how the parameters happen to be scaled: here
        ``kass`` is of order 1e5 while ``kdiss`` is of order 1e-2, which by
        itself makes the condition number large even for a good fit. Compare it
        between fits of the same model rather than against an absolute cut-off.
        """
        if self.covariance is None or not self.covariance_available:
            return None
        cov = np.asarray(self.covariance, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.size == 0:
            return None
        if not np.all(np.isfinite(cov)):
            return None
        try:
            value = float(np.linalg.cond(cov))
        except np.linalg.LinAlgError:
            return None
        return value if np.isfinite(value) else None

    @property
    def converged(self) -> bool:
        """Whether the solver reported success *and* actually moved.

        ``leastsq`` codes 1-4 mean it stopped on one of its convergence
        criteria, which on its own is not enough. A model whose residuals do
        not depend on the parameters has a zero Jacobian, and the solver then
        reports success while handing the initial guess straight back. That is
        not hypothetical on real data: fits return the guess
        ``(2.5e+05, 0.01)`` unchanged. So the parameters are compared with
        ``parameter_guess`` too. Exact equality is the right test: a fit that
        genuinely searched does not land bit for bit on its starting point.

        If no ``parameter_guess`` was recorded, the success code decides alone.
        """
        if self.success not in (1, 2, 3, 4):
            return False
        if self.parameter_guess is None:
            return True
        guess = np.asarray(self.parameter_guess, dtype=float)
        fitted = np.asarray(self.parameters, dtype=float)
        if guess.shape != fitted.shape:
            return True
        return bool(np.any(fitted != guess))

    @property
    def relative_errors(self) -> dict[str, float]:
        """``name -> abs(standard error / value)`` for every parameter.

        A parameter fitted to exactly zero has no scale to be relative to, so
        it maps to infinity instead of raising. Duplicate parameter names
        collapse into one entry, as they already do in :meth:`as_dict`, so a
        caller that gives two parameters the same name gets one result back
        for both.
        """
        out: dict[str, float] = {}
        for i, value in enumerate(self.parameters):
            error = self._parameter_error(i)
            scale = abs(float(value))
            out[self._parameter_name(i)] = abs(error) / scale if scale else float("inf")
        return out

    def predict(self, x, model: Callable) -> np.ndarray:
        """Evaluate ``model`` at ``x`` with the fitted parameters."""
        return model(np.asarray(x), self.parameters)

    def curve(self, x, model: Callable, num_points: int = 3000, extra_fraction: float = 0.0):
        """A smooth fitted curve over the range of ``x``.

        ``extra_fraction`` widens the range on both sides. It must stay 0 for
        single-cycle traces: the model keys each phase off the boundary times,
        so evaluating outside the measured range shifts the phases.
        """
        x = np.asarray(x, dtype=float)
        lo, hi = np.nanmin(x), np.nanmax(x)
        if hasattr(extra_fraction, "__len__") and len(extra_fraction) == 2:
            xs = np.linspace(extra_fraction[0], extra_fraction[1], num_points)
        else:
            pad = extra_fraction * (hi - lo)
            xs = np.linspace(lo - pad, hi + pad, num_points)
        return xs, self.predict(xs, model)


def _normalise_bounds(bounds: Sequence | None) -> list | None:
    """Turn ``None`` entries into the unbounded sentinel on both sides."""
    if bounds is None:
        return None
    out = []
    for entry in bounds:
        if entry is None:
            out.append((UNBOUNDED, UNBOUNDED))
            continue
        lower, upper = entry
        out.append((UNBOUNDED if lower is None else lower,
                    UNBOUNDED if upper is None else upper))
    return out


def _make_residual(model, bounds):
    """Residual function, with the soft out-of-bounds penalty if bounds apply."""
    if bounds is None:
        return lambda p, x, y: y - model(x, p)

    lower, upper = (np.array(a) for a in zip(*bounds, strict=True))
    upper_active = np.where(upper != UNBOUNDED)[0]
    lower_active = np.where(lower != UNBOUNDED)[0]

    def residual(p, x, y):
        penalty = (_BOUND_PENALTY * (p > upper)[upper_active].sum()
                   + _BOUND_PENALTY * (p < lower)[lower_active].sum())
        # Added to every residual rather than returned alone, so the function
        # stays differentiable inside the allowed region.
        return (y - model(x, p)) + penalty

    return residual


def fit_curve(
    model: Callable,
    xdata,
    ydata,
    parameter_guess: Sequence[float],
    bounds: Sequence | None = None,
    parameter_names: Sequence[str] | None = None,
) -> FitResult:
    """Fit ``model(x, parameters)`` to ``(xdata, ydata)`` by least squares.

    ``model`` takes the whole parameter vector as its second argument, rather
    than splatted arguments as ``scipy.optimize.curve_fit`` expects.
    """
    x_in = np.asarray(xdata)
    y_in = np.asarray(ydata)

    # Range of the data as supplied: RMSE/range is reported against this, so
    # it must be taken before any points are dropped.
    y_min, y_max = np.nanmin(y_in), np.nanmax(y_in)

    x_fit, y_fit = x_in, y_in
    if "float" in str(y_in.dtype) or "int" in str(y_in.dtype):
        keep = ~np.isnan(y_in)
        if not keep.all():
            x_fit, y_fit = x_in[keep], y_in[keep]
            keep_x = ~np.isnan(x_fit)
            if not keep_x.all():
                x_fit, y_fit = x_fit[keep_x], y_fit[keep_x]

    guess = np.array(parameter_guess, dtype=float)
    bounds = _normalise_bounds(bounds)
    residual = _make_residual(model, bounds)

    pfit, pcov, infodict, message, success = scipy.optimize.leastsq(
        residual, guess, args=(x_fit, y_fit), full_output=1, maxfev=_MAXFEV)

    ssr = float((residual(pfit, x_fit, y_fit) ** 2).sum())

    n_dof = len(y_fit) - len(guess)
    reduced_chi2 = None
    if n_dof > 0 and pcov is not None:
        reduced_chi2 = ssr / n_dof
        pcov = pcov * reduced_chi2

    errors = []
    for i in range(len(pfit)):
        try:
            errors.append(np.absolute(pcov[i][i]) ** 0.5)
        except (TypeError, IndexError):
            # leastsq returns pcov=None for a singular Jacobian. The 0.0 is
            # kept for compatibility; covariance_available below is what says
            # the fit determined nothing.
            errors.append(0.0)

    # Over the points that were fitted, like ssr. With no gap, y_fit is y_in
    # itself, so this is exactly the old arithmetic. With a gap, the old rule
    # took the total sum of squares over NaN and returned R2 = NaN for a fit
    # that was otherwise fine -- which refused every reference-subtracted fit
    # whose reference ran a shorter phase than the sample.
    ss_tot = float(((y_fit - np.mean(y_fit)) ** 2).sum())
    r2 = 1 - ssr / ss_tot if ss_tot else float("nan")
    rmse = float(np.sqrt(ssr / len(y_fit)))
    rmse_range = 100.0 * rmse / (y_max - y_min) if y_max != y_min else float("nan")

    return FitResult(
        parameters=np.array(pfit),
        parameter_errors=np.array(errors),
        sum_of_squared_residuals=ssr,
        reduced_chi2=reduced_chi2,
        R2=r2,
        RMSE=rmse,
        RMSE_over_range_percent=rmse_range,
        parameter_names=list(parameter_names) if parameter_names else [],
        success=success,
        n_function_evaluations=infodict.get("nfev"),
        message=message,
        covariance=None if pcov is None else np.array(pcov, dtype=float),
        covariance_available=pcov is not None,
        parameter_guess=guess.copy(),
    )


def fit_curve_global(
    model: Callable,
    xdata: Sequence,
    ydata: Sequence,
    parameter_guess: Sequence[float],
    local_parameter_indices: Sequence[int],
    parameter_names: Sequence[str] | None = None,
) -> FitResult:
    """Fit several traces at once, sharing some parameters between them.

    ``ydata`` is a list of traces and ``xdata`` a matching list of time
    arrays. Parameters at ``local_parameter_indices`` are fitted separately
    for each trace; the rest are shared.

    This is how the loading step estimates a common ``Rmax``: every sensor
    carries the same ligand capacity, but each was loaded at its own
    concentration.

    The returned ``parameters`` are the shared ones first, then each trace's
    local ones in order, which is not the order of ``parameter_guess``.

    **The traces need not be the same length.** They are not, as soon as any
    sensor has a gap, and the counts this function reports depend on getting
    that right: the residual is summed over every trace, so the degrees of
    freedom and the RMSE have to count every trace's points. They used to count
    the first trace's length -- multiplied by the number of traces for the
    degrees of freedom, and not multiplied at all for the RMSE. On traces of 20
    and 50 points that reported an RMSE 87% too large and a reduced chi-square
    81% out, and the reduced chi-square scales the covariance, so every
    parameter error inherited it.

    Gaps are dropped per trace, exactly as :func:`fit_curve` drops them, and
    only from the trace they are in.
    """
    guess = np.array(parameter_guess, dtype=float)
    local_parameter_indices = np.array(local_parameter_indices)

    local_guess = guess[local_parameter_indices]
    global_guess = np.array([guess[j] for j in range(len(guess))
                             if j not in local_parameter_indices])
    separator = len(global_guess)
    n_traces = len(ydata)

    if n_traces > len(local_guess):
        # One guess per local parameter, reused for every trace.
        packed = np.hstack([global_guess] + [local_guess.copy() for _ in range(n_traces)])
        n_local = len(local_guess)
    else:
        if len(local_guess) % n_traces != 0:
            raise ValueError(
                "%d local parameter guesses is not a multiple of the %d traces"
                % (len(local_guess), n_traces))
        packed = np.hstack((global_guess, local_guess.copy()))
        n_local = len(local_guess) // n_traces

    per_trace_x = hasattr(xdata[0], "__len__")
    # One x array per trace whether or not the caller shared one, so a trace can
    # be masked without touching any other. With nothing masked this is the same
    # array the caller passed, so the arithmetic below is unchanged.
    x_traces = [np.asarray(xdata[j]) if per_trace_x else np.asarray(xdata)
                for j in range(n_traces)]
    y_traces = [np.asarray(ydata[j]) for j in range(n_traces)]

    # Gaps come out per trace and stay out of that trace only: a missing sample
    # in one sensor must not shift, shorten or contaminate another. This is what
    # leaves the traces unequal in length, which is the case the counts below
    # exist to get right.
    x_fit, y_fit = [], []
    for x_trace, y_trace in zip(x_traces, y_traces, strict=True):
        keep = ~(np.isnan(np.asarray(x_trace, dtype=float))
                 | np.isnan(np.asarray(y_trace, dtype=float)))
        x_fit.append(x_trace if keep.all() else x_trace[keep])
        y_fit.append(y_trace if keep.all() else y_trace[keep])

    def residual(p, x, y):
        chunks = []
        for j in range(len(y)):
            local = list(p[separator:])[n_local * j: n_local * (j + 1)]
            chunks.append(np.asarray(y[j])
                          - model(np.asarray(x[j]), list(p)[:separator] + local))
        return np.concatenate(chunks)

    pfit, pcov, infodict, message, success = scipy.optimize.leastsq(
        residual, packed, args=(x_fit, y_fit), full_output=1, maxfev=_MAXFEV)

    ssr = float((residual(pfit, x_fit, y_fit) ** 2).sum())

    # Every trace's points, since ssr is summed over every trace. The free
    # parameters are the packed vector itself -- the shared ones once and each
    # trace's local ones once per trace -- rather than a count re-derived from
    # the guess, which over-counted whenever the caller supplied the local
    # guesses one per trace already.
    n_points_fitted = int(sum(len(trace) for trace in y_fit))
    n_dof = n_points_fitted - len(packed)
    reduced_chi2 = None
    if n_dof > 0 and pcov is not None:
        reduced_chi2 = ssr / n_dof
        pcov = pcov * reduced_chi2

    errors = []
    for i in range(len(pfit)):
        try:
            errors.append(np.absolute(pcov[i][i]) ** 0.5)
        except (TypeError, IndexError):
            # As in fit_curve: the 0.0 is kept, covariance_available reports it.
            errors.append(0.0)

    # As in fit_curve: R2, RMSE and the degrees of freedom all count the points
    # that were fitted. With no gap in any trace, each y_fit[j] is the caller's
    # own array, so this is exactly the old arithmetic.
    flat = np.concatenate([np.asarray(t) for t in y_fit])
    ss_tot = float(((flat - np.mean(flat)) ** 2).sum())
    rmse = float(np.sqrt(ssr / n_points_fitted))
    y_min, y_max = np.nanmin(flat), np.nanmax(flat)

    return FitResult(
        parameters=np.array(pfit),
        parameter_errors=np.array(errors),
        sum_of_squared_residuals=ssr,
        reduced_chi2=reduced_chi2,
        R2=1 - ssr / ss_tot if ss_tot else float("nan"),
        RMSE=rmse,
        RMSE_over_range_percent=100.0 * rmse / (y_max - y_min) if y_max != y_min else float("nan"),
        parameter_names=list(parameter_names) if parameter_names else [],
        success=success,
        n_function_evaluations=infodict.get("nfev"),
        message=message,
        covariance=None if pcov is None else np.array(pcov, dtype=float),
        covariance_available=pcov is not None,
        # The packed guess, not the one passed in: it is ordered like the
        # returned parameters (shared first, then each trace's locals), which
        # is what FitResult.converged compares against.
        parameter_guess=packed.copy(),
    )


def propagate_error(function: Callable, args: Sequence[float], errors: Sequence[float],
                    h: float = 0.00000001):
    """Value of ``function(*args)` and its error, by numerical differentiation.

    Partial derivatives come from a central difference with a fixed step ``h``
    and are combined in quadrature, correlations ignored.

    The step is absolute, not scaled to each argument. For an argument as large
    as ``kass`` (of order 1e5) a step of 1e-8 is close to the resolution of a
    float64, so the derivative carries some rounding noise. An adaptive step
    would be more accurate but would shift the reported errors, so the original
    fixed step is kept.
    """
    args = list(args)
    partials = []
    for i in range(len(args)):
        up = function(*(args[:i] + [args[i] + h] + args[i + 1:]))
        down = function(*(args[:i] + [args[i] - h] + args[i + 1:]))
        partials.append((((up - down) / (2.0 * h)) ** 2) * (errors[i] ** 2))
    return function(*args), float(np.sqrt(np.array(partials).sum(axis=0)))


def diagnostic_dissociation_constant_error_with_covariance(
        kass: float, kdiss: float, covariance, kass_index: int = 0,
        kdiss_index: int = 1) -> float | None:
    """KD standard error including rate covariance for automatic screening.

    The original sweep and finalise paths keep their regression-pinned errors.
    :func:`dissociation_constant` propagates in
    quadrature from the two standard errors, which is exact only if the two
    rates are uncorrelated; in a single-cycle fit they are strongly correlated,
    because a larger ``kass`` and a larger ``kdiss`` describe much the same
    curve. Keeping the off-diagonal term,

        (sigma_KD / KD)^2 = (s_kdiss / kdiss)^2 + (s_kass / kass)^2
                            - 2 cov(kass, kdiss) / (kass kdiss)

    gives the error the fit actually implies, so the size of the disagreement
    can be measured on real data.

    ``None`` when there is no usable covariance to read: no matrix at all (a
    singular Jacobian, where nothing was determined), one too small to hold
    both rates, or one that is not finite. The sign of the correction can make
    the variance negative by rounding on a near-degenerate fit, and it is
    clamped at zero there rather than returning a NaN that would read as a
    failure of the input.
    """
    if covariance is None:
        return None
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) <= max(kass_index, kdiss_index):
        return None
    if not np.all(np.isfinite(matrix)):
        return None
    kass, kdiss = float(kass), float(kdiss)
    if kass == 0.0 or kdiss == 0.0:
        return None
    variance_kass = matrix[kass_index, kass_index]
    variance_kdiss = matrix[kdiss_index, kdiss_index]
    covariance_term = matrix[kass_index, kdiss_index]
    relative_variance = (variance_kdiss / kdiss ** 2
                         + variance_kass / kass ** 2
                         - 2.0 * covariance_term / (kass * kdiss))
    if not np.isfinite(relative_variance):
        return None
    return abs(kdiss / kass) * float(np.sqrt(max(relative_variance, 0.0)))


def dissociation_constant(kass: float, kdiss: float,
                          kass_error: float, kdiss_error: float):
    """``KD = kdiss / kass`` in molar, with its propagated error."""
    return propagate_error(lambda x, y: x / y, [kdiss, kass], [kdiss_error, kass_error])
