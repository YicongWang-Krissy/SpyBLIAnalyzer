"""Kinetic models for BLI single-cycle (kinetic titration) experiments.

A single-cycle experiment runs one sensor through alternating association and
dissociation phases, raising the analyte concentration at each association.
The models here build the full predicted trace across all those phases, with
each phase starting from the signal the previous one ended at.

The sentinel returns (large constant arrays) are how the original code keeps
``scipy.optimize.leastsq`` inside the physical region: an unphysical parameter
set produces a huge residual instead of an exception. They are part of the
fitted result, so the constants are preserved exactly.
"""

from __future__ import annotations

import sys

import numpy as np

__all__ = [
    "R_eq",
    "association",
    "dissociation",
    "association_covalent",
    "simulate_standard",
    "simulate_partial_dissociation",
    "simulate_partial_dissociation_linear_Yinf",
]

# Sentinel magnitudes returned for unphysical parameters. Different models use
# different values; leastsq only needs them to be large, but changing them
# changes which local minimum is reached, so they are kept as they were.
_SENTINEL_TRACE = 1e5
_SENTINEL_RATE = 1e7
_SENTINEL_YTINF = 1e3


def R_eq(conc: float, kass: float, kdiss: float, Rmax: float) -> float:
    """Equilibrium response for a 1:1 interaction at ``conc`` (molar)."""
    return Rmax / (1.0 + kdiss / (kass * conc))


def association(t, params, Y0=0.0, T0=0.0):
    """Single association phase.

    ``params`` is ``[conc, kass, kdiss, Rmax]``, optionally with a trailing
    ``Ytinf`` that this phase ignores (it only matters for dissociation) but
    which callers pass through unchanged.
    """
    if len(params) == 5:
        conc, kass, kdiss, Rmax, _Ytinf = params
    else:
        conc, kass, kdiss, Rmax = params
    if kass <= 0 or kdiss < 0 or Rmax <= 0:
        return _SENTINEL_RATE * np.ones(t.shape)
    Req = R_eq(conc, kass, kdiss, Rmax)
    return (Y0 - Req) * np.exp(-(kass * conc + kdiss) * (t - T0)) + Req


def dissociation(t, params, Ytbreak=1.0, Tbreak=0.0, Ytinf=0.0):
    """Single dissociation phase, decaying towards ``Ytinf`` rather than zero.

    A five-element ``params`` carries its own ``Ytinf`` and overrides the
    keyword, which is how the partial-dissociation models pass it down.
    """
    if len(params) == 5:
        _, _, kdiss, _, Ytinf = params
        if kdiss < 0:
            return _SENTINEL_RATE * np.ones(t.shape)
        # A plateau above where dissociation started, or below zero, is
        # unphysical. This makes the fit sensitive to the initial guess.
        if Ytinf > Ytbreak:
            return _SENTINEL_YTINF * np.ones(t.shape)
        if Ytinf < 0:
            return _SENTINEL_YTINF * np.ones(t.shape)
    else:
        _, _, kdiss, _ = params
        if kdiss < 0:
            return _SENTINEL_RATE * np.ones(t.shape)
    return (Ytbreak - Ytinf) * np.exp(-kdiss * (t - Tbreak)) + Ytinf


def association_covalent(t, params, Y0=0.0, T0=0.0, kdiss=0.0):
    """Association with no measurable off-rate, as for SpyTag/SpyCatcher.

    ``params`` is ``[kass_times_conc, Rmax]``: the pseudo-first-order rate is
    fitted directly because the loading concentration is what we are after.
    """
    kass_times_conc, Rmax = params[0], params[1]
    if kass_times_conc <= 0 or Rmax <= 0:
        return _SENTINEL_RATE * np.ones(t.shape)
    Req = Rmax * kass_times_conc / (kass_times_conc + kdiss) if kdiss else Rmax
    return (Y0 - Req) * np.exp(-(kass_times_conc + kdiss) * (t - T0)) + Req


def _resolve_breaks(times, Tbreak, T0):
    """Normalise the phase boundaries into a list spanning the whole trace."""
    if not hasattr(Tbreak, "__len__"):
        t_breaks = [T0, Tbreak]
    else:
        t_breaks = list(Tbreak)
    if t_breaks[-1] < times[-1]:
        t_breaks = t_breaks + [times[-1]]
    if t_breaks[0] > T0:
        t_breaks = [T0] + t_breaks
    return t_breaks


def _phase_times(times, t0, t1, association_phase):
    """Times belonging to one phase, padded so boundary conditions land exactly.

    An association phase takes its closed interval, a dissociation phase the
    open one. Where the sampled times miss a boundary we insert it, evaluate,
    then drop it again so the returned trace lines up with ``times``.
    """
    if association_phase:
        sel = times[(times >= t0) & (times <= t1)]
    else:
        sel = times[(times > t0) & (times < t1)]
    rem_first = False
    if sel[0] > t0:
        sel = np.insert(sel, 0, t0)
        rem_first = True
    pop_last = False
    if sel[-1] < t1:
        sel = np.append(sel, [t1])
        pop_last = True
    return sel, rem_first, pop_last


def _trim(vals, rem_first, pop_last):
    if rem_first:
        vals = vals[1:]
    if pop_last:
        vals = vals[:-1]
    return vals


def _append(vals, chunk, baseline):
    """Accumulate a phase, stacking along the extra axis for multivalent models."""
    if len(chunk.shape) > 1:
        if vals is None:
            return np.vstack((baseline, chunk)) if len(baseline) > 0 else chunk
        return np.vstack((vals, chunk))
    if vals is None:
        return np.hstack((baseline, chunk))
    return np.hstack((vals, chunk))


def _finalise(vals, times, nextY0):
    """Restore the final boundary point and collapse multivalent traces."""
    if len(vals) == len(times) - 1:
        # The last break was excluded by the strict `<` on the dissociation
        # phase; its value was carried in nextY0.
        if len(vals.shape) > 1:
            vals = np.vstack((vals, nextY0))
        else:
            vals = np.append(vals, nextY0)
    if len(vals.shape) > 1:
        vals = vals.T
        return vals.sum(axis=0), vals
    return vals, None


def simulate_standard(
    times,
    parameters,
    analyte_conc=None,
    Tbreak=None,
    Y0=0.0,
    T0=None,
    Ytinf=0.0,
    local_params=None,
    association_function=association,
    dissociation_function=dissociation,
    full_return=False,
):
    """Full single-cycle trace for the standard 1:1 model with a global Rmax.

    ``parameters`` is ``[kass, kdiss, Rmax]``; the analyte concentration for
    each phase is taken from ``analyte_conc`` by phase index. ``local_params``
    supplies per-concentration parameters (used by the local-Rmax variant),
    flattened concentration by concentration.
    """
    if Tbreak is None:
        raise ValueError("simulate_standard requires Tbreak (the phase boundaries)")
    if analyte_conc is None:
        raise ValueError("simulate_standard requires analyte_conc")
    times = np.asarray(times)
    if T0 is None:
        T0 = times[0]

    Ybaseline = np.array([Y0 for _ in times[times < T0]])
    analyte_concs = list(analyte_conc) if hasattr(analyte_conc, "__len__") else [analyte_conc]
    t_breaks = _resolve_breaks(times, Tbreak, times[0])

    if len(t_breaks) > 2 * len(analyte_concs) + 1:
        sys.stderr.write(
            "**ERROR** simulate_standard: %d phase boundaries for %d concentrations "
            "- was the fit x-range extended beyond the data?\n"
            % (len(t_breaks), len(analyte_concs))
        )

    if any(np.array(parameters) < 0):
        return _SENTINEL_TRACE * np.ones(times.shape)

    nloc = None
    if local_params is not None:
        if len(local_params) % len(analyte_concs) != 0:
            raise ValueError(
                "local_params length %d is not a multiple of the %d concentrations"
                % (len(local_params), len(analyte_concs))
            )
        nloc = len(local_params) // len(analyte_concs)

    nextY0, base, vals = Y0, 0.0, None
    for j, t0 in enumerate(t_breaks[:-1]):
        t1 = t_breaks[j + 1]
        if t0 == t1:
            # Consecutive associations with no dissociation between them.
            continue
        params = [analyte_concs[j // 2]] + list(parameters)
        if local_params is not None:
            params += list(local_params[nloc * (j // 2): nloc * (j // 2 + 1)])

        is_assoc = j % 2 == 0
        sel, rem_first, pop_last = _phase_times(times, t0, t1, is_assoc)
        if is_assoc:
            chunk = base + association_function(sel, params, Y0=nextY0, T0=t0)
        else:
            chunk = base + dissociation_function(
                sel, params, Ytbreak=nextY0, Tbreak=t0, Ytinf=Ytinf)
        nextY0 = chunk[-1]
        chunk = _trim(chunk, rem_first, pop_last)
        vals = _append(vals, chunk, Ybaseline)

    R, components = _finalise(vals, times, nextY0)
    if full_return and components is not None:
        return R, components
    return R


def simulate_partial_dissociation(
    times,
    kass,
    kdiss,
    Rmax_guess_or_list,
    Ytinf_guess_or_list,
    analyte_conc=None,
    Ytinf_guess_is_fraction_of_associationEnd=False,
    Tbreak=None,
    Y0=0.0,
    T0=None,
    full_return=False,
    constrain_multiple_Ytinf_to_maxPreviousOne=True,
):
    """1:1 model whose dissociation levels off at ``Ytinf`` instead of zero.

    ``Rmax_guess_or_list`` and ``Ytinf_guess_or_list`` are either one value
    (fitted globally) or one per concentration (fitted locally).

    ``constrain_multiple_Ytinf_to_maxPreviousOne`` forces the plateaus to be
    non-decreasing with concentration, which is what a sensor accumulating
    non-dissociating analyte does; without it the fit is unstable.
    ``Ytinf_guess_is_fraction_of_associationEnd`` instead reads a single Ytinf
    as a fraction of where each association ended.
    """
    if Tbreak is None:
        raise ValueError("simulate_partial_dissociation requires Tbreak")
    if analyte_conc is None:
        raise ValueError("simulate_partial_dissociation requires analyte_conc")
    times = np.asarray(times)
    if T0 is None:
        T0 = times[0]

    Ybaseline = np.array([Y0 for _ in times[times < T0]])
    analyte_concs = list(analyte_conc) if hasattr(analyte_conc, "__len__") else [analyte_conc]

    if hasattr(Rmax_guess_or_list, "__len__") and len(Rmax_guess_or_list) != len(analyte_concs):
        raise ValueError(
            "Rmax list has %d entries but there are %d concentrations"
            % (len(Rmax_guess_or_list), len(analyte_concs)))
    if hasattr(Ytinf_guess_or_list, "__len__") and Ytinf_guess_is_fraction_of_associationEnd:
        raise ValueError(
            "Ytinf_guess_is_fraction_of_associationEnd needs a single Ytinf in 0-1, not a list")
    if hasattr(Ytinf_guess_or_list, "__len__") and len(Ytinf_guess_or_list) != len(analyte_concs):
        raise ValueError(
            "Ytinf list has %d entries but there are %d concentrations"
            % (len(Ytinf_guess_or_list), len(analyte_concs)))
    if Ytinf_guess_or_list is None:
        Ytinf_guess_or_list = 0  # degenerates to the standard model

    t_breaks = _resolve_breaks(times, Tbreak, T0)
    if len(t_breaks) > 2 * len(analyte_concs) + 1:
        sys.stderr.write(
            "**ERROR** simulate_partial_dissociation: %d phase boundaries for %d "
            "concentrations - was the fit x-range extended beyond the data?\n"
            % (len(t_breaks), len(analyte_concs)))

    if any(np.array([kass, kdiss]) < 0):
        return _SENTINEL_TRACE * np.ones(times.shape)

    nextY0, base, vals = Y0, 0.0, None
    Yass = None
    previous_Ytinf = 0.0
    for j, t0 in enumerate(t_breaks[:-1]):
        t1 = t_breaks[j + 1]

        Rmax = (Rmax_guess_or_list[j // 2] if hasattr(Rmax_guess_or_list, "__len__")
                else Rmax_guess_or_list)
        if Rmax < 0:
            return _SENTINEL_TRACE * np.ones(times.shape)

        if hasattr(Ytinf_guess_or_list, "__len__"):
            Ytinf = Ytinf_guess_or_list[j // 2]
            if constrain_multiple_Ytinf_to_maxPreviousOne and Ytinf < 0.99 * previous_Ytinf:
                return _SENTINEL_TRACE * np.ones(times.shape)
        else:
            Ytinf = Ytinf_guess_or_list

        if Ytinf < 0:
            return _SENTINEL_TRACE * np.ones(times.shape)
        if Ytinf_guess_is_fraction_of_associationEnd and Ytinf > 1:
            return _SENTINEL_TRACE * np.ones(times.shape)

        previous_Ytinf = Ytinf
        conc = analyte_concs[j // 2]

        if t0 == t1:
            continue

        if j % 2 == 0:
            sel, rem_first, pop_last = _phase_times(times, t0, t1, True)
            Req = R_eq(conc, kass, kdiss, Rmax)
            Yass = base + (nextY0 - Req) * np.exp(-(kass * conc + kdiss) * (sel - t0)) + Req
            nextY0 = Yass[-1]
            vals = _append(vals, _trim(Yass, rem_first, pop_last), Ybaseline)
        else:
            if Ytinf_guess_is_fraction_of_associationEnd:
                # nextY0 is now the end of the association we just built.
                Ytinf = Ytinf_guess_or_list * nextY0
            if Yass is not None and Ytinf >= nextY0:
                return _SENTINEL_TRACE * np.ones(times.shape)
            sel, rem_first, pop_last = _phase_times(times, t0, t1, False)
            Ydiss = base + (nextY0 - Ytinf) * np.exp(-kdiss * (sel - t0)) + Ytinf
            nextY0 = Ydiss[-1]
            vals = _append(vals, _trim(Ydiss, rem_first, pop_last), Ybaseline)

    R, components = _finalise(vals, times, nextY0)
    if full_return and components is not None:
        return R, components
    return R


def simulate_partial_dissociation_linear_Yinf(
    times,
    params,
    analyte_conc=None,
    Tbreak=None,
    Y0=0.0,
    T0=None,
    full_return=False,
    constrain_multiple_Ytinf_to_maxPreviousOne=True,
):
    """Partial dissociation whose plateau varies linearly with concentration.

    ``params`` is ``[kass, kdiss, m_Ytinf, q_Ytinf, *Rmax]``. Fitting one
    plateau per concentration is unstable, and a single global plateau ignores
    that more analyte sticks at higher concentration. Tying them to a line
    costs two parameters instead of one per concentration; a zero slope
    recovers the single global plateau ``q_Ytinf``.
    """
    kass, kdiss, m_Ytinf, q_Ytinf = params[:4]
    Rmax_guess_or_list = params[4:]
    if len(Rmax_guess_or_list) <= 1:
        Rmax_guess_or_list = Rmax_guess_or_list[0]

    if not hasattr(analyte_conc, "__len__") or len(analyte_conc) <= 1:
        sys.stderr.write(
            "**WARNING** the linear-Yinf model expects several increasing analyte "
            "concentrations, but got analyte_conc=%s\n" % (str(analyte_conc)))

    Ytinf_list = [c * m_Ytinf + q_Ytinf for c in analyte_conc]
    return simulate_partial_dissociation(
        times, kass, kdiss, Rmax_guess_or_list, Ytinf_list,
        analyte_conc=analyte_conc, Tbreak=Tbreak, Y0=Y0, T0=T0,
        full_return=full_return,
        constrain_multiple_Ytinf_to_maxPreviousOne=constrain_multiple_Ytinf_to_maxPreviousOne,
    )
