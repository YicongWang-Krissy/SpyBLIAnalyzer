"""SpyBLIAnalyzer -- analysis of BLI single-cycle kinetics on SpyTag-loaded sensors.

A single-cycle (kinetic titration) experiment probes several analyte
concentrations on one sensor without waiting for full dissociation between
them. This package reads the instrument export, cuts it into phases, applies
the usual corrections, and fits the whole series for a single pair of rate
constants.

Start with ``notebooks/analyse_single_cycle_kinetics.ipynb`` for automatic
screening. For low-level CSV analysis with explicit step merging::

    from spyblianalyzer import io, phases, analysis

    raw = io.read_time_interpolated_data("Time Interpolated Data.csv")
    steps = io.read_assay_steps("assay_steps.txt")
    by_phase, by_sensor = phases.separate_into_phases(raw, steps)

    series = phases.build_phase_series(by_sensor, "A1", baseline_index=7)
    corrected = phases.align(series, all_merged=True, association_begins_at_zero=True)
    fit = analysis.fit_concentration_series(
        corrected, [25, 50, 100, 200, 400], model="standard")
    print(fit.summary())

See ``docs/`` for the full workflow, including choosing a pre-processing
pipeline with :mod:`spyblianalyzer.sweep` and recording the choice with
``spybli pick`` (:mod:`spyblianalyzer.pick`).
"""

from . import (
    analysis,
    config,
    fitting,
    io,
    loading,
    loading_ranking,
    models,
    phases,
    plotting,
    sweep,
    workflow,
)
from .analysis import ConcentrationSeriesFit, fit_concentration_series
from .config import ExperimentConfig
from .fitting import FitResult, fit_curve
from .phases import PhaseSeries

__version__ = "2.1.0"

__all__ = [
    "analysis", "config", "fitting", "io", "loading", "loading_ranking", "models", "phases",
    "plotting", "sweep", "workflow",
    "ConcentrationSeriesFit", "fit_concentration_series",
    "ExperimentConfig", "FitResult", "fit_curve", "PhaseSeries",
    "__version__",
]
