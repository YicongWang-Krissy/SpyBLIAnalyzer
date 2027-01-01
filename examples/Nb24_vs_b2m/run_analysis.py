#!/usr/bin/env python3
"""Run the manual workflow with a saved configuration.

    python run_analysis.py [experiment.yaml]

The bundled example includes the CSV step indices and chosen pipelines.
For another experiment, supply a YAML with the selected ``champion_combos``.
FRD exports provide their own step indices.
"""

import os
import sys

# Use this checkout even if another copy is installed.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from spyblianalyzer import ExperimentConfig, plotting, workflow  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "experiment.yaml")
    config = ExperimentConfig.from_yaml(path)
    print("Experiment: %s" % config.name)

    prepared = workflow.prepare(config)
    print("  %d sensors, %d phases" % (len(prepared.sensors),
                                       sum(len(run.by_sensor) for run in prepared.runs)))

    # 1. Check step indices on each run overview.
    plotting.save_figures(config, workflow.plot_overviews(prepared), dpi=150, close=True)

    # 2. Baseline-aligned traces.
    def draw(group, labels, colors):
        return plotting.plot_phase_series(group, prepared.smoothed, title="Baseline aligned",
                                          labels=labels, colors=colors, analyte=prepared.analyte,
                                          concentrations_nM=prepared.ladder_nM)

    aligned = plotting.grouped("02_baseline_aligned", prepared.sensors, prepared.plot_labels,
                               prepared.reference_sensors, draw, prepared.reference_map)
    plotting.save_figures(config, aligned, dpi=150, close=True)

    # 3. Loading step, and the concentration proxies derived from it.
    _, loading_table = workflow.analyse_loading(prepared)
    if loading_table is not None:
        print("\n  Loading-step concentration proxies (for ranking only; rank by "
              "a proxy only where its verdict is usable):")
        print(loading_table[["Sample", "verdict", "Concentration Proxy (nM)", "R2"]]
              .to_string(index=False))

    # 4. Sweep over pre-processing pipelines and models.
    print("\n  Sweeping pipelines ...")
    result = workflow.run_sweep(prepared, progress=False)
    quality = result.quality()
    print("  %d fits. Best five by R2:" % len(result.fits))
    print(quality.head(5)[["fit_model", "n_parameters", "R2", "KD (M)"]]
          .to_string(index=False))
    print("  (check parameter uncertainty and prefer the simplest model that fits)")

    # 5. Final figure, from the pipeline recorded in the config.
    fits = workflow.finalise(prepared)
    print("\n  Final fits:")
    for fit in fits.values():
        print("    " + fit.summary())

    print("\nWrote outputs to %s" % config.output_path)


if __name__ == "__main__":
    main()
