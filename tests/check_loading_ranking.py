"""Check loading ranks without changing the experiment settings or outputs.

Run ``python tests/check_loading_ranking.py examples/Nb24_vs_b2m/experiment.yaml --binder vhh``
or pass a YAML for your own CSV or FRD experiment.
"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spyblianalyzer import ExperimentConfig, workflow


def check_ranks(table):
    assert table["sample"].is_unique, "Duplicate samples in the loading table"
    for row in table.itertuples():
        if pd.isna(row.rank_best) and pd.isna(row.rank_worst):
            continue
        assert row.state != "reference", f"{row.sample}: ranked a reference"
        assert not pd.isna([row.rank_best, row.rank_worst, row.n_assessable]).any(), (
            f"{row.sample}: incomplete rank interval")
        assert 1 <= row.rank_best <= row.rank_worst <= row.n_assessable, (
            f"{row.sample}: rank interval outside the assessable samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the experiment YAML")
    parser.add_argument("--binder", choices=["vhh", "scfv"],
                        help="Use a binder preset for this check only. Defaults to the YAML.")
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    if args.binder:
        config = config.updated(binder=args.binder)

    # FRD preparation writes a plate report even when rank_loading uses save=False.
    with TemporaryDirectory() as output:
        prepared = workflow.prepare(config.updated(output_dir=output), legacy_smoothing=False)
        ranking = workflow.rank_loading(prepared, save=False)
    if ranking is None:
        parser.error("The experiment has no loading step.")

    check_ranks(ranking.table)
    columns = ["plate", "well", "sample", "reference", "state", "k_half_kind",
               "k_half_per_s", "k_half_bound_per_s", "rank_best", "rank_worst",
               "n_assessable", "needs_review", "above", "reasons"]
    print(ranking.table[columns].to_string(index=False, na_rep="-"))


if __name__ == "__main__":
    main()
