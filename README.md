# SpyBLIAnalyzer

Screen binders from Octet single-cycle BLI experiments. The
[analysis notebook](notebooks/analyse_single_cycle_kinetics.ipynb) matches
references, evaluates loading and reports which affinities the data support.

## Install

```bash
git clone https://github.com/YicongWang-Krissy/SpyBLIAnalyzer.git
cd SpyBLIAnalyzer
conda env create -f environment.yml
conda activate spybli
```

Alternatively, use `pip install -e ".[notebook]"` with Python 3.10+.

## Run a plate

Launch the notebook from the repository root.

```bash
jupyter lab notebooks/analyse_single_cycle_kinetics.ipynb
```

1. **Try the example.** Choose **Run All** with the supplied Nb24 YAML.
   Open `examples/Nb24_vs_b2m/output/screen/report.html`.
2. **Use your data.** Set `INPUT` to an Octet ZIP, an FRD folder or an
   [experiment YAML](docs/advanced-usage.md#inputs-and-settings). Relative
   paths start in `notebooks/`. Run the first code cell to see the analytes.
3. **Set one analyte.** For a mixed plate, copy its exact name into the
   settings cell. For new FRD data, also set the binder and analyte mass,
   e.g. `analyte="HSA", binder="vhh", analyte_mw_kDa=66.5`. Clear or
   replace typed masses when switching targets.
4. **Run the settings cell.** Check the source, save option and result path.
   Run the remaining cells and open the printed report path.

## Inputs and settings

| Notebook option | What to enter |
|---|---|
| `binder` | `"vhh"`, `"scfv"` or the full construct mass in kDa for loading capacity. |
| `analyte_mw_kDa` | Target mass in kDa for the kinetic Rmax check. |
| `inter_step_correction` | `"off"` keeps jumps (default). `"full"` aligns each eligible step to the mean of the previous three readings before reference subtraction. |
| `screening_smoothing` | `True` by default. Smooths the kinetic response within each step using 11 points. Set `False` to disable independently. |

The first successful run on a ZIP or FRD folder saves one `screen_settings.yaml`
per analyte. Both modes reuse it. Opening a YAML directly uses only that file.
`None` inherits a saved value or the default. To update an existing YAML after a
successful run, set `overwrite_yaml=True`. Otherwise edits apply to this run only.
Copy the bundled example before saving edits.

## Find the results

For `plate.zip` and HSA, look in `plate.zip_analysis/analyte-HSA/`.
`"full"` puts results in `inter_step_full/` inside that folder.
**Rerunning replaces results for the same target and mode.**

- Open **`report.html`**. **Settings used** shows this run’s software
  version and settings. Check each binder’s NTC, response and fit.
  A dash means KD was withheld. A tilde marks an order of magnitude.
- See `screening_summary.csv` for decisions, `kinetic_parameters.csv` for
  fit values and `loading_results.csv` for loading when available.
- `figures/` holds standalone PNGs, including **Fits by sample** when run.
  The report groups up to eight binders per panel. Check each y-axis.
  `diagnostics/` holds curves, fit checks, corrections and `analysis.log`.

Each run selects references and models afresh. See
[Optional review](docs/advanced-usage.md#optional-review) to change choices,
[selection and QC](docs/advanced-usage.md#reading-the-automatic-screen) to
interpret them, or the [advanced guide](docs/advanced-usage.md) for Python,
CLI and manual analysis.

[Plate setup](PROTOCOL.md) · [CSV export](docs/exporting-data.md) ·
[Loading method](docs/loading-method.md) · [Changes](CHANGELOG.md)

[Optional tests](docs/advanced-usage.md#reproducibility) · Run `python -m pytest -q` with the Conda environment or pip’s `dev` extra.

## License

MIT. Copyright (c) 2025 P. Sormanni, (c) 2026 Yicong Wang.
See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). If this contributes to
published work, please cite the original repository alongside this one.
