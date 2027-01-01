# Advanced usage and methods

Start with the [notebook quick start](../README.md#run-a-plate). Paths in commands are relative to the repository root.

## Automatic screening

Use the [main results](../README.md#find-the-results) to review a screen.
In `diagnostics/`, `kinetic_curves.csv` contains the traces,
`kinetic_model_comparison.csv` compares candidates and
`kinetic_fit_quality.csv` describes each selected fit.

You can call the same functions from Python. For a ZIP with HSA as one target,
run the following from the directory containing the ZIP.

```python
from pathlib import Path
from spyblianalyzer import notebook, screening

experiment = notebook.Experiment("plate.zip")
print(experiment.analytes)
config = experiment.settings(analyte="HSA", binder="vhh", analyte_mw_kDa=66.5)
overwrite_yaml = False
print(notebook.preview(config, overwrite_yaml=overwrite_yaml))
result = notebook.analyse(config, overwrite_yaml=overwrite_yaml)
```

For a ZIP or FRD folder, the first successful analysis creates
`<export>_analysis/analyte-<target>/screen_settings.yaml`. Both correction
modes share it. Opening a `.yaml` or `.yml` explicitly selects that file
alone. Paths inside it are relative to its own directory. Each option
inherits the saved value, then the default, when omitted or set to `None`.
`False` and `"off"` are explicit choices.

The preview shows the source, changes, save behaviour and results path.
Use `overwrite_yaml=True` to update selected options after a successful
ordinary run. The bundled example stays unchanged. The report’s
**Settings used** records this run, including temporary changes. Copy results
you need before rerunning the same target and mode.

Set `SHOW_VERDICT = False` to hide the verdict column in the kinetic fit
summary figures. To refresh the figures and report without refitting or
editing YAML, call `screening.export_report(result, show_verdict=False)`.

### Optional terminal check

```bash
spybli assemble plate.zip
# Fill in both masses in the template before checking again.
spybli assemble plate.zip --config plate_assembled/experiment.yaml
```

This writes `wells.csv`, `report.txt` and a starter YAML in `plate_assembled/`.
The first check can report STOP until the masses are supplied. For mixed
plates use the notebook’s analyte selector. The notebook reads FRD directly
and needs no prior terminal commands.

### Filtering in the notebook

Override either switch in the settings cell. These defaults apply when no value is supplied or saved.

```yaml
inter_step_correction: "off"  # set full for three-point alignment
screening_smoothing: true     # false keeps the unfiltered kinetic response
screening_window_points: 11   # odd, at least 5
```

The automatic screen applies a quadratic Savitzky–Golay filter once to the
paired kinetic response. Eleven points span two seconds at 5 Hz. Separate
steps, missing values and time gaps split the filter. Short segments pass
through unchanged. Sampling times, baseline noise, loading amounts and
loading half-times are independent of this switch. Open **Kinetic inputs by well**
in the report to see the actual fit inputs. Smoothing can reduce scatter and make fit errors
look smaller. The manual sweep retains its own `smoothing_window_length`,
`align_on_smoothed` and `fit_smoothed` settings.

### Reading the automatic screen

1. The screen subtracts each available reference once and uses the mean
   over the final third of the baseline. All models use the same kinetic
   points after preprocessing. The screen adds no further step shifts
   or concentration corrections.
2. Check reference availability and retained binder above three times its
   uncertainty. Insufficient evidence makes the well inconclusive. Compare late
   association medians (last 10 s or final third, whichever is shorter) with
   the baseline and preceding phase. The background guide is the larger of three
   robust standard deviations (1.4826 times MAD) and the shift between halves
   of the last 30 s of baseline. A rise above this guide, within-phase growth
   above one robust standard deviation and elevated levels at two or more
   doses indicate a net response. Smaller rises above one robust standard
   deviation remain review candidates, including a signal at the last dose alone.
   A net response can include drift or matrix effects. Inspect dose and buffer traces in the report. NTCs alone cannot establish specificity or a false-positive rate.
3. Start with `standard`. Compare `YinfFrac` and `YinfLin` using the default
   initial values and a second start based on the simple fit when feasible.
   Prefer extra parameters only with over 10% lower RMSE and lower median
   absolute dissociation bias. A worse fit than the nested simple solution,
   unsupported parameters or a fraction outside [0, 0.95] prevent promotion.
   `Yinf` and `localRmax` remain available for manual inspection.
4. A quantitative KD requires response evidence, convergence, identifiable
   parameters, finite R² of at least 0.5 and relative KD standard error below
   30%. From 30% to below 100% the table gives the nearest decade only.
   Withhold KD when similarly fitting supported alternatives disagree by
   more than twofold. The automatic analysis propagates the rate covariance.
   Crossing the 30% threshold compared with independent errors prompts review.
   The manual workflow propagates rate errors independently. These are provisional
   screening rules. Standard errors describe one fit and exclude between-run
   variability.

### Optional review

Ordinary runs select models and FRD references again. To review individual
choices, use a separate folder. For example, assign B11 to C11, leave D11
unsubtracted and request the standard model for B11. Use IDs from the
report. A unique name also works for reference choices. Here `None` in
the mapping explicitly disables subtraction. For CSV, use sample names
and omit `reference_overrides`. All five [kinetic models](#kinetic-models)
are available for review.

```python
manual = config.updated(output_dir=str(Path(config.output_dir) / "review"))
reviewed = notebook.analyse(
    manual,
    reference_overrides={"B11": "C11", "D11": None},
    model_overrides={"B11": "standard"},
)
```

Only call `notebook.save_review(reviewed)` if you want a reusable
`reviewed.yaml`. It returns the path. To replay, open that file as `INPUT`,
run the input and settings cells, then skip to the following call.

```python
reviewed = notebook.analyse(config, review=experiment.base)
```

Replay checks FRD acquisition records before applying saved choices.
If a source changed or cannot be verified, review the export again.
New overrides take precedence. The same QC checks apply to manual fits.
The report distinguishes automatic, unmatched, saved and manual reference
choices. An unmatched sample has no subtraction and no quantitative KD.

## Inputs and settings

**FRD input (preferred):** a `.zip` or directory of instrument `.frd` files.
Names, steps and injected concentrations come from FRD.

```yaml
name: my_plate
octet_export: raw_data/my_plate.zip
binder: vhh
analyte_mw_kDa: 11.9
# analyte: B2M                  # exact FRD name; choose in the notebook
# references: ["A11", "C11"]    # optional: declare NTCs explicitly
# keys_to_fit: ["B11", "D11"]   # optional: fit only these sensors
```

| Field | What to enter / purpose |
|---|---|
| `binder` | `vhh` (16.7 ± 1.0 kDa), `scfv` (28.7 ± 1.5), or complete construct MW in kDa; loading occupancy. |
| `analyte_mw_kDa` | Target MW as a number in kDa; checks expected kinetic Rmax. Both MW fields are required for FRD. |
| `references` | Sensor IDs or unique names. Omit to detect NTC/ref names; `[]` declares none. |
| `keys_to_fit` | Omit to fit all eligible non-reference samples; a list selects a subset. Loading still includes all eligible wells. |

Use quoted strings for sensor IDs or unique sample names, especially
numeric names such as `"007"`. For repeated names such as `ntc`, specify
the sensor ID. Multiple plates use `plate/position`. Rename a sensor with
`sensors: {D2: "011_original"}` if the instrument name is misleading.

**CSV input:** provide both tables and set the steps and concentrations in YAML.

```yaml
name: my_experiment
analyte: B2M  # Optional label for CSV reports and plots
time_interpolated_file: raw_data/Time Interpolated Data.csv
assay_step_file: raw_data/assay_steps.txt
baseline_index: 7
loading_index: 3
sensors: {A1: Design1, F1: reference}
analyte_concentrations_nM: [31.25, 62.5, 125, 250, 500, 1000]
```

### Reference selection

An explicit `references` list takes precedence. Otherwise `ref`,
`reference` or `ntc` as a word identifies a control.

- **Notebook or selected FRD analyte.** The software pairs each binder with
  a compatible NTC on the same plate, with the same analyte, dose ladder
  and kinetic step types. It prefers the same binder-loading column,
  then the same kinetic run and nearest time within that column. The
  fallback is the leftmost compatible NTC, then the topmost. Check
  unmatched samples and individual pairings in the report.
- **CSV.** The sensor mapping gives the names. One reference serves the
  experiment. Set `references` to at most one sensor ID or unique name.
- **Manual FRD without `analyte`.** The whole export must share one analyte
  and ladder. The software uses at most one reference per plate and
  prefers complete controls. For multiple detected candidates, the single
  exact `reference` or `ntc` wins if unique, otherwise the first is used.
  Check the import report or set `references` explicitly.

## How an analysis goes

### Well changes (FRD and CSV)

Set `inter_step_correction` in the notebook or YAML.
Rerun from settings after a change.

- `"off"` (default) keeps jumps. Quote `"off"` in YAML.
- `"full"` shifts each new step so its first reading equals the mean of the
  previous step's last three readings. Averaging only the previous side
  reduces endpoint noise while retaining the new step's initial slope.
  Each run and sensor starts independently. Missing endpoints, fewer than
  three previous readings or a gap break the chain.

This applies to loading and kinetics before reference subtraction. The
automatic screen filters the net kinetic signal within steps. Endpoints
can still differ slightly after averaging or filtering. Plots use the same
coordinates as analysis. Fast changes during transfer cannot be recovered.

Loading fits and half-capacity crossings use the aligned traces. Amounts,
capacity and occupancy use the original baseline windows (last 30 s).
Compare the raw overview with the corrected one and inspect
`diagnostics/step_corrections.csv` for shifts, residual differences and
skipped boundaries. See `diagnostics/analysis.log` for counts and warnings.
Manual runs use `*_inter_step_offsets.csv` and `*_octet_report.txt` (FRD).

Optional: for a verified same-run blank, specify the overview run and step
(`run1` for CSV). This removes the blank's deviation from a straight line
over the specified seconds. Whole-reference subtraction skips this local
subtraction to avoid applying it twice.

```yaml
inter_step_correction: full
inter_step_transient_windows_s:
  run1:
    3: 15.0
```

## Manual analysis

To run the historical sweep and final fits with the choices in the
[example YAML](../examples/Nb24_vs_b2m/experiment.yaml), use the standalone
script. Supply your own YAML as an optional argument.

```bash
python examples/Nb24_vs_b2m/run_analysis.py
```

The script writes experiment-prefixed figures and tables to the configured
output directory. It uses the saved `champion_combos` for the final fits.
An ordinary notebook run selects models afresh.
See the [original Nb24 figure](../examples/Nb24_vs_b2m/reference_figure_from_original.png) for comparison.

For **FRD**, step indices come from the export. With `analyte` specified
in a new YAML, the manual API requires explicit confirmation before
`prepare`. Inspect the table and candidates, then pass only changes to
`confirm_references`. An empty mapping accepts all suggestions if every
binder has a match. Enter `None` explicitly for any unpaired binder.

```python
from spyblianalyzer import ExperimentConfig, workflow

config = ExperimentConfig.from_yaml("experiment.yaml")
review = workflow.review_references(config)
print(review.table, review.candidates)
confirmed = workflow.confirm_references(review, {})
prepared = workflow.prepare(confirmed)
```

This saves an analyte YAML beside the original. Use it for subsequent
manual commands in place of `experiment.yaml` and use sensor IDs for
`--sensor`. Continue at [the sweep](#4-sweep-the-pipelines).
For **CSV**, start at step 1 below.

### 1. Export from the instrument

Two files, both described in [docs/exporting-data.md](exporting-data.md):

- **Time-interpolated data** (`.csv`) — one time column, one column per sensor.
- **Assay step table** (`.txt`) — the step durations, pasted out of the Excel
  report.

In comma-separated data, a blank sensor cell stays missing at its time
point. R² and RMSE use the points actually fitted.

### 2. Write the config

Copy [`examples/Nb24_vs_b2m/experiment.yaml`](../examples/Nb24_vs_b2m/experiment.yaml)
beside your `raw_data/` folder. Replace the example settings and remove
its `champion_combos` before choosing your own.

```yaml
name: my_experiment
time_interpolated_file: raw_data/Time Interpolated Data.csv
assay_step_file: raw_data/assay_steps.txt
baseline_index: 7          # read off the overview figure
loading_index: 3
sensors:
  A1: Design1
  B1: Design2
  F1: reference
keys_to_fit: ["Design1"]   # omit to fit both designs
analyte_concentrations_nM: [31.25, 62.5, 125, 250, 500, 1000]
kass_kdiss_guess: [250000, 0.01]
```

Give each well a unique name, including replicates. Use `pretty_labels`
to display a shared label. Supply one positive concentration per association
in injection order. Values must increase strictly.

The two mass fields below are optional for CSV and required for FRD.

```yaml
binder: vhh            # vhh, scfv, or the binder construct's MW in kDa
analyte_mw_kDa: 11.9   # the analyte's MW in kDa
```

Use the [molecular-weight values and filling rules above](#inputs-and-settings).
For the calculations, see [Loading amounts, occupancy and the Rmax bound](#loading-amounts-occupancy-and-the-rmax-bound).

### 3. Find the step indices

<img src="images/example_overview.png" width="620">

```python
from spyblianalyzer import ExperimentConfig, workflow

config = ExperimentConfig.from_yaml("experiment.yaml")
prepared = workflow.prepare(config)
overviews = workflow.plot_overviews(prepared)
```

Check the step numbers in the overview. Set `baseline_index` to the baseline
immediately before the first association and `loading_index` to the binder
loading step. After editing the YAML, reload it and rerun `prepare`.

### 4. Sweep the pipelines

The sweep compares reference subtraction, alignment, sticking corrections
and model choices. `workflow.run_sweep` disables forced joins between phases
in both modes. The bundled example runs 48 combinations under `"off"`.
The [historical regression](#reproducibility) also tests forced joins
directly through the lower-level API.

```python
result = workflow.run_sweep(prepared)
result.mean_quality().head(10)
```

Higher R² can reflect extra parameters. Prefer the simplest model that
describes the data and use the same pipeline for samples you compare.
Review [reference selection](#reference-selection) before comparing fits
with subtraction enabled.

- `result.quality()` lists R², convergence, covariance availability,
  condition number, total and unresolved parameter counts, relative KD
  error and flags. Compare condition numbers only within the same model.
- `result.mean_quality()` ranks pipelines by mean R² across sensors.
  It excludes degenerate fits by default. Check `n_sensors` and
  `n_degenerate_excluded`. Pass `include_degenerate=True` to include them.
- `result.best(sensor="Design1")` checks the highest-R² fit. It raises an
  error if the fit is degenerate or R² is below 0.50. For inspection,
  `allow_degenerate=True` and `min_R2=None` disable those checks separately.

If most fits look poor, inspect the response against baseline noise, step
indices, residuals and initial rates (`kass_kdiss_guess`).

### 5. Record the choice and produce the figure

Choose one pipeline for each fit target. This example fits only `Design1`.
The command prompts for a choice and updates `champion_combos` in the YAML.

```bash
spybli pick experiment.yaml --sensor Design1
```

`pick` ranks by R² with no preselection. It reuses the sweep when its saved
inputs still match. Use `--refresh` to recompute, `--top N` to change the
number shown, `--choose N` to select a rank and `--no-write` to preview.

| Flag | Meaning |
|---|---|
| `did not converge` | The solver failed or returned the initial guess unchanged. |
| `singular covariance` | Parameter errors are unavailable. Zeros in these fields are placeholders. |
| `N/M not determined` | N of M parameters have a standard error at least as large as their magnitude. |
| `KD not determined` | The propagated KD error reaches or exceeds KD. |
| `KD to order of magnitude` | The relative KD error is at least 30% and below 100%. |
| `R2 below 0.50` | R² falls below the default reporting threshold. |
| `R2 not finite` | Fit quality could not be measured. |

`pick` warns before saving a flagged choice. The manual figure withholds
constants for failed or undetermined fits and for missing or low R².
An order-of-magnitude warning alone still allows the value to appear.

A saved selection can include a reference for display.

```yaml
champion_combos:
  Design1:
    align_on_smoothed: true
    subtract_reference: false
    association_begins_at_zero: true
    all_merged: false
    fit_smoothed: false
    stick_correction_nM: 2
    model: YinfLin
  reference:
    align_on_smoothed: true
    subtract_reference: false
    association_begins_at_zero: true
    all_merged: false
    fit_smoothed: false
    stick_correction_nM: 2
    model: "None"
```

Use YAML booleans (`true` or `false`). With `model: "None"`, the trace is
plotted without fitting. Older configurations can also use a positional
string for each pipeline.

```yaml
champion_combos:
  Design1: "sub-al-smooth:True subtract-refe:False assoc-start-0:True all-phas-merg:False fit-smooth-da:False stick-correct:2 fit-model:YinfLin"
```

Reload the edited YAML so the final fits use the saved choices. A preview
with `--no-write` leaves the saved choices unchanged.

```python
prepared = workflow.prepare(ExperimentConfig.from_yaml("experiment.yaml"))
fits = workflow.finalise(prepared)
```

The main outputs are in the configured results folder. With both masses
and loading amounts, the run also writes `*_rmax_plausibility.csv`.

| file | what it holds |
|---|---|
| `*_final_fit_results.csv` | the fitted constants and their standard errors, and for each one a `determined` column and the fit's `verdict` |
| `*_final_fit_diagnostics.csv` | one row per sample: the verdict, whether the fit converged, whether a covariance came back at all, which parameters were not determined, and the condition number |
| `*_final_fit_source_data.csv` | source data for the plotted curves |
| `*_final_fit.png` | kinetic fit summary with verdicts |

Check `determined` and `verdict` before using an estimate. A singular
covariance leaves zero placeholders in the standard-error column.

## Kinetic models

| Model | Parameters | Use when |
|---|---|---|
| `standard` | kass, kdiss, Rmax | Dissociation tends towards zero. The automatic screen starts here. |
| `YinfFrac` | + one shared fraction | Each dissociation tends towards the same fraction of the preceding association endpoint. |
| `YinfLin` | + slope, intercept | Dissociation plateaus above zero, plateaus rising with concentration. Two extra parameters in total. |
| `Yinf` | + one plateau per concentration | Each dissociation has its own plateau. |
| `localRmax` | kass, kdiss and one Rmax per concentration | Sensor capacity changes through the run. |

All phases are fitted together with a single shared `kass` and `kdiss`, so the
whole titration constrains one pair of rate constants.

Extra parameters can raise R² without improving precision. Inspect
identifiability, residuals and the [screening rules](#reading-the-automatic-screen)
before quoting a KD.

## The loading step as a concentration proxy

With SpyTag/SpyCatcher the loading reaction is covalent: how fast the loading
curve rises is set by the capturable binder's concentration and its effective
capture rate, how high it goes by the SpyCatcher on the sensor. That makes it
a readout for ranking binders from crude preparations — cell-free expressed
designs, for instance — as far as their effective capture rates are alike.

```python
fits, table = workflow.analyse_loading(prepared)
```

**This is a proxy, not a concentration.** It divides the fitted rate by
44,805 M⁻¹s⁻¹, a SpyCatcher003/SpyTag003 rate constant measured earlier in the
lab and carried over from the original notebook — not a literature value:
Keeble et al. (PNAS 2019) report 5.5 ± 0.6 × 10⁵ M⁻¹s⁻¹ for the reaction in
solution (25 °C, pH 7.0), about 12 times more, and neither describes a sensor
surface in a cell-free matrix. It also assumes every sensor carries the same
amount of SpyCatcher. Use it to rank.

Use these columns in `<name>_loading_fit_results.csv` to assess each proxy.

| column | what it says |
|---|---|
| `verdict` | `usable`, `order of magnitude only`, `not determined: <names>`, `did not converge`, `fit quality not measured`, `does not follow the data`, or `not applicable (reference control)` |
| `determined` | whether the data pinned down both fitted parameters — `no` also when no covariance came back, where the standard errors are reported as `0.0` |
| `flags` | the evidence, in the same vocabulary as the sweep's `flags`: `singular covariance`, `2/2 not determined`, `R2 below 0.50` |

The remaining diagnostics include convergence, covariance availability,
unresolved parameters and the condition number. Loading uses the proxy’s
own relative error and a separate R² floor of 0.50. Call
`fit.not_a_result()` to check whether to exclude the fit.

The bundled example’s control reads `not applicable (reference control)`.
Use that row to check unexpected loading. The control is excluded from
sample ranking and from the shared plateau estimate. See
[reference selection](#reference-selection) for how controls are identified.

The concentration proxy and the fitted 5-second slope both depend on
the same fit. For `R(t) = Rmax × (1 − exp(−k t))`, the instantaneous
slope at zero is `k × Rmax`. The table reports the average slope from
the first fitted point to the point nearest 5 seconds, in nm/s. Check
`Loading Rmax (nm)` for capacity differences when rankings disagree.
The [loading guide](loading-method.md#9-outputs) explains the two
standard-error columns.

Each well's loading verdict is also in the legend of `<name>_loading.png`, and
a sample (not a reference) whose verdict is not a result raises a warning.

### Loading amounts, occupancy and the Rmax bound

Loading amounts need no fit. They are columns of the loading table
`<name>_loading.csv` that `analyse_loading` writes (below), one row per well
with a loading step; `workflow.loading_amounts(prepared)` returns them as a
table of their own, with these columns (`flags` and `note` are `amount_flags`
and `amount_note` in the loading table, which adds `capacity_nm` and
`occupancy_basis`):

| column | what it is |
|---|---|
| `delta_SpyCatcher_nm` | the baseline after the SpyCatcher step less the one before it, each the mean of its last 30 s |
| `drift_SpyCatcher_nm` | how much of that step may be baseline drift rather than SpyCatcher: the earlier baseline's drift carried across the step, or the later one's over one more minute, whichever is larger. Reported, not subtracted -- the true amount lies between `delta_SpyCatcher_nm - drift_SpyCatcher_nm` and `delta_SpyCatcher_nm` when the drift is upward |
| `delta_binder_raw_nm` | the same across the binder step |
| `drift_binder_nm` | the same drift estimate for the binder step |
| `delta_binder_ntc_corrected_nm` | that, less the same step on the well's own reference: the matrix's share |
| `occupancy` | θ = (Δ_binder / MW_binder) / (Δ_SpyCatcher / MW_SpyCatcher), binder per SpyCatcher; from the raw step where there is no reference |
| `u_...` | each value's standard uncertainty from the noise alone (`u_occupancy` also carries the molecular weights') |
| `flags` | `saturated`, `baseline not settled`, `SpyCatcher outside 0.1-0.3 nm`, `occupancy above 1.3 (excess deposition or wrong MW)` |
| `note` | which baseline drifts, and what was not corrected or computed |

θ about 1 is a SpyCatcher surface filled 1:1 — the binder step then measures
the surface, not the expression; below 1 it is not filled; above 1.3 there is
more material than sites. The SpyCatcher003 is taken as 13.30 ± 0.1 kDa (the
lab's S49C variant, His-tag removed with TEV, Maleimide-PEG2-Biotin label).

**The `u` columns are lower bounds.** They are the noise of the 30-s means,
with the effective number of points reduced for the correlation between
neighbours (GUM 4.2.7; Zhang, Metrologia 2008). Drift, the matrix and
differences between sensors are not included. Replicate sensors give the
uncertainty to quote.

`finalise` writes `<name>_rmax_plausibility.csv` when both molecular
weights and loading amounts are available. It compares each fitted
kinetic Rmax with `U` = Δ_SpyCatcher × MW_analyte / MW_SpyCatcher (one
analyte on every SpyCatcher), `E` = U × min(θ, 1) (one on every captured
binder) and `r` = Rmax / E. `r` above 1.3 is flagged and warned
`above the 1:1 bound: non-specific binding, aggregation or wrong MW`, below 0.2
`mostly inactive or weak binder`. For `localRmax` the largest of its Rmax is
used; a sample with model `None` is left out. A fit that did not converge, or
whose Rmax the data did not determine, gets no `r` (the `verdict` and `note`
columns say why), as does a sample without an occupancy. The final results tables are
unchanged. How to read all of this at the bench is in
[PROTOCOL.md](../PROTOCOL.md#4-the-binder-loading-step).

### Ranking binders by their loading step

To rank binders expressed in parallel by how much of each the sensor can
capture, `analyse_loading` also writes the loading table
`<name>_loading.csv` and the figure `<name>_loading_net.png`
by default. Use `workflow.rank_loading(prepared, save=False)` on its own
for a `LoadingRanking` object. Calling both repeats the fits. Ranking uses the capture
*rate*, read on the binder step less its paired `ntc` (the net curve), and
uses two algorithms that are never merged into one number:

- **k_half** = ln 2 / t_half, where t_half is the time the net curve takes to
  reach half the sensor's own capacity C (Δ_SpyCatcher × MW_binder /
  MW_SpyCatcher) and to stay there for 2 s, observed throughout. It is the
  evidence every comparison needs, and the one value reported per binder. A
  crossing before 15 s gives only a lower bound; a curve that never reaches
  C/2 only an upper bound; a gap across the crossing, a hold that was not
  observed, or a fall back below 0.40 C gives none.
- **the original method** (a plateau shared by the plate, each sensor's bounded
  to ±50% of it) on the same net curves. It can only add "both algorithms" to a
  comparison k_half makes, or stop it as "unresolved" when it points the other
  way past the threshold; it never decides alone, and counts only when
  estimating the shared plateau without the samples of occupancy above 2 does
  not change its call.

Each binder gets a state with every reason for it: `rankable`, `tentative`
(occupancy 1.3-2, an odd shape, background 0.2-0.5, SpyCatcher away from the
plate median, no paired NTC, ...), `below half capacity` (an
observation, not an expression rank), `apparent only` (occupancy above 2),
`high background` (a conditional statement only), `not rankable`, or
`reference`. Rankable and tentative binders of one plate are compared in
pairs: 1.25× between two rankable ones, 2× otherwise. The pairs are closed
transitively and checked for consistency, and each binder gets a rank interval
out of an explicit denominator. It is **not** a confidence interval: there is
one curve per binder and at most one NTC per binder. A pair whose call would change if
an occupancy within its uncertainty sat across 1.3 or 2 is flagged, and the
binder is marked `needs_review`.

| file | what it holds |
|---|---|
| `<name>_loading.csv` | one row per well: the amounts, k_half and how it was read, detection and background, the original method in both plateau scenarios, the published fit, the state and reasons, the rank interval, and `pairs_json` -- every comparison with its tier, threshold and the two algorithms' ratios |
| `<name>_loading_net.png` | the curves k_half was read on, each with its half capacity and crossing marked |
| `<name>_loading_agreement.png` | whole-step fit vs k_half on the same curves, with equal estimates on the diagonal and per-well values in nM. Triangles show bounds, open markers show QC limits, and an asterisk marks an invalid fit under the alternate plateau estimate. |
| `<name>_loading_legacy_scatter.png` | apparent concentration (nM) and fitted 5 s slope (pm/s) from the unsubtracted whole-step fit, with per-well values and QC. The fixed-plateau guide shows the initial slope k × median usable Rmax. |
| `<name>_loading_fit_results.csv`, `<name>_loading.png` | the original fit on unsubtracted loading curves, with verdicts in the figure legend |

k_half needs `binder:` in the config (no capacity without it). The method, the
reason for every threshold, its limitations and the experiments that would
calibrate it are in [docs/loading-method.md](loading-method.md).

## Version history

The manual workflow descends from P. Sormanni’s
[original implementation](https://gitlab.developers.cam.ac.uk/ch/sormanni/bli_one_sensor_multi_concentration).
See [NOTICE](../NOTICE.md) for attribution and [the changelog](../CHANGELOG.md)
for later changes. The automatic screen has its own preprocessing, selection
and uncertainty rules. Compare like workflows when checking numerical results.

## Reproducibility

From the repository root in the Conda environment or after installing
`pip install -e ".[dev,notebook]"`, run the local checks.

```bash
python -m pytest -q
ruff check src tests examples
```

- [Kinetic regression](../tests/test_regression.py) compares preprocessing
  and 96 historical Nb24 fits with two JSON baselines from the original code in
  `tests/baseline/`. Deterministic steps are checked exactly. Smoothing and
  solver results allow for numerical differences between environments.
- [Loading regression](../tests/test_loading_ranking.py) uses
  `tests/data/Nb24_vs_b2m_loading_fit_results.csv`. For the determined Nb24
  row, six fit-related fields allow `rtol=1e-7, atol=1e-8`. R², RMSE,
  RMSE/range and the residual sum of squares use `rtol=1e-9, atol=1e-11`.
  These tolerances apply to this regression check alone. The reference
  control is undetermined.
- One optional check skips when no local `nbparams.json` is supplied.
  Set `SPYBLI_PARAMS` to that file or `SPYBLI_DATA` to its directory.

### Optional checks

These run separately from pytest. The first uses the supplied Nb24 data.
The second checks your own export and can compare its ZIP and folder copies.

```bash
python tests/check_loading_ranking.py examples/Nb24_vs_b2m/experiment.yaml --binder vhh
python tests/check_frd_exports.py plate.zip --compare plate/
```

For additional CSV datasets, see the input formats in
[kinetic checks](../tests/check_discrimination.py),
[loading checks](../tests/check_loading_verdicts.py) and the
[comparison with the original](../tests/compare_with_original.py).
Set `SPYBLI_DATA` to your own data directory. The comparison also needs
`SPYBLI_ORIGINAL` pointing to the original `extraBLImodules/` directory.
These additional inputs are not bundled.

### Where the two implementations differ on purpose

- The original raised `NameError` with `fit_smoothed=True`. Fitting and
  plotting are independent here.
- Per-dose column names use the given nM values, avoiding rounding.
- The manual CSV workflow chooses one control and reports unused ones.
  The automatic FRD screen uses [per-sample pairing](#reference-selection).

### Numerical stability, and a caution

Solver results can vary across platforms and numerical libraries. An
unresolved fit can give similar curves and different parameter values.
Check the fit verdict and uncertainties as well as R². See
[loading verdicts](#the-loading-step-as-a-concentration-proxy).

## Where things live

```
src/spyblianalyzer/
  __init__.py    public imports and package version
  notebook.py    inputs and settings
  screening.py   automatic screening and export
  report.py      standalone HTML report
  octet.py       FRD reader and run assembly
  io.py          CSV and assay step readers
  references.py  per-sample reference review
  selection.py   sensor and sample name lookup
  phases.py      phase separation, alignment, reference subtraction
  models.py      kinetic models
  fitting.py     least-squares engine (separate from plotting)
  analysis.py    fitting one concentration series
  sweep.py       pipeline/model search
  loading.py     SpyTag/SpyCatcher loading analysis
  loading_ranking.py  ranking binders by their loading step
  plotting.py    figures
  config.py      per-experiment settings
  workflow.py    preparation and manual analysis
  pick.py        choosing a pipeline from the sweep, and recording it
  cli.py         the `spybli` command
notebooks/       one analysis notebook
examples/        worked example with data
tests/           automated tests, reference data and optional checks
CHANGELOG.md     what changed between versions, and what stays comparable
```

The repository includes the Nb24 example and regression data. Keep your
own exports and analysis results outside version control.
