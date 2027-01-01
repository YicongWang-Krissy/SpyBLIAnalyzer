# Bench protocol

What to do at the bench so that SpyBLIAnalyzer can analyse the plate, and what
to change in the next experiment when it says a fit did not work. Read the
first half before designing a plate and the last half after reading the
tool's output.

The assay, in the order the sensor sees it:

| Step | In the well | Why |
|---|---|---|
| Baseline | buffer | a flat start |
| SpyCatcher loading | biotinylated SpyCatcher003 | captured by the streptavidin sensor |
| Binder loading | the SpyTagged binder — often a nanobody expressed cell-free | captured covalently by SpyCatcher; the loading curve doubles as a concentration readout |
| Block | SpyTag003 | occupies the SpyCatcher the binder left free |
| Baseline | buffer | the zero the kinetics are measured from |
| Associations | analyte, at rising concentrations, no regeneration between them | the titration, one concentration after another |
| Final dissociation | buffer | the off-rate |

There is no regeneration anywhere: one sensor sees the whole ladder. The Octet
K2 reads two sensors at a time, so one 96-well plate is normally several runs.
The tool treats those runs as one plate.

## Before the run: a checklist

- [ ] Identify the controls for each analyte (SampleID `ntc` or `reference`).
- [ ] After the run: one `.zip` of the plate's run folders
      ([what to hand over](#what-to-hand-over)).
- [ ] Every binder well has its own SampleID (`Nb24_1`, `Nb24_2`, ...).
- [ ] SpyCatcher's SampleID starts `SC` and SpyTag's `ST`, the same on every well.
- [ ] All samples analysed together share one analyte and concentration ladder.
- [ ] **Every association step has a molar concentration and its unit, typed
      in the Octet software.** Required: without it the analysis stops.
- [ ] The concentrations strictly increase from one association to the next.
- [ ] Association and dissociation times chosen for the expected rates
      ([section 5](#5-designing-the-titration)).

## 1. Plate layout and naming in the Octet software

With the instrument's own files as input (a `.zip` or folder of `.frd` files),
the tool reads the sample names, the step types and the concentrations from the
plate definition you type into the Octet software. What is typed there is what
gets analysed, so it has to be right before the run, not corrected afterwards.

### Example plate layout

This example has one binder-loading column with one control and seven
binders. An FRD export can contain several columns, runs or plates.
The software reads the recorded steps and well positions.

| Column | In the well | Step |
|---|---|---|
| 1 | buffer | baseline (every baseline of the loading part returns here) |
| 2 | SpyCatcher, SampleID `SC...` (e.g. `SC12.5nM`) | SpyCatcher LOADING |
| 3 | buffer | baseline before the binder |
| 4 | the binder, or `ntc` — one per row, each its own name | binder step, typed LOADING or ASSOC |
| 5 | SpyTag, SampleID `ST...` | SpyTag LOADING |
| 6 | buffer | baseline before the kinetics, and every dissociation |
| 7–12 | the analyte ladder, lowest to highest | the associations |

In this example, the analyte (columns 7–12) sits in rows A and B only.
Each pair of sensors reuses them for its kinetics. The binder step (column 4) may be typed LOADING
or ASSOC in the Octet software: the tool finds it by position, between
SpyCatcher and SpyTag, and counts as analyte associations only the ASSOC steps
after the SpyTag step. **With the binder typed ASSOC, the SpyTag LOADING step
must follow it**, or the binder cannot be told from the first association and
the analysis stops.

Check the column assignments before export. A misplaced binder may be
reported as a well with no sample loaded.

**Example step times** (adjust for the binder and analyte)

| Step | Column | Time |
|---|---|---|
| Baseline | 1 | 300 s (see below) |
| SpyCatcher | 2 | 150–210 s |
| Baseline | 3 | 60 s |
| Binder or `ntc` | 4 | 400–500 s (see [section 4](#ranking-binders-by-their-loading-step-name_loadingcsv)) |
| Baseline | 1 | 60 s |
| SpyTag | 5 | 20 s |
| Baseline | 1 | 60 s |
| Baseline before the kinetics | 6 | 280–450 s |
| Associations 1 to 6, lowest concentration first | 7–12 | 300, 250, 200, 150, 100–150, 100–150 s |
| Dissociations between them | 6 | 60–100 s |
| Final dissociation | 6 | 600–1000 s |

### Reference controls

The reference is the negative control: the cell-free expression mixture with
**no nanobody expressed**, taken through every step exactly as the samples are.
Give its binder-loading step the SampleID `ntc` (or `reference`).

It has to be matrix-matched because the samples are not clean protein. A binder
loaded from a cell-free mixture leaves a surface that has seen that mixture, and
the reference must have seen the same one. Subtracting it then removes three
things at once: the analyte's bulk refractive-index shift, instrument drift, and
the analyte's non-specific binding to a surface exposed to the cell-free
mixture. A buffer-only reference would not remove the third.

Several controls can share the name `ntc`. The notebook shows sensor IDs
to distinguish them. Check each pairing using the
[reference selection rules](docs/advanced-usage.md#reference-selection).

### Sample names

| Step | SampleID | Example |
|---|---|---|
| SpyCatcher loading (column 2) | starts `SC`, the same on every well | `SC12.5nM` |
| Binder (column 4, LOADING or ASSOC) | give binder replicates distinct names | `Nb24_1`, `Nb24_2`, `ntc` |
| Block (column 5) | starts `ST`, the same on every well | `ST` |
| Association | the analyte, the same name on every association, with concentration and unit | `b2m`, 25 nM |

The tool follows the protocol's fixed order: SpyCatcher, then the binder,
then SpyTag (a plate without the block has the first two). The binder step's SampleID is the well's sample. The `SC` and `ST`
names are the cross-check: a SpyCatcher or SpyTag step named otherwise is
reported, and a binder step left empty or carrying the SpyCatcher or SpyTag
name means no sample was loaded on that well — it is reported and not
analysed. A name in the wrong slot is reported and costs only its own well.
SpyCatcher and SpyTag are always LOADING steps: typed ASSOC, a reagent would be
read as an association, and associations carrying two names stop the analysis. So a binder's own name must not start with `SC` or `ST` followed by
something other than a letter (`ST2_vhh` would be taken for SpyTag; `scFv_3`
is fine). A well with any other number of loading steps stops the analysis.

Use distinct names to identify binder replicates. The notebook tracks FRD
wells by sensor ID. In the whole-export manual workflow, duplicate names
on complete samples are ambiguous. A complete repeat can replace an
incomplete well with the same name.

### Concentrations

**Enter the molar concentration and its unit for every association step, in
the Octet software, before the run. This is required.** The tool reads the
ladder from the instrument record instead of from a list typed into the
config, which is where ladders go wrong; an association with no concentration
recorded stops the analysis, and the config's list is not used in its place. If the config lists
concentrations as well and they differ from the record, the tool reports it for
you to check.

**Analyse one analyte and ladder at a time.** The notebook lists the
analytes on a mixed plate. Verify the concentration and unit in the FRD
records if the selected samples disagree. FRD analysis also requires the
binder and analyte masses in the [settings cell](README.md#inputs-and-settings).

## 2. Running the plate

- **The concentration must strictly increase** from one association to the
  next. Single-cycle kinetics raises the concentration without washing the
  analyte out in between, so an ascending ladder is the premise of the
  experiment. How many concentrations, and how long each step lasts, is up to
  you. The software checks the configured or recorded ladder.
- **A run stopped early.** Check the import notes for excluded wells.
  In the notebook, a control missing part of the ladder cannot be paired
  with samples measured across the full ladder. A manual whole-export
  run can stop if no complete control is available for a failed reference.
- **Let every step finish.** A step cut short is reported, and fitted with the
  data that exist — but a shorter phase constrains the rates less. A step
  skipped with no data at all, followed by steps that have data, stops the
  analysis: every later step would otherwise be taken for the one before it.
  A sensor with no data in one of its fitted steps, or in the steps around its
  binder loading, is left out of the analysis and reported; the other sensors
  of its run keep all their steps. Check the report for incomplete controls.
- **Check the reference’s kinetic run.** Loading alone cannot supply a
  kinetic reference. Review samples without a compatible NTC separately.
- **Run the reference with the same steps, for the same time, as the
  samples.** The reference may sit in another run of the plate; it is
  subtracted phase by phase. Where its phase is shorter than a sample's, the
  uncovered part is left out of that sample's reference-subtracted fit, and
  `spybli assemble` reports the difference before anything is fitted. Keep the
  runs of one plate close in time: drift between runs is not corrected.
- **Loading and kinetics may be separate runs, or one full assay.** Both are
  read the same way; split runs are stitched together by well position.
- **Hand over every run of the plate, as the instrument wrote it** — see
  below. Keep each run intact so the step order and concentrations can be checked.

### What to hand over

**One `.zip` per experiment, holding the run folders the Octet Data
Acquisition software wrote for it** — every run: loading, kinetic and full
assay. A folder works as well as a zip.

- **The tool reads only the `.frd` files**, one per sensor per run. They hold
  the traces, the step types and times, the SampleIDs and the concentrations —
  everything the analysis needs. Nothing has to be processed or exported in
  Octet Data Analysis first.
- Everything else in the folders is ignored and may stay: `.fmf`, `.fmx`,
  `.efrd`, logs, the temperature log, images, a `Results` folder, and CSV or
  Excel exports.
- **Multiple plates.** Distinct `PlateName` values identify the sources.
  The software uses `plate/position` (for example, `plate1/A1`) for
  sensor IDs when the export contains multiple plates. Loading and
  kinetics are matched within a plate.
- For older experiments, the [CSV route](docs/exporting-data.md) uses
  the time-interpolated data and assay-step table.

Open the export in the [notebook](README.md#run-a-plate). Choose one
analyte, set the binder type or construct mass and enter the analyte mass.
The optional
[terminal check](docs/advanced-usage.md#optional-terminal-check) writes
`wells.csv`, `report.txt` and a starter YAML. These example values describe
a VHH against beta-2-microglobulin.

```yaml
binder: vhh           # vhh, scfv, or the binder construct's MW in kDa
analyte_mw_kDa: 11.9  # the analyte's MW in kDa (beta2m 11.9)
```

`vhh` and `scfv` stand for binder-(G3S)2-SpyTag003 constructs of
16.7 ± 1.0 kDa and 28.7 ± 1.5 kDa, computed from sequence (Nb24, PDB 4KDT; the
scFv of PDB 1X9Q). When the binder's sequence is known, write its construct's
MW as a number instead; it is then taken as exact. The SpyCatcher003 is the
lab's S49C variant with the His-tag cut off by TEV and a Maleimide-PEG2-Biotin
label, 13.30 ± 0.1 kDa. Binder mass enters the loading capacity and
occupancy estimates. Analyte mass enters the kinetic Rmax check.

## 3. SpyBLI loading targets

- **SpyCatcher loading: aim for 0.1–0.3 nm** (the lab's reference level; the
  loading table flags a sensor outside it).
  The SpyBLI paper finds 0.1–0.2 nm gives good signal-to-noise with negligible
  mass-transport and surface-crowding artefacts, and usually stops at about
  0.15 nm; loading more raises the signal but also the deviation from the
  binding models, because a crowded surface is heterogeneous and captures the
  analyte faster than it diffuses in — the fitted association rate then
  measures diffusion rather than binding (see
  [section 6](#6-optional-control-mass-transport)). A small analyte (such as
  β2m, about 12 kDa) or a weak binder can justify the upper end.
- **Let the baselines settle.** A baseline that is still drifting puts its
  drift into every step read against it. The SpyBLI paper traces drift to
  sensors not hydrated long enough and to a plate not yet at the assay
  temperature, and finds it negligible otherwise; long runs add evaporation.
  Hydrate the sensors in the running buffer for at least 15–20 min, let the
  plate equilibrate at the assay temperature (30 °C) before starting, make
  every buffer from one batch (Tween-20 included), and avoid runs longer
  than needed. Check that the first baseline has settled. A shared drift
  can be reduced by NTC subtraction, but sensor-specific drift remains.
- **Expect the analyte signal to scale with its molecular weight.** The SpyBLI
  protocol reports a maximum response of roughly 0.14 nm for a 12 kDa analyte
  and 0.75 nm for a 63 kDa one. Use that as a sanity check on what to expect
  from yours.

## 4. The binder loading step

When loading data are available, see `report.html` and `loading_results.csv`.
The experiment-prefixed files below belong to the manual workflow.
See the [loading guide](docs/loading-method.md#9-outputs) for both sets of outputs.

With SpyTag/SpyCatcher the capture is covalent, so how fast the loading curve
rises is set by the capturable binder concentration and its effective capture
rate, and how high it goes by the SpyCatcher on the sensor. The tool reports two things. The published
method fits the curve and reports a concentration proxy per well
(`<name>_loading_fit_results.csv`) — for ranking cell-free expressed binders,
as explained in the
[advanced guide](docs/advanced-usage.md#the-loading-step-as-a-concentration-proxy).
Its verdicts appear in [section 7](#loading-verdicts) and the legend
of `<name>_loading.png`. The loading table `<name>_loading.csv` ranks the
binders by k_half and says what each comparison rests on
([below](#ranking-binders-by-their-loading-step-name_loadingcsv)).

The proxy divides the fitted rate by 44,805 M⁻¹s⁻¹, a SpyCatcher003/SpyTag003
rate constant measured earlier in the lab and carried over from the original
notebook. Keeble et al. (PNAS 2019) report 5.5 ± 0.6 × 10⁵ M⁻¹s⁻¹ for the
reaction in solution (25 °C, pH 7.0), about 12 times more; neither describes a
sensor surface in a cell-free matrix. That is why the proxy ranks and does not
measure.

### What each sensor carries: columns of `<name>_loading.csv`

Read without a fit, as the step between two buffer baselines — the mean of
each baseline's last 30 s:

- `delta_SpyCatcher_nm`: the baseline after the SpyCatcher step less the one
  before it. Aim for 0.1–0.3 nm ([section 3](#3-spybli-loading-targets)).
- `drift_SpyCatcher_nm`, `drift_binder_nm`: how much of each step may be
  baseline drift rather than loading. Reported, not subtracted: a sensor's
  settling slows during the step, so carrying the earlier baseline's slope
  across it would over-correct. With a still-rising first baseline the true
  SpyCatcher amount lies between `delta_SpyCatcher_nm` less this and
  `delta_SpyCatcher_nm`; a 300 s first baseline makes it negligible.
- `delta_binder_raw_nm`: the same across the binder step.
- `delta_binder_ntc_corrected_nm`: that, less the same step on the paired
  `ntc` well, which measures the background left by the matrix.
  One `ntc` gives no estimate of how much that varies between sensors.
- `occupancy` (θ): binder per SpyCatcher,
  (Δ_binder / MW_binder) / (Δ_SpyCatcher / MW_SpyCatcher), from the corrected
  step (the raw one where there is no reference, said in `note`). About 1: the
  SpyCatcher is filled 1:1 and the binder step measures the surface, not the
  expression. Below 1: not filled, and only then does the step say something
  about how much binder there was. Above 1.3: more material than SpyCatcher
  sites — aggregates, non-specific deposition, or a wrong MW.

Each value has a `u_` column beside it: its standard uncertainty from the
**noise alone**, corrected for the correlation between neighbouring points
(the occupancy's also carries the molecular weights' uncertainties).
It is a lower bound. Drift, the matrix and differences between sensors are
not included.
**Replicate sensors** — the same binder on two or more wells, ideally from two
expressions — give the uncertainty to quote.

`flags`, where they apply:

| flag | what it means | what to change |
|---|---|---|
| `saturated` | The binder step rose less than 3% of its total in its last minute. The amount then reflects the surface's capacity, not the binder's concentration; rank such wells by `k_half`. | Nothing, if saturation was the aim. |
| `baseline not settled` | The drift a step may hold is over 10% of it (and over 0.005 nm): the earlier baseline's drift carried across the step, or the later baseline's drift over one more minute, whichever is larger. `note` gives both drifts. | Hydrate the sensors longer (15–20 min), let the plate reach the assay temperature, lengthen the baselines ([section 3](#3-spybli-loading-targets)). |
| `SpyCatcher outside 0.1-0.3 nm` | The SpyCatcher loading is outside the lab's reference level. | Adjust the SpyCatcher concentration or time. |
| `occupancy above 1.3 (excess deposition or wrong MW)` | More binder than SpyCatcher sites. | Check the binder's MW, and look for material washing off in the baseline after the binder. |

### Ranking binders by their loading step: `<name>_loading.csv`

The table ranks the binders of each plate by **k_half**: the time the binder
step less its paired `ntc` takes to reach half of that sensor's capacity
(C = SpyCatcher step × MW_binder / 13.30 kDa), held for 2 s; k_half = ln 2 /
t_half. The original method's fit, on the same ntc-subtracted curves, is
there as a second algorithm; `docs/loading-method.md` has the whole method.
What the states mean at the bench:

| state | what it means | what to change next time |
|---|---|---|
| `rankable` | Compared with the other rankable binders of the plate at 1.25x. | Nothing. |
| `tentative` | Compared at 2x; `reasons` says why (occupancy 1.3-2, the curve's shape, background from the `ntc`, SpyCatcher away from the plate median, no `ntc` on the plate, C/2 reached before 15 s). | Follow the reason: an `ntc` on every plate, SpyCatcher within 0.1-0.3 nm, a diluted sample if C/2 comes within seconds. |
| `below half capacity` | The curve did not reach C/2 within the step. Only an observation ("others reached C/2 at least 2x sooner"); not an expression rank, since a curve can also level off below C/2 (for instance when truncated products carrying SpyTag take up sites). | A longer binder step if these binders matter: t_half of the slowest binder you want ranked must fit in it (a 400 s step reads k_half down to ln 2 / 400 = 0.0017 /s). |
| `apparent only` | Occupancy above 2: much more material than SpyCatcher sites. Its k_half is reported, and which of these reaches C/2 first, but not ranked for expression. | Check the binder's MW; consider a diluted sample and the blocked-SpyCatcher control in the to-do list. |
| `high background` | The `ntc` accounts for half or more of the rise; only a conditional statement is given. | A cleaner matrix, or a longer binder step. |
| `not rankable` | Not detected, no capacity (no SpyCatcher step, no `binder:` in the config), or no reliable crossing time; `reasons` says which. | As the reason says. |

`needs_review` marks a binder with a comparison that would change if either
sample's occupancy, within its uncertainty, sat across 1.3 or 2, a comparison
the two algorithms disagree on, or a rank withheld as inconsistent: look at its
curve in `<name>_loading_net.png` before using the rank. The
rank interval is the range of ranks consistent with the separated pairs, out
of `n_assessable`; it is not a confidence interval. Replicate sensors of the
same binder, and a dilution series, are what would calibrate it.

### The kinetic Rmax against the surface: `<name>_rmax_plausibility.csv`

Written by the final fit when both MWs are given. Per sample:

- `U_nm` = Δ_SpyCatcher × MW_analyte / MW_SpyCatcher: one analyte on every
  SpyCatcher, the 1:1 upper bound. Set from the SpyCatcher, not the binder
  step, which non-specific deposition inflates.
- `E_nm` = U × min(θ, 1): one analyte on every captured binder.
- `r` = fitted Rmax / E (for `localRmax`, the largest of its Rmax).

`r` above 1.3 is flagged `above the 1:1 bound: non-specific binding,
aggregation or wrong MW`; below 0.2, `mostly inactive or weak binder`. Both
are also warnings. A fit that did not converge, or whose Rmax the data did not
determine, gets no `r` and no flag -- its `verdict` and `note` say why -- as
does a sample without an occupancy.

## 5. Designing the titration

- **Bracket the expected KD**: a ladder from roughly 0.1× to 10× KD. The fit
  needs concentrations where the surface is far from full and concentrations
  where it is close to full; a ladder entirely on one side determines one end
  of the curve and leaves KD to extrapolation.
- **If KD is unknown**, run a wide geometric ladder first (the bundled example
  doubles, 25 to 400 nM), then centre the next experiment on the KD it gives.
- **Associations long enough to see the curve bend.** At concentration c the
  signal approaches equilibrium with the rate `kass·c + kdiss`, and gets there
  in about `5 / (kass·c + kdiss)`. The lowest concentration is the slowest. A
  curve that is still a straight line at the end of its association shows only
  its initial slope, `kass·c·Rmax`; the bend, which is what separates `kass`
  from `kdiss`, never appears.
- **A final dissociation long enough to see a slow off-rate decay.** If the
  signal has barely moved by the end, `kdiss` — and so KD — is not determined.
- **Lowest concentration at least 5 nM.** The default sweep also tries a
  2 nM sticking correction (every concentration lowered by 2 nM, for analyte
  lost to the plate). Below about 5 nM that correction takes up most of the
  lowest concentration and can leave the ladder out of order, which stops the
  sweep.
- **Good starting rates** go in `kass_kdiss_guess`. If most fits come out poor,
  take the rates from whichever fit did work and re-run.

## 6. Optional control: mass transport

Load one binder on two sensors at two SpyCatcher densities, about 0.15 nm and
0.6 nm, and run the same titration on both. If the fitted rates agree, the
higher density is not limiting. If they differ, the higher-density data are
transport-limited — use the lower density for the real experiment.

## 7. Reading the verdicts, and what to change next time

For the notebook, follow the [automatic screening rules](docs/advanced-usage.md#reading-the-automatic-screen).
The following tables describe the [manual sweep](docs/advanced-usage.md#4-sweep-the-pipelines).

The manual **verdict** in `*_final_fit_results.csv`,
`*_final_fit_diagnostics.csv` and `fit.summary()` describes whether the fit
determined its parameters. Check the **flags** in the sweep table or
`spybli pick` for details, including the separate R² threshold.

### Kinetic fits

| Verdict / flag | What it means | What to change at the bench |
|---|---|---|
| `usable` | Converged, every parameter determined, R2 measured, and the error on KD under 0.3 of KD. | Nothing. Replicate it. |
| `order of magnitude only` (verdict), `KD to order of magnitude` (flag) | The error on KD is between 0.3 and 1 of KD. It places the binder on a scale — nanomolar versus micromolar — but does not support comparing it with another binder on the same scale. | Centre the next ladder on this KD so that it brackets it from 0.1× to 10×, and lengthen whichever phase the curve had not finished: association if it was still straight, the final dissociation if it had barely decayed. |
| `not determined: KD (M)` (verdict), `KD not determined` (flag) | The error on KD reaches KD itself, although each rate on its own may be determined. Usually the ladder does not bracket KD. | If the response is still rising roughly linearly at the top concentration, the concentrations are too low relative to KD: raise them. If it saturates from the first step, they are too high: lower them. |
| `N/M not determined` (flag, e.g. `3/8 not determined`) | N of the model's M parameters have a standard error at least as large as themselves: too few concentrations for this model. The verdict reads `not determined: <names>`, naming them. | Add concentrations, or prefer a simpler model. `Yinf` and `localRmax` cost one parameter per concentration; `standard` and `YinfLin` do not. |
| `R2 below 0.50` (flag) | The curve does not follow the data, however well its parameters are determined. | Do not reach for a more flexible model first. Check, in order: **is there binding at all** — compare the association amplitude with the noise, and the sample with the reference; **are the right phases being fitted** — with the CSV input, a `baseline_index` or `loading_index` off by one; **does the residual have structure** or is it noise. Only then is the model the problem: avidity from a bivalent analyte or a spread of affinities from a heterogeneous surface, both better confirmed at the bench — a monovalent analyte, or lighter ligand loading — than by fitting more parameters. |
| `did not converge` (verdict and flag) | The solver reported no convergence, or handed back its starting values. | Often there is no binding to fit: compare the sample with the reference. Otherwise the starting values are far off — take `kass_kdiss_guess` from a fit that worked. |
| `singular covariance` (flag) | No covariance came back, so nothing was determined. The standard errors read `0.0`, which is an absence of information, not a measurement of zero. | As for `did not converge`: first check there is binding, then the starting values. |
| `R2 not finite` (flag), `fit quality not measured` (verdict) | R2 could not be computed — the trace has no variation at all, or no measured points — so how well the curve follows the data was never measured. | Check that the sensor recorded the step at all; export the whole experiment folder, not a merged or trimmed CSV. |
| `not fitted` (verdict) | The sample was plotted with `model: "None"` and never fitted. | Nothing — this is how the reference is shown. |

By default, `best()` and the manual figure withhold failed or undetermined
fits and those with missing R² or R² below 0.50. An `order of magnitude only`
verdict still allows the estimate to appear when the fit passes those checks.

### Loading verdicts

| Verdict | What it means | What to change at the bench |
|---|---|---|
| `usable` | The proxy is determined and the curve follows the data. | Nothing. |
| `order of magnitude only` | The proxy places the well on a scale but does not support ranking it against a neighbour. | A longer binder-loading step, so the curve visibly bends toward its plateau. |
| `not determined: <names>` | The binder did not load, or too little to fit. | Check the expression of that binder, and the loading time. |
| `did not converge` | The loading fit found no answer — often the same cause as `not determined`. | As above. |
| `does not follow the data` | The parameters are pinned down, but the fitted curve does not follow the measured one (R2 below the same 0.50 floor). | Look at that well's loading trace for a shape a covalent capture does not make — a drop, a step, a second phase. |
| `fit quality not measured` | The loading trace is flat or has no measured points. | Check that the sensor recorded the loading step at all. |
| `not applicable (reference control)` | The reference well. It is expected not to load, so its proxy is not a concentration. | Nothing, as long as its loading trace is flat. A reference that visibly loaded is worth investigating before trusting the subtraction: check what went into that well. |

The loading table's `flags` column uses the same words as the kinetic one:
`singular covariance`, `2/2 not determined`, `R2 below 0.50`.

## 8. How references are assigned

- The **FRD notebook** matches one NTC per sample. It checks plate,
  analyte, concentrations and kinetic step types. It prefers a control
  in the same binder-loading column, then the same run and closest time
  within that column. Otherwise it uses the leftmost compatible control,
  then the topmost. A shared NTC can serve several columns.
- **CSV** uses one reference from the sensor mapping. **Manual FRD without
  a selected analyte** uses at most one per plate. With a selected analyte,
  the manual workflow asks you to confirm each pairing.
- A reference is never borrowed from another plate. The notebook flags
  unmatched samples and withholds quantitative KD. Check the actual
  choices in the report and use [Optional review](docs/advanced-usage.md#optional-review)
  to change a pairing or deliberately skip subtraction.

The software subtracts at most one reference per sample. It does not
combine a matrix control with a separate buffer blank.
