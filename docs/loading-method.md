# Ranking binders by their loading step

Open `report.html` for the loading curves and `loading_results.csv` for the
rankings. Start with `state`, `reasons` and `needs_review`. The
[output guide](#9-outputs) explains the rank intervals and supporting diagnostics.

For manual runs, `workflow.analyse_loading(prepared)` already writes the
rankings. Call `workflow.rank_loading(prepared, save=False)` on its own if
you only need the ranking in memory.

The [implementation](../src/spyblianalyzer/loading_ranking.py) and
[regression tests](../tests/test_loading_ranking.py) cover the calculations
below. The tests use constructed curves and the bundled example.

## 1. What the loading step measures

The ranking compares how quickly binders load onto SpyCatcher on the same
plate. Under a 1:1 capture model with binder in excess, the expected response is

    R(t) = C × (1 − exp(−k × t))
    C = ΔSpyCatcher × MW_binder / MW_SpyCatcher
    k = k_on,eff × [capturable binder]

The software estimates capacity `C` from the SpyCatcher step on each sensor.
It uses 13.30 kDa for SpyCatcher003. Set `binder` to the full construct mass
in kDa or use the `vhh` (16.7 kDa) or `scfv` (28.7 kDa) preset.

Occupancy `θ` is the retained binder response after washing divided by `C`.
Extra deposition or an inaccurate mass can inflate occupancy. A rate ratio
reflects relative amounts of capturable binder only if the effective capture
rates are comparable and the capacity model holds.

## 2. Two algorithms, never merged

| Method | What it reads | Main limitation |
|---|---|---|
| Half-time rate (`k_half`) | Time to reach half of the sensor's estimated capacity | Sensitive to the capacity estimate and early background |
| Original whole-step fit | Exponential rise with a plateau constrained around a shared estimate | Sensitive to late signal and outliers that shift the shared plateau |

Every expression comparison requires evidence from `k_half`. The whole-step
fit can support or contradict that evidence. Both use the same loading
trace and reference, so their agreement measures sensitivity to the method.
The software reports their results separately. It also preserves the
published whole-step fit on traces before reference subtraction.

## 3. Reading k_half

The net curve is the sample's loading response minus its paired control
(NTC). The software interpolates the NTC at the sample's step-relative
times, preserves gaps and never extrapolates beyond the reference. If the
control is missing or has no loading step, it uses the unsubtracted trace.

1. **Smooth within the loading step.** At each measured point, average
   the readings within ±0.5 s. At least three readings are required.
   Missing points stay missing. This calculation is independent of the
   notebook's kinetic smoothing option.
2. **Find a sustained crossing.** The smoothed trace must rise from below
   the target to at least the target and stay there for 2 s. Measurements
   must cover the entire hold, with gaps of at most 1 s across the crossing
   and during the hold. Interpolate the crossing time between the points
   on either side. If an excursion fails this check, continue to the next
   candidate. Report a gap or incomplete hold if no later crossing qualifies.
3. **Read the first sustained crossing of `C/2`.** Let `T` be the last
   measured time on the curve used, in seconds. Apply the checks in order.

| Condition | Result |
|---|---|
| Missing capacity, fewer than 20 readings, median sampling interval above 0.34 s, fewer than 5 readings in the last 10 s, or no smoothed values | Unreliable |
| First smoothed point already at or above `C/2` | Unreliable |
| Sustained fall to or below `0.40 C` after crossing | Unreliable |
| Crossing before 15 s | Lower bound of `ln(2) / 15` per second |
| Crossing at or after 15 s | Point estimate `k_half = ln(2) / t_half` |
| No crossing, no unresolved gap or hold, and mean of the last 10 s below `C/2` | Upper bound of `ln(2) / T` per second |
| Any other outcome | Unreliable, with the reason in `k_half_problem` |

A sustained fall to or below `0.48 C` makes an otherwise usable result
tentative. For a point estimate, the software also looks for a sustained
crossing of `0.70 C` after `t_half`. It computes `k70 = −ln(0.30) / t70`.
A missing `t70` or a `k70 / k_half` ratio outside 0.75–1.33 makes the
result tentative. This check covers only the rise from 50% to 70% of capacity.

A curve can level off below half capacity despite an initially fast rise.
The upper bound describes the time to reach half capacity. It cannot establish
an expression rank. The diagnostic `k_end = −ln(1 − f_end) / T` uses the
tail mean as a fraction of capacity when that fraction lies between 0 and 1.

## 4. Detection and background

The software estimates least-squares slopes for the net, unsubtracted and NTC
curves over a common window for each sample. It adjusts the slope uncertainty
for lag-one autocorrelation of the residuals.

| Half-time result | Slope window |
|---|---|
| Point estimate | 10 s to `t_half` |
| Lower bound | 5 to 15 s |
| Other | 10 s to the end of the measured curve |

Detection requires all three conditions.

- The mean of the last 10 s reaches at least 10% of capacity.
- The net slope exceeds three times its standard error.
- The unsubtracted sample slope is positive.

When a paired NTC is available and the denominator is positive, the
background ratio is `abs(E_ntc) / max(E_raw, E_net)`. Here `E` denotes the
slope over the sample's window. Using the larger slope accounts for an NTC
that rises or falls. A ratio of at least 0.20 triggers review. A ratio of
at least 0.50 excludes the sample from expression comparisons.

For a high-background sample, the software can report a conditional upper
bound. If the matrix signal lies between zero and the NTC signal at every
time, the binder signal cannot exceed `raw(t) − min(0, ntc(t))`. Where this
curve yields an upper bound, `conditional_below` lists assessable binders
at least twice as fast. One NTC cannot verify that assumption.

## 5. The original method as a second algorithm

The software runs the whole-step fit on net curves twice per plate. The
first estimate of the shared plateau uses all samples with at least 20
measured points. The second excludes samples with `θ > 2` from the plateau
estimate and keeps samples with unknown occupancy. Both scenarios fit
individual curves with a soft plateau constraint of ±50% around the shared
estimate.

A scenario requires at least two eligible samples, a converged global fit and
a finite, positive shared plateau. For a sample to contribute to a comparison,
its fit must be `usable` and pass the following checks.

- A plateau within 0.1% of a bound or beyond it counts as on that bound.
  A plateau within 5% of a bound that fails the 0.1% test is excluded.
- A free plateau requires `k × T ≥ 1`, using the last measured time of
  the fitted curve.
- Both samples must have free plateaus or sit on the same bound.

The pair contributes evidence only if both scenarios agree on the direction
of the ratio and whether it reaches the comparison threshold.

## 6. States

The first applicable state wins. The `reasons` column lists all applicable
conditions, including those that would assign a lower-priority state.

| State | Condition |
|---|---|
| `reference` | The sensor is a control. |
| `not rankable` | Missing or unreliable capacity, failed detection or unreliable `k_half`. |
| `apparent only` | Occupancy above 2. |
| `high background` | Background ratio at least 0.50. |
| `below half capacity` | The half-time rate has only an upper bound. |
| `tentative` | At least one of the review conditions below applies. |
| `rankable` | All preceding checks passed. |

The following conditions make an otherwise rankable sample tentative.

- No usable NTC, unsubtracted occupancy or missing occupancy.
- Occupancy above 1.3 and at most 2.
- Background ratio at least 0.20 and below 0.50.
- A lower bound, a sustained dip to `0.48 C`, or a missing or out-of-range
  shape check for a point estimate.
- A SpyCatcher response more than 20% from the plate median.

**Occupancy sensitivity.** If the distance to 1.3 or 2 is smaller than
`u_occupancy`, the software checks the pair with occupancy just across that
threshold. A change in the outcome flags the pair as `occupancy_sensitive`.
If a sample could enter the comparison, the software records hypothetical
pairs and checks the possible states of both samples. The measured occupancy
still determines the reported state and rank.

## 7. Comparisons and ranks

Only `rankable` and `tentative` samples on the same plate enter the ranking.
The minimum ratio is 1.25× for two rankable samples and 2× if either is
tentative. A outranks B on half-time evidence when the lowest supported
rate for A is at least the threshold times the highest supported rate for B.

| Half-time evidence | Whole-step evidence | Pair outcome |
|---|---|---|
| Inconclusive or below threshold | Any | `not separated` |
| A above B | Unavailable or unstable | A above B, `k_half only` |
| A above B | A above B | A above B, `both algorithms` |
| A above B | Below threshold | A above B, with the whole-step direction recorded |
| A above B | B above A at or beyond the threshold | `unresolved` |

The algorithm adds implied relations. If A ranks above B and B above C,
A ranks above C. A cycle withholds the ranks of its members. An implied
ordering that conflicts with an unresolved pair withholds both ranks.

For each remaining sample, the best rank is one plus the number above it.
The worst rank is `n_assessable` minus the number below it. The interval
describes all positions consistent with the pair comparisons. It carries
no statistical confidence level.

The `observations` column records half-capacity timing separately. A rankable,
tentative or apparent-only sample may reach half capacity at least twice as
fast as a sample that stayed below it. Comparisons between two apparent-only
samples require a 1.25× difference. These observations leave ranks unchanged.

Check `needs_review` for occupancy-sensitive, hypothetical or unresolved
pairs and withheld ranks.

## 8. How closely the two algorithms agree (descriptive)

For each sample, the software compares half-time rate ratios with whole-step
rate ratios on the same plate. Both samples need a point estimate and a
valid fit with matching bound status in the all-samples scenario.

`agreement_median_fold` is the exponential of the median absolute log
difference between those ratios. `agreement_n_pairs` gives the number of
comparisons. These columns describe method agreement and leave the state,
pair outcomes and ranks unchanged.

## 9. Outputs

| Output | Automatic screen | Manual workflow |
|---|---|---|
| Loading amounts and ranking | `loading_results.csv` | `<name>_loading.csv` |
| Original whole-step fits | `diagnostics/loading_fit_results.csv` | `<name>_loading_fit_results.csv` |
| Paired fits when an NTC is available | `diagnostics/loading_fits_before_after_ntc.csv` | `<name>_loading_paired_fits.csv` in `full` mode |

The ranking table includes one row per analysed well with a loading step.
Check warnings for wells that the software could not analyse.

### Read these columns first

| Question | Columns | Interpretation |
|---|---|---|
| Does the sample enter the ranking? | `state`, `reasons` | Only rankable and tentative samples contribute. |
| Does it need review? | `needs_review`, `rank_note` | Inspect the net curve and flagged pairs. |
| What rate does the trace support? | `k_half_kind`, `k_half_per_s`, `k_half_bound_per_s` | Read the point estimate or the appropriate bound. |
| Which positions are possible? | `rank_best`, `rank_worst`, `n_assessable` | The rank interval among assessable samples on this plate. |
| Which pairs support the result? | `above`, `below`, `not_separated_from`, `unresolved_with` | See `pairs_json` for the algorithms, ratios and thresholds. |

### Column reference

- **Pairing.** `sample`, `well`, `plate`, `reference`, `ntc_subtracted`, `run`,
  `reference_run` and `minutes_after_reference` identify the sensor and control.
- **Amounts.** `capacity_nm`, `occupancy`, `u_occupancy` and `occupancy_basis`
  accompany the SpyCatcher and binder amounts, uncertainties and drift.
  Read `amount_flags`, `amount_note` and `note` for measurement and pairing issues.
- **Curve.** `t_half_s`, `k_half_problem`, `t70_s`, `shape_ratio`,
  `dip_after_crossing`, `f_end`, `k_end_per_s` and `ntc_coverage` explain the
  half-time result. `ln_k_half` is available for rankable samples and
  `log2_k_half` for point estimates.
- **Background.** The window limits, slopes and net slope uncertainty
  accompany `background_ratio`, `conditional_high_k_per_s` and `conditional_below`.
- **Comparisons.** Each entry in `pairs_json` identifies the other sample,
  comparison type, direction, evidence tier, threshold, ratios, occupancy
  sensitivity and notes. Ratios use the current row's sample as numerator.
- **Whole-step fits.** `original_all_*` and
  `original_excluding_occupancy_above_2_*` cover the two scenarios in
  section 5. The `published_*` fields give the unsubtracted fit.

The original fit table keeps two historical column names.
`Least-Squared-Error Concentration Proxy (nM)` is the standard error of
the fitted rate converted to nM. `Least-Squared-Error Loading Rmax (nm)`
is the standard error of the fitted plateau in nm. Both come from the fit
covariance matrix. When `covariance_available` is false, zero errors are
placeholders. Check the verdict before using either estimate.

The manual plot `<name>_loading_net.png` marks half capacity and the crossing
on each curve. With `inter_step_correction: full` and a loading reference,
the manual workflow also writes `<name>_loading_paired_before.png` and
`<name>_loading_paired_after.png`. The paired fits use the same observed
times on both sides of subtraction. Their early and whole-step RMSE values
are diagnostics and leave the loading ranks unchanged.

## 10. Limitations

- The effective capture rate may vary between constructs. The published
  proxy relies on a fixed rate constant. Treat the ranking as a comparison
  of capturable binder under the assumptions in section 1.
- Errors in binder mass, active SpyCatcher or baseline drift affect capacity.
  `u_occupancy` includes measurement noise and mass uncertainties. The
  `vhh` and `scfv` presets assign mass uncertainties of 1.0 and 1.5 kDa.
  A numeric binder mass contributes no mass uncertainty. Drift, matrix
  effects and between-sensor variation remain outside this estimate.
- A single paired control cannot quantify variation between controls.
  The notebook can assign different controls to different binders.
  Without a usable control the highest possible state is `tentative`.
- A gap can hide the first crossing. A later sustained crossing can then
  overestimate `t_half`. The shape check cannot establish the cause of
  an early rise.
- The whole-step comparison tests one source of sensitivity by excluding
  high-occupancy samples from the shared plateau. The occupancy check
  varies only the occupancy used to classify a sample.

## 11. Calibration and optional checks

Use replicate measurements to assess the spread of log rates and the
reproducibility of pair orderings across runs. Dilution data can test
whether each rate scales with concentration. A common positive control can
help identify drift across plates. The thresholds below are screening
conventions and require validation for each application.

The optional `tests/check_loading_ranking.py` script reports half-time
estimates, rank intervals and comparisons for separately supplied exports.
See [Reproducibility](advanced-usage.md#reproducibility) for data requirements.

## Appendix: constants

| Code constant | Value | Purpose |
|---|---|---|
| `SMOOTH_HALF_S`, `SMOOTH_MIN_POINTS` | 0.5 s, 3 | Require local measurements for smoothing. |
| `HOLD_S`, `MAX_GAP_S` | 2 s, 1 s | Reject brief excursions and incomplete observations. |
| `MAX_SAMPLING_S` | 0.34 s | Exclude sparsely sampled curves. |
| `T_EARLY_S` | 15 s | Limit the influence of early transients by reporting a lower bound. |
| `DIP_TENTATIVE`, `DIP_UNRELIABLE` | 0.48 C, 0.40 C | Flag or reject sustained falls after crossing. |
| `MIN_POINTS`, `TAIL_S`, `TAIL_MIN_POINTS` | 20, 10 s, 5 | Require enough readings across the curve and its tail. |
| `F_END_MIN`, `DETECTION_SE` | 0.10, 3 | Require a measurable final response and a positive net slope above noise. |
| `WINDOW_START_S`, `EARLY_WINDOW_S` | 10 s, 5–15 s | Define the slope windows for ordinary and early crossings. |
| `BACKGROUND_TENTATIVE`, `BACKGROUND_HIGH` | 0.20, 0.50 | Flag or exclude background-sensitive rates. |
| `OCCUPANCY_TENTATIVE`, `OCCUPANCY_APPARENT` | 1.3, 2 | Flag or exclude excess deposition. |
| `SHAPE_RANGE` | 0.75–1.33 | Check the rate ratio at 70% and 50% of capacity. |
| `SPYCATCHER_DEVIATION` | 20% | Flag unusual SpyCatcher responses within a plate. |
| `THRESHOLD_RANKABLE`, `THRESHOLD_OTHER` | 1.25, 2 | Require greater separation if either sample is tentative. |
| `APPARENT_THRESHOLD`, `OBSERVATION_THRESHOLD`, `CONDITIONAL_THRESHOLD` | 1.25, 2, 2 | Set minimum ratios for timing observations and conditional statements. |
| `ORIGINAL_TOLERANCE`, `AT_BOUND`, `NEAR_BOUND` | 50%, 0.1%, 5% | Define the plateau constraint and classify fits near it. |
| `MIN_KT` | 1 | Require a free-plateau fit to cover at least one time constant. |
| `loading.SPYCATCHER_MIN_SE` | 3 | Require a positive SpyCatcher step above its measured noise. |
