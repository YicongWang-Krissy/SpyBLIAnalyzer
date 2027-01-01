# Changelog

## 2.1.0 — 2027-01-01

### Notebook and automatic screening

- Start with the bundled Nb24 example or open an Octet ZIP, FRD folder
  or experiment YAML. Select one analyte at a time on mixed plates.
- The notebook matches a compatible NTC per binder, preferring the same
  loading column. It distinguishes automatic, unmatched, manual and saved
  choices, including manual edits by sample name. An unmatched control
  no longer appears as a confirmed decision to skip subtraction.
- The optional review can save reference and model choices. Reopening a
  review resolves relative paths from the saved file. Explicit replay
  checks FRD acquisition records before applying choices. Ordinary runs
  select references and models again.
- Step correction defaults to `"off"`. `"full"` aligns steps on each
  sensor before reference subtraction. Independent kinetic smoothing is
  enabled by default and operates within steps.
- The automatic screen compares kinetic models, checks response evidence
  and propagates rate covariance into KD uncertainty. It can report a
  quantitative KD, an order of magnitude or no estimate. Its selection
  rules and outputs differ from the manual sweep.
- A standalone `report.html` records **Settings used**, reference choices,
  software version, processing and fit quality. Grouped figures show binder ranges and use
  adaptive scales. Standalone PNGs live in `figures/` and detailed checks
  in `diagnostics/`.
- ZIP and folder inputs reuse one `screen_settings.yaml` per analyte across
  both modes. Opening a YAML selects that file. Existing settings change
  only on request after a successful run. The bundled example is protected.
  Reruns replace the results for that analyte and mode, clearing obsolete
  generated files.
- The CSV reader skips instrument preamble text without copying historical
  paths into the console or analysis log.

### Loading and fit diagnostics

- FRD analysis requires the binder and analyte molecular weights. Use
  `vhh`, `scfv` or the construct mass in kDa for the binder. Both fields
  remain optional for CSV input.
- Loading tables report the SpyCatcher and binder steps, NTC correction,
  baseline drift, occupancy and uncertainty. Missing or unusable steps are
  flagged. Kinetic Rmax can be checked against the measured loading.
- Binder ranking uses time to half capacity and a shared-plateau fit as a
  cross-check. The table includes rank intervals, pairwise comparisons and
  reasons to review a result. See the [loading guide](docs/loading-method.md).
- The 44,805 M⁻¹s⁻¹ rate used in the original concentration proxy comes
  from an earlier measurement in the lab. Its value is unchanged.

### Manual analysis and compatibility

- `spybli assemble --config` uses the export supplied on the command line.
  Plate reports identify incomplete runs, ladder conflicts and unusable
  references. A plate cannot borrow a reference from another plate.
- CSV input stops on a missing interior step to prevent phase labels
  from shifting. Validation covers sample names, `keys_to_fit`, initial
  guesses, smoothing settings and sticking corrections.
- `spybli pick` offers samples present in the sweep and preserves literal
  names such as `"007"`, `"24"` and `"NA"`. Older sweep caches are recomputed.
- Automated tests and five optional checks now share `tests/`. The Nb24
  loading test uses separate tolerances for fitted values and quality
  metrics. The frozen data and scientific thresholds are unchanged.

## Earlier releases

- **2.0.0** added direct Octet FRD input, multi-run assembly, reference
  coverage checks and the `spybli assemble` command.
- **1.1.0** added fit diagnostics, pipeline selection checks and validation
  of cached sweeps.
- **1.0.0** packaged the original single-cycle workflow in Python.
