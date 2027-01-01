# Attribution

SpyBLIAnalyzer is derived from **bli_one_sensor_multi_concentration** by
P. Sormanni (Sormanni group, Yusuf Hamied Department of Chemistry, University
of Cambridge), released under the MIT License:

<https://gitlab.developers.cam.ac.uk/ch/sormanni/bli_one_sensor_multi_concentration>

## What was inherited

The original work provides the single-cycle kinetic models, phase
separation, baseline alignment, reference subtraction, least-squares
fitting, fit diagnostics, pipeline comparison and the SpyTag/SpyCatcher
loading-step concentration proxy used in the manual workflow.

## What changed in this rewrite

The rewrite separates fitting from plotting and replaces the original
lab modules with NumPy, SciPy, pandas and matplotlib. It handles blank
assay rows and creates missing output directories, following later edits
by the original author.

The bundled Nb24 regression tests compare the manual analysis against
the original implementation. See [Reproducibility](docs/advanced-usage.md#reproducibility)
for scope, exceptions and numerical limits.

The Nb24 example comes from the original repository. Instrument paths
and operator names have been removed from the example metadata.
The measurements and assay steps are unchanged.

The automatic notebook workflow adds per-sample FRD reference pairing,
optional step correction, kinetic filtering, model selection and a report.
Its results can differ from those of the historical manual workflow.

## Citing

If this software contributes to published work, please cite this repository,
the original repository above and the [SpyBLI paper by Predeina et al.
(2025)](https://doi.org/10.1039/D5CB00079C).
