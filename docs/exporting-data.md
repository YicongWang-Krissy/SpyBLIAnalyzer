# Exporting data from the BLI instrument

For an Octet ZIP or a folder of FRD files, open the
[analysis notebook](../README.md#run-a-plate) directly.
The CSV route needs two files from the Octet software. Menu names
vary by instrument and version.

Keep both in a `raw_data/` folder next to the experiment's `experiment.yaml`.

## 1. Time-interpolated data (`.csv`)

Open the run in the analysis application on the instrument computer (double
click it -- do not drag). In the **pre-process data** panel at the top there is
a button to export raw data, offering *raw* or *time-interpolated*.

The two differ only in the third decimal of the reads: time-interpolated data
are interpolated to the nearest millisecond. Either works; time-interpolated is
preferred.

Use a time column followed by one column per sensor, as in
`examples/Nb24_vs_b2m/raw_data/Time Interpolated Data_nb24_vs_b2m.csv`.
Prefer comma-separated data with a header such as `X Values,A1,B1`.
Use commas if any readings are missing. The whitespace reader treats
consecutive tabs as a single separator.

In some software versions the time-interpolated data are instead a sheet of the
Excel report described below; export that sheet as a standalone `.csv`.

## 2. Assay step table (`.txt`)

From the same toolbar choose **Export Excel Report**, selecting the experiment
summary and the plate and sensor images and details.

What the analysis needs from it is the **Assay Step Info** table, which gives
the length of each step. It is usually in the first sheet, just below the line
`Assay Step Info:`. In some versions it is instead in a sheet named
`Sensor Tray`, under a header `Assay Table`.

Select that table in Excel and paste it into a plain text file, for example
`assay_steps.txt`. Compare against
`examples/Nb24_vs_b2m/raw_data/assay_steps.txt` and the corresponding
`Excel_report_for_Nb24_vs_b2m.xls`.

Blank trailing rows are tolerated -- rows without a step time are dropped.

## 3. Keep the Excel report

The analysis does not read it, but it records the analyte concentrations and
other run details you will need when writing the config. Keep it in
`raw_data/`. Record concentrations in nM and in injection order in your
[experiment YAML](advanced-usage.md#inputs-and-settings).

## Resulting layout

```
my_experiment/
  experiment.yaml
  raw_data/
    Time Interpolated Data.csv     <- read by the analysis
    assay_steps.txt                <- read by the analysis
    Excel_report.xls               <- reference only
  output/                          <- written by the analysis
```
