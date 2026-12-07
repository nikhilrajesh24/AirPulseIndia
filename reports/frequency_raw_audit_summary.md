# Frequency-balanced raw timestamp validation

**Audit end:** 2026-10-31
**Unique candidate stations:** 54
**Station-frequency candidates:** 80
**Raw API calls:** 15
**Raw rows fetched:** 2,231,825

## Validated frequency panels

| Frequency | Candidates | Raw-valid stations | Cities | States/UTs | Eligible target periods |
|---|---:|---:|---:|---:|---:|
| Daily | 32 | 32 | 32 | 15 | 31886 |
| Weekly | 25 | 25 | 25 | 12 | 6099 |
| Monthly | 23 | 23 | 23 | 11 | 1854 |

## Raw checks

- Duplicate timestamp rows: zero required.
- Off-hour timestamps: zero required.
- Unparseable timestamps, invalid numeric readings, infinities and negative values: zero required.
- Daily candidates additionally must pass the daily completeness rule on raw readings.
- Weekly and monthly candidates use their own aggregate-frequency completeness screens.
- Zeros are retained. Values above 500 and 1000 µg/m3 are flagged, not automatically removed.

## Published modelling panels

data/frequency_daily_model_panel.csv
data/frequency_weekly_model_panel.csv
data/frequency_monthly_model_panel.csv

Only raw-valid station-frequency combinations are included. Missing or ineligible periods remain blank; no imputation is performed.

## Attribution

Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Underlying network: CPCB CAAQM. Licence: CC BY 4.0. The private API key is a credential and is not part of the citation or report.

Raw consistency checks do not independently establish monitor calibration or measurement accuracy.
