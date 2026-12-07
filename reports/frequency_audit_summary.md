# PM2.5 frequency and history-window audit

**Data source:** XKDR India Air Quality Database; CPCB CAAQM only  
**Daily aggregates retrieved:** 1,080,182  
**Station histories retrieved:** 632 across 326 cities and 33 states/UTs  
**Period pulled:** 2016-01-01 to 2026-10-31

## Frequency/window comparison

frequency window_name window_start  stations_audited  stations_passing  cities_passing  states_passing  median_coverage_pct
    daily         11y   2016-01-01               632                 0               0               0               32.655
    daily          9y   2018-01-01               632                 5               4               4               39.975
    daily          7y   2020-01-01               632                18              10               6               51.040
    daily          5y   2022-01-01               632                35              17               8               68.700
    daily          3y   2024-01-01               632               116              66              15               81.015
  monthly         11y   2016-01-01               632                 1               1               1               31.540
  monthly          9y   2018-01-01               632                32              15               7               38.680
  monthly          7y   2020-01-01               632                70              35              11               50.000
  monthly          5y   2022-01-01               632                 0               0               0               67.240
  monthly          3y   2024-01-01               632                 0               0               0               79.410
   weekly         11y   2016-01-01               632                 0               0               0               32.620
   weekly          9y   2018-01-01               632                 9               7               6               39.890
   weekly          7y   2020-01-01               632                44              24              10               51.130
   weekly          5y   2022-01-01               632                72              36              12               68.530
   weekly          3y   2024-01-01               632               172             100              17               80.270

## Screening rules

- Daily: each year has at least 90% of days with at least 18 of 24 hourly readings; no missing run longer than 7 days; at least 700 usable days.
- Weekly: complete Monday-Sunday weeks only; at least 5 daily-eligible days per week; each year has at least 85% valid weeks; no missing run longer than 2 weeks; at least 104 usable weeks.
- Monthly: at least 80% of expected hourly readings in a month; each year has at least 10 of 12 valid months (scaled for partial years); no missing run longer than 2 months; at least 60 usable months.

These are candidate-screen rules, not claims of forecast accuracy. The final station pool must also pass raw timestamp checks. A passing aggregate station does not guarantee every point is valid.

## Aggregation and modelling interpretation

The source is hourly. Daily is its directly supported daily aggregation. Weekly is derived from Monday-Sunday daily aggregates using observation-count weighting and a five-of-seven-valid-days rule. Monthly means are reconstructed from daily means weighted by the number of hourly observations, so partial days contribute in proportion to their observed readings.

A shorter daily history may admit more recently commissioned stations, while a longer monthly history requires older continuous records. The final choice should balance (a) number of stations, (b) states/cities, (c) valid points per station, and (d) a long enough common validation period. Do not select a cadence solely because it produces the largest station count.

## Attribution and access credential

Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). Underlying source: CPCB CAAQM. The API key is a private access credential, not a citation; it is intentionally excluded from this report and source control.

## Required next step

Re-audit the selected station pool at raw timestamp level. Then benchmark statistical, machine-learning and deep-learning models with the same station-specific target dates, chronological folds, forecast horizon and missing-target mask. Fit all preprocessing inside each training fold.
