# Forecast-model validation protocol

This protocol governs the statistical, machine-learning and deep-learning comparison in AirPulseIndia. Model quality is established using held-out forecasts, not training fit.

## 1. Forecast targets

The target is station-level PM2.5 concentration in µg/m³ at one of three frequencies:

- **Daily:** calendar-day mean; each forecast output is one calendar day.
- **Weekly:** Monday-to-Sunday mean; a week is eligible when at least five of its seven daily means are eligible.
- **Monthly:** calendar-month mean; a month is eligible when at least 80% of expected hourly observations are present.

At each validation or test origin, the models forecast the entire next block recursively, producing one output per target period. Later outputs within that block use the model's own earlier predictions as lag inputs; they do not use newly observed actual values from within the block.

Daily values are computed from raw hourly readings only when a day has at least 18 valid hourly observations. Weekly values are observation-count-weighted aggregations of eligible daily values. Monthly means are observation-count-weighted aggregations of raw hourly values. The source data are CPCB CAAQM records obtained through the XKDR India Air Quality Database.

The three frequencies are different forecasting tasks. Their error magnitudes are compared within frequency, not ranked directly against one another.

## 2. Candidate data and eligible target periods

The model panels have been generated only from the balanced candidate stations that passed:
- aggregate-frequency completeness screening,
- raw timestamp uniqueness and on-hour checks,
- valid numeric, finite, non-negative reading checks,
- station and parameter identity checks,
- consistent measurement units, and
- their own frequency-specific completeness, annual coverage and maximum missing-run rules.

There are currently three independent panels:
- Daily: 32 stations, 32 cities, 15 states/UTs; Jan 2024–Oct 2026.
- Weekly: 25 stations, 25 cities, 12 states/UTs; Jan 2022–Oct 2026.
- Monthly: 23 stations, 23 cities, 11 states/UTs; Jan 2020–Oct 2026.

A panel row with `eligible=False` has no target value. It stays missing; it is not interpolated, carried forward or treated as actual ground truth. The panels have a regular expected calendar grid, so each fold uses identical calendar cut-offs for all stations in that frequency.

Raw structural checks do not prove that an instrument is calibrated or that readings are equivalent to reference-monitor ground truth. The source publishes values as received.

## 3. Chronological validation design

No random train/test split is used.

For each frequency, the benchmark currently uses:
- first 65% of the calendar periods as the initial training window,
- the next 20% as five consecutive, non-overlapping expanding-window validation forecast blocks, and
- the final 15% as an untouched chronological test block.

The validation forecast origins expand through time. At every origin, all model families are fitted using only data available at or before that origin. The final test is run after the validation backtest using the full pre-test history. Model specifications are fixed before evaluating the final test; no final-test data are used for model selection.

Approximate block sizes are determined from each panel's calendar length:
- Daily: about 41 days per validation block and about 155 days in the final test.
- Weekly: about 10 weeks per validation block and about 38 weeks in the final test.
- Monthly: about 3 months per validation block and about 12 months in the final test.

The exact train and forecast start/end dates, calendar periods, eligible targets, common scored targets and model failures are saved in `reports/forecast_backtest_folds.csv`.

## 4. Identical evaluation samples

Within a station, frequency, fold and segment:
- All models receive the same historical target series and the same forecast origin.
- All models forecast the same calendar block.
- A target period is scored only when the actual PM2.5 value is eligible and every model in the comparison has produced a finite forecast for that target period.
- The identical common target mask is used for every model's metrics in that station/fold comparison.
- If a model fails for a station/fold, the failure is reported. The benchmark does not score the other models on an easier, larger target set for that comparison.

Metrics are computed separately by station and fold, then summarised as the median and interquartile range across station-fold results. The number of stations, station-fold records and total scored target points are reported. Aggregated medians are not a substitute for examining station-level variation.

## 5. Models in the current benchmark

Five approaches are benchmarked within each frequency.

**Statistical**
1. Seasonal naive: repeats the value from the matching seasonal period (7 daily periods, 52 weekly periods or 12 monthly periods), using recursive seasonal predictions when the forecast block extends beyond the available seasonal history.
2. Last-value naive: repeats the most recent observed training value.
3. SARIMAX: a station-specific SARIMAX model with order (1,0,1), seasonal order (1,0,0,s), and seasonal period s equal to 7, 52 or 12 for daily, weekly or monthly data respectively. It is fitted separately for each station and fold. No future exogenous variables are used.

**Machine learning**
4. HistGradientBoosting: one panel-global model per frequency and fold, trained on pooled candidate-station histories. Features contain the most recent 28 daily, 13 weekly or 12 monthly observed target values, their elapsed-period ages, known calendar-season sine/cosine terms and a one-hot station identifier.

**Deep learning**
5. LSTM_Global: one panel-global LSTM per frequency and fold, trained on the same pooled station histories and the same lag, elapsed-period, calendar and station identity information. The LSTM is a small recurrent network (16 units) with dropout and a dense output layer.

The SARIMAX model is station-specific, whereas the ML and LSTM models are global across stations within a frequency. This is an explicit model-design difference: the global models can learn shared patterns across stations, while SARIMAX estimates each station's time-series dynamics independently. All approaches are still compared on exactly the same station/frequency/fold target dates. This distinction must accompany any interpretation of the results.

All models produce recursive multi-step forecasts within each validation or final-test block. After the forecast origin, each model uses its own previous predictions as lagged inputs. Actual future values are not fed into later forecast steps.

The current run uses predeclared model settings rather than tuning a large hyperparameter grid. This keeps the first comparison reproducible and avoids using validation results to repeatedly search until one model appears best. Any subsequent tuning must be confined to validation folds and the final-test period must remain untouched.

## 6. Leakage controls

- Station-specific mean and standard deviation are calculated from that station's training portion only, separately at each forecast origin.
- Histories and lag sequences contain only observed values before an origin; missing target periods are not filled.
- During recursive forecast blocks, each model appends only its own predictions, never actual future target values.
- Calendar features are known in advance and are limited to seasonal position (day of year, ISO week or month).
- Station identity is known at forecast time.
- No future exogenous variables are used.
- Final-test outcomes do not affect model specification, scaling, feature construction or fitted parameters.

## 7. Metrics

The benchmark reports the following for every station/fold/model, on the common observed target dates:

- **MAE (µg/m³):** mean absolute error.
- **RMSE (µg/m³):** root mean squared error, penalising large misses.
- **WAPE (%):** total absolute error divided by total absolute actual concentration.
- **sMAPE (%):** symmetric percentage error, with a small denominator safeguard.
- **MASE:** MAE divided by a seasonal-naive scale computed from that fold's training history only.
- **R²:** supplementary goodness-of-fit measure, never the only selection criterion.

Ordinary MAPE is intentionally not used as a headline metric because zero or near-zero concentrations make it unstable. The report includes median, 25th percentile and 75th percentile across station-fold metrics, plus counts of stations, station-fold records and scored target points.

Fit and inference times are recorded separately for SARIMAX, HistGradientBoosting and LSTM. Global-model fit time is repeated alongside the station-fold diagnostics for traceability; it must not be summed across stations as though the global model were re-trained separately for each station.

## 8. Reporting and interpretation

The main outputs are:
- `reports/forecast_predictions.csv`: actuals and model predictions by station, fold, segment and target period.
- `reports/forecast_station_metrics.csv`: station/fold/model metric values.
- `reports/forecast_metric_summary.csv`: median and interquartile range by frequency, segment and model.
- `reports/forecast_backtest_folds.csv`: time boundaries, eligible and common target counts, fit/inference times and SARIMAX failure details.
- `reports/forecast_benchmark_summary.json`: run configuration, panel sizes, model definitions and summary metadata.

Model comparisons are performed within a frequency first. A daily MAE must not be compared directly with a monthly MAE as if it reflected only model quality. Any claim that ML or DL outperforms statistical methods must be supported by validation results and then confirmed on the untouched final test, across multiple stations rather than a single best-performing city.

## 9. Attribution and limitations

Citation:

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Underlying monitoring network: Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQM). Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The private `AQI_API_KEY` is an access credential, not a citation. It is stored as a GitHub Actions secret and is neither required for the committed-panel benchmark nor included in source code, outputs or reports.

Completeness, timestamp integrity and predictive performance against held-out source observations do not establish independent sensor calibration. AirPulseIndia is an academic forecasting and model-comparison project, not a regulatory or health-monitoring authority.
