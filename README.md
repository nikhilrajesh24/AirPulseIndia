# AirPulseIndia

**A reproducible, multi-frequency PM2.5 forecasting and model-comparison project for India.**

AirPulseIndia uses hourly CPCB CAAQM monitoring readings from the XKDR India Air Quality Database. It audits station coverage, constructs daily/weekly/monthly PM2.5 targets, validates candidate histories against raw timestamps, and compares statistical, machine-learning and deep-learning forecasts on chronological validation and final-test periods.

The project deliberately separates three claims:
1. A station has enough data for a particular forecasting frequency.
2. A model predicts held-out observations accurately for that station/frequency.
3. The underlying monitor reading is independently calibrated ground truth.

The first two can be tested here. The project does not certify sensor calibration.

## Current data panels

The nationwide aggregate audit covered **632 CPCB stations**, **326 cities**, **33 states/UTs** and 1,080,182 daily aggregate records (2016-01-01 to 2026-10-31). It compared five history windows and three frequencies.

The initial aggregate screen selected geographically balanced candidate panels. A second-stage raw audit then fetched **2,231,825 hourly readings** for 54 unique candidates across 80 station-frequency assignments. The latest raw validation passed all 19 unit tests and all 80 station-frequency assignments.

| Panel | Stations | Cities | States/UTs | Forecast history | Eligible target periods |
|---|---:|---:|---:|---|---:|
| Daily | 32 | 32 | 15 | 2024-01 to 2026-10 | 31,886 |
| Weekly | 25 | 25 | 12 | 2022-01 to 2026-10 | 6,099 |
| Monthly | 23 | 23 | 11 | 2020-01 to 2026-10 | 1,854 |

The panels are independent frequency-specific candidate sets; stations can appear in more than one frequency. Their sizes are not forecast-accuracy scores.

### Model-panel files

- `data/frequency_daily_model_panel.csv`
- `data/frequency_weekly_model_panel.csv`
- `data/frequency_monthly_model_panel.csv`

Each row identifies a station, city, state, target period, PM2.5 mean, underlying hourly observation count and eligibility flag. An ineligible target stays blank. No missing target is interpolated or silently filled.

### Raw data validation

The raw audit checks duplicate timestamps, on-hour alignment, parseable timestamps, valid finite numeric values, negative readings, parameter/station identity and measurement-unit consistency. It then rechecks each frequency's own annual completeness, maximum missing run and minimum number of eligible target periods.

In the audited candidate sample there were no duplicate timestamps, off-hour timestamps, invalid/non-numeric values, negative readings, station/parameter mismatches or unit inconsistencies. Observations above 500 µg/m³ are flagged for inspection rather than automatically deleted; zeros are retained. These structural checks do not establish instrument calibration.

## Forecasting and model comparison

The benchmark compares five methods within each frequency:

**Statistical:** seasonal naive, last-value naive and station-specific SARIMAX.

**Machine learning:** panel-global HistGradientBoosting using past PM2.5 values, elapsed-period information, calendar season and station identity.

**Deep learning:** panel-global LSTM using the same station histories, time-gap information, calendar season and station identity.

The model-design difference is explicit: SARIMAX is fitted separately to each station, while ML and LSTM learn shared patterns across the stations in one frequency panel. All five methods are evaluated on the same station/frequency/fold target dates.

### Chronological evaluation

The benchmark uses expanding-window chronological validation:
- first 65% of periods for the initial training window,
- next 20% divided into five expanding validation forecast blocks,
- final 15% retained as an untouched test block.

Forecasts are recursive across each block: after the origin, each model feeds its own previous predictions into later lag features. It never receives actual future target values. Scaling is fitted from the training history at each origin. Missing target periods are not imputed.

Metrics include MAE, RMSE, WAPE, sMAPE and MASE; R² is supplementary. Reports contain station/fold metrics, median and interquartile range across station-fold results, actual and predicted values, common scored-target counts, train/test dates, fit/inference times and SARIMAX failures. Results should be compared within frequency, not by directly ranking daily MAE against monthly MAE.

See [MODEL_VALIDATION_PROTOCOL.md](MODEL_VALIDATION_PROTOCOL.md) for the full validation and leakage-control protocol.

### Run the benchmark locally

Python 3.11+ is recommended.

```bash
pip install -r requirements.txt -r requirements-models.txt
python -m pytest -q
python scripts/model_benchmark.py
```

The benchmark uses the committed raw-validated panels; it does not call the XKDR API and does not need the API key.

Outputs:
- `reports/forecast_predictions.csv`
- `reports/forecast_station_metrics.csv`
- `reports/forecast_metric_summary.csv`
- `reports/forecast_backtest_folds.csv`
- `reports/forecast_benchmark_summary.json`

The current benchmark workflow is defined in `.github/workflows/model-benchmark.yml`. Forecast accuracy is not reported as established until this workflow completes and its validation and final-test reports have been reviewed.

## Reproducing the data audit

Install base requirements and set a private XKDR API key:

**PowerShell**
```powershell
pip install -r requirements.txt
$env:AQI_API_KEY = "your_key_here"
python scripts/frequency_audit.py
python scripts/frequency_raw_audit.py
```

Do not commit the key. In GitHub, store it only as the repository Actions secret named `AQI_API_KEY`. The audit workflows read the secret automatically. The deployed Streamlit app can consume the committed model-panel CSVs and does not need the private key.

## Data source and attribution

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Underlying monitoring network for this project: **Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQM)**. The XKDR compilation is released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Cite the database and CPCB CAAQM, link the licence and identify the project's aggregations/processing. Do not imply XKDR or CPCB endorses AirPulseIndia.

The XKDR source publishes readings as received and does not independently calibrate monitors. The data are not certified for regulatory, legal or health decisions.

See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution, licence and credential-handling details.

## Streamlit status

The data and model benchmark layers are being established before deploying the app. The intended Streamlit interface will let users select a frequency, city/station and forecast horizon, then inspect forecasts and the statistical/ML/DL comparison. Deployment should use the validated committed panels and published benchmark results; it should not contain or request the private XKDR API key.
