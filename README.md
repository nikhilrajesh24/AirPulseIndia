# AirPulse India

AirPulse India asks a practical question: **how well can past PM2.5 readings help us estimate future levels at monitoring stations across India?**

The app lets you explore the readings, make daily, weekly or monthly forecasts, and compare five methods using dates that were held back from training. It is built as an academic project, so the aim is to make the data, modelling choices and results easy to follow.

## Open the app

The Streamlit application is in `app.py`.

To run it on your computer:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 is recommended.

To put it online, create an app at [Streamlit Community Cloud](https://share.streamlit.io/), select this repository, choose the `main` branch and set `app.py` as the main file. The app uses the data files already saved in this repository, so it does not need the private XKDR API key.

## What you can do

- **A quick look at AirPulse India:** see how many stations and usable readings are available for each time scale.
- **Look at a station's past readings:** choose a city and monitoring station to see its PM2.5 history. The app points out how the latest reading compares with the station's usual level and how complete the record is.
- **Estimate future PM2.5 levels:** choose a station and forecast horizon, then see what each method predicts.
- **Compare the methods:** choose daily, weekly or monthly forecasts; look at validation or final-test results; and narrow the comparison to all stations, one city or one station. The written explanation updates with your choices.
- **How we built and tested the forecasts:** read about the data, models, testing approach and what the results can (and cannot) tell us.

## Where the readings come from

AirPulse India uses PM2.5 readings from the **Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring (CAAQMS) network**. We access the records through the **India Air Quality Database maintained by XKDR Forum**.

Useful source links:

- [XKDR's India Air Quality Database](https://www.xkdr.org/system/india-air-quality-database)
- [XKDR data access](https://airquality.xkdr.org/) and [API documentation](https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md)
- [CPCB monitoring dashboard](https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing) and [CPCB's all-India station list](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf)
- [Dataset record and recommended citation](https://doi.org/10.5281/zenodo.24869180)

### How much data is included?

| Forecast time scale | Stations | Cities | States / UTs | Usable averages | Data period |
|---|---:|---:|---:|---:|---|
| Daily | 32 | 32 | 15 | 31,886 | Jan 2024 – Oct 2026 |
| Weekly | 25 | 25 | 12 | 6,099 | Jan 2022 – Oct 2026 |
| Monthly | 23 | 23 | 11 | 1,854 | Jan 2020 – Oct 2026 |

We check each time scale separately. Some stations have enough consistent readings for monthly averages but not for daily ones, so the station lists are not identical. A few stations appear in more than one group; don't add the three station counts together.

Before a reading is used, the project checks its date and time, value, station and pollutant details, measurement unit and the amount of data available for that period. If a day, week or month does not meet the coverage rule, we leave it blank rather than filling in a value.

These checks help us catch incomplete or inconsistent records. They do not independently confirm that a monitoring instrument has been calibrated.

## The five methods

| Method | In everyday terms |
|---|---|
| Seasonal pattern | Uses the reading from the matching point in the previous seasonal cycle. |
| Last observed value | Uses the latest available reading as the estimate for future periods. It is a simple reference point. |
| SARIMAX | A statistical time-series model fitted separately to each station's history. |
| Gradient boosting | A machine-learning method that learns patterns from the histories of stations in the same time-scale group. |
| LSTM | A deep-learning method that looks for patterns in sequences of past readings across stations in the same group. |

SARIMAX learns from one station at a time. Gradient boosting and LSTM learn from the histories of all stations in the selected daily, weekly or monthly group. Keep that difference in mind when comparing them.

## How we check the forecasts

We keep the dates in order rather than randomly mixing older and newer readings. That way, a model can only learn from information it would actually have had at the time.

- **First 65% of the timeline — training:** the models learn from this part of the data.
- **Next 20% — validation:** we split this section into five forecast rounds. The training history grows as we move from one round to the next.
- **Final 15% — final test:** we keep this later period separate and use it only after the validation exercise.

Each method predicts a block of future periods. After its first prediction, it uses its own earlier predictions to make the next one; it never gets to see the actual future readings while forecasting.

For a fair comparison, all five methods are scored on the same available dates within each station and forecast round.

### How to read the error measures

- **MAE:** the average size of the forecast error, measured in µg/m³.
- **RMSE:** similar to MAE, but larger misses count more heavily.
- **sMAPE:** expresses the forecast error as a percentage.
- **WAPE and MASE:** two additional ways to describe forecast error.
- **R²:** supporting information about how well predictions track variation. We do not use it on its own to pick a winner.

The app summarises scores using the median and the range covering the middle half of results. A lower MAE, RMSE or sMAPE means smaller errors. Compare methods within the same time scale and test period; daily errors should not be ranked directly against monthly errors.

## Run the model benchmark yourself

The benchmark uses the data panels already stored in the repository. It does not call the XKDR API and does not need an API key.

```bash
pip install -r requirements-audit.txt -r requirements-models.txt
python -m pytest -q
python scripts/model_benchmark.py
```

The benchmark saves its results in `reports/`:

- `forecast_predictions.csv` — recorded readings alongside model predictions.
- `forecast_station_metrics.csv` — error measures for each station and forecast round.
- `forecast_metric_summary.csv` — summary scores used in the app.
- `forecast_backtest_folds.csv` — training dates, forecast dates and model checks.
- `forecast_benchmark_summary.json` — settings and a summary of the benchmark run.

The GitHub Actions workflow in `.github/workflows/model-benchmark.yml` runs the same benchmark and publishes the reports when it completes successfully.

## Acknowledgement

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. [https://doi.org/10.5281/zenodo.24869180](https://doi.org/10.5281/zenodo.24869180).

Underlying monitoring network: Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQMS).

The XKDR compilation is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). AirPulse India processes and aggregates the source data. XKDR Forum and CPCB do not endorse this project.

## A few things to keep in mind

- The source publishes readings as received. We check record quality and completeness, but we do not independently calibrate the monitors.
- The models use past PM2.5 readings and calendar patterns. They do not currently use weather, traffic, emissions, policy changes or local events.
- Forecasts are estimates for research and learning. They are not live readings, official air-quality assessments or health advice.

For the full technical detail, see [the model validation protocol](MODEL_VALIDATION_PROTOCOL.md) and [the data-source notes](DATA_SOURCES.md).
