# AirPulse India

**AirPulse India explores how well we can forecast PM2.5 levels at air-quality monitoring stations across India.**

The project compares five forecasting methods using daily, weekly and monthly data. It is designed as an academic forecasting and model-comparison project: it shows what the data contain, how the models make forecasts, and how their accuracy is tested.

## Open the app

The Streamlit app is in `app.py`.

To run it on your computer:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 is recommended.

To deploy it, create an app at [Streamlit Community Cloud](https://share.streamlit.io/), select this repository, choose the `main` branch and set `app.py` as the main file. The app uses the data files already stored in this repository. It does not need the private XKDR API key.

## What you can do in the app

- **Overview:** see how many stations and usable averages are available for daily, weekly and monthly forecasting.
- **Explore a station:** select a city and monitoring station to view its recorded PM2.5 history, with an interpretation of the latest reading, historical median, recent-period movement and data coverage.
- **Forecast future PM2.5:** choose how far ahead to forecast and compare the five model estimates. The app explains the range of estimates and how the horizon-end projection compares with the latest recorded value.
- **Compare models:** filter results by frequency, validation/final-test period and all stations, one city or one station. The interpretation updates to identify the lowest-error method and describe the score range for the exact selection.
- **How the project works:** read about the data, models, validation and limitations in plain language.

## The data

The project uses PM2.5 readings from the Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring (CAAQM) network, accessed through the India Air Quality Database maintained by XKDR Forum.

Original source links:
- [XKDR India Air Quality Database](https://www.xkdr.org/system/india-air-quality-database)
- [XKDR data/API access](https://airquality.xkdr.org/) and [API documentation](https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md)
- [CPCB CAAQMS monitoring portal](https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing) and [CPCB all-India station list](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf)
- [Archived dataset and recommended citation](https://doi.org/10.5281/zenodo.24869180)

The frequency-specific model panels contain:

| Forecast frequency | Stations | Cities | States / UTs | Usable averages | Data period |
|---|---:|---:|---:|---:|---|
| Daily | 32 | 32 | 15 | 31,886 | Jan 2024 – Oct 2026 |
| Weekly | 25 | 25 | 12 | 6,099 | Jan 2022 – Oct 2026 |
| Monthly | 23 | 23 | 11 | 1,854 | Jan 2020 – Oct 2026 |

The three panels are checked separately. A station may have enough complete records for monthly forecasting but not daily forecasting. Some stations appear in more than one panel, so the station counts should not be added together.

Before a station-period is used, the project checks record structure, timestamps, duplicate readings, numeric values, station and pollutant identity, measurement units and data coverage. Periods that do not meet the coverage rule remain missing; they are not filled with invented values.

These checks help assess whether the records are usable for modelling. They do not independently confirm that a monitor is calibrated.

## The five forecasting methods

The app compares:

1. **Seasonal pattern:** uses the value from the matching point in the previous seasonal cycle.
2. **Last observed value:** assumes the next periods will remain at the latest available value. This is a simple reference method.
3. **SARIMAX:** a statistical time-series model fitted separately to each station.
4. **Gradient boosting:** a machine-learning model that learns from the histories of stations in the selected frequency.
5. **LSTM:** a deep-learning model that learns patterns from sequences of past readings across stations in the selected frequency.

SARIMAX learns from one station at a time. Gradient boosting and LSTM learn from the pooled histories of stations in the same frequency panel. This difference is part of the model design and should be considered when interpreting the comparison.

## How model accuracy is tested

Dates are kept in chronological order; they are never randomly shuffled.

- **First 65% of dates:** used to train the models.
- **Next 20%:** used for five consecutive validation rounds. The training history grows from one round to the next.
- **Final 15%:** kept aside as a final test. It is not used to choose the model.

Each model forecasts a complete block of future periods. Within that block, later predictions use the model's own earlier predictions, not actual future readings. All five methods are scored on the same usable target dates within each station and forecast round.

The main measures are:

- **MAE:** average size of the forecast error, in µg/m³.
- **RMSE:** similar to MAE, but gives larger errors more weight.
- **sMAPE:** expresses the forecast error as a percentage.
- **WAPE and MASE:** additional error measures.
- **R²:** supplementary information; it is not used alone to decide which model is best.

The app summarises results across stations and forecast rounds using the median and the 25th–75th percentile range. Models should be compared within the same frequency and evaluation period. Daily errors should not be ranked directly against monthly errors.

## Reproduce the model benchmark

The benchmark uses the committed frequency panels and does not need an API key.

```bash
pip install -r requirements-audit.txt -r requirements-models.txt
python -m pytest -q
python scripts/model_benchmark.py
```

The benchmark writes the following files to `reports/`:

- `forecast_predictions.csv`: recorded values and model predictions.
- `forecast_station_metrics.csv`: accuracy measures by station and forecast round.
- `forecast_metric_summary.csv`: summary scores used by the app.
- `forecast_backtest_folds.csv`: training and forecast dates, scored observations and model diagnostics.
- `forecast_benchmark_summary.json`: run settings and summary information.

The GitHub Actions workflow in `.github/workflows/model-benchmark.yml` runs the same benchmark and publishes its reports when successful.

## Data source and acknowledgement

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. [https://doi.org/10.5281/zenodo.24869180](https://doi.org/10.5281/zenodo.24869180).

Underlying monitoring network: Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQM).

The XKDR compilation is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). AirPulse India aggregates and processes the source data; XKDR Forum and CPCB do not endorse this project.

## Important limitations

- The data source publishes readings as received. The project checks record quality and completeness but does not independently calibrate the monitors.
- Forecasts use past PM2.5 readings, station identity and calendar timing. They do not currently use weather, traffic, emissions, policy changes or special events.
- Forecasts are research estimates, not live readings, a regulatory assessment or health advice.

For the full technical details, see [MODEL_VALIDATION_PROTOCOL.md](MODEL_VALIDATION_PROTOCOL.md) and [DATA_SOURCES.md](DATA_SOURCES.md).
