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


## What you can do

- **A quick look at AirPulse India:** see how many stations and usable readings are available for each time scale.
- **Look at a station's past readings:** choose a city and monitoring station to see its PM2.5 history. The app points out how the latest reading compares with the station's usual level and how complete the record is.
- **Estimate future PM2.5 levels:** choose a station and forecast horizon, then see what each method predicts.
- **Compare the methods:** choose daily, weekly or monthly forecasts; look at validation or final-test results; and narrow the comparison to all stations, one city or one station. The written explanation updates with your choices.
- **Understand what the numbers mean:** see indicative daily PM2.5 categories, how often elevated readings appear, and what the outlook could mean for schools, employers and outdoor teams.
- **How we built and tested the forecasts:** read about the data, models, testing approach and what the results can (and cannot) tell us.

## Where the readings come from

AirPulse India uses PM2.5 readings from the **Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring (CAAQMS) network**. We access the records through the **India Air Quality Database maintained by XKDR Forum**.

Useful source links:

- [XKDR's India Air Quality Database](https://www.xkdr.org/system/india-air-quality-database)
- [XKDR data access](https://airquality.xkdr.org/) and [API documentation](https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md)
- [CPCB monitoring dashboard](https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing) and [CPCB's all-India station list](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf)
- [Dataset record and recommended citation](https://doi.org/10.5281/zenodo.24869180)

### How much data is included?

The table below describes the fixed station groups used for the reproducible model benchmark. The station-history and forecasting pages use separate live panels that can extend beyond these dates as XKDR publishes more observations; those updates do not change the benchmark sample or its test results.

| Forecast time scale | Stations | Cities | States / UTs | Usable averages | Data period |
|---|---:|---:|---:|---:|---|
| Daily | 32 | 32 | 15 | 31,886 | Jan 2024 – Oct 2026 |
| Weekly | 25 | 25 | 12 | 6,099 | Jan 2022 – Oct 2026 |
| Monthly | 23 | 23 | 11 | 1,854 | Jan 2020 – Oct 2026 |

We check each time scale separately. Some stations have enough consistent readings for monthly averages but not for daily ones, so the station lists are not identical. A few stations appear in more than one group; don't add the three station counts together.

Before a reading is used, the project checks its date and time, value, station and pollutant details, measurement unit and the amount of data available for that period. If a day, week or month does not meet the coverage rule, we leave it blank rather than filling in a value.

These checks help us catch incomplete or inconsistent records. They do not independently confirm that a monitoring instrument has been calibrated.

## What do the readings mean in practice?

For daily readings and daily forecasts, AirPulse adds an **indicative PM2.5 category** using CPCB's published PM2.5 concentration bands:

| Daily PM2.5 concentration | Indicative category |
|---:|---|
| 0–30 µg/m³ | Good |
| Above 30–60 µg/m³ | Satisfactory |
| Above 60–90 µg/m³ | Moderately polluted |
| Above 90–120 µg/m³ | Poor |
| Above 120–250 µg/m³ | Very Poor |
| Above 250 µg/m³ | Severe |

These are the PM2.5 concentration bands used for the 24-hour PM2.5 sub-index in the [CPCB National AQI methodology](https://airquality.cpcb.gov.in/ccr_docs/About_AQI.pdf). AirPulse does **not** calculate the official National AQI: that index uses multiple pollutants and the highest relevant sub-index. This project models PM2.5 only.

There is another reason to treat the labels as a guide. Our daily panel accepts a day with at least 18 valid hourly readings; a qualifying day can therefore have fewer than 24 readings. The category is an indicative comparison with CPCB's 24-hour bands, not a formal AQI calculation or a statement that a level is completely safe.

The station-history page uses recent readings to explain the latest category and whether elevated days are becoming more or less common. The forecast page uses the median of the available model predictions for each date to show the expected category pattern and how many methods agree. Model agreement is a count, not a probability or confidence interval.

Weekly and monthly averages are used to explain longer-term movement and persistence. We do not apply daily CPCB categories to weekly or monthly averages.

The app also explains practical considerations for schools, employers, logistics and delivery teams, construction and other outdoor work. These are prompts to check local official advisories and review exposure precautions; they are not automatic directions to close institutions or stop operations. AirPulse does not estimate illness, absenteeism, lost productivity or revenue impact.

## Live data updates

The station-history and forecasting pages use a separate set of live panels. A scheduled GitHub Actions job checks XKDR every six hours and fetches only a recent overlap for the stations already included in the project. That overlap catches late-arriving readings and small source corrections without downloading the full history on every run.

New raw hourly readings pass timestamp, value, station, pollutant and unit checks before the daily, weekly and monthly panels are rebuilt. Daily readings are refreshed through the latest observation date available from XKDR. Weekly values are added only for completed Monday-to-Sunday weeks, and monthly values only for completed calendar months. If the source has not published anything new, the job finishes without changing the saved panels. If the API is temporarily unavailable, the last successful data remains in place.

The live panels are kept separate from the frozen model-benchmark panels. New observations can feed the station explorer and forecasts without moving the historical training, validation and final-test cut-offs or changing model-comparison results each time data arrives.

The refresh runs every six hours (the schedule is defined in UTC) and can also be started manually from the repository's Actions tab. It uses the `AQI_API_KEY` GitHub Actions secret; the key is never stored in the app or data files.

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

We test the models as if we were standing in the past: give them only the readings available at that point, ask them to forecast the next block, and compare those estimates with the readings that were actually recorded. Dates stay in order; we never randomly mix older and newer data.

| Part of the timeline | What happens |
|---|---|
| **First 65% — training** | The models learn from this earlier history. |
| **Next 20% — validation** | We run five forecast rounds. Before each round, the training history grows to include readings that would by then have become available. |
| **Last 15% — final test** | We score the models on this later period and report the results separately. We do not use them to retune the models. |

In each validation round, the model forecasts a block of future periods. For later steps in that block, it uses its own earlier predictions — not the actual future readings. This is closer to how a real forecast would be made.

For a fair comparison, all five methods are scored on exactly the same dates within each station and round. A date counts only when the actual reading is available and every method has made a valid prediction. If one method fails for a station and round, we leave that whole comparison out for all five methods rather than giving the others an easier set of dates.

We calculate errors for each station and round first, then summarise them using the **median** and the **middle 50% of results**. The median shows the typical result; the middle 50% shows how much scores vary across stations and rounds. Daily, weekly and monthly forecasts are compared separately because they cover different lengths of time.

For a plain-English walkthrough, including how the five rounds work and what each error measure means, see [How AirPulse India tests its forecasts](MODEL_VALIDATION_PROTOCOL.md).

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
