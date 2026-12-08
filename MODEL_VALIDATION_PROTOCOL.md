# How AirPulse India tests its forecasts

## The idea in one minute

We want to know whether a model can forecast PM2.5 readings it has not seen. The fairest way to find out is to **go back to an earlier point in time, give the model only the readings it would have had then, ask it to forecast the next block, and compare its estimates with the readings that were actually recorded**.

We repeat this at five points in the timeline. After that, we score the models on one later period that was held back until the validation exercise was complete.

| Part of the timeline | What happens |
|---|---|
| First 65% — training | The models learn from this earlier history. |
| Next 20% — validation | We run five forecast rounds, moving forward through time. |
| Last 15% — final test | We score the models on one later period. We report these results separately and do not use them to retune the models. |

The split is based on calendar periods, separately for daily, weekly and monthly data. We keep the dates in order; we never shuffle old and new readings together.

## 1. What happens in the five validation rounds?

Think of each round as a small rehearsal of how forecasting would work in real life.

1. **Round 1:** train on the first 65% of the timeline, then forecast the next block.
2. **Round 2:** add the actual readings that have now become available, retrain, and forecast the next block.
3. **Rounds 3, 4 and 5:** repeat the same process. The training history gets longer each time, and the model forecasts a new block it has not seen.

The five blocks together make up the next 20% of the timeline. They are consecutive and do not overlap. Each block is made as equal in length as the calendar allows.

This is called an *expanding-window test*: the model gets more past information as time moves forward. It is a better match for real forecasting than randomly splitting the data, because a real model cannot learn from tomorrow's readings today.

**A simple illustration (not the project's actual dates):** imagine a dataset with 1,000 daily periods. The first 650 periods are used for initial training. The next 200 are split into five blocks of about 40 days each. The final 150 periods are kept for the last test.

The real panels have different lengths, so the blocks are different sizes at each time scale:

| Forecast type | One validation round | Final test block |
|---|---:|---:|
| Daily | About 41 days | About 155 days |
| Weekly | About 10 weeks | About 38 weeks |
| Monthly | About 3 months | About 12 months |

These are rounded estimates. The exact start and end dates are saved in the benchmark report.

### What happens in the final test?

Once the validation rounds are complete, we train each model again using all readings available before the final 15% begins. We then forecast that entire last block.

We report the final-test scores separately from the validation scores. This gives us an independent check on how the methods perform later in time. We do not feed those results back into the models or use them to retune their settings.

## 2. How do we stop future information from sneaking in?

A forecast is only a fair test when the model does not get clues from the future. We apply the following rules:

- **Dates stay in order.** Each round uses only readings dated on or before that round's forecast start.
- **Forecasts are made in one block.** A model predicts every period in the block. For the second and later steps, it uses its own earlier predictions as inputs — never the actual readings from later in that block.
- **Missing readings stay missing.** We do not fill a gap with an invented value, carry an old value forward, or treat a missing period as ground truth.
- **Scaling uses training data only.** The mean and standard deviation used to scale a station's readings are calculated from the history available before that forecast round.
- **Only known calendar information is added.** The models can use the time of year (such as the day of the year, week of the year or month). They do not receive future weather, traffic or emissions data.
- **The final test stays out of model decisions.** Its readings do not affect model settings, scaling or training before the final forecast is made. We can compare the final scores across methods, but we do not use those scores to keep changing the models.

The models use fixed settings in this benchmark; we do not run a large hyperparameter search and keep changing settings until one method looks best. Should we tune models in a later version, that work must use validation data only. The final test must remain untouched until the end.

## 3. What data are the models tested on?

We run three separate forecasting exercises:

| Forecast type | What one forecast period represents | Stations | Cities | States / UTs | Available period |
|---|---|---:|---:|---:|---|
| Daily | One calendar-day average | 32 | 32 | 15 | Jan 2024 – Oct 2026 |
| Weekly | One Monday-to-Sunday average | 25 | 25 | 12 | Jan 2022 – Oct 2026 |
| Monthly | One calendar-month average | 23 | 23 | 11 | Jan 2020 – Oct 2026 |

The station lists differ because not every station has enough complete readings at every time scale. Each frequency has its own panel of stations that passed the data checks. Within a frequency, the stations share the same calendar grid, so every station is tested over the same date ranges.

Before a reading enters a panel, we check that timestamps are unique and fall on the hour, readings are numeric and non-negative, and the station, pollutant and measurement unit are consistent. We also check data coverage, missing periods and long gaps.

A period that does not meet the coverage rule is left blank:

- A **daily** average needs at least 18 valid hourly readings.
- A **weekly** average needs at least five eligible daily averages out of seven.
- A **monthly** average needs at least 80% of the expected hourly readings.

Weekly and monthly averages are weighted by the number of source observations behind them. We do not fill periods that fail these checks.

These checks help identify incomplete or inconsistent records. They do not independently prove that a monitoring instrument has been calibrated.

## 4. Which forecasting methods are compared?

The same five methods are tested at each time scale.

| Method | What it does |
|---|---|
| **Seasonal pattern** | Uses the reading from the matching point in the previous cycle — seven days, 52 weeks or 12 months earlier. |
| **Last observed value** | Repeats the latest available reading as the forecast. This is a simple reference point. |
| **SARIMAX (statistical)** | Finds patterns in one station's own history. A separate SARIMAX model is fitted for each station. |
| **Gradient boosting (machine learning)** | Learns from recent readings, gaps in the history, calendar patterns and station identity. One model learns from all stations in that frequency group. |
| **LSTM (deep learning)** | Uses a small neural network to learn patterns in sequences of readings. Like gradient boosting, it learns from all stations in that frequency group. |

There is one important difference to keep in mind: **SARIMAX is fitted separately for each station, while gradient boosting and LSTM learn across the stations in the same frequency group.** This is a deliberate difference in how the models are built. It does not change which dates they are scored on.

The machine-learning model uses the most recent 28 daily, 13 weekly or 12 monthly values. The LSTM uses the same history lengths. Both also use elapsed-time information, calendar-season features and a one-hot station identifier.

The SARIMAX settings are fixed at order (1,0,1), with a seasonal AR term and a seasonal period of 7, 52 or 12. The LSTM has 16 recurrent units, dropout of 0.10, and is trained for 15 epochs. Gradient boosting uses a fixed learning rate of 0.05 and 100 boosting iterations. The simple reference methods do not need model fitting.

All five methods forecast the full block recursively: once the forecast starts, each method uses its own earlier predictions to produce later ones.

## 5. How do we make the comparison fair?

For a given station and forecast round, all five methods are judged on **exactly the same dates**. A date is included only when:

1. the actual PM2.5 reading is available and passed the data checks; and
2. every method has produced a valid forecast for that date.

This matters. We do not let one model look better simply because it was scored on easier dates.

If a method cannot produce a valid forecast for a station and round — for example, if SARIMAX cannot be fitted — we leave that whole station-and-round comparison out for all five methods. The failure is still recorded in the benchmark reports. This can reduce the number of results, but it keeps the comparison like-for-like.

We first calculate each error measure for each station and round. We then summarise those results across stations and rounds using:

- **Median:** the middle result. Half the station-round results are lower and half are higher.
- **Middle 50% (25th to 75th percentile):** the range containing the middle half of the results. This shows whether a method performs fairly consistently or varies a lot between stations and rounds.

We also report how many stations, station-round results and individual forecast periods contributed to the scores. A national summary should not hide the fact that a method may work well in one place and less well in another.

## 6. What do the error measures mean?

All measures are calculated using the same dates for all five methods within a station and round.

| Measure | In everyday language | Better result |
|---|---|---|
| **MAE** | The average size of the miss, in µg/m³. For example, an MAE of 5 means the forecast is off by 5 µg/m³ on average. | Lower |
| **RMSE** | Similar to MAE, but gives extra weight to larger misses. | Lower |
| **WAPE** | Total forecast error expressed as a share of the total actual PM2.5 readings. | Lower |
| **sMAPE** | Forecast error expressed as a percentage, using a balanced calculation for actual and predicted values. | Lower |
| **MASE** | MAE compared with a simple seasonal reference calculated from the training history. Below 1 means the model beats that reference on this measure. | Lower |
| **R²** | A supporting measure of how well forecasts track variation in the actual readings. It is not used on its own to choose a winner. | Usually higher |

We do not use ordinary MAPE as a headline measure because zero or near-zero readings can make it unstable.

Daily, weekly and monthly results are compared separately. A daily error should not be ranked directly against a monthly error: they refer to different lengths of time and different target averages.

## 7. Where can I check the results?

The benchmark writes its results to the reports folder:

| File | What it contains |
|---|---|
| forecast_predictions.csv | Actual readings and forecasts by station, round and date. |
| forecast_station_metrics.csv | Error measures for each station, round and method. |
| forecast_metric_summary.csv | Median and middle-50% range for each method, frequency and test segment. |
| forecast_backtest_folds.csv | Training dates, forecast dates, counts of usable targets, run times and SARIMAX failures. |
| forecast_benchmark_summary.json | Benchmark settings, station coverage, model descriptions and run summary. |

The exact date boundaries and the number of usable target periods are recorded in forecast_backtest_folds.csv. This lets you check what history each round used and what dates were actually scored.

The benchmark also records model fit and forecast times. For gradient boosting and LSTM, training happens once per frequency and round across all stations. That same training time is repeated in the station-level report for reference, so do not add those repeated values together as though the global model were trained separately for every station.

## 8. What this test can — and cannot — tell us

This benchmark tells us how closely each method predicted later CPCB source readings using the information available before those readings were recorded. It does not prove that the source monitors are independently calibrated, and it does not explain why PM2.5 rose or fell.

The current models use past PM2.5 readings and calendar patterns. They do not use forecasts of weather, traffic, emissions, policy changes or local events. These factors can affect actual pollution levels and may cause forecasts to miss sudden changes.

AirPulse India is an academic forecasting and model-comparison project. It is not a regulatory monitoring system, an official air-quality assessment or health advice.

## 9. How we translate readings into practical context

For daily readings, the app maps the PM2.5 concentration to the six CPCB PM2.5 concentration bands: Good, Satisfactory, Moderately polluted, Poor, Very Poor and Severe. These bands are intended for a 24-hour PM2.5 sub-index. AirPulse calls the result an **indicative PM2.5 category**, not the official National AQI, because the project models PM2.5 only and does not combine the other pollutants used in the National AQI.

Our daily panel accepts a day with at least 18 valid hourly readings. Some eligible days therefore contain fewer than 24 observations. The category is a useful reference point, but it is not a formal AQI calculation and should not be read as a guarantee that a level is safe.

The station-history page explains the latest daily category, the recent count of days in the Moderately polluted band or higher, and whether the latest seven usable daily readings are moving up or down compared with the seven before them.

For a daily forecast, the app takes the median of the available model predictions for each forecast date and maps that value to an indicative category. It also shows how many available methods fall in that same category. This is a transparent way to see agreement; it is **not a probability, confidence interval or extra forecasting model**. When methods span different categories, the app says so rather than hiding the disagreement.

Weekly and monthly readings are not assigned daily CPCB categories. They are used to describe longer-term movement and persistence against the selected station's own history. Daily official advisories remain more appropriate for decisions about a particular day.

The business and community interpretation connects the outlook with practical considerations for schools, employers, logistics and delivery teams, construction and other outdoor work. It encourages users to check official local advisories and review exposure precautions. It does not prescribe closures or work stoppages and does not estimate illness, absenteeism, productivity or financial loss.

## Data source and acknowledgement

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Underlying monitoring network: Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQM). Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The XKDR compilation is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). AirPulse India processes and aggregates the source data. XKDR Forum and CPCB do not endorse this project.
