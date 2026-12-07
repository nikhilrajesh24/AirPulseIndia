# Forecast-model validation protocol

This protocol is the acceptance standard for comparing statistical, machine-learning and deep-learning forecasts in AirPulseIndia. A model is not considered better because it fits the training series more closely.

## 1. Forecasting unit and target

The single target is PM2.5 concentration in µg/m³ for one station and one aggregation frequency:
- Daily: one-day-ahead forecast of the next calendar day's mean.
- Weekly: one-week-ahead forecast of the next complete Monday-Sunday mean.
- Monthly: one-month-ahead forecast of the next complete calendar month's mean.

Daily observations are sourced from the XKDR API's daily aggregation of hourly records. Weekly observations are derived locally from daily mean and hourly-count pairs, using count-weighted means. Monthly observations are derived from daily mean and hourly-count pairs, or checked against the API's monthly aggregation. No incomplete or missing target period is silently filled.

## 2. Data eligibility and common evaluation sample

A separate candidate station panel is selected for each frequency. Each station must meet that frequency's completeness and minimum-history screen and then pass raw timestamp checks where raw rows are available.

For any given station, frequency, fold and forecast horizon:
- Every model receives the same training cut-off date and the same observed target history.
- Every model is evaluated on exactly the same target timestamps with observed, eligible PM2.5 values.
- Target dates that are missing or ineligible are excluded from every model's metric calculation for that fold. They are not imputed and counted as ground truth.
- Models must not use any future target or future exogenous information.
- Comparisons across frequencies are reported separately; a daily MAE is not directly ranked against a monthly MAE.

## 3. Chronological backtesting

Use expanding-window rolling-origin evaluation, never random train/test splitting.

Proposed starting protocol:
- Keep the latest 20% of eligible periods as a final untouched chronological test segment.
- On the earlier 80%, use five expanding-window validation origins with non-overlapping forecast blocks.
- Minimum initial training history is frequency-specific and enforced by the audit: 700 eligible daily points, 104 eligible weekly points, or 60 eligible monthly points.
- The validation block is 30 days for daily, 8 weeks for weekly and 6 months for monthly; the exact block lengths can be adjusted once station counts and available history are known, but all models within a cadence use identical origins and blocks.
- Hyperparameter selection uses only the earlier folds. The final test period is not used for model choice.

Final fold definitions and sample counts are recorded in the benchmark output so the evaluation can be reproduced.

## 4. Model families

Keep the comparison compact and interpretable:

**Statistical**
- Seasonal-naive benchmark: use the value from the matching seasonal period (7 days, 52 weeks or 12 months) where available; also report a simple last-observation benchmark.
- SARIMAX/SARIMA: tune a small, pre-declared order grid using training/validation data only. Do not use future exogenous variables.

**Machine learning**
- Random Forest or HistGradientBoosting on lagged PM2.5 and calendar features.
- Features may include lags 1, 2, 3, 7, 14 and 28 periods where supported, rolling summaries shifted by one period, and calendar variables. Every rolling feature must be shifted so it never includes the target period.

**Deep learning**
- LSTM using the same target history and calendar information.
- Prefer a shared/global model across eligible stations of the same frequency if individual series are too short. Station identity may be encoded, but train/validation/test cut-offs remain chronological and station-specific target dates remain identical across models.
- No DL result is reported for a cadence if the training panel is too small or the model is unstable; do not manufacture a comparison just to populate the category.

The final model list may be reduced when runtime or sample-size evidence supports that decision. A weak but properly evaluated model is more informative than a complex model trained on too few observations.

## 5. Leakage controls

- Fit scalers, imputers, feature selection and transformations on each training fold only.
- Build rolling means, lagged variables and target encodings using past observations only.
- Tune hyperparameters on validation folds, never on the final test segment.
- Refit the selected configuration on the full pre-test history before the final test.
- Keep a per-fold record of train start/end, validation start/end, eligible targets and skipped targets.
- If model fitting fails on a fold, record the failure; do not silently omit only the difficult stations from the comparison.

## 6. Metrics

Report metrics per station, per fold and as a cross-station distribution:
- MAE (µg/m³): typical absolute forecast error.
- RMSE (µg/m³): penalises large misses.
- WAPE (%): total absolute error divided by total absolute observed concentration.
- sMAPE (%): symmetric percentage error; protect the zero/near-zero denominator.
- MASE: error scaled against a training-only seasonal-naive benchmark.
- R² may be shown as a supplementary metric, never as the sole ranking criterion.

Do not use ordinary MAPE as a headline metric because low or zero PM2.5 observations make it unstable. Do not pool station-specific absolute errors into one city-wide MAE without also showing station-level distributions. Present median and interquartile range across stations, plus the number of stations/folds contributing.

## 7. Fairness and reporting

The primary model comparison table must include:
- identical station/frequency/horizon/fold identifiers,
- same train/validation/test date cut-offs,
- same observed test target timestamps,
- eligible and skipped test target counts,
- all metrics above,
- fit time and forecast time,
- model configuration and random seed.

Compare approaches within a frequency first. Any cross-frequency comparison must be described as a different prediction task, not an algorithm-only comparison.

## 8. Data-quality caveat

Completeness and timestamp consistency do not establish sensor calibration or ground-truth accuracy. XKDR publishes readings as received from CPCB and other source networks. AirPulseIndia can assess data structure, flag suspicious values, and evaluate predictive performance against held-out observations; it cannot claim that the source observations are independently calibrated truth.
