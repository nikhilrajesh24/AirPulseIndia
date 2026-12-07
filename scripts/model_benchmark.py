from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FREQUENCIES = {
    "daily": {"file": "frequency_daily_model_panel.csv", "lookback": 28, "season": 7},
    "weekly": {"file": "frequency_weekly_model_panel.csv", "lookback": 13, "season": 52},
    "monthly": {"file": "frequency_monthly_model_panel.csv", "lookback": 12, "season": 12},
}
TRAIN_FRACTION = 0.65
PRETEST_FRACTION = 0.85
VALIDATION_FOLDS = 5
FINAL_TEST_FRACTION = 1.0 - PRETEST_FRACTION
RANDOM_SEED = 42


def expanding_folds(
    n_periods: int,
    train_fraction: float = TRAIN_FRACTION,
    pretest_fraction: float = PRETEST_FRACTION,
    n_folds: int = VALIDATION_FOLDS,
) -> tuple[list[dict[str, int]], dict[str, int]]:
    """Chronological expanding-window folds plus a final untouched test block."""
    train_end = int(math.floor(n_periods * train_fraction))
    pretest_end = int(math.floor(n_periods * pretest_fraction))
    if train_end < 1 or pretest_end <= train_end or pretest_end >= n_periods:
        raise ValueError(
            f"Insufficient periods ({n_periods}) for train/validation/test split"
        )
    edges = np.linspace(train_end, pretest_end, n_folds + 1, dtype=int)
    folds = []
    for i in range(n_folds):
        start = int(edges[i])
        end = int(edges[i + 1])
        if end <= start:
            raise ValueError(f"Fold {i + 1} has no validation periods")
        folds.append({
            "fold": i + 1,
            "train_end_exclusive": start,
            "forecast_start": start,
            "forecast_end_exclusive": end,
        })
    final = {
        "train_end_exclusive": pretest_end,
        "forecast_start": pretest_end,
        "forecast_end_exclusive": n_periods,
    }
    return folds, final


def feature_arrays(
    history: list[tuple[int, float]],
    target_index: int,
    target_date: pd.Timestamp,
    station_index: int,
    station_count: int,
    mean: float,
    std: float,
    lookback: int,
    frequency: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build lags from observed/predicted history without filling missing source periods."""
    entries = history[-lookback:]
    if len(entries) < lookback:
        raise ValueError("Insufficient history for the configured lookback")
    values = np.asarray([(value - mean) / std for _, value in entries], dtype=np.float32)
    ages = np.asarray(
        [(target_index - index) / lookback for index, _ in entries], dtype=np.float32
    )
    sequence = np.column_stack([values, ages]).astype(np.float32)

    station_one_hot = np.zeros(station_count, dtype=np.float32)
    station_one_hot[station_index] = 1.0
    if frequency == "daily":
        phase = (target_date.dayofyear - 1) / 365.25
    elif frequency == "weekly":
        phase = (int(target_date.isocalendar().week) - 1) / 52.18
    else:
        phase = (target_date.month - 1) / 12.0
    seasonal = np.asarray(
        [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)],
        dtype=np.float32,
    )
    static = np.concatenate([station_one_hot, seasonal]).astype(np.float32)
    ml_features = np.concatenate([sequence.reshape(-1), static]).astype(np.float32)
    return sequence, ml_features


def metric_bundle(
    actual: np.ndarray,
    predicted: np.ndarray,
    mase_scale: float,
) -> dict[str, float | int]:
    mask = np.isfinite(actual) & np.isfinite(predicted)
    y = np.asarray(actual[mask], dtype=float)
    p = np.asarray(predicted[mask], dtype=float)
    n = int(len(y))
    if n == 0:
        return {
            "n_targets": 0, "mae": np.nan, "rmse": np.nan,
            "wape_pct": np.nan, "smape_pct": np.nan,
            "mase": np.nan, "r2": np.nan,
        }
    error = p - y
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    denominator = float(np.sum(np.abs(y)))
    wape = float(np.sum(np.abs(error)) / denominator * 100) if denominator else np.nan
    smape = float(np.mean(
        200 * np.abs(error) / (np.abs(y) + np.abs(p) + 1e-8)
    ))
    mase = float(mae / mase_scale) if np.isfinite(mase_scale) and mase_scale > 0 else np.nan
    r2 = (
        float(1 - np.sum(np.square(error)) / np.sum(np.square(y - np.mean(y))))
        if n > 1 and np.var(y) > 0 else np.nan
    )
    return {
        "n_targets": n,
        "mae": mae,
        "rmse": rmse,
        "wape_pct": wape,
        "smape_pct": smape,
        "mase": mase,
        "r2": r2,
    }


def seasonal_mase_scale(y_train: np.ndarray, season: int) -> float:
    values = np.asarray(y_train, dtype=float)
    if len(values) > season:
        valid = np.isfinite(values[season:]) & np.isfinite(values[:-season])
        errors = np.abs(values[season:][valid] - values[:-season][valid])
        if len(errors):
            return float(np.mean(errors))
    valid = np.isfinite(values[1:]) & np.isfinite(values[:-1])
    errors = np.abs(values[1:][valid] - values[:-1][valid])
    return float(np.mean(errors)) if len(errors) else np.nan


def load_frequency_panel(
    frequency: str,
    file_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], pd.DatetimeIndex]:
    spec = FREQUENCIES[frequency]
    source_path = Path(file_path) if file_path is not None else DATA_DIR / spec["file"]
    frame = pd.read_csv(source_path, parse_dates=["period_start"])
    required = {
        "station_id", "station_name", "city", "state", "period_start",
        "pm25_mean_ug_m3", "eligible",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{frequency} panel missing columns: {sorted(missing)}")
    frame["eligible"] = frame["eligible"].astype(str).str.lower().isin(["true", "1"])
    frame["pm25_mean_ug_m3"] = pd.to_numeric(frame["pm25_mean_ug_m3"], errors="coerce")
    frame.loc[~frame["eligible"], "pm25_mean_ug_m3"] = np.nan
    stations = []
    for station_id, group in frame.groupby("station_id", sort=True):
        group = group.sort_values("period_start").reset_index(drop=True)
        dates = pd.DatetimeIndex(group["period_start"])
        if dates.duplicated().any():
            raise ValueError(f"{frequency} {station_id}: duplicate target periods in panel")
        if len(dates) and not (dates[1:] > dates[:-1]).all():
            raise ValueError(f"{frequency} {station_id}: period dates are not increasing")
        stations.append({
            "station_id": str(station_id),
            "station_name": str(group["station_name"].iloc[0]),
            "city": str(group["city"].iloc[0]),
            "state": str(group["state"].iloc[0]),
            "dates": dates,
            "y": group["pm25_mean_ug_m3"].to_numpy(dtype=float),
            "eligible": group["eligible"].to_numpy(dtype=bool),
        })
    if not stations:
        raise ValueError(f"No stations found in {frequency} panel")
    common_dates = stations[0]["dates"]
    for station in stations[1:]:
        if not station["dates"].equals(common_dates):
            raise ValueError(
                f"{frequency}: station panels do not share an identical calendar grid"
            )
    return stations, common_dates


def training_scalers(
    stations: list[dict[str, Any]], origin: int
) -> dict[str, tuple[float, float]]:
    scalers: dict[str, tuple[float, float]] = {}
    for station in stations:
        y = station["y"][:origin]
        observed = y[np.isfinite(y)]
        if len(observed) < 30:
            scalers[station["station_id"]] = (float(np.nanmean(observed)) if len(observed) else 0.0, 1.0)
            continue
        mean = float(np.mean(observed))
        std = float(np.std(observed))
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        scalers[station["station_id"]] = (mean, std)
    return scalers


def build_global_training_samples(
    stations: list[dict[str, Any]],
    dates: pd.DatetimeIndex,
    origin: int,
    lookback: int,
    frequency: str,
    scalers: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build one pooled, chronological training set for ML and LSTM."""
    station_order = {s["station_id"]: i for i, s in enumerate(stations)}
    ml_x, seq_x, static_x, target_y = [], [], [], []
    station_train_counts: dict[str, int] = {}
    for station in stations:
        sid = station["station_id"]
        station_index = station_order[sid]
        y = station["y"]
        mean, std = scalers[sid]
        count = 0
        history: list[tuple[int, float]] = []
        for t in range(origin):
            if np.isfinite(y[t]):
                if len(history) >= lookback:
                    sequence, features = feature_arrays(
                        history, t, dates[t], station_index, len(stations),
                        mean, std, lookback, frequency
                    )
                    seq_x.append(sequence)
                    ml_x.append(features)
                    static_x.append(features[-(len(stations) + 2):])
                    target_y.append((float(y[t]) - mean) / std)
                    count += 1
                history.append((t, float(y[t])))
        station_train_counts[sid] = count
    if not ml_x:
        raise ValueError(f"{frequency}: no valid lagged training samples at origin {origin}")
    return (
        np.asarray(ml_x, dtype=np.float32),
        np.asarray(seq_x, dtype=np.float32),
        np.asarray(static_x, dtype=np.float32),
        np.asarray(target_y, dtype=np.float32),
        station_train_counts,
    )


def train_global_ml(
    x: np.ndarray, y: np.ndarray
) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    model.fit(x, y)
    return model


def train_global_lstm(
    sequence_x: np.ndarray,
    static_x: np.ndarray,
    y: np.ndarray,
    station_count: int,
    lookback: int,
) -> Any:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    sequence_input = tf.keras.Input(shape=(lookback, 2), name="lag_sequence")
    static_input = tf.keras.Input(shape=(station_count + 2,), name="station_calendar")
    recurrent = tf.keras.layers.LSTM(16, dropout=0.10)(sequence_input)
    combined = tf.keras.layers.Concatenate()([recurrent, static_input])
    hidden = tf.keras.layers.Dense(16, activation="relu")(combined)
    output = tf.keras.layers.Dense(1)(hidden)
    model = tf.keras.Model([sequence_input, static_input], output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss="mse",
    )
    model.fit(
        [sequence_x, static_x],
        y,
        epochs=15,
        batch_size=64,
        verbose=0,
        shuffle=True,
    )
    return model


def fit_sarimax(
    station: dict[str, Any],
    origin: int,
    season: int,
) -> tuple[Any | None, float, str]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    start = time.perf_counter()
    y = pd.Series(station["y"][:origin], index=station["dates"][:origin])
    finite_count = int(y.notna().sum())
    if finite_count < max(36, 2 * season):
        return None, time.perf_counter() - start, f"only {finite_count} observed training periods"
    try:
        model = SARIMAX(
            y,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, season),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
            simple_differencing=False,
        )
        result = model.fit(disp=False, maxiter=35)
        return result, time.perf_counter() - start, ""
    except Exception as exc:
        return None, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"


def recursive_global_predictions(
    model_ml: Any,
    model_lstm: Any,
    station: dict[str, Any],
    station_index: int,
    station_count: int,
    dates: pd.DatetimeIndex,
    origin: int,
    forecast_end: int,
    mean: float,
    std: float,
    lookback: int,
    frequency: str,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    ml_history = [
        (i, float(value)) for i, value in enumerate(station["y"][:origin])
        if np.isfinite(value)
    ]
    lstm_history = list(ml_history)
    ml_predictions = []
    lstm_predictions = []
    ml_elapsed = 0.0
    lstm_elapsed = 0.0
    for t in range(origin, forecast_end):
        seq_ml, x_ml = feature_arrays(
            ml_history, t, dates[t], station_index, station_count,
            mean, std, lookback, frequency
        )
        seq_dl, x_dl = feature_arrays(
            lstm_history, t, dates[t], station_index, station_count,
            mean, std, lookback, frequency
        )
        ml_started = time.perf_counter()
        pred_ml = float(model_ml.predict(x_ml.reshape(1, -1))[0]) * std + mean
        ml_elapsed += time.perf_counter() - ml_started

        # Direct eager inference avoids repeated tf.data setup overhead.
        lstm_started = time.perf_counter()
        lstm_output = model_lstm(
            [
                seq_dl.reshape(1, lookback, 2),
                x_dl[-(station_count + 2):].reshape(1, -1),
            ],
            training=False,
        )
        pred_lstm_z = float(np.asarray(lstm_output)[0, 0])
        pred_lstm = pred_lstm_z * std + mean
        lstm_elapsed += time.perf_counter() - lstm_started

        ml_predictions.append(pred_ml)
        lstm_predictions.append(pred_lstm)
        ml_history.append((t, pred_ml))
        lstm_history.append((t, pred_lstm))
    return (
        np.asarray(ml_predictions),
        np.asarray(lstm_predictions),
        ml_elapsed,
        lstm_elapsed,
    )


def recursive_baseline_predictions(
    y_train: np.ndarray, block_length: int, season: int
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(y_train, dtype=float)
    last_values = observed[np.isfinite(observed)]
    last_value = float(last_values[-1]) if len(last_values) else np.nan
    last = np.full(block_length, last_value, dtype=float)

    history = list(observed)
    seasonal = []
    for step in range(block_length):
        target_index = len(history)
        lag_index = target_index - season
        value = history[lag_index] if lag_index >= 0 and np.isfinite(history[lag_index]) else last_value
        seasonal.append(float(value))
        history.append(float(value))
    return last, np.asarray(seasonal, dtype=float)


def forecast_segment(
    frequency: str,
    stations: list[dict[str, Any]],
    dates: pd.DatetimeIndex,
    origin: int,
    end: int,
    segment: str,
    fold: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    spec = FREQUENCIES[frequency]
    lookback, season = spec["lookback"], spec["season"]
    scalers = training_scalers(stations, origin)

    t0 = time.perf_counter()
    ml_x, seq_x, static_x, train_y, train_counts = build_global_training_samples(
        stations, dates, origin, lookback, frequency, scalers
    )
    ml_model = train_global_ml(ml_x, train_y)
    ml_fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    lstm_model = train_global_lstm(
        seq_x, static_x, train_y, len(stations), lookback
    )
    lstm_fit_seconds = time.perf_counter() - t0

    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    block_length = end - origin
    for station_index, station in enumerate(stations):
        sid = station["station_id"]
        y = station["y"]
        mean, std = scalers[sid]
        stat_model, stat_fit_seconds, stat_error = fit_sarimax(station, origin, season)
        t0 = time.perf_counter()
        if stat_model is not None:
            try:
                sarimax_pred = np.asarray(
                    stat_model.get_forecast(steps=block_length).predicted_mean,
                    dtype=float,
                )
                sarimax_error = ""
            except Exception as exc:
                sarimax_pred = np.full(block_length, np.nan)
                sarimax_error = f"{type(exc).__name__}: {exc}"
        else:
            sarimax_pred = np.full(block_length, np.nan)
            sarimax_error = stat_error
        sarimax_forecast_seconds = time.perf_counter() - t0

        ml_pred, lstm_pred, ml_forecast_seconds, lstm_forecast_seconds = (
            recursive_global_predictions(
                ml_model, lstm_model, station, station_index, len(stations),
                dates, origin, end, mean, std, lookback, frequency
            )
        )

        last_pred, seasonal_pred = recursive_baseline_predictions(
            y[:origin], block_length, season
        )
        model_predictions = {
            "SeasonalNaive": seasonal_pred,
            "LastValueNaive": last_pred,
            "SARIMAX": sarimax_pred,
            "HistGradientBoosting": ml_pred,
            "LSTM_Global": lstm_pred,
        }
        actual = y[origin:end]
        common = np.isfinite(actual)
        for values in model_predictions.values():
            common &= np.isfinite(values)
        mase_scale = seasonal_mase_scale(y[:origin], season)

        fold_rows.append({
            "frequency": frequency,
            "station_id": sid,
            "city": station["city"],
            "state": station["state"],
            "segment": segment,
            "fold": fold,
            "train_start": dates[0].strftime("%Y-%m-%d"),
            "train_end": dates[origin - 1].strftime("%Y-%m-%d"),
            "forecast_start": dates[origin].strftime("%Y-%m-%d"),
            "forecast_end": dates[end - 1].strftime("%Y-%m-%d"),
            "forecast_periods": block_length,
            "eligible_targets": int(np.isfinite(actual).sum()),
            "common_targets_all_models": int(common.sum()),
            "training_samples_global": int(len(train_y)),
            "station_training_samples": int(train_counts.get(sid, 0)),
            "sarimax_status": "PASS" if stat_model is not None and not sarimax_error else "FAILED",
            "sarimax_error": sarimax_error,
            "sarimax_fit_seconds": stat_fit_seconds,
            "sarimax_forecast_seconds": sarimax_forecast_seconds,
            "ml_global_fit_seconds": ml_fit_seconds,
            "lstm_global_fit_seconds": lstm_fit_seconds,
            "ml_forecast_seconds": ml_forecast_seconds,
            "lstm_forecast_seconds": lstm_forecast_seconds,
        })

        if common.any():
            truth = actual[common]
            for model_name, values in model_predictions.items():
                score = metric_bundle(truth, values[common], mase_scale)
                metric_rows.append({
                    "frequency": frequency,
                    "station_id": sid,
                    "station_name": station["station_name"],
                    "city": station["city"],
                    "state": station["state"],
                    "segment": segment,
                    "fold": fold,
                    "model": model_name,
                    **score,
                    "mase_training_scale": mase_scale,
                    "fit_seconds": (
                        stat_fit_seconds if model_name == "SARIMAX"
                        else ml_fit_seconds if model_name == "HistGradientBoosting"
                        else lstm_fit_seconds if model_name == "LSTM_Global"
                        else 0.0
                    ),
                })
            target_indices = np.arange(origin, end)[common]
            for model_name, values in model_predictions.items():
                for idx in target_indices:
                    prediction_rows.append({
                        "frequency": frequency,
                        "station_id": sid,
                        "city": station["city"],
                        "state": station["state"],
                        "segment": segment,
                        "fold": fold,
                        "model": model_name,
                        "target_date": dates[idx].strftime("%Y-%m-%d"),
                        "actual_pm25_ug_m3": float(y[idx]),
                        "predicted_pm25_ug_m3": float(values[idx - origin]),
                    })
    return prediction_rows, metric_rows, fold_rows


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    rows = []
    keys = ["frequency", "segment", "model"]
    for key, group in metrics.groupby(keys):
        row = dict(zip(keys, key))
        for col in ("mae", "rmse", "wape_pct", "smape_pct", "mase", "r2"):
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_median"] = float(values.median()) if len(values) else np.nan
            row[f"{col}_q25"] = float(values.quantile(0.25)) if len(values) else np.nan
            row[f"{col}_q75"] = float(values.quantile(0.75)) if len(values) else np.nan
        row["stations"] = int(group["station_id"].nunique())
        row["station_fold_rows"] = int(len(group))
        row["scored_target_points"] = int(group["n_targets"].sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def run_benchmark() -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_predictions, all_metrics, all_folds = [], [], []
    run_summary = {"source_panels": {}, "frequency_results": {}}

    for frequency in FREQUENCIES:
        stations, dates = load_frequency_panel(frequency)
        folds, final_test = expanding_folds(len(dates))
        run_summary["source_panels"][frequency] = {
            "stations": len(stations),
            "expected_periods_per_station": len(dates),
            "eligible_targets": int(sum(np.isfinite(s["y"]).sum() for s in stations)),
            "start": dates[0].strftime("%Y-%m-%d"),
            "end": dates[-1].strftime("%Y-%m-%d"),
        }
        for fold in folds:
            pred, metrics, fold_rows = forecast_segment(
                frequency, stations, dates,
                fold["train_end_exclusive"], fold["forecast_end_exclusive"],
                "validation", fold["fold"],
            )
            all_predictions.extend(pred)
            all_metrics.extend(metrics)
            all_folds.extend(fold_rows)

        pred, metrics, fold_rows = forecast_segment(
            frequency, stations, dates,
            final_test["train_end_exclusive"], final_test["forecast_end_exclusive"],
            "final_test", 0,
        )
        all_predictions.extend(pred)
        all_metrics.extend(metrics)
        all_folds.extend(fold_rows)

    prediction_frame = pd.DataFrame(all_predictions)
    metric_frame = pd.DataFrame(all_metrics)
    fold_frame = pd.DataFrame(all_folds)
    summary_frame = summarize_metrics(metric_frame)

    prediction_frame.to_csv(REPORTS_DIR / "forecast_predictions.csv", index=False)
    metric_frame.to_csv(REPORTS_DIR / "forecast_station_metrics.csv", index=False)
    fold_frame.to_csv(REPORTS_DIR / "forecast_backtest_folds.csv", index=False)
    summary_frame.to_csv(REPORTS_DIR / "forecast_metric_summary.csv", index=False)

    failures = (
        fold_frame[fold_frame["sarimax_status"] != "PASS"]
        [["frequency", "station_id", "segment", "fold", "sarimax_error"]]
        .to_dict("records")
        if not fold_frame.empty else []
    )
    run_summary.update({
        "models": [
            "SeasonalNaive", "LastValueNaive", "SARIMAX",
            "HistGradientBoosting", "LSTM_Global",
        ],
        "model_design": {
            "SeasonalNaive": "Statistical benchmark using the previous seasonal cycle (7 days, 52 weeks, or 12 months), recursively extended within the forecast block.",
            "LastValueNaive": "Statistical benchmark repeating the last observed training value.",
            "SARIMAX": "Station-specific SARIMAX(1,0,1) with seasonal AR(1), fit independently per station and fold.",
            "HistGradientBoosting": "One panel-global model per frequency/fold, trained on lagged observed values, elapsed-period features, seasonal calendar features and station identity.",
            "LSTM_Global": "One panel-global LSTM per frequency/fold using the same lag history, elapsed-period information, calendar features and station identity.",
            "fairness_note": "All five approaches are scored on the same station/frequency/fold target dates. Statistical SARIMAX is station-specific; ML and LSTM pool the training histories across stations within the same frequency."
        },
        "validation_folds_per_frequency": VALIDATION_FOLDS,
        "final_test_fraction": FINAL_TEST_FRACTION,
        "train_fraction_before_validation": TRAIN_FRACTION,
        "pretest_fraction": PRETEST_FRACTION,
        "sarimax_fit_failures": failures,
        "metric_rows": int(len(metric_frame)),
        "prediction_rows": int(len(prediction_frame)),
        "attribution": {
            "citation": "Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180",
            "underlying_network": "Central Pollution Control Board (CPCB), CAAQM",
            "license": "CC BY 4.0",
            "credential": "AQI_API_KEY remains a private GitHub Actions secret and is not required for benchmark execution.",
        },
        "important_interpretation": (
            "Validation and final-test metrics are computed only on identical observed target dates "
            "for all compared models within each station/frequency/fold. Forecasts are recursive "
            "multi-step blocks: models use their own prior predictions after each forecast origin. "
            "No actual future values or imputed targets enter model inputs."
        ),
    })
    (REPORTS_DIR / "forecast_benchmark_summary.json").write_text(
        json.dumps(run_summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(run_summary, indent=2, default=str), flush=True)
    return run_summary


if __name__ == "__main__":
    run_benchmark()
