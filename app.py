from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scripts.impact_interpretation import (
    daily_forecast_outlook,
    daily_history_context,
    longer_period_history_context,
    longer_term_forecast_context,
)

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

PANELS = {
    "Daily": {
        "file": "frequency_daily_live_panel.csv",
        "benchmark_file": "frequency_daily_model_panel.csv",
        "key": "daily", "unit": "days", "default": 14, "maximum": 60,
    },
    "Weekly": {
        "file": "frequency_weekly_live_panel.csv",
        "benchmark_file": "frequency_weekly_model_panel.csv",
        "key": "weekly", "unit": "weeks", "default": 8, "maximum": 26,
    },
    "Monthly": {
        "file": "frequency_monthly_live_panel.csv",
        "benchmark_file": "frequency_monthly_model_panel.csv",
        "key": "monthly", "unit": "months", "default": 6, "maximum": 18,
    },
}

MODEL_NAMES = {
    "SeasonalNaive": "Seasonal pattern",
    "LastValueNaive": "Last observed value",
    "SARIMAX": "SARIMAX (statistical)",
    "HistGradientBoosting": "Gradient boosting (machine learning)",
    "LSTM_Global": "LSTM (deep learning)",
}

MODEL_EXPLANATIONS = {
    "SeasonalNaive": "Looks back one full seasonal cycle and repeats the matching reading. For example, a daily forecast uses the same day of the previous week.",
    "LastValueNaive": "A simple starting point: it repeats the latest recorded PM2.5 average for every future period.",
    "SARIMAX": "A statistical model fitted to this station's own history. It looks for patterns in past readings, including patterns that repeat over time.",
    "HistGradientBoosting": "A machine-learning model that looks for useful patterns in recent readings, calendar dates and gaps in the data. It learns from all stations in this time-scale group.",
    "LSTM_Global": "A neural network that reads past PM2.5 values in order and learns patterns across stations in this time-scale group.",
}

st.set_page_config(
    page_title="AirPulse India",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1280px; padding-top: 1.35rem; padding-bottom: 2.5rem;}
      [data-testid="stMetric"] {background: rgba(120,130,150,.07); padding: 12px 15px; border-radius: 9px;}
      .eyebrow {font-size:.75rem; letter-spacing:.11em; text-transform:uppercase; opacity:.68; font-weight:700;}
      .intro {font-size:1.03rem; opacity:.82; margin-top:-.45rem; margin-bottom:1rem;}
      .small-note {font-size:.88rem; opacity:.78;}
      div[data-testid="stAlert"] {border-radius:9px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_panel_path(frequency: str) -> Path:
    settings = PANELS[frequency]
    live_path = DATA_DIR / settings["file"]
    if live_path.exists():
        return live_path
    # Keep the last validated data available until the first successful live refresh.
    return DATA_DIR / settings["benchmark_file"]


@st.cache_data(ttl=300, show_spinner=False)
def load_panel(frequency: str) -> pd.DataFrame:
    path = resolve_panel_path(frequency)
    frame = pd.read_csv(path, parse_dates=["period_start", "period_end"])
    required = {
        "station_id", "station_name", "city", "state",
        "period_start", "pm25_mean_ug_m3", "eligible",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    frame["eligible"] = (
        frame["eligible"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    )
    frame["pm25_mean_ug_m3"] = pd.to_numeric(
        frame["pm25_mean_ug_m3"], errors="coerce"
    )
    frame.loc[~frame["eligible"], "pm25_mean_ug_m3"] = np.nan
    frame["station_id"] = frame["station_id"].astype(str)
    frame["city"] = frame["city"].fillna("Unknown")
    frame["state"] = frame["state"].fillna("Unknown")
    return frame.sort_values(["station_id", "period_start"]).reset_index(drop=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_report(filename: str) -> pd.DataFrame:
    path = REPORTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def panel_stats(frame: pd.DataFrame) -> dict[str, Any]:
    valid = frame.loc[frame["eligible"] & frame["pm25_mean_ug_m3"].notna()]
    return {
        "stations": int(frame["station_id"].nunique()),
        "cities": int(frame["city"].nunique()),
        "states": int(frame["state"].nunique()),
        "eligible": int(len(valid)),
        "expected": int(len(frame)),
        "start": frame["period_start"].min(),
        "end": frame["period_start"].max(),
    }


def choose_station(frame: pd.DataFrame, key_prefix: str) -> tuple[str, str, str, pd.DataFrame]:
    cities = sorted(frame["city"].dropna().unique().tolist())
    city = st.selectbox("City", cities, key=f"{key_prefix}_city")
    city_frame = frame.loc[frame["city"] == city]
    options = (
        city_frame[["station_id", "station_name"]]
        .drop_duplicates()
        .sort_values(["station_name", "station_id"])
    )
    station_map = {
        str(row.station_id): str(row.station_name)
        for row in options.itertuples(index=False)
    }
    station_id = st.selectbox(
        "Choose a monitoring station",
        list(station_map),
        format_func=lambda sid: station_map[sid],
        key=f"{key_prefix}_station",
    )
    station = frame.loc[frame["station_id"] == station_id].sort_values("period_start").copy()
    state_values = station["state"].dropna().unique()
    state = str(state_values[0]) if len(state_values) else "Unknown"
    return city, state, station_id, station


XKDR_DATA_URL = "https://www.xkdr.org/system/india-air-quality-database"
XKDR_API_URL = "https://airquality.xkdr.org/"
XKDR_API_DOCS_URL = "https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md"
CPCB_CAAQMS_URL = "https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing"
CPCB_STATION_LIST_URL = "https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf"
CPCB_AQI_METHOD_URL = "https://airquality.cpcb.gov.in/ccr_docs/About_AQI.pdf"
DATA_DOI_URL = "https://doi.org/10.5281/zenodo.24869180"


def source_links() -> None:
    st.markdown("**Want to check the original sources?**")
    st.markdown(
        f"[XKDR's India Air Quality Database]({XKDR_DATA_URL}) · "
        f"[XKDR data access]({XKDR_API_URL}) · "
        f"[XKDR API guide]({XKDR_API_DOCS_URL})"
    )
    st.markdown(
        f"[CPCB monitoring dashboard]({CPCB_CAAQMS_URL}) · "
        f"[CPCB station list]({CPCB_STATION_LIST_URL}) · "
        f"[CPCB AQI methodology]({CPCB_AQI_METHOD_URL}) · "
        f"[Dataset record and citation]({DATA_DOI_URL})"
    )
    st.caption(
        "The readings are from CPCB monitoring stations. We access them through "
        "XKDR's India Air Quality Database, which compiles the data and makes them "
        "available through an API."
    )

def percentage_change(new_value: float, old_value: float) -> float | None:
    if not np.isfinite(new_value) or not np.isfinite(old_value) or abs(old_value) < 1e-9:
        return None
    return (new_value - old_value) / abs(old_value) * 100.0


def history_interpretation(
    frequency: str,
    city: str,
    state: str,
    station_name: str,
    station: pd.DataFrame,
    eligible: pd.Series,
) -> str:
    """Turn the selected station's readings into a short, factual explanation."""
    values = eligible.dropna().astype(float)
    total_periods = len(station)
    usable_periods = len(values)
    missing_periods = total_periods - usable_periods
    coverage = usable_periods / total_periods * 100.0 if total_periods else 0.0

    latest = float(values.iloc[-1])
    median = float(values.median())
    latest_date = station.loc[eligible.notna(), "period_start"].iloc[-1]
    start_date = station["period_start"].min()
    end_date = station["period_start"].max()
    difference = percentage_change(latest, median)

    if difference is None:
        latest_text = (
            f"The latest {frequency.lower()} average is **{latest:.1f} µg/m³**. "
            f"The historical median is **{median:.1f} µg/m³**."
        )
    elif abs(difference) < 0.05:
        latest_text = (
            f"The latest {frequency.lower()} average, **{latest:.1f} µg/m³**, "
            "is very close to this station's historical median."
        )
    elif difference > 0:
        latest_text = (
            f"The latest {frequency.lower()} average is **{latest:.1f} µg/m³**. "
            f"That's **{difference:.1f}% above** this station's historical median "
            f"of {median:.1f} µg/m³."
        )
    else:
        latest_text = (
            f"The latest {frequency.lower()} average is **{latest:.1f} µg/m³**. "
            f"That's **{abs(difference):.1f}% below** this station's historical median "
            f"of {median:.1f} µg/m³."
        )

    recent_text = ""
    if usable_periods >= 8:
        split_at = max(1, int(np.floor(usable_periods * 0.8)))
        earlier_median = float(values.iloc[:split_at].median())
        recent_median = float(values.iloc[split_at:].median())
        recent_change = percentage_change(recent_median, earlier_median)
        if recent_change is not None:
            if abs(recent_change) < 0.05:
                recent_text = (
                    f"Looking at the most recent 20% of usable readings, the median "
                    f"is {recent_median:.1f} µg/m³ — almost unchanged from the earlier "
                    f"periods ({earlier_median:.1f} µg/m³)."
                )
            elif recent_change > 0:
                recent_text = (
                    f"Across the most recent 20% of usable readings, the median is "
                    f"{recent_median:.1f} µg/m³. That's {recent_change:.1f}% higher "
                    f"than the earlier-period median of {earlier_median:.1f} µg/m³."
                )
            else:
                recent_text = (
                    f"Across the most recent 20% of usable readings, the median is "
                    f"{recent_median:.1f} µg/m³. That's {abs(recent_change):.1f}% lower "
                    f"than the earlier-period median of {earlier_median:.1f} µg/m³."
                )

    coverage_text = (
        f"We have **{usable_periods} of {total_periods} periods** for this station "
        f"({coverage:.1f}%); {missing_periods} periods did not meet the data checks "
        "and are left blank."
    )
    opening = (
        f"You're looking at **{station_name}** in **{city}, {state}**. "
        f"The available {frequency.lower()} history runs from {start_date:%d %b %Y} "
        f"to {end_date:%d %b %Y}. The latest usable reading is from "
        f"{latest_date:%d %b %Y}."
    )
    parts = [opening, latest_text, recent_text, coverage_text]
    if frequency == "Daily":
        context = daily_history_context(values.tolist())
        if context:
            parts.extend([
                (
                    f"**Indicative PM2.5 category: {context['category']}** "
                    f"({latest:.1f} µg/m³). {context['health_context']}"
                ),
                context["recent_text"],
                context["trend_text"],
                context["planning_text"],
                (
                    "These are indicative PM2.5 concentration bands based on CPCB's "
                    "24-hour breakpoints, not the official National AQI. AirPulse accepts "
                    "daily averages with at least 18 valid hourly readings, so the category "
                    "is a guide rather than a formal AQI calculation."
                ),
            ])
    else:
        parts.append(longer_period_history_context(values.tolist(), frequency))

    parts.append(
        "This is a summary of what the station recorded. It doesn't tell us what "
        "caused the levels to rise or fall."
    )
    return "\n\n".join(part for part in parts if part)

def forecast_interpretation(
    forecast: pd.DataFrame,
    frequency: str,
    city: str,
    state: str,
    station_name: str,
    horizon: int,
    latest_observation: float,
) -> tuple[str, pd.DataFrame]:
    if forecast.empty:
        return "No forecast values were returned for these choices.", pd.DataFrame()

    ordered = forecast.sort_values("target_date")
    rows = []
    for (model_key, model_name), group in ordered.groupby(["model", "model_name"], sort=False):
        values = group["forecast_pm25_ug_m3"].astype(float).to_numpy()
        rows.append({
            "Method": model_name,
            "Average PM2.5 across forecast": float(np.mean(values)),
            "First forecast": float(values[0]),
            "Last forecast": float(values[-1]),
            "Lowest forecast": float(np.min(values)),
            "Highest forecast": float(np.max(values)),
        })

    by_model = pd.DataFrame(rows).sort_values("Average PM2.5 across forecast")
    low = float(by_model.iloc[0]["Average PM2.5 across forecast"])
    high = float(by_model.iloc[-1]["Average PM2.5 across forecast"])
    spread = high - low
    low_model = str(by_model.iloc[0]["Method"])
    high_model = str(by_model.iloc[-1]["Method"])
    end_average = float(by_model["Last forecast"].mean())
    end_change = percentage_change(end_average, latest_observation)

    opening = (
        f"For **{station_name}** in **{city}, {state}**, the models have been asked "
        f"to look **{horizon} {PANELS[frequency]['unit']} ahead**. Across that period, "
        f"their average forecasts range from **{low:.1f} to {high:.1f} µg/m³**. "
        f"{low_model} gives the lower average; {high_model} gives the higher one."
    )
    if spread < 0.05:
        agreement = (
            "The methods are giving very similar average forecasts, so there is little "
            "difference between their overall estimates."
        )
    else:
        agreement = (
            f"That is a spread of **{spread:.1f} µg/m³** between the lowest and highest "
            "average forecasts. This shows how much the methods differ; it is not a "
            "confidence interval or a guarantee that the actual reading will fall in this range."
        )

    if end_change is None:
        ending = (
            f"At the end of the forecast, the average across methods is "
            f"{end_average:.1f} µg/m³. The latest recorded value was "
            f"{latest_observation:.1f} µg/m³."
        )
    elif abs(end_change) < 0.05:
        ending = (
            f"By the final forecast period, the average across methods is close to "
            f"the latest recorded value ({latest_observation:.1f} µg/m³): "
            f"{end_average:.1f} µg/m³."
        )
    elif end_change > 0:
        ending = (
            f"By the final forecast period, the average across methods is "
            f"{end_average:.1f} µg/m³, {end_change:.1f}% above the latest recorded "
            f"value of {latest_observation:.1f} µg/m³."
        )
    else:
        ending = (
            f"By the final forecast period, the average across methods is "
            f"{end_average:.1f} µg/m³, {abs(end_change):.1f}% below the latest "
            f"recorded value of {latest_observation:.1f} µg/m³."
        )

    if frequency == "Daily":
        outlook = daily_forecast_outlook(ordered)
        impact_text = [
            outlook.get("summary_text", ""),
            outlook.get("agreement_text", ""),
            outlook.get("planning_text", ""),
        ]
    else:
        impact_text = [
            longer_term_forecast_context(ordered, frequency, latest_observation)
        ]

    caveat = (
        "These are estimates based on past PM2.5 readings and calendar patterns. "
        "They are not future measurements, and the models do not have forecasts for "
        "weather, traffic or emissions to work with."
    )
    return "\n\n".join(
        part for part in [opening, agreement, ending, *impact_text, caveat] if part
    ), by_model

def comparison_interpretation(
    view: pd.DataFrame,
    metric: str,
    frequency: str,
    segment_label: str,
    scope_label: str,
    station_count: int,
) -> str:
    if view.empty:
        return "There aren't any scores for these choices yet."

    ordered = view.sort_values(f"{metric}_median")
    winner = ordered.iloc[0]
    best_name = str(winner["Method"])
    best_score = float(winner[f"{metric}_median"])
    q25 = float(winner[f"{metric}_q25"])
    q75 = float(winner[f"{metric}_q75"])
    records = int(winner["station_fold_rows"])
    points = int(winner["scored_target_points"])

    if metric == "mae":
        metric_name, unit = "median absolute error", "µg/m³"
    elif metric == "rmse":
        metric_name, unit = "median RMSE", "µg/m³"
    else:
        metric_name, unit = "median sMAPE", "%"

    if len(ordered) > 1:
        runner_up = ordered.iloc[1]
        runner_score = float(runner_up[f"{metric}_median"])
        if abs(runner_score - best_score) < 1e-9:
            comparison = (
                f"{runner_up['Method']} has the same median score "
                f"({runner_score:.2f} {unit}), so the two methods are level on this measure."
            )
        elif runner_score > 0:
            advantage = (runner_score - best_score) / runner_score * 100.0
            comparison = (
                f"The next closest is {runner_up['Method']} at {runner_score:.2f} {unit}. "
                f"{best_name}'s score is {advantage:.1f}% lower."
            )
        else:
            comparison = f"The next closest is {runner_up['Method']} at {runner_score:.2f} {unit}."
    else:
        comparison = "Only one method has a score for these choices, so there is nothing to compare it with."

    if scope_label == "All stations in this group":
        location_text = f"across all {station_count} stations in this group"
    elif scope_label.startswith("A single station"):
        station_name = scope_label.replace("A single station", "").strip(" —-")
        location_text = f"at {station_name}"
    else:
        location_text = f"across the stations in {scope_label}"

    if records > 1:
        spread_text = (
            f"For {best_name}, the middle half of the scores falls between "
            f"{q25:.2f} and {q75:.2f} {unit}. This gives you a sense of how much "
            "the results vary from one station or forecast round to another."
        )
    else:
        spread_text = (
            "There's only one score behind this result, so there's no wider range to show."
        )

    count_text = (
        f"That's based on {records:,} scores — one for each station in each forecast "
        f"round — covering {points:,} actual forecast periods."
    )
    closing = (
        "This is the strongest result for the choices above. Another method may do "
        "better at a different station or in a different period."
    )
    return "\n\n".join([
        f"For the **{frequency.lower()}** **{segment_label.lower()}**, **{best_name}** "
        f"has the lowest {metric_name} {location_text}: **{best_score:.2f} {unit}**.",
        comparison,
        spread_text,
        count_text,
        closing,
    ])

def history_chart(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frame["period_start"],
        y=frame["pm25_mean_ug_m3"],
        mode="lines",
        name="Recorded PM2.5",
        connectgaps=False,
        line={"width": 1.9},
        hovertemplate="%{x|%d %b %Y}<br>%{y:.1f} µg/m³<extra></extra>",
    ))
    fig.update_layout(
        height=370,
        margin={"l": 8, "r": 8, "t": 15, "b": 8},
        xaxis_title="Date",
        yaxis_title="Average PM2.5 (µg/m³)",
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(120,130,150,.16)", rangemode="tozero")
    return fig


def build_forecast(
    frequency: str,
    station_id: str,
    horizon: int,
    panel_signature: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the five project models on available history and forecast recursively."""
    from scripts.model_benchmark import (
        FREQUENCIES,
        build_global_training_samples,
        feature_arrays,
        fit_sarimax,
        load_frequency_panel,
        recursive_baseline_predictions,
        training_scalers,
        train_global_lstm,
        train_global_ml,
    )

    frequency_key = PANELS[frequency]["key"]
    spec = FREQUENCIES[frequency_key]
    stations, dates = load_frequency_panel(
        frequency_key, file_path=resolve_panel_path(frequency)
    )
    lookup = {station["station_id"]: i for i, station in enumerate(stations)}
    if station_id not in lookup:
        raise ValueError("The selected station is not in this frequency panel.")

    if frequency_key == "daily":
        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    elif frequency_key == "weekly":
        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D")
    else:
        future_dates = pd.date_range(dates[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    extended_dates = dates.append(future_dates)
    origin = len(dates)
    forecast_end = origin + horizon
    selected_index = lookup[station_id]
    selected_station = stations[selected_index]
    y = selected_station["y"]
    lookback, season = spec["lookback"], spec["season"]

    rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, str]] = []

    def add_forecast(model_key: str, values: np.ndarray, explanation: str) -> None:
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(values) != horizon or not np.isfinite(values).all():
            raise ValueError(f"{MODEL_NAMES[model_key]} did not return a complete forecast.")
        # PM2.5 is a concentration, so a negative forecast is not meaningful.
        values = np.maximum(values, 0.0)
        for target_date, value in zip(future_dates, values):
            rows.append({
                "target_date": target_date,
                "model": model_key,
                "model_name": MODEL_NAMES[model_key],
                "forecast_pm25_ug_m3": float(value),
            })
        status_rows.append({
            "Model": MODEL_NAMES[model_key],
            "Result": "Forecast ready",
            "What it does": explanation,
        })

    last_values, seasonal_values = recursive_baseline_predictions(y, horizon, season)
    add_forecast("SeasonalNaive", seasonal_values, "Repeats the matching seasonal value.")
    add_forecast("LastValueNaive", last_values, "Repeats the latest available value.")

    try:
        fitted, _, error = fit_sarimax(selected_station, origin, season)
        if fitted is None:
            raise RuntimeError(error or "Not enough history to fit this model.")
        values = np.asarray(fitted.get_forecast(steps=horizon).predicted_mean, dtype=float)
        add_forecast("SARIMAX", values, "Fitted to the selected station's own history.")
    except Exception as exc:
        status_rows.append({
            "Model": MODEL_NAMES["SARIMAX"],
            "Result": "Could not run",
            "What it does": f"{type(exc).__name__}: {exc}",
        })

    scalers = training_scalers(stations, origin)
    ml_x, sequence_x, static_x, target_y, _ = build_global_training_samples(
        stations, dates, origin, lookback, frequency_key, scalers
    )
    mean, std = scalers[station_id]

    try:
        ml_model = train_global_ml(ml_x, target_y)
        history = [(i, float(value)) for i, value in enumerate(y) if np.isfinite(value)]
        predictions = []
        for t in range(origin, forecast_end):
            _, features = feature_arrays(
                history, t, extended_dates[t], selected_index, len(stations),
                mean, std, lookback, frequency_key,
            )
            value = float(ml_model.predict(features.reshape(1, -1))[0]) * std + mean
            predictions.append(value)
            history.append((t, value))
        add_forecast(
            "HistGradientBoosting", np.asarray(predictions),
            "Learns from the histories of all stations in this frequency panel.",
        )
    except Exception as exc:
        status_rows.append({
            "Model": MODEL_NAMES["HistGradientBoosting"],
            "Result": "Could not run",
            "What it does": f"{type(exc).__name__}: {exc}",
        })

    try:
        lstm_model = train_global_lstm(
            sequence_x, static_x, target_y, len(stations), lookback
        )
        history = [(i, float(value)) for i, value in enumerate(y) if np.isfinite(value)]
        predictions = []
        for t in range(origin, forecast_end):
            sequence, features = feature_arrays(
                history, t, extended_dates[t], selected_index, len(stations),
                mean, std, lookback, frequency_key,
            )
            static_features = features[-(len(stations) + 2):]
            output = lstm_model(
                [sequence.reshape(1, lookback, 2), static_features.reshape(1, -1)],
                training=False,
            )
            value = float(np.asarray(output)[0, 0]) * std + mean
            predictions.append(value)
            history.append((t, value))
        add_forecast(
            "LSTM_Global", np.asarray(predictions),
            "Learns sequence patterns using histories from all stations in this frequency panel.",
        )
    except Exception as exc:
        status_rows.append({
            "Model": MODEL_NAMES["LSTM_Global"],
            "Result": "Could not run",
            "What it does": f"{type(exc).__name__}: {exc}",
        })

    return pd.DataFrame(rows), pd.DataFrame(status_rows)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_forecast(
    frequency: str,
    station_id: str,
    horizon: int,
    panel_signature: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_forecast(frequency, station_id, horizon, panel_signature)


def page_header() -> None:
    st.markdown('<div class="eyebrow">India · CPCB monitoring stations · PM2.5</div>', unsafe_allow_html=True)
    st.title("AirPulse India")
    st.markdown(
        '<div class="intro">Explore air-quality readings from across India and see how different methods try to predict future PM2.5 levels.</div>',
        unsafe_allow_html=True,
    )


def overview() -> None:
    st.header("Welcome to AirPulse India")
    st.write(
        "This project looks at whether past PM2.5 readings can help us estimate "
        "future levels at air-quality monitoring stations. We compare five forecasting "
        "methods and test them on readings that were kept out of training."
    )
    st.info(
        "We're forecasting average PM2.5 concentration, measured in micrograms per "
        "cubic metre (µg/m³). We look at daily, weekly and monthly averages separately."
    )

    st.subheader("What do these numbers mean?")
    st.write(
        "For daily readings and daily forecasts, AirPulse adds an indicative PM2.5 "
        "category using CPCB's published concentration bands. This helps put a number "
        "into everyday context; it is not the official National AQI."
    )
    st.markdown(
        "| Daily PM2.5 (µg/m³) | Indicative category |\n"
        "|---:|---|\n"
        "| 0–30 | Good |\n"
        "| >30–60 | Satisfactory |\n"
        "| >60–90 | Moderately polluted |\n"
        "| >90–120 | Poor |\n"
        "| >120–250 | Very Poor |\n"
        "| >250 | Severe |"
    )
    st.caption(
        "CPCB's bands are defined for 24-hour PM2.5 concentrations. AirPulse's daily "
        "averages may use 18–23 valid hourly readings, so the category is indicative. "
        "The app does not combine multiple pollutants to calculate the official National AQI."
    )
    st.write(
        "The interpretation also looks at whether higher readings are persisting and "
        "what a forecast could mean for schools, employers and outdoor-work teams. "
        "These are planning prompts, not automatic instructions to close or stop work."
    )

    st.header("Where the readings come from")
    st.write(
        "The readings come from CPCB monitoring stations across India. We access them "
        "through the India Air Quality Database maintained by XKDR Forum, then check "
        "and prepare them for daily, weekly and monthly forecasts."
    )
    source_links()

    live_status_path = REPORTS_DIR / "live_data_refresh.json"
    if live_status_path.exists():
        try:
            live_status = json.loads(live_status_path.read_text(encoding="utf-8"))
            refreshed_at = live_status.get("refreshed_at_ist", "not recorded")
            source_latest = live_status.get("latest_source_observation_ist")
            latest_text = (
                f" Latest source observation: **{source_latest} IST**."
                if source_latest else ""
            )
            st.caption(
                f"**Live data:** last time new readings were saved **{refreshed_at}**. "
                f"The app checks XKDR every 6 hours.{latest_text} "
                "A check with no new validated readings leaves the saved data unchanged."
            )
        except (OSError, json.JSONDecodeError):
            st.caption(
                "Live refresh status is temporarily unavailable. The last saved data remains available."
            )
    else:
        st.caption(
            "Live refresh is being set up. The app continues to use the last validated data "
            "until the first successful update."
        )

    panels = {name: load_panel(name) for name in PANELS}
    stats = {name: panel_stats(frame) for name, frame in panels.items()}
    st.subheader("How much data is available?")
    columns = st.columns(3)
    for column, frequency in zip(columns, PANELS):
        info = stats[frequency]
        with column:
            st.metric(f"{frequency} stations", f"{info['stations']}")
            st.caption(f"{info['cities']} cities · {info['states']} states/UTs")
            st.caption(
                f"{info['eligible']:,} {frequency.lower()} averages passed the data checks"
            )

    summary = pd.DataFrame([
        {
            "Time scale": frequency,
            "Choose a stations": info["stations"],
            "Cities": info["cities"],
            "States / UTs": info["states"],
            "Averages that passed checks": f"{info['eligible']:,}",
            "Data period": f"{info['start']:%b %Y} to {info['end']:%b %Y}",
        }
        for frequency, info in stats.items()
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    with st.expander("Why do the station counts change between daily, weekly and monthly data?"):
        st.write(
            "Not every station has enough consistent readings for every time scale. "
            "A station might qualify for monthly forecasts but not daily ones. We check "
            "each time scale on its own and include only stations that meet its data "
            "requirements. Some stations appear in more than one group, so don't add "
            "the three station counts together."
        )
    with st.expander("When does a period count as usable?"):
        st.write(
            "We count a day, week or month only when enough underlying readings are "
            "available. If a period falls short, we leave it blank. We don't fill the "
            "gap with an estimate or copy the previous reading forward."
        )

def station_explorer() -> None:
    st.header("Explore past readings")
    st.write(
        "Choose a time scale, city and monitoring station to see how PM2.5 has changed "
        "over time. This page shows recorded readings, not forecasts."
    )
    frequency = st.selectbox("Show readings by", list(PANELS), key="history_frequency")
    frame = load_panel(frequency)
    city, state, station_id, station = choose_station(frame, "history")
    eligible = station["pm25_mean_ug_m3"].dropna()
    if eligible.empty:
        st.warning(
            "We couldn't find any periods that meet the data checks for this station "
            "and time scale."
        )
        return

    st.subheader(f"{city}, {state}")
    st.caption(station["station_name"].iloc[0])
    latest_row = station.loc[station["pm25_mean_ug_m3"].notna()].iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest recorded average", f"{latest_row['pm25_mean_ug_m3']:.1f} µg/m³")
    c2.metric("Usual level (median)", f"{eligible.median():.1f} µg/m³")
    c3.metric("Periods with enough data", f"{len(eligible):,}")

    if frequency == "Daily":
        latest_context = daily_history_context(eligible.tolist())
        category = latest_context.get("category")
        if category:
            st.markdown(
                (
                    '<div style="display:inline-flex; flex-wrap:wrap; align-items:center; '
                    'gap:0.35rem; max-width:100%; margin:0.2rem 0 0.7rem; padding:0.45rem 0.7rem; '
                    'border-radius:0.5rem; background:rgba(120,130,150,0.09); '
                    'font-size:0.84rem; line-height:1.35; white-space:normal; overflow-wrap:anywhere;">'
                    '<span style="opacity:0.78;">Indicative PM2.5 category:</span> '
                    f'<strong style="font-size:0.88rem; font-weight:650; '
                    f'white-space:normal; overflow-wrap:anywhere;">{category}</strong>'
                    '</div>'
                ),
                unsafe_allow_html=True,
            )

    st.plotly_chart(history_chart(station), use_container_width=True)
    st.subheader("What stands out in these readings")
    st.write(history_interpretation(
        frequency, city, state, str(station["station_name"].iloc[0]),
        station, station["pm25_mean_ug_m3"],
    ))
    st.caption(
        "Each point is one daily, weekly or monthly average. A gap means there "
        "weren't enough readings for that period, so we've left it blank."
    )
    with st.expander("See the latest readings"):
        recent = station.tail(15).copy()
        recent["period_start"] = recent["period_start"].dt.strftime("%d %b %Y")
        recent = recent[["period_start", "pm25_mean_ug_m3", "eligible"]].rename(columns={
            "period_start": "Period beginning",
            "pm25_mean_ug_m3": "Average PM2.5 (µg/m³)",
            "eligible": "Enough readings available",
        })
        st.dataframe(recent, use_container_width=True, hide_index=True)

def forecast_explorer() -> None:
    st.header("Estimate future PM2.5 levels")
    st.write(
        "Pick a station and decide how far ahead you'd like to look. We'll use its "
        "history to build forecasts and show what each method expects for the coming "
        "days, weeks or months. Daily forecasts also translate PM2.5 estimates into "
        "indicative categories; weekly and monthly forecasts focus on longer-term trends."
    )
    frequency = st.selectbox("Choose a time scale", list(PANELS), key="forecast_frequency")
    frame = load_panel(frequency)
    city, state, station_id, station = choose_station(frame, "forecast")
    settings = PANELS[frequency]
    horizon = st.slider(
        f"How far ahead? ({settings['unit']})",
        min_value=1,
        max_value=settings["maximum"],
        value=settings["default"],
        key="forecast_horizon",
    )
    usable = station["pm25_mean_ug_m3"].dropna()
    latest_recorded_period = station.loc[
        station["pm25_mean_ug_m3"].notna(), "period_start"
    ].max()
    if usable.empty:
        st.warning("There isn't enough usable history at this station to make a forecast.")
        return

    st.caption(
        f"Choose a station: **{station['station_name'].iloc[0]}** · "
        f"latest usable period for this station: **{latest_recorded_period:%d %b %Y}**"
    )
    st.info(
        "These estimates use past PM2.5 readings. They don't account for future weather, "
        "traffic, emissions or local events, so treat them as research estimates — not "
        "live readings or health advice."
    )
    with st.expander("A quick guide to the five methods"):
        for key, label in MODEL_NAMES.items():
            st.markdown(f"**{label}.** {MODEL_EXPLANATIONS[key]}")
        st.caption(
            "Gradient boosting and LSTM learn from the histories of all stations in "
            "this time-scale group. SARIMAX uses this station's history on its own."
        )

    stat = resolve_panel_path(frequency).stat()
    signature = f"{stat.st_size}:{stat.st_mtime_ns}"
    if st.button("Make the forecast", type="primary", key="create_forecast"):
        cached_forecast.clear()
        with st.spinner(
            "We're fitting the models and working out the forecasts. The first run can take a few minutes."
        ):
            try:
                forecast, statuses = cached_forecast(
                    frequency, station_id, horizon, signature
                )
                st.session_state["airpulse_forecast"] = {
                    "key": (frequency, station_id, horizon, signature),
                    "forecast": forecast,
                    "statuses": statuses,
                }
            except Exception as exc:
                st.error(f"We couldn't finish the forecast: {type(exc).__name__}: {exc}")
                return

    result = st.session_state.get("airpulse_forecast")
    expected_key = (frequency, station_id, horizon, signature)
    if not result or result.get("key") != expected_key:
        st.caption("Your forecast will appear here once you select **Make the forecast**.")
        return

    forecast = result["forecast"]
    statuses = result["statuses"]
    if forecast.empty:
        st.warning("None of the methods could produce a complete forecast for these choices.")
        st.dataframe(statuses, use_container_width=True, hide_index=True)
        return

    st.subheader("What the models are predicting")
    explanation, forecast_summary = forecast_interpretation(
        forecast, frequency, city, state, str(station["station_name"].iloc[0]),
        horizon, float(usable.iloc[-1]),
    )
    st.write(explanation)
    if frequency == "Daily":
        outlook = daily_forecast_outlook(forecast)
        if not outlook["table"].empty:
            st.subheader("Daily PM2.5 outlook by forecast date")
            metric_columns = st.columns(2)
            metric_columns[0].metric(
                "Days in Moderately polluted band or higher",
                f"{outlook['elevated_days']} of {outlook['forecast_days']}",
            )
            metric_columns[1].metric(
                "Days with majority category agreement",
                f"{outlook['majority_agreement_days']} of {outlook['forecast_days']}",
            )
            st.dataframe(outlook["table"], use_container_width=True, hide_index=True)
            st.caption(outlook.get("caveat", ""))

    fig = px.line(
        forecast, x="target_date", y="forecast_pm25_ug_m3",
        color="model_name", markers=True, height=390,
    )
    fig.update_layout(
        margin={"l": 5, "r": 5, "t": 10, "b": 5},
        xaxis_title="Date",
        yaxis_title="Forecast average PM2.5 (µg/m³)",
        legend_title="Method",
        hovermode="x unified",
    )
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)

    wide = forecast.pivot(
        index="target_date", columns="model_name", values="forecast_pm25_ug_m3"
    ).reset_index()
    wide["target_date"] = pd.to_datetime(wide["target_date"]).dt.strftime("%d %b %Y")
    wide = wide.rename(columns={"target_date": "Forecast period"})
    st.dataframe(wide, use_container_width=True, hide_index=True)
    st.download_button(
        "Download forecast table",
        data=forecast.to_csv(index=False).encode("utf-8"),
        file_name=f"airpulse_{frequency.lower()}_{station_id}_forecast.csv",
        mime="text/csv",
    )

    st.subheader("How the methods compare over your chosen period")
    st.write(
        "This table gives you a quick summary of each method's forecasts. Compare "
        "the first and last values to see how each method expects PM2.5 to change."
    )
    st.dataframe(forecast_summary.round(2), use_container_width=True, hide_index=True)

    with st.expander("Method status"):
        st.dataframe(statuses, use_container_width=True, hide_index=True)

    st.caption(
        "Each method predicts one period at a time. To predict the next period, it "
        "uses its own previous prediction along with the past data. It never gets to "
        "see the actual future readings."
    )

def metric_label(metric: str) -> str:
    return {
        "mae": "MAE – average distance from the recorded value (µg/m³)",
        "rmse": "RMSE – gives larger misses more weight (µg/m³)",
        "smape_pct": "sMAPE – average percentage error",
    }[metric]


def model_comparison() -> None:
    st.header("Which methods made the most accurate forecasts?")
    st.caption(
        "These scores come from the fixed benchmark dataset and are kept separate "
        "from live data refreshes. New observations update station history and "
        "forecasts, but they do not move the benchmark's training, validation or final-test dates."
    )
    st.write(
        "Choose the time scale, evaluation period and location you want to examine. "
        "The explanation below will change to describe the models' results for those selections."
    )

    summary = load_report("forecast_metric_summary.csv")
    station_metrics = load_report("forecast_station_metrics.csv")
    predictions = load_report("forecast_predictions.csv")
    fold_details = load_report("forecast_backtest_folds.csv")
    if summary.empty or station_metrics.empty or predictions.empty:
        st.info(
            "The benchmark reports are not available yet. Once the benchmark finishes "
            "and publishes its results, this page will show the model comparison."
        )
        st.markdown(
            "[Check benchmark progress](https://github.com/nikhilrajesh24/AirPulseIndia/actions/workflows/model-benchmark.yml)"
        )
        return

    frequency = st.selectbox(
        "Choose a time scale", list(PANELS), key="comparison_frequency"
    )
    segment_choice = st.radio(
        "Which results do you want to look at?",
        ["Validation results", "Final test"],
        horizontal=True,
    )
    segment = "validation" if segment_choice == "Validation results" else "final_test"
    metric = st.selectbox(
        "How should we measure forecast errors?",
        ["mae", "rmse", "smape_pct"],
        format_func=metric_label,
    )

    frequency_key = PANELS[frequency]["key"]
    selected_metrics = station_metrics.loc[
        (station_metrics["frequency"] == frequency_key)
        & (station_metrics["segment"] == segment)
    ].copy()
    if selected_metrics.empty:
        st.warning("There aren't any published scores for these forecasting choices yet.")
        return

    scope = st.radio(
        "Which locations should we include?",
        ["All stations in this group", "One city", "A single station"],
        horizontal=True,
        key="comparison_scope",
    )
    scope_label = "All stations in this group"
    if scope == "One city":
        city_options = sorted(selected_metrics["city"].dropna().unique().tolist())
        chosen_city = st.selectbox("City", city_options, key="comparison_city")
        selected_metrics = selected_metrics.loc[selected_metrics["city"] == chosen_city]
        scope_label = chosen_city
    elif scope == "A single station":
        station_choices = (
            selected_metrics[["station_id", "station_name", "city"]]
            .drop_duplicates()
            .sort_values(["city", "station_name"])
        )
        station_ids = station_choices["station_id"].astype(str).tolist()
        station_lookup = {
            str(row.station_id): f"{row.station_name} — {row.city}"
            for row in station_choices.itertuples(index=False)
        }
        selected_station = st.selectbox(
            "Choose a monitoring station",
            station_ids,
            format_func=lambda station_id: station_lookup[station_id],
            key="comparison_station",
        )
        selected_metrics = selected_metrics.loc[
            selected_metrics["station_id"].astype(str) == selected_station
        ]
        scope_label = f"A single station — {station_lookup[selected_station]}"

    for column in ["mae", "rmse", "smape_pct", "n_targets"]:
        selected_metrics[column] = pd.to_numeric(selected_metrics[column], errors="coerce")
    selected_metrics = selected_metrics.dropna(subset=[metric])
    if selected_metrics.empty:
        st.warning("There are no valid scores for these choices.")
        return

    rows = []
    for model_key, group in selected_metrics.groupby("model"):
        values = group[metric].dropna()
        if values.empty:
            continue
        rows.append({
            "model": model_key,
            "Method": MODEL_NAMES.get(model_key, model_key),
            f"{metric}_median": float(values.median()),
            f"{metric}_q25": float(values.quantile(0.25)),
            f"{metric}_q75": float(values.quantile(0.75)),
            "stations": int(group["station_id"].nunique()),
            "station_fold_rows": int(len(group)),
            "scored_target_points": int(group["n_targets"].sum()),
        })
    view = pd.DataFrame(rows)
    if view.empty:
        st.warning("None of the methods has a valid score for these choices.")
        return

    median_col = f"{metric}_median"
    q25_col = f"{metric}_q25"
    q75_col = f"{metric}_q75"
    view = view.sort_values(median_col, ascending=True).reset_index(drop=True)
    best_method = str(view.iloc[0]["Method"])

    st.subheader("Here's what the results show")
    st.write(comparison_interpretation(
        view, metric, frequency, segment_choice, scope_label,
        int(selected_metrics["station_id"].nunique()),
    ))
    st.caption(
        "A lower error means a closer estimate of the PM2.5 concentration. It does not "
        "guarantee that a model will always place a day in the correct category: a "
        "prediction close to a category boundary can move into another band after a "
        "small change. These scores measure forecast accuracy, not health outcomes or "
        "the effectiveness of a business or public-policy response."
    )

    chart = go.Figure()
    chart.add_trace(go.Bar(
        x=view["Method"],
        y=view[median_col],
        error_y={
            "type": "data",
            "array": (view[q75_col] - view[median_col]).clip(lower=0),
            "arrayminus": (view[median_col] - view[q25_col]).clip(lower=0),
            "visible": True,
        },
        hovertemplate="%{x}<br>Median error: %{y:.2f}<extra></extra>",
    ))
    chart.update_layout(
        height=370,
        margin={"l": 5, "r": 5, "t": 10, "b": 5},
        xaxis_title="Method",
        yaxis_title=metric.upper(),
        showlegend=False,
    )
    st.plotly_chart(chart, use_container_width=True)

    display = view[[
        "Method", median_col, q25_col, q75_col,
        "stations", "station_fold_rows", "scored_target_points",
    ]].rename(columns={
        median_col: "Median error",
        q25_col: "Lower end of the middle 50%",
        q75_col: "Upper end of the middle 50%",
        "stations": "Choose a stations included",
        "station_fold_rows": "Scores by station and forecast round",
        "scored_target_points": "Forecast periods scored",
    })
    st.dataframe(display.round(2), use_container_width=True, hide_index=True)
    st.caption(
        "Lower scores mean smaller forecast errors. The bars show the median across "
        "station-and-round results; the whiskers show the middle half of those results."
    )

    with st.expander("What do these error measures mean?"):
        if metric == "mae":
            st.write(
                "MAE is the average absolute difference between a forecast and the "
                "recorded PM2.5 value. For example, an MAE of 8 µg/m³ means the average "
                "forecast was 8 µg/m³ away from the recorded value."
            )
        elif metric == "rmse":
            st.write(
                "RMSE is measured in µg/m³ like MAE, but larger errors affect it more. "
                "This is useful when you want large misses to count more heavily."
            )
        else:
            st.write(
                "sMAPE expresses the difference between forecasts and recorded values "
                "as a percentage. It helps describe relative error, but should still "
                "be compared within the same forecasting frequency."
            )
        st.write(
            "The validation results combine five chronological forecast rounds. The "
            "final test is a later, separate period that was not used to choose the models."
        )
        st.write(
            "Daily, weekly and monthly errors are not directly interchangeable. "
            "Always compare methods within the same time scale."
        )

    with st.expander("See how the forecasts matched the readings at a station"):
        available_predictions = predictions.loc[
            (predictions["frequency"] == frequency_key)
            & (predictions["segment"] == segment)
        ].copy()
        if scope == "One city":
            available_predictions = available_predictions.loc[
                available_predictions["city"] == scope_label
            ]
        elif scope == "A single station":
            available_predictions = available_predictions.loc[
                available_predictions["station_id"].astype(str) == selected_station
            ]

        station_choices = (
            available_predictions[["station_id", "city", "state"]]
            .drop_duplicates()
            .sort_values(["city", "station_id"])
        )
        if station_choices.empty:
            st.write("There aren't any station-level forecast results for these choices.")
        else:
            if scope == "A single station":
                trace_station_id = selected_station
            else:
                city_options = sorted(station_choices["city"].dropna().unique().tolist())
                trace_city = st.selectbox("Choose a city to explore", city_options, key="trace_city")
                station_in_city = station_choices.loc[station_choices["city"] == trace_city]
                ids = station_in_city["station_id"].astype(str).tolist()
                trace_station_id = st.selectbox("Choose a station", ids, key="trace_station")

            trace = available_predictions.loc[
                available_predictions["station_id"].astype(str) == str(trace_station_id)
            ].copy()
            if not trace.empty:
                trace["target_date"] = pd.to_datetime(trace["target_date"])
                folds = sorted(trace["fold"].dropna().astype(int).unique().tolist())
                fold = st.selectbox(
                    "Which forecast round would you like to see?",
                    folds,
                    format_func=lambda value: (
                        "Final test period" if segment == "final_test"
                        else f"Validation round {value}"
                    ),
                    key="trace_fold",
                )
                trace = trace.loc[trace["fold"].astype(int) == fold]
                chosen = st.multiselect(
                    "Which methods do you want to see?",
                    options=list(MODEL_NAMES),
                    default=list(MODEL_NAMES),
                    format_func=lambda value: MODEL_NAMES[value],
                    key="trace_models",
                )
                fig = go.Figure()
                actual = trace[["target_date", "actual_pm25_ug_m3"]].drop_duplicates("target_date")
                fig.add_trace(go.Scatter(
                    x=actual["target_date"], y=actual["actual_pm25_ug_m3"],
                    name="Recorded PM2.5", mode="lines",
                    line={"width": 3, "color": "#26364A"},
                ))
                trace_mae = []
                for model in chosen:
                    series = trace.loc[trace["model"] == model].sort_values("target_date")
                    if not series.empty:
                        fig.add_trace(go.Scatter(
                            x=series["target_date"],
                            y=series["predicted_pm25_ug_m3"],
                            name=MODEL_NAMES[model],
                            mode="lines",
                        ))
                        error = np.abs(
                            series["predicted_pm25_ug_m3"].to_numpy(dtype=float)
                            - series["actual_pm25_ug_m3"].to_numpy(dtype=float)
                        )
                        trace_mae.append({
                            "Method": MODEL_NAMES[model],
                            "Average error in this round": float(np.mean(error)),
                        })
                fig.update_layout(
                    height=370, margin={"l": 5, "r": 5, "t": 10, "b": 5},
                    xaxis_title="Date", yaxis_title="PM2.5 (µg/m³)",
                    hovermode="x unified",
                )
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(fig, use_container_width=True)
                if trace_mae:
                    trace_scores = pd.DataFrame(trace_mae).sort_values("Average error in this round")
                    lead = trace_scores.iloc[0]
                    st.write(
                        f"At this station, in this forecast round, "
                        f"**{lead['Method']}** has the smallest average error among the methods shown "
                        f"({lead['Average error in this round']:.2f} µg/m³). This is a single "
                        f"station-round result, not the national ranking."
                    )

    if not fold_details.empty:
        with st.expander("More detail on how we worked out the scores"):
            details = fold_details.loc[
                (fold_details["frequency"] == frequency_key)
                & (fold_details["segment"] == segment)
            ].copy()
            if scope == "One city":
                details = details.loc[details["city"] == scope_label]
            elif scope == "A single station":
                details = details.loc[
                    details["station_id"].astype(str) == selected_station
                ]
            if not details.empty:
                st.write(
                    "Each row represents one monitoring station in one forecast round. "
                    "The table shows the dates used for training and forecasting, how "
                    "many target periods were scored, and whether SARIMAX ran successfully."
                )
                columns = [
                    c for c in [
                        "city", "state", "station_id", "fold", "train_start",
                        "train_end", "forecast_start", "forecast_end",
                        "eligible_targets", "common_targets_all_models", "sarimax_status",
                    ] if c in details.columns
                ]
                st.dataframe(details[columns], use_container_width=True, hide_index=True)

def methodology() -> None:
    st.header("How we built and tested the forecasts")
    st.write(
        "Here's where the readings come from, what each method does and how we check "
        "its forecasts against data it hasn't seen before."
    )

    st.subheader("1. What are we trying to predict?")
    st.write(
        "We estimate the average PM2.5 concentration at each monitoring station. "
        "PM2.5 is made up of tiny particles in the air. We measure it in micrograms "
        "per cubic metre (µg/m³), and look at daily, weekly and monthly averages separately."
    )

    st.subheader("2. Where do the readings come from?")
    st.write(
        "The readings come from CPCB's Continuous Ambient Air Quality Monitoring "
        "stations. We access them through the India Air Quality Database maintained "
        "by XKDR Forum. The source provides hourly readings, which we use to build "
        "daily, weekly and monthly averages for each station."
    )
    source_links()
    st.write(
        "Before using the data, we check that dates and times make sense, that readings "
        "are numeric and non-negative, and that each record belongs to the right station "
        "and pollutant. We also check the units, missing periods and long gaps. If a "
        "period doesn't meet the coverage rule, we leave it blank rather than guessing a value."
    )
    st.warning(
        "These checks help us spot incomplete or inconsistent records. They don't tell "
        "us whether a monitor has been independently calibrated."
    )

    st.subheader("3. Which methods are we comparing?")
    for key, label in MODEL_NAMES.items():
        st.markdown(f"**{label}**  \n{MODEL_EXPLANATIONS[key]}")
    st.write(
        "We compare three statistical approaches (two simple reference methods and "
        "SARIMAX), one machine-learning method and one deep-learning method. SARIMAX "
        "is fitted separately for each station. Gradient boosting and LSTM learn from "
        "the histories of all stations in the same time-scale group."
    )

    # Keep this walkthrough aligned with the chronological backtest in model_benchmark.py.
    st.subheader("4. How do we test the forecasts?")

    st.write(
        "We test the models as if we were standing in the past. At each point, "
        "a model gets only the readings that would have been available then. It "
        "forecasts the next block, and we compare those estimates with the readings "
        "that were actually recorded."
    )
    steps = st.columns(3)
    with steps[0]:
        st.metric("First 65%", "Learn")
        st.caption("The models learn from this earliest part of the timeline.")
    with steps[1]:
        st.metric("Next 20%", "5 validation rounds")
        st.caption(
            "We forecast five blocks in order. Before each new round, we add the "
            "readings that would by then have become available."
        )
    with steps[2]:
        st.metric("Last 15%", "Final check")
        st.caption(
            "We score the models on this later period and report the results "
            "separately. We do not use these scores to retune the models."
        )

    st.write(
        "In the first round, the models learn from the first 65% of the timeline "
        "and forecast the next block. In the second round, they can also use the "
        "actual readings from the first block before forecasting the next one. "
        "We repeat this until all five validation blocks have been tested. The "
        "training history gets longer each time."
    )
    st.write(
        "Each model forecasts the whole block in one go. After its first prediction, "
        "it uses its own earlier predictions to make the next one — never the actual "
        "readings from later in that block."
    )
    st.write(
        "After validation, we train the models again using all readings from before "
        "the final 15% and forecast that last block. We report these results separately "
        "as a final check; they do not feed back into the models or their settings."
    )

    with st.expander("How do we make sure the comparison is fair?"):
        st.write(
            "For a given station and forecast round, all five methods are scored on "
            "exactly the same dates. A date counts only when the actual PM2.5 reading "
            "is available and every method has produced a valid forecast."
        )
        st.write(
            "If one method cannot produce a forecast for a station and round, we leave "
            "that whole comparison out for all five methods. We still record the failure. "
            "This means no method gets an easier set of dates just because another method "
            "could not make a prediction."
        )
        st.write(
            "We calculate the errors for each station and round first. Then we summarise "
            "the results using the median (the middle score) and the middle 50% of scores. "
            "This shows both the typical result and how much performance varies across "
            "stations and forecast rounds."
        )
    st.caption(
        "Daily, weekly and monthly forecasts are compared separately. Their errors "
        "refer to different lengths of time, so we do not rank them against one another."
    )

    st.subheader("5. How do we decide which forecasts are more accurate?")
    st.markdown(
        """
        - **MAE:** tells us, on average, how far a forecast was from the recorded value.
          It is measured in µg/m³; lower is better.
        - **RMSE:** also uses µg/m³, but gives more weight to large misses.
        - **sMAPE:** shows the size of the error as a percentage.
        - **WAPE and MASE:** two other ways to describe forecast error.
        - **R²:** gives supporting information about how closely forecasts follow changes
          in the readings. We don't use it on its own to pick a winner.
        """
    )
    st.write(
        "For each station and forecast round, we compare all methods on exactly the "
        "same dates: the reading must be available, and every method must have made "
        "a prediction. We then look at the median score and the range covering the "
        "middle half of results across stations and rounds. That way, no method gets "
        "an easier set of dates to score against."
    )
    st.write(
        "We don't rank daily, weekly and monthly errors against one another. The "
        "periods are different, so we compare methods within the same time scale."
    )

    st.subheader("6. What do the readings mean in practice?")
    st.write(
        "For daily averages, AirPulse shows an indicative PM2.5 category using CPCB's "
        "published 24-hour concentration bands. The latest category, recent run of "
        "readings and forecast outlook are translated into plain-language health and "
        "exposure context. The category is not the official National AQI: that index "
        "combines multiple pollutants, while this project models PM2.5 only."
    )
    st.write(
        "The daily panel accepts a day when at least 18 hourly readings pass the data "
        "checks. Since a qualifying day may still have fewer than 24 readings, the "
        "category is a guide and should not be treated as a formal AQI calculation."
    )
    st.write(
        "For weekly and monthly averages, the app describes whether levels are moving "
        "up or down and whether elevated readings are persisting. It does not apply daily "
        "CPCB categories to these longer averages."
    )
    st.write(
        "The business and community notes are practical prompts for schools, employers, "
        "outdoor workers, logistics teams and local administrators. They do not estimate "
        "lost productivity, revenue, illness or hospital admissions, and they do not "
        "automatically recommend closures or work stoppages."
    )

    st.subheader("7. What should we bear in mind?")
    st.write(
        "The models learn from past PM2.5 readings and calendar patterns. They don't "
        "currently know about weather, traffic, emissions, policy changes or local events. "
        "A sudden change in any of these could make the forecasts less accurate."
    )
    st.write(
        "AirPulse India is a forecasting project for research and learning. Its estimates "
        "aren't live readings, an official air-quality assessment or health advice."
    )

    with st.expander("Data citation and licence"):
        st.markdown(
            """
            Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum.
            [https://doi.org/10.5281/zenodo.24869180](https://doi.org/10.5281/zenodo.24869180)

            Underlying monitoring network: Central Pollution Control Board (CPCB),
            Continuous Ambient Air Quality Monitoring (CAAQM).

            Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
            AirPulse India processes and aggregates the source data; XKDR Forum and
            CPCB do not endorse this project.
            """
        )

    with st.expander("For the full technical detail"):
        st.markdown(
            "[Model validation protocol](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/MODEL_VALIDATION_PROTOCOL.md) · "
            "[Data sources and processing](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/DATA_SOURCES.md)"
        )

def main() -> None:
    page_header()
    page = st.radio(
        "Explore",
        ["Overview", "Explore a station", "Estimate future PM2.5 levels", "Compare models", "How we built and tested the forecasts"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown("---")

    if page == "Overview":
        overview()
    elif page == "Explore a station":
        station_explorer()
    elif page == "Estimate future PM2.5 levels":
        forecast_explorer()
    elif page == "Compare models":
        model_comparison()
    else:
        methodology()

    st.markdown("---")
    st.caption(
        "AirPulse India · CPCB CAAQM PM2.5 data via XKDR Forum · "
        "Built for academic research and demonstration."
    )


if __name__ == "__main__":
    main()
