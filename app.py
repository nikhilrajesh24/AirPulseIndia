from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

PANELS = {
    "Daily": {"file": "frequency_daily_model_panel.csv", "key": "daily", "unit": "days", "default": 14, "maximum": 60},
    "Weekly": {"file": "frequency_weekly_model_panel.csv", "key": "weekly", "unit": "weeks", "default": 8, "maximum": 26},
    "Monthly": {"file": "frequency_monthly_model_panel.csv", "key": "monthly", "unit": "months", "default": 6, "maximum": 18},
}

MODEL_NAMES = {
    "SeasonalNaive": "Seasonal pattern",
    "LastValueNaive": "Last observed value",
    "SARIMAX": "SARIMAX (statistical)",
    "HistGradientBoosting": "Gradient boosting (machine learning)",
    "LSTM_Global": "LSTM (deep learning)",
}

MODEL_EXPLANATIONS = {
    "SeasonalNaive": "Uses the value from the matching point in the previous seasonal cycle (for example, the same weekday last week for daily data).",
    "LastValueNaive": "Assumes the next periods will stay at the latest available PM2.5 value. This is a simple reference point for the other models.",
    "SARIMAX": "A statistical time-series model fitted separately to the selected monitoring station. It uses that station's past PM2.5 values.",
    "HistGradientBoosting": "A machine-learning model trained across stations in the selected frequency. It learns patterns from recent PM2.5 values, gaps in the history, calendar timing and station identity.",
    "LSTM_Global": "A deep-learning sequence model trained across stations in the selected frequency. It learns patterns from ordered histories of past PM2.5 values, along with calendar timing and station identity.",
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


@st.cache_data(show_spinner=False)
def load_panel(frequency: str) -> pd.DataFrame:
    path = DATA_DIR / PANELS[frequency]["file"]
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.name}")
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
        "Monitoring station",
        list(station_map),
        format_func=lambda sid: station_map[sid],
        key=f"{key_prefix}_station",
    )
    station = frame.loc[frame["station_id"] == station_id].sort_values("period_start").copy()
    state_values = station["state"].dropna().unique()
    state = str(state_values[0]) if len(state_values) else "Unknown"
    return city, state, station_id, station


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
    stations, dates = load_frequency_panel(frequency_key)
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
        '<div class="intro">A simple way to explore air-quality data and compare methods for forecasting PM2.5.</div>',
        unsafe_allow_html=True,
    )


def overview() -> None:
    st.header("What this project does")
    st.write(
        "AirPulse India studies whether past PM2.5 readings can help predict future "
        "readings at individual monitoring stations. It compares statistical, "
        "machine-learning and deep-learning methods using the same historical data."
    )
    st.info(
        "**The forecast target is PM2.5 concentration**, measured in micrograms per "
        "cubic metre (µg/m³). Daily, weekly and monthly averages are studied separately."
    )

    st.header("The data used in this project")
    st.write(
        "The data come from CPCB Continuous Ambient Air Quality Monitoring (CAAQM) "
        "stations, through the India Air Quality Database maintained by XKDR Forum. "
        "Only stations that passed the project's data-completeness and raw-record checks "
        "are included in the forecasting panels."
    )

    panels = {name: load_panel(name) for name in PANELS}
    stats = {name: panel_stats(frame) for name, frame in panels.items()}
    columns = st.columns(3)
    for column, frequency in zip(columns, PANELS):
        info = stats[frequency]
        with column:
            st.metric(f"{frequency} stations", f"{info['stations']}")
            st.caption(f"{info['cities']} cities · {info['states']} states/UTs")
            st.caption(f"{info['eligible']:,} usable {frequency.lower()} averages")

    summary = pd.DataFrame([
        {
            "Forecast frequency": frequency,
            "Stations": info["stations"],
            "Cities": info["cities"],
            "States / UTs": info["states"],
            "Usable averages": f"{info['eligible']:,}",
            "Data period": f"{info['start']:%b %Y} to {info['end']:%b %Y}",
        }
        for frequency, info in stats.items()
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    with st.expander("Why are there different stations for daily, weekly and monthly forecasts?"):
        st.write(
            "A station may have enough complete records to support monthly averages but "
            "not enough consistent records for daily forecasting, or vice versa. We "
            "therefore check each frequency separately and include only stations that "
            "meet that frequency's requirements. The three station counts should not "
            "be added together because some stations appear in more than one panel."
        )
    with st.expander("What does 'usable average' mean?"):
        st.write(
            "A period is counted as usable only when it meets the project's observation "
            "coverage rule. Periods that fail the rule remain blank. We do not fill "
            "missing readings with estimates or carry values forward."
        )


def station_explorer() -> None:
    st.header("Explore a monitoring station")
    st.write(
        "Choose a time scale, city and station to see the PM2.5 readings available for "
        "that location. This page shows recorded historical data; it does not show forecasts."
    )
    frequency = st.selectbox("Show readings by", list(PANELS), key="history_frequency")
    frame = load_panel(frequency)
    city, state, station_id, station = choose_station(frame, "history")
    eligible = station["pm25_mean_ug_m3"].dropna()
    if eligible.empty:
        st.warning("There are no usable PM2.5 averages for this station in the selected period.")
        return

    st.subheader(f"{city}, {state}")
    st.caption(station["station_name"].iloc[0])
    latest_row = station.loc[station["pm25_mean_ug_m3"].notna()].iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest recorded average", f"{latest_row['pm25_mean_ug_m3']:.1f} µg/m³")
    c2.metric("Typical level (median)", f"{eligible.median():.1f} µg/m³")
    c3.metric("Usable periods", f"{len(eligible):,}")

    st.plotly_chart(history_chart(station), use_container_width=True)
    st.caption(
        "Each point represents the average for one day, week or month. A gap means "
        "that period did not meet the data-coverage rule; the missing value has not been filled."
    )
    with st.expander("See the most recent recorded periods"):
        recent = station.tail(15).copy()
        recent["period_start"] = recent["period_start"].dt.strftime("%d %b %Y")
        recent = recent[["period_start", "pm25_mean_ug_m3", "eligible"]].rename(columns={
            "period_start": "Period starting",
            "pm25_mean_ug_m3": "Average PM2.5 (µg/m³)",
            "eligible": "Meets coverage rule",
        })
        st.dataframe(recent, use_container_width=True, hide_index=True)


def forecast_explorer() -> None:
    st.header("Forecast future PM2.5")
    st.write(
        "Choose a station and how far ahead to forecast. AirPulse will fit the available "
        "models using historical data, then show their estimates for the coming periods."
    )
    frequency = st.selectbox("Forecast time scale", list(PANELS), key="forecast_frequency")
    frame = load_panel(frequency)
    city, state, station_id, station = choose_station(frame, "forecast")
    settings = PANELS[frequency]
    horizon = st.slider(
        f"How many {settings['unit']} ahead?",
        min_value=1,
        max_value=settings["maximum"],
        value=settings["default"],
        key="forecast_horizon",
    )
    last_date = station["period_start"].max()
    usable = station["pm25_mean_ug_m3"].dropna()
    if usable.empty:
        st.warning("This station does not have enough usable history to generate a forecast.")
        return

    st.caption(
        f"Station: **{station['station_name'].iloc[0]}** · "
        f"latest period in the panel: **{last_date:%d %b %Y}**"
    )
    st.info(
        "The estimates use past PM2.5 readings only. The models do not currently use "
        "weather forecasts, traffic, emissions or upcoming events. Treat the results as "
        "research projections, not as live readings or health advice."
    )
    with st.expander("Which models will be run?"):
        for key, label in MODEL_NAMES.items():
            st.markdown(f"**{label}.** {MODEL_EXPLANATIONS[key]}")
        st.caption(
            "The two machine-learning models learn from the selected frequency's "
            "stations together. SARIMAX is fitted to the chosen station alone."
        )

    stat = (DATA_DIR / settings["file"]).stat()
    signature = f"{stat.st_size}:{stat.st_mtime_ns}"
    if st.button("Create forecast", type="primary", key="create_forecast"):
        cached_forecast.clear()
        with st.spinner("Fitting the models and calculating the forecast. The first run may take a few minutes."):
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
                st.error(f"The forecast could not be completed: {type(exc).__name__}: {exc}")
                return

    result = st.session_state.get("airpulse_forecast")
    expected_key = (frequency, station_id, horizon, signature)
    if not result or result.get("key") != expected_key:
        st.caption("Your forecast will appear here after you select **Create forecast**.")
        return

    forecast = result["forecast"]
    statuses = result["statuses"]
    if forecast.empty:
        st.warning("None of the models returned a complete forecast for this selection.")
        st.dataframe(statuses, use_container_width=True, hide_index=True)
        return

    st.subheader("Forecast results")
    st.write(
        "The lines show the PM2.5 level each model expects for each future period. "
        "Differences between the lines show how the methods interpret the same history differently."
    )
    fig = px.line(
        forecast, x="target_date", y="forecast_pm25_ug_m3",
        color="model_name", markers=True, height=390,
    )
    fig.update_layout(
        margin={"l": 5, "r": 5, "t": 10, "b": 5},
        xaxis_title="Future period",
        yaxis_title="Forecast average PM2.5 (µg/m³)",
        legend_title="Forecast method",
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

    st.subheader("Which methods ran successfully?")
    st.dataframe(statuses, use_container_width=True, hide_index=True)
    st.caption(
        "Forecasts are made one period at a time. After predicting the first future "
        "period, a model uses its own prediction as part of the input for the next one. "
        "It does not get to see the actual future readings."
    )


def metric_label(metric: str) -> str:
    return {
        "mae": "MAE – average absolute error (µg/m³)",
        "rmse": "RMSE – gives extra weight to large errors (µg/m³)",
        "smape_pct": "sMAPE – average percentage error (%)",
    }[metric]


def model_comparison() -> None:
    st.header("How well did the models perform?")
    st.write(
        "This page compares each model's predictions with readings that were held back "
        "from model training. It is the fairest way to judge which approach has been more accurate."
    )

    summary = load_report("forecast_metric_summary.csv")
    predictions = load_report("forecast_predictions.csv")
    fold_details = load_report("forecast_backtest_folds.csv")
    if summary.empty or predictions.empty:
        st.info(
            "The model benchmark is still running or its results have not yet been published. "
            "Once the benchmark reports are saved to the repository, this page will show the comparison."
        )
        st.markdown(
            "[Check benchmark progress](https://github.com/nikhilrajesh24/AirPulseIndia/actions/workflows/model-benchmark.yml)"
        )
        return

    frequency = st.selectbox("Compare forecasts at this time scale", list(PANELS), key="comparison_frequency")
    segment_choice = st.radio(
        "Which results should we look at?",
        ["Validation", "Final test"],
        horizontal=True,
    )
    segment = "validation" if segment_choice == "Validation" else "final_test"
    metric = st.selectbox(
        "Compare using",
        ["mae", "rmse", "smape_pct"],
        format_func=metric_label,
    )

    frequency_key = PANELS[frequency]["key"]
    view = summary.loc[
        (summary["frequency"] == frequency_key) & (summary["segment"] == segment)
    ].copy()
    median_col = f"{metric}_median"
    q25_col, q75_col = f"{metric}_q25", f"{metric}_q75"
    if view.empty or median_col not in view:
        st.warning("There are no published scores for this selection yet.")
        return
    view = view.dropna(subset=[median_col])
    if view.empty:
        st.warning("The selected metric has no valid scores for this period.")
        return

    view["Method"] = view["model"].map(MODEL_NAMES).fillna(view["model"])
    view["Range above median"] = (view[q75_col] - view[median_col]).clip(lower=0)
    view["Range below median"] = (view[median_col] - view[q25_col]).clip(lower=0)
    lower_is_better = metric != "r2"
    view = view.sort_values(median_col, ascending=lower_is_better)

    st.caption(
        f"Showing **{segment_choice.lower()}** results for the **{frequency.lower()}** "
        f"forecasting task. {metric_label(metric)}."
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=view["Method"],
        y=view[median_col],
        error_y={
            "type": "data",
            "array": view["Range above median"],
            "arrayminus": view["Range below median"],
            "visible": True,
        },
        hovertemplate="%{x}<br>Median score: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=390,
        margin={"l": 5, "r": 5, "t": 12, "b": 5},
        xaxis_title="Forecast method",
        yaxis_title=metric.upper(),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    display = view[[
        "Method", median_col, q25_col, q75_col,
        "stations", "station_fold_rows", "scored_target_points",
    ]].rename(columns={
        median_col: "Median error",
        q25_col: "25th percentile",
        q75_col: "75th percentile",
        "stations": "Stations included",
        "station_fold_rows": "Station-fold results",
        "scored_target_points": "Forecast periods scored",
    })
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption(
        "The score shown is the median across station-and-validation-period results. "
        "The 25th and 75th percentiles show how much performance varies across those results. "
        "Lower MAE, RMSE and sMAPE indicate more accurate forecasts."
    )

    with st.expander("How should I interpret these scores?"):
        st.markdown(
            """
            - **MAE:** the average size of the model's error. For example, an MAE of
              5 means the prediction was typically 5 µg/m³ away from the recorded value.
            - **RMSE:** similar to MAE, but it penalises a few very large misses more heavily.
            - **sMAPE:** expresses forecast error as a percentage, allowing a relative
              comparison within the same frequency.
            """
        )
        st.write(
            "A daily MAE should not be compared directly with a monthly MAE: the "
            "forecast periods and natural variation are different. Compare models "
            "within the same frequency and test period."
        )

    with st.expander("See actual readings against model predictions for one station"):
        station_ids = predictions.loc[
            (predictions["frequency"] == frequency_key)
            & (predictions["segment"] == segment),
            ["station_id", "city"],
        ].drop_duplicates()
        if station_ids.empty:
            st.write("No station-level prediction traces are available for this selection.")
        else:
            city_options = sorted(station_ids["city"].dropna().unique().tolist())
            city = st.selectbox("City to inspect", city_options, key="trace_city")
            ids_for_city = station_ids.loc[station_ids["city"] == city, "station_id"].astype(str).unique()
            station_id = st.selectbox("Station ID", sorted(ids_for_city), key="trace_station")
            trace = predictions.loc[
                (predictions["frequency"] == frequency_key)
                & (predictions["segment"] == segment)
                & (predictions["station_id"].astype(str) == station_id)
            ].copy()
            if not trace.empty:
                trace["target_date"] = pd.to_datetime(trace["target_date"])
                folds = sorted(trace["fold"].dropna().astype(int).unique().tolist())
                fold = st.selectbox(
                    "Forecast period to inspect",
                    folds,
                    format_func=lambda value: "Final test period" if segment == "final_test" else f"Validation round {value}",
                    key="trace_fold",
                )
                trace = trace.loc[trace["fold"].astype(int) == fold]
                chosen = st.multiselect(
                    "Methods to show",
                    options=list(MODEL_NAMES),
                    default=list(MODEL_NAMES),
                    format_func=lambda value: MODEL_NAMES[value],
                    key="trace_models",
                )
                fig = go.Figure()
                actual = trace[["target_date", "actual_pm25_ug_m3"]].drop_duplicates("target_date")
                fig.add_trace(go.Scatter(
                    x=actual["target_date"], y=actual["actual_pm25_ug_m3"],
                    name="Recorded PM2.5", mode="lines", line={"width": 3, "color": "#26364A"},
                ))
                for model in chosen:
                    series = trace.loc[trace["model"] == model].sort_values("target_date")
                    if not series.empty:
                        fig.add_trace(go.Scatter(
                            x=series["target_date"], y=series["predicted_pm25_ug_m3"],
                            name=MODEL_NAMES[model], mode="lines",
                        ))
                fig.update_layout(
                    height=370, margin={"l": 5, "r": 5, "t": 10, "b": 5},
                    xaxis_title="Date", yaxis_title="PM2.5 (µg/m³)",
                    hovermode="x unified",
                )
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(fig, use_container_width=True)

    if not fold_details.empty:
        with st.expander("Technical details about the evaluation"):
            details = fold_details.loc[
                (fold_details["frequency"] == frequency_key)
                & (fold_details["segment"] == segment)
            ]
            if not details.empty:
                st.write(
                    "Each row represents one station and one forecast round. "
                    "These fields show how much history the models had, the forecast "
                    "period, the number of usable periods scored, and whether SARIMAX ran."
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
    st.header("How the project works")
    st.write(
        "This page explains where the data come from, what each model does and how "
        "we check whether its forecasts are genuinely useful."
    )

    st.subheader("1. What are we trying to predict?")
    st.write(
        "The project predicts the average PM2.5 concentration recorded at an individual "
        "monitoring station. PM2.5 refers to fine particles in the air. The target is "
        "measured in µg/m³. We treat daily, weekly and monthly averages as three separate tasks."
    )

    st.subheader("2. Where do the data come from?")
    st.write(
        "The observations are from CPCB Continuous Ambient Air Quality Monitoring "
        "(CAAQM) stations, accessed through the India Air Quality Database maintained "
        "by XKDR Forum. The source provides hourly readings; the project uses them to "
        "prepare daily, weekly and monthly station-level averages."
    )
    st.write(
        "Before forecasting, the project checks timestamps, duplicate records, valid "
        "numeric values, negative readings, station and pollutant identity, measurement "
        "units, data coverage and long gaps. A period that fails its coverage rule is "
        "left blank rather than filled with an estimated value."
    )
    st.warning(
        "These checks establish whether records are structurally usable; they do not "
        "independently prove that a monitoring instrument is calibrated."
    )

    st.subheader("3. Which forecasting methods are compared?")
    for key, label in MODEL_NAMES.items():
        st.markdown(f"**{label}**  \n{MODEL_EXPLANATIONS[key]}")
    st.write(
        "The comparison includes three statistical reference approaches (two simple "
        "benchmarks and SARIMAX), one machine-learning model and one deep-learning model. "
        "SARIMAX is fitted separately for each station. The gradient-boosting and LSTM "
        "models learn from station histories pooled within the selected frequency."
    )

    st.subheader("4. How do we check that the models are not just memorising the past?")
    st.write(
        "We keep the order of time intact. We do not randomly shuffle dates into "
        "training and test sets."
    )
    steps = st.columns(3)
    with steps[0]:
        st.metric("First 65%", "Training")
        st.caption("The models learn from this initial part of the history.")
    with steps[1]:
        st.metric("Next 20%", "Validation")
        st.caption("This section is divided into five consecutive forecast rounds.")
    with steps[2]:
        st.metric("Final 15%", "Final test")
        st.caption("Kept separate until model choices are fixed.")
    st.write(
        "For each validation round, the model is trained using only dates available "
        "before that round begins. The training history grows as time moves forward. "
        "The final test is evaluated after the validation exercise and is not used to "
        "choose the model."
    )
    st.write(
        "Each model forecasts a full block of future dates. For later dates in that "
        "block, it uses its own earlier predictions, not the actual future readings. "
        "This reflects how a multi-period forecast would be used in practice."
    )

    st.subheader("5. How do we compare forecast accuracy?")
    st.markdown(
        """
        - **MAE:** the average distance between a forecast and the recorded value.
          It is measured in µg/m³; lower is better.
        - **RMSE:** similar to MAE, but large misses count more heavily; lower is better.
        - **sMAPE:** expresses the error as a percentage; lower is better.
        - **WAPE and MASE:** additional error measures available in the detailed benchmark report.
        - **R²:** a supplementary measure of how much variation is explained. It is not
          used alone to decide which model is best.
        """
    )
    st.write(
        "Within each station and forecast round, all models are scored on the same "
        "dates where the actual reading is usable and every model produced a forecast. "
        "We then summarise scores across stations and rounds using the median and "
        "25th–75th percentile range. This prevents one model from appearing better "
        "simply because it was scored on easier dates."
    )
    st.write(
        "Daily, weekly and monthly error values are not ranked against one another. "
        "The correct comparison is between models doing the same forecasting task."
    )

    st.subheader("6. What should we keep in mind?")
    st.write(
        "The models use past PM2.5 readings, station identity and calendar timing. "
        "They do not currently use weather, traffic, emissions, policy changes or "
        "special events. Forecast accuracy may therefore be limited when these factors change."
    )
    st.write(
        "AirPulse India is an academic forecasting project. Its forecasts are not "
        "real-time monitor readings, a regulatory assessment or health advice."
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

    with st.expander("Read the full technical protocol"):
        st.markdown(
            "[Model validation protocol](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/MODEL_VALIDATION_PROTOCOL.md) · "
            "[Data sources and processing](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/DATA_SOURCES.md)"
        )


def main() -> None:
    page_header()
    page = st.radio(
        "Go to",
        ["Overview", "Explore a station", "Forecast future PM2.5", "Compare models", "How the project works"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown("---")

    if page == "Overview":
        overview()
    elif page == "Explore a station":
        station_explorer()
    elif page == "Forecast future PM2.5":
        forecast_explorer()
    elif page == "Compare models":
        model_comparison()
    else:
        methodology()

    st.markdown("---")
    st.caption(
        "AirPulse India · CPCB CAAQM PM2.5 data via XKDR Forum · "
        "For academic research and demonstration only."
    )


if __name__ == "__main__":
    main()
