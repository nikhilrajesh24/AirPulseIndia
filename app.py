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

ROOT = Path(__file__).resolve().parent
# Keep TensorFlow's CPU thread usage bounded on small hosted instances.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

PANEL_FILES = {
    "Daily": ("frequency_daily_model_panel.csv", "daily"),
    "Weekly": ("frequency_weekly_model_panel.csv", "weekly"),
    "Monthly": ("frequency_monthly_model_panel.csv", "monthly"),
}
HORIZON_LIMITS = {
    "Daily": (14, 60, "days"),
    "Weekly": (8, 26, "weeks"),
    "Monthly": (6, 18, "months"),
}
MODEL_LABELS = {
    "SeasonalNaive": "Seasonal naive",
    "LastValueNaive": "Last-value naive",
    "SARIMAX": "SARIMAX",
    "HistGradientBoosting": "HistGradientBoosting",
    "LSTM_Global": "Global LSTM",
}

st.set_page_config(
    page_title="AirPulse India | PM2.5 Forecasting",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
      [data-testid="stMetric"] {background: rgba(120, 130, 150, 0.08); padding: 14px 16px; border-radius: 10px;}
      .airpulse-kicker {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; opacity: .7; font-weight: 700;}
      .airpulse-subtitle {font-size: 1.05rem; opacity: .78; margin-top: -.35rem;}
      .airpulse-note {font-size: .9rem; opacity: .82;}
      div[data-testid="stAlert"] {border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_panel(frequency_label: str) -> pd.DataFrame:
    filename, _ = PANEL_FILES[frequency_label]
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required data panel is missing: {path}")
    frame = pd.read_csv(path, parse_dates=["period_start", "period_end"])
    required = {
        "station_id", "station_name", "city", "state", "period_start",
        "pm25_mean_ug_m3", "eligible",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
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
def load_json_report(filename: str) -> dict[str, Any]:
    path = REPORTS_DIR / filename
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(ttl=300, show_spinner=False)
def load_csv_report(filename: str) -> pd.DataFrame:
    path = REPORTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def frequency_period_name(label: str) -> str:
    return {"Daily": "day", "Weekly": "week", "Monthly": "month"}[label]


def panel_overview(frame: pd.DataFrame) -> dict[str, Any]:
    eligible = frame.loc[frame["eligible"] & frame["pm25_mean_ug_m3"].notna()]
    return {
        "stations": int(frame["station_id"].nunique()),
        "cities": int(frame["city"].nunique()),
        "states": int(frame["state"].nunique()),
        "eligible": int(len(eligible)),
        "start": frame["period_start"].min(),
        "end": frame["period_start"].max(),
        "coverage_pct": float(len(eligible) / len(frame) * 100) if len(frame) else 0.0,
    }


def select_station(frame: pd.DataFrame, station_id: str) -> pd.DataFrame:
    return (
        frame.loc[frame["station_id"] == station_id]
        .sort_values("period_start")
        .reset_index(drop=True)
    )


def build_history_chart(station_frame: pd.DataFrame, frequency_label: str) -> go.Figure:
    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=station_frame["period_start"],
            y=station_frame["pm25_mean_ug_m3"],
            mode="lines",
            name="Observed PM2.5",
            connectgaps=False,
            line={"width": 1.8},
            hovertemplate="%{x|%d %b %Y}<br>%{y:.1f} µg/m³<extra></extra>",
        )
    )
    chart.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 28, "b": 10},
        xaxis_title="Target period",
        yaxis_title="PM2.5 (µg/m³)",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(gridcolor="rgba(120,130,150,.18)", rangemode="tozero")
    return chart


def build_forecast(
    frequency_label: str,
    station_id: str,
    horizon: int,
    panel_signature: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all currently available panel history and recursively forecast."""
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

    frequency = PANEL_FILES[frequency_label][1]
    spec = FREQUENCIES[frequency]
    stations, dates = load_frequency_panel(frequency)
    station_lookup = {station["station_id"]: i for i, station in enumerate(stations)}
    if station_id not in station_lookup:
        raise ValueError("The selected station is not present in the selected frequency panel.")

    if frequency == "daily":
        future_dates = pd.date_range(
            dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
    elif frequency == "weekly":
        future_dates = pd.date_range(
            dates[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D"
        )
    else:
        next_month = dates[-1] + pd.offsets.MonthBegin(1)
        future_dates = pd.date_range(next_month, periods=horizon, freq="MS")

    extended_dates = dates.append(future_dates)
    origin = len(dates)
    forecast_end = origin + horizon
    selected_index = station_lookup[station_id]
    selected = stations[selected_index]
    y = selected["y"]
    lookback, season = spec["lookback"], spec["season"]
    output_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, str]] = []

    def add_result(name: str, values: np.ndarray, note: str = "") -> None:
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(values) != horizon or not np.isfinite(values).all():
            raise ValueError(f"{name} did not return {horizon} finite forecasts.")
        # PM2.5 concentration cannot be negative; constrain only forward outputs.
        values = np.maximum(values, 0.0)
        for target_date, prediction in zip(future_dates, values):
            output_rows.append({
                "target_date": target_date,
                "model": name,
                "model_label": MODEL_LABELS[name],
                "forecast_pm25_ug_m3": float(prediction),
            })
        status_rows.append({"model": MODEL_LABELS[name], "status": "Ready", "detail": note})

    last_pred, seasonal_pred = recursive_baseline_predictions(y, horizon, season)
    add_result("SeasonalNaive", seasonal_pred, "Repeats the matching seasonal lag.")
    add_result("LastValueNaive", last_pred, "Repeats the latest eligible observation.")

    try:
        fitted, _, error = fit_sarimax(selected, origin, season)
        if fitted is None:
            raise RuntimeError(error or "SARIMAX could not be fitted.")
        sarimax_values = np.asarray(
            fitted.get_forecast(steps=horizon).predicted_mean, dtype=float
        )
        add_result("SARIMAX", sarimax_values, "Station-specific SARIMAX fitted to the full available history.")
    except Exception as exc:
        status_rows.append({
            "model": MODEL_LABELS["SARIMAX"], "status": "Unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        })

    scalers = training_scalers(stations, origin)
    ml_x, sequence_x, static_x, target_y, _ = build_global_training_samples(
        stations, dates, origin, lookback, frequency, scalers
    )
    mean, std = scalers[station_id]

    try:
        ml_model = train_global_ml(ml_x, target_y)
        history = [
            (i, float(value)) for i, value in enumerate(y) if np.isfinite(value)
        ]
        predictions: list[float] = []
        for t in range(origin, forecast_end):
            _, features = feature_arrays(
                history, t, extended_dates[t], selected_index, len(stations),
                mean, std, lookback, frequency,
            )
            value = float(ml_model.predict(features.reshape(1, -1))[0]) * std + mean
            predictions.append(value)
            history.append((t, value))
        add_result("HistGradientBoosting", np.asarray(predictions), "Global model trained across all stations in this frequency panel.")
    except Exception as exc:
        status_rows.append({
            "model": MODEL_LABELS["HistGradientBoosting"], "status": "Unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        })

    try:
        lstm_model = train_global_lstm(
            sequence_x, static_x, target_y, len(stations), lookback
        )
        history = [
            (i, float(value)) for i, value in enumerate(y) if np.isfinite(value)
        ]
        predictions = []
        for t in range(origin, forecast_end):
            sequence, features = feature_arrays(
                history, t, extended_dates[t], selected_index, len(stations),
                mean, std, lookback, frequency,
            )
            static_features = features[-(len(stations) + 2):]
            prediction_z = float(np.asarray(lstm_model(
                [
                    sequence.reshape(1, lookback, 2),
                    static_features.reshape(1, -1),
                ],
                training=False,
            ))[0, 0])
            value = prediction_z * std + mean
            predictions.append(value)
            history.append((t, value))
        add_result("LSTM_Global", np.asarray(predictions), "Global LSTM trained across all stations in this frequency panel.")
    except Exception as exc:
        status_rows.append({
            "model": MODEL_LABELS["LSTM_Global"], "status": "Unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        })

    return pd.DataFrame(output_rows), pd.DataFrame(status_rows)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_forecast(
    frequency_label: str,
    station_id: str,
    horizon: int,
    panel_signature: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_forecast(frequency_label, station_id, horizon, panel_signature)


def render_header() -> None:
    st.markdown('<div class="airpulse-kicker">India · CPCB CAAQM · PM2.5</div>', unsafe_allow_html=True)
    st.title("AirPulse India")
    st.markdown(
        '<div class="airpulse-subtitle">Explore air-quality histories, compare forecasting approaches, and generate station-level projections.</div>',
        unsafe_allow_html=True,
    )


def render_overview(all_panels: dict[str, pd.DataFrame]) -> None:
    st.subheader("National panel coverage")
    cards = st.columns(3)
    totals = {}
    for label, frame in all_panels.items():
        totals[label] = panel_overview(frame)
    for column, label in zip(cards, PANEL_FILES):
        info = totals[label]
        with column:
            st.metric(f"{label} stations", f"{info['stations']:,}")
            st.caption(
                f"{info['cities']} cities · {info['states']} states/UTs · "
                f"{info['eligible']:,} eligible target periods"
            )
            st.caption(
                f"History: {info['start']:%d %b %Y} – {info['end']:%d %b %Y}"
            )

    st.markdown("---")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Eligible target periods by frequency")
        coverage_rows = [
            {
                "Frequency": label,
                "Eligible": info["eligible"],
                "Ineligible": int(len(all_panels[label]) - info["eligible"]),
            }
            for label, info in totals.items()
        ]
        chart_frame = pd.DataFrame(coverage_rows).melt(
            id_vars="Frequency", var_name="Record status", value_name="Periods"
        )
        chart = px.bar(
            chart_frame, x="Frequency", y="Periods", color="Record status",
            barmode="stack", height=330,
        )
        chart.update_layout(margin={"l": 0, "r": 0, "t": 15, "b": 0}, legend_title="")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.subheader("How to read the panels")
        st.write(
            "Each frequency has its own eligible station set. A station can qualify "
            "for daily forecasting but not weekly or monthly forecasting. Blank or "
            "ineligible target periods are kept missing; they are not interpolated."
        )
        st.info(
            "Data are validated through 31 October 2026 for the frequency-specific "
            "forecast panels. Projections begin after the last available target period; "
            "they are not real-time monitor readings."
        )

    st.subheader("Station directory")
    directory = []
    for label, frame in all_panels.items():
        info = (
            frame.groupby(["station_id", "station_name", "city", "state"], as_index=False)
            .agg(eligible_periods=("pm25_mean_ug_m3", "count"))
        )
        info.insert(0, "Frequency", label)
        directory.append(info)
    directory_frame = pd.concat(directory, ignore_index=True)
    st.dataframe(
        directory_frame.rename(columns={
            "station_id": "Station ID", "station_name": "Monitoring station",
            "city": "City", "state": "State/UT", "eligible_periods": "Eligible periods",
        }),
        use_container_width=True, hide_index=True,
    )


def render_station_explorer(
    frequency_label: str,
    station_frame: pd.DataFrame,
    station_label: str,
) -> None:
    st.subheader(station_label)
    eligible = station_frame["pm25_mean_ug_m3"].dropna()
    if eligible.empty:
        st.warning("This station has no eligible target values in the selected panel.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible periods", f"{len(eligible):,}")
    c2.metric("Latest eligible PM2.5", f"{eligible.iloc[-1]:.1f} µg/m³")
    c3.metric("Median PM2.5", f"{eligible.median():.1f} µg/m³")
    c4.metric("Latest target date", f"{station_frame.loc[station_frame['pm25_mean_ug_m3'].notna(), 'period_start'].max():%d %b %Y}")

    st.plotly_chart(build_history_chart(station_frame, frequency_label), use_container_width=True)
    st.caption(
        "Gaps in the line indicate ineligible target periods. They have not been filled."
    )
    st.markdown("**Recent observations**")
    recent = station_frame.tail(20).copy()
    recent["period_start"] = recent["period_start"].dt.strftime("%d %b %Y")
    st.dataframe(
        recent[["period_start", "pm25_mean_ug_m3", "eligible"]].rename(columns={
            "period_start": "Period start",
            "pm25_mean_ug_m3": "PM2.5 (µg/m³)",
            "eligible": "Eligible",
        }),
        use_container_width=True, hide_index=True,
    )


def render_forecast_explorer(
    frequency_label: str,
    station_id: str,
    station_label: str,
    station_frame: pd.DataFrame,
    horizon: int,
    panel_signature: str,
) -> None:
    st.subheader("Future forecast")
    last_date = station_frame["period_start"].max()
    eligible = station_frame["pm25_mean_ug_m3"].dropna()
    if eligible.empty:
        st.warning("There is not enough eligible history to forecast this station.")
        return
    st.write(
        f"Selected station: **{station_label}**. The frequency panel ends on "
        f"**{last_date:%d %B %Y}**. Forecast horizon: **{horizon} {HORIZON_LIMITS[frequency_label][2]}**."
    )
    st.warning(
        "These are model-generated projections from the committed historical panel, "
        "not live CPCB readings or health advisories. Future weather, emissions, policy "
        "changes and local events are not model inputs."
    )
    generate = st.button("Generate / refresh forecast", type="primary", key="generate_forecast")
    if generate:
        cached_forecast.clear()
        with st.spinner("Training the selected-frequency panel models and generating recursive forecasts..."):
            try:
                forecast_frame, statuses = cached_forecast(
                    frequency_label, station_id, horizon, panel_signature
                )
                st.session_state["airpulse_forecast"] = {
                    "key": (frequency_label, station_id, horizon, panel_signature),
                    "forecast": forecast_frame,
                    "statuses": statuses,
                }
            except Exception as exc:
                st.error(f"Forecast generation failed: {type(exc).__name__}: {exc}")
                return

    result = st.session_state.get("airpulse_forecast")
    expected_key = (frequency_label, station_id, horizon, panel_signature)
    if not result or result.get("key") != expected_key:
        st.info("Select **Generate / refresh forecast** to train the models for this station and horizon.")
        return

    forecast_frame = result["forecast"]
    statuses = result["statuses"]
    if forecast_frame.empty:
        st.error("No model returned a complete forecast for this selection.")
        st.dataframe(statuses, use_container_width=True, hide_index=True)
        return

    status_col, detail_col = st.columns([1, 1.4])
    with status_col:
        st.markdown("**Model availability**")
        st.dataframe(statuses, use_container_width=True, hide_index=True)
    with detail_col:
        st.markdown("**Forecast path**")
        chart = px.line(
            forecast_frame, x="target_date", y="forecast_pm25_ug_m3",
            color="model_label", markers=True, height=350,
        )
        chart.update_layout(
            margin={"l": 0, "r": 0, "t": 15, "b": 0},
            xaxis_title="Forecast period",
            yaxis_title="PM2.5 (µg/m³)",
            legend_title="Model",
        )
        chart.update_yaxes(rangemode="tozero")
        st.plotly_chart(chart, use_container_width=True)

    st.markdown("**Forecast values**")
    wide = forecast_frame.pivot(
        index="target_date", columns="model_label", values="forecast_pm25_ug_m3"
    ).reset_index()
    wide["target_date"] = pd.to_datetime(wide["target_date"]).dt.strftime("%d %b %Y")
    st.dataframe(wide, use_container_width=True, hide_index=True)
    st.download_button(
        "Download forecast CSV",
        data=forecast_frame.to_csv(index=False).encode("utf-8"),
        file_name=f"airpulse_{frequency_label.lower()}_{station_id}_forecast.csv",
        mime="text/csv",
    )
    st.caption(
        "HistGradientBoosting and LSTM are global models trained on the selected "
        "frequency's full candidate panel; SARIMAX is fitted to the selected station. "
        "All models forecast recursively. These future projections are not part of "
        "the historical validation or final-test score."
    )


def render_model_evaluation(
    frequency_label: str,
    station_id: str,
    station_label: str,
) -> None:
    metric_summary = load_csv_report("forecast_metric_summary.csv")
    predictions = load_csv_report("forecast_predictions.csv")
    fold_details = load_csv_report("forecast_backtest_folds.csv")

    st.subheader("Statistical, machine-learning and deep-learning comparison")
    if metric_summary.empty or predictions.empty:
        st.info(
            "The benchmark has not published its output files yet. The app is ready; "
            "this page will populate automatically once the GitHub Actions benchmark "
            "completes and commits the reports."
        )
        st.markdown(
            "[View the benchmark workflow](https://github.com/nikhilrajesh24/AirPulseIndia/actions/workflows/model-benchmark.yml)"
        )
        return

    frequency = PANEL_FILES[frequency_label][1]
    selected = metric_summary.loc[metric_summary["frequency"] == frequency].copy()
    if selected.empty:
        st.warning("No benchmark results are available for this frequency.")
        return

    segment = st.radio(
        "Evaluation segment", ["validation", "final_test"], horizontal=True,
        format_func=lambda value: "Validation backtest" if value == "validation" else "Untouched final test",
    )
    metric_key = st.selectbox(
        "Primary metric",
        ["mae", "rmse", "wape_pct", "smape_pct", "mase", "r2"],
        format_func=lambda value: {
            "mae": "MAE (µg/m³)", "rmse": "RMSE (µg/m³)",
            "wape_pct": "WAPE (%)", "smape_pct": "sMAPE (%)",
            "mase": "MASE", "r2": "R² (supplementary)",
        }[value],
    )
    view = selected.loc[selected["segment"] == segment].copy()
    median_col = f"{metric_key}_median"
    lower_col, upper_col = f"{metric_key}_q25", f"{metric_key}_q75"
    if median_col not in view:
        st.error(f"The benchmark report does not contain {median_col}.")
        return
    view = view.dropna(subset=[median_col])
    if view.empty:
        st.warning("No finite metric values are available for this segment.")
        return
    view["Model"] = view["model"].map(MODEL_LABELS).fillna(view["model"])
    view["Error above median"] = (view[upper_col] - view[median_col]).clip(lower=0)
    view["Error below median"] = (view[median_col] - view[lower_col]).clip(lower=0)
    chart = px.bar(
        view, x="Model", y=median_col, error_y="Error above median",
        error_y_minus="Error below median", height=390,
        title="Median station-fold score with interquartile range",
    )
    chart.update_layout(
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
        xaxis_title="", yaxis_title=metric_key.upper(),
    )
    st.plotly_chart(chart, use_container_width=True)
    st.caption(
        "Each bar is the median across station-fold metric records. Whiskers show "
        "the 25th–75th percentile range. Compare models within the same frequency "
        "and evaluation segment."
    )
    display_cols = [
        "Model", median_col, lower_col, upper_col, "stations",
        "station_fold_rows", "scored_target_points",
    ]
    st.dataframe(
        view[display_cols].rename(columns={
            median_col: "Median", lower_col: "25th percentile",
            upper_col: "75th percentile", "stations": "Stations",
            "station_fold_rows": "Station-fold records",
            "scored_target_points": "Scored target points",
        }),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    st.subheader(f"Historical forecast trace · {station_label}")
    selected_predictions = predictions.loc[
        (predictions["frequency"] == frequency)
        & (predictions["station_id"].astype(str) == str(station_id))
        & (predictions["segment"] == segment)
    ].copy()
    if selected_predictions.empty:
        st.info("No historical predictions exist for this station and segment.")
        return
    selected_predictions["target_date"] = pd.to_datetime(selected_predictions["target_date"])
    folds = sorted(selected_predictions["fold"].dropna().astype(int).unique().tolist())
    selected_fold = st.selectbox(
        "Forecast fold", folds, index=0,
        format_func=lambda value: "Final test" if segment == "final_test" else f"Validation fold {value}",
    )
    trace = selected_predictions.loc[selected_predictions["fold"].astype(int) == selected_fold]
    chosen_models = st.multiselect(
        "Models to display",
        options=list(MODEL_LABELS),
        default=[m for m in MODEL_LABELS if m in trace["model"].unique()],
        format_func=lambda value: MODEL_LABELS[value],
    )
    fig = go.Figure()
    actual = trace[["target_date", "actual_pm25_ug_m3"]].drop_duplicates("target_date")
    fig.add_trace(go.Scatter(
        x=actual["target_date"], y=actual["actual_pm25_ug_m3"],
        name="Actual PM2.5", mode="lines", line={"width": 3, "color": "#202a44"},
    ))
    for model in chosen_models:
        series = trace.loc[trace["model"] == model].sort_values("target_date")
        if not series.empty:
            fig.add_trace(go.Scatter(
                x=series["target_date"], y=series["predicted_pm25_ug_m3"],
                name=MODEL_LABELS[model], mode="lines",
            ))
    fig.update_layout(
        height=420, margin={"l": 0, "r": 0, "t": 15, "b": 0},
        xaxis_title="Target date", yaxis_title="PM2.5 (µg/m³)",
        hovermode="x unified", legend_title="",
    )
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)

    if not fold_details.empty:
        fold_view = fold_details.loc[
            (fold_details["frequency"] == frequency)
            & (fold_details["station_id"].astype(str) == str(station_id))
            & (fold_details["segment"] == segment)
        ]
        if not fold_view.empty:
            st.markdown("**Fold diagnostics**")
            st.dataframe(fold_view, use_container_width=True, hide_index=True)


def render_methodology() -> None:
    st.subheader("Data, validation and limitations")
    st.markdown(
        """
        **Forecast target:** station-level PM2.5 concentration in µg/m³. Daily targets
        are calendar-day means; weekly targets are Monday–Sunday means; monthly targets
        are calendar-month means.

        **Data source:** India Air Quality Database, XKDR Forum, using the CPCB
        Continuous Ambient Air Quality Monitoring (CAAQM) network. The committed
        frequency panels passed station-specific raw timestamp, numeric-value,
        parameter identity, unit and completeness checks.

        **Candidate coverage:** daily 32 stations across 15 states/UTs; weekly 25
        stations across 12 states/UTs; monthly 23 stations across 11 states/UTs.
        These are independent frequency-specific candidate sets.

        **Models:** seasonal naive, last-value naive, station-specific SARIMAX,
        panel-global HistGradientBoosting and panel-global LSTM. SARIMAX is trained
        separately for each station. The ML and DL approaches learn pooled patterns
        across candidate stations within a frequency.

        **Historical validation:** expanding-window chronological backtesting. The
        first 65% of periods form the initial training history; the next 20% is split
        into five validation blocks; the final 15% is held out as an untouched test.
        Forecasts are recursive within each block. Scaling and model fitting use only
        information available at each forecast origin. Metrics are calculated on the
        same common eligible target dates for all five models in each station/fold.

        **Metrics:** MAE, RMSE, WAPE, sMAPE and MASE; R² is supplementary. Results
        should be compared within frequency, not by directly ranking daily against
        monthly error magnitudes.

        **Important limitations:** completeness and timestamp checks do not certify
        sensor calibration. The source publishes readings as received. The model
        inputs do not include weather, traffic, emissions, policy or event data.
        AirPulse India is an academic forecasting and model-comparison project, not
        a regulatory monitoring service or a source of health advice.
        """
    )
    st.markdown(
        """
        **Citation**

        Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum.
        [https://doi.org/10.5281/zenodo.24869180](https://doi.org/10.5281/zenodo.24869180)

        Underlying network: Central Pollution Control Board (CPCB), Continuous Ambient
        Air Quality Monitoring (CAAQM). Licence: [Creative Commons Attribution 4.0
        International](https://creativecommons.org/licenses/by/4.0/). AirPulse India
        aggregates and processes the source data and is not endorsed by XKDR or CPCB.
        """
    )
    st.markdown(
        "[Full validation protocol](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/MODEL_VALIDATION_PROTOCOL.md) · "
        "[Data-source notes](https://github.com/nikhilrajesh24/AirPulseIndia/blob/main/DATA_SOURCES.md)"
    )


def main() -> None:
    render_header()
    with st.sidebar:
        st.markdown("## AirPulse India")
        page = st.radio(
            "Workspace",
            ["Overview", "Station explorer", "Forecast explorer", "Model evaluation", "Data & methodology"],
        )
        st.markdown("---")
        frequency_label = st.selectbox("Forecast frequency", list(PANEL_FILES), index=0)

    try:
        panels = {label: load_panel(label) for label in PANEL_FILES}
    except Exception as exc:
        st.error(f"Unable to load the committed forecasting panels: {type(exc).__name__}: {exc}")
        st.stop()

    frame = panels[frequency_label]
    with st.sidebar:
        cities = sorted(frame["city"].dropna().unique().tolist())
        city = st.selectbox("City", cities)
        city_frame = frame.loc[frame["city"] == city]
        station_options = (
            city_frame[["station_id", "station_name"]]
            .drop_duplicates()
            .sort_values(["station_name", "station_id"])
        )
        station_ids = station_options["station_id"].astype(str).tolist()
        station_names = station_options["station_name"].astype(str).tolist()
        labels = {
            str(row.station_id): f"{row.station_name} · {row.station_id}"
            for row in station_options.itertuples(index=False)
        }
        station_id = st.selectbox(
            "Monitoring station", station_ids,
            format_func=lambda value: labels.get(str(value), str(value)),
        )
        station_label = labels.get(station_id, station_id)
        st.caption("The station list changes when the frequency or city changes.")

    station_frame = select_station(frame, station_id)
    info = panel_overview(frame)
    stat = (DATA_DIR / PANEL_FILES[frequency_label][0]).stat()
    panel_signature = f"{stat.st_size}:{stat.st_mtime_ns}"

    if page == "Overview":
        render_overview(panels)
    elif page == "Station explorer":
        render_station_explorer(frequency_label, station_frame, station_label)
    elif page == "Forecast explorer":
        default_horizon, max_horizon, unit = HORIZON_LIMITS[frequency_label]
        horizon = st.sidebar.slider(
            f"Horizon ({unit})", min_value=1, max_value=max_horizon,
            value=default_horizon,
        )
        render_forecast_explorer(
            frequency_label, station_id, station_label, station_frame,
            horizon, panel_signature,
        )
    elif page == "Model evaluation":
        render_model_evaluation(frequency_label, station_id, station_label)
    else:
        render_methodology()

    st.markdown("---")
    st.caption(
        f"AirPulse India · {frequency_label.lower()} panel · "
        f"{info['stations']} stations · data through {info['end']:%d %b %Y} · "
        "For research and demonstration only."
    )


if __name__ == "__main__":
    main()
