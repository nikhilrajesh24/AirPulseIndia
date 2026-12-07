from __future__ import annotations

import io
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

API_BASE = "https://airquality.xkdr.org"
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "validation_stations.json"
REPORTS_DIR = ROOT / "reports"
TIMEOUT_SECONDS = 90
EXTREME_PM25_THRESHOLD = 1000.0  # flag for review; never auto-delete source observations


def load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config.get("parameter") != "PM2.5":
        raise ValueError("This validator is designed specifically for PM2.5")
    if not config.get("stations"):
        raise ValueError("No stations are configured for hourly validation")
    return config


def audit_dates(config: dict[str, Any]) -> tuple[date, date]:
    start = date.fromisoformat(os.getenv("AUDIT_START", config["start"]))
    end = date.fromisoformat(os.getenv("AUDIT_END", config["end"]))
    if start > end:
        raise ValueError("AUDIT_START must not be later than AUDIT_END")
    return start, end


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("AQI_API_KEY is missing. Add it as a GitHub Actions repository secret.")
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/0.2 (hourly PM2.5 data validation)",
    })
    return session


def fetch_station_year(
    session: requests.Session,
    station: dict[str, str],
    year_start: date,
    year_end: date,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    params = {
        "station": station["station_id"],
        "source": "cpcb_caaqm",
        "parameter": "PM2.5",
        "start": year_start.isoformat(),
        "end": year_end.isoformat(),
        "agg": "raw",
        "format": "csv",
    }
    response = session.get(
        f"{API_BASE}/v1/measurements",
        params=params,
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    truncated = response.headers.get("X-Truncated", "false").lower() == "true"
    row_count_header = response.headers.get("X-Row-Count")
    if truncated:
        raise RuntimeError(
            f"{station['station_id']} {year_start.year}: API returned a truncated response"
        )
    if not response.text.strip():
        frame = pd.DataFrame(columns=[
            "station_id", "parameter_name", "unit", "collected_at", "value"
        ])
    else:
        frame = pd.read_csv(io.StringIO(response.text))

    required = {"station_id", "parameter_name", "collected_at", "value"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{station['station_id']} {year_start.year}: missing raw fields {sorted(missing)}; "
            f"received {list(frame.columns)}"
        )
    response_info = {
        "station_id": station["station_id"],
        "year": year_start.year,
        "http_status": response.status_code,
        "row_count_header": row_count_header,
        "parsed_rows": int(len(frame)),
        "truncated": truncated,
    }
    return frame, response_info


def fetch_all_readings(
    session: requests.Session,
    stations: list[dict[str, str]],
    start: date,
    end: date,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Fetch all selected stations in one raw query per year.

    The API supports repeatable station= parameters. Batching cuts the number
    of requests from station_count × year_count to year_count while preserving
    raw hourly observations and per-station validation.
    """
    station_ids = [station["station_id"] for station in stations]
    pieces_by_station: dict[str, list[pd.DataFrame]] = {
        station_id: [] for station_id in station_ids
    }
    request_log: list[dict[str, Any]] = []

    for year in range(start.year, end.year + 1):
        year_start = max(start, date(year, 1, 1))
        year_end = min(end, date(year, 12, 31))
        params = [( "station", station_id) for station_id in station_ids]
        params.extend([
            ("source", "cpcb_caaqm"),
            ("parameter", "PM2.5"),
            ("start", year_start.isoformat()),
            ("end", year_end.isoformat()),
            ("agg", "raw"),
            ("format", "csv"),
        ])
        response = session.get(
            f"{API_BASE}/v1/measurements",
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        truncated = response.headers.get("X-Truncated", "false").lower() == "true"
        if truncated:
            raise RuntimeError(
                f"{year}: API returned a truncated multi-station response. "
                "Split the station panel into smaller batches."
            )
        if not response.text.strip():
            frame = pd.DataFrame(columns=[
                "station_id", "parameter_name", "unit", "collected_at", "value"
            ])
        else:
            frame = pd.read_csv(io.StringIO(response.text))
        required = {"station_id", "parameter_name", "unit", "collected_at", "value"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{year}: missing raw fields {sorted(missing)}; "
                f"received {list(frame.columns)}"
            )
        frame["station_id"] = frame["station_id"].astype(str)
        unexpected_ids = sorted(set(frame["station_id"]) - set(station_ids))
        if unexpected_ids:
            raise ValueError(f"{year}: API returned unrequested station IDs: {unexpected_ids}")
        for station_id, group in frame.groupby("station_id", sort=False):
            pieces_by_station[str(station_id)].append(group.reset_index(drop=True))
        request_info = {
            "year": year,
            "stations_requested": len(station_ids),
            "stations_returned": int(frame["station_id"].nunique()),
            "http_status": response.status_code,
            "row_count_header": response.headers.get("X-Row-Count"),
            "parsed_rows": int(len(frame)),
            "truncated": truncated,
        }
        request_log.append(request_info)
        print(
            f"Fetched {year}: {len(frame):,} raw rows across "
            f"{frame['station_id'].nunique()} of {len(station_ids)} stations",
            flush=True,
        )

    readings: dict[str, pd.DataFrame] = {}
    for station_id, pieces in pieces_by_station.items():
        readings[station_id] = (
            pd.concat(pieces, ignore_index=True)
            if pieces else pd.DataFrame(columns=[
                "station_id", "parameter_name", "unit", "collected_at", "value"
            ])
        )
    return readings, request_log

def _expected_index(start: date, end: date) -> pd.DatetimeIndex:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(hours=23)
    return pd.date_range(start=start_ts, end=end_ts, freq="h")


def _coverage_band(rate: float, months_80: int, expected_months: int) -> str:
    strong_months_required = math.ceil((10 / 12) * expected_months)
    usable_months_required = math.ceil((9 / 12) * expected_months)
    if rate >= 0.80 and months_80 >= strong_months_required:
        return "strong"
    if rate >= 0.65:
        return "usable"
    return "weak"


def analyse_station(
    station: dict[str, str],
    raw: pd.DataFrame,
    start: date,
    end: date,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected = _expected_index(start, end)
    data = raw.copy()
    if data.empty:
        data = pd.DataFrame(columns=[
            "station_id", "parameter_name", "unit", "collected_at", "value"
        ])

    data["station_id"] = data.get("station_id", pd.Series(dtype=str)).astype(str)
    data["parameter_name"] = data.get("parameter_name", pd.Series(dtype=str)).astype(str)
    data["collected_at"] = pd.to_datetime(data.get("collected_at"), errors="coerce")
    data["value"] = pd.to_numeric(data.get("value"), errors="coerce")

    wrong_station_rows = int((data["station_id"] != station["station_id"]).sum())
    wrong_parameter_rows = int((data["parameter_name"].str.upper() != "PM2.5").sum())
    total_rows = int(len(data))
    bad_timestamp_rows = int(data["collected_at"].isna().sum())
    bad_value_rows = int(data["value"].isna().sum())
    infinite_value_rows = int(np.isinf(data["value"].to_numpy(dtype=float, na_value=np.nan)).sum())

    timestamp_valid = data["collected_at"].notna()
    inside_period = (
        timestamp_valid
        & (data["collected_at"] >= expected[0])
        & (data["collected_at"] <= expected[-1])
    )
    timestamp = data.loc[inside_period, "collected_at"]
    off_hour_mask = (
        (timestamp.dt.minute != 0)
        | (timestamp.dt.second != 0)
        | (timestamp.dt.microsecond != 0)
    )
    off_hour_rows = int(off_hour_mask.sum())

    in_period = data.loc[inside_period].copy()
    counts_by_timestamp = in_period.dropna(subset=["collected_at"]).groupby("collected_at").size()
    duplicate_groups = int((counts_by_timestamp > 1).sum())
    duplicate_excess_rows = int((counts_by_timestamp - 1).clip(lower=0).sum())
    conflicting_duplicate_groups = 0
    if not in_period.empty:
        distinct_values = in_period.groupby("collected_at")["value"].nunique(dropna=True)
        conflicting_duplicate_groups = int((distinct_values > 1).sum())

    negative_rows = int((data["value"] < 0).sum())
    zero_rows = int((data["value"] == 0).sum())
    extreme_rows = int((data["value"] > EXTREME_PM25_THRESHOLD).sum())
    high_rows = int((data["value"] > 500).sum())

    # A timestamp counts as an observation only when it is on the hour and
    # carries a finite, non-negative numeric value. Duplicates count once.
    usable_rows = in_period[
        in_period["value"].notna()
        & np.isfinite(in_period["value"])
        & (in_period["value"] >= 0)
        & (in_period["collected_at"].dt.minute == 0)
        & (in_period["collected_at"].dt.second == 0)
        & (in_period["collected_at"].dt.microsecond == 0)
    ]
    observed_index = pd.DatetimeIndex(usable_rows["collected_at"].drop_duplicates()).sort_values()
    expected_set = set(expected)
    observed_in_expected = observed_index.intersection(expected)
    unique_valid_hours = int(len(observed_in_expected))
    missing_index = expected.difference(observed_in_expected)

    # Maximum run of consecutive missing hours across the full expected grid.
    missing_mask = pd.Series(expected.isin(missing_index), index=expected)
    run_ids = missing_mask.ne(missing_mask.shift()).cumsum()
    missing_runs = missing_mask[missing_mask].groupby(run_ids[missing_mask]).size()
    max_consecutive_missing_hours = int(missing_runs.max()) if not missing_runs.empty else 0

    if len(observed_in_expected) >= 2:
        intervals = observed_in_expected.to_series().diff().dropna()
        max_interval_hours = float(intervals.max() / pd.Timedelta(hours=1))
        gaps = intervals[intervals > pd.Timedelta(hours=1)]
        gaps_over_6h = int((gaps > pd.Timedelta(hours=6)).sum())
        gaps_over_24h = int((gaps > pd.Timedelta(hours=24)).sum())
        gaps_over_7d = int((gaps > pd.Timedelta(days=7)).sum())
    else:
        max_interval_hours = float("nan")
        gaps_over_6h = gaps_over_24h = gaps_over_7d = 0

    expected_hours = len(expected)
    coverage = unique_valid_hours / expected_hours if expected_hours else 0.0
    monthly_rows: list[dict[str, Any]] = []
    monthly_pass_count = 0
    monthly_expected_count = 0
    for period in pd.period_range(start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M"):
        month_start = max(start, period.start_time.date())
        month_end = min(end, period.end_time.date())
        month_index = _expected_index(month_start, month_end)
        month_observed = observed_in_expected.intersection(month_index)
        month_rate = len(month_observed) / len(month_index)
        monthly_expected_count += 1
        monthly_pass_count += int(month_rate >= 0.80)
        monthly_rows.append({
            "station_id": station["station_id"],
            "station_name": station["station_name"],
            "city": station["city"],
            "state": station["state"],
            "month": str(period),
            "expected_hours": len(month_index),
            "unique_valid_hours": int(len(month_observed)),
            "coverage_pct": round(month_rate * 100, 2),
            "months_meeting_80pct": int(month_rate >= 0.80),
        })

    annual_rows = []
    year_pass = True
    for year in range(start.year, end.year + 1):
        year_start = max(start, date(year, 1, 1))
        year_end = min(end, date(year, 12, 31))
        year_index = _expected_index(year_start, year_end)
        year_observed = observed_in_expected.intersection(year_index)
        year_rate = len(year_observed) / len(year_index)
        months_in_year = len(pd.period_range(
            start=year_start.isoformat()[:7], end=year_end.isoformat()[:7], freq="M"
        ))
        year_months = [
            row for row in monthly_rows
            if row["month"].startswith(str(year))
        ]
        months_at_80 = sum(row["coverage_pct"] >= 80 for row in year_months)
        required_months = math.ceil((10 / 12) * months_in_year)
        annual_pass = year_rate >= 0.80 and months_at_80 >= required_months
        year_pass = year_pass and annual_pass
        annual_rows.append({
            "station_id": station["station_id"],
            "year": year,
            "expected_hours": len(year_index),
            "unique_valid_hours": int(len(year_observed)),
            "coverage_pct": round(year_rate * 100, 2),
            "months_at_least_80pct": months_at_80,
            "required_months_at_least_80pct": required_months,
            "year_pass": bool(annual_pass),
        })

    overall_band = _coverage_band(coverage, monthly_pass_count, monthly_expected_count)
    duplicate_pass = duplicate_excess_rows == 0
    timestamp_pass = bad_timestamp_rows == 0 and off_hour_rows == 0
    value_pass = bad_value_rows == 0 and infinite_value_rows == 0 and negative_rows == 0
    gap_pass = max_consecutive_missing_hours <= 72
    strict_pass = (
        year_pass and duplicate_pass and timestamp_pass and value_pass
        and gap_pass and wrong_station_rows == 0 and wrong_parameter_rows == 0
    )

    # Daily target check: a day is eligible only with at least 18 distinct,
    # valid hourly readings. Duplicate timestamps are excluded from daily means.
    duplicated_times = set(counts_by_timestamp[counts_by_timestamp > 1].index)
    daily_source = usable_rows[~usable_rows["collected_at"].isin(duplicated_times)].copy()
    daily_source["date"] = daily_source["collected_at"].dt.floor("D")
    daily_stats = (
        daily_source.groupby("date")["value"]
        .agg(hours_observed="count", pm25_daily_mean_ug_m3="mean")
        .reset_index()
    )
    expected_dates = pd.date_range(start=start.isoformat(), end=end.isoformat(), freq="D")
    daily_panel = pd.DataFrame({"date": expected_dates})
    daily_panel = daily_panel.merge(daily_stats, on="date", how="left")
    daily_panel["hours_observed"] = daily_panel["hours_observed"].fillna(0).astype(int)
    daily_panel["eligible_for_forecasting"] = daily_panel["hours_observed"] >= 18
    daily_panel.loc[
        ~daily_panel["eligible_for_forecasting"], "pm25_daily_mean_ug_m3"
    ] = np.nan

    daily_missing = ~daily_panel["eligible_for_forecasting"]
    daily_run_ids = daily_missing.ne(daily_missing.shift()).cumsum()
    daily_missing_runs = daily_missing[daily_missing].groupby(
        daily_run_ids[daily_missing]
    ).size()
    max_consecutive_missing_days = (
        int(daily_missing_runs.max()) if not daily_missing_runs.empty else 0
    )
    daily_year_rates = []
    daily_year_pass = True
    for year in range(start.year, end.year + 1):
        year_start = max(start, date(year, 1, 1))
        year_end = min(end, date(year, 12, 31))
        year_days = daily_panel[
            (daily_panel["date"] >= pd.Timestamp(year_start))
            & (daily_panel["date"] <= pd.Timestamp(year_end))
        ]
        year_rate = (
            float(year_days["eligible_for_forecasting"].mean())
            if len(year_days) else 0.0
        )
        daily_year_rates.append(year_rate)
        daily_year_pass = daily_year_pass and year_rate >= 0.90
    daily_coverage = float(daily_panel["eligible_for_forecasting"].mean())
    daily_gap_pass = max_consecutive_missing_days <= 7
    daily_strict_pass = (
        daily_year_pass and daily_gap_pass and duplicate_pass
        and timestamp_pass and value_pass
        and wrong_station_rows == 0 and wrong_parameter_rows == 0
    )

    station_daily_panel = daily_panel.copy()
    station_daily_panel.insert(0, "station_id", station["station_id"])
    station_daily_panel.insert(1, "station_name", station["station_name"])
    station_daily_panel.insert(2, "city", station["city"])
    station_daily_panel.insert(3, "state", station["state"])
    station_daily_panel["hours_expected"] = 24
    station_daily_panel["daily_hour_coverage_pct"] = (
        station_daily_panel["hours_observed"] / 24 * 100
    ).round(2)
    station_daily_panel["date"] = station_daily_panel["date"].dt.strftime("%Y-%m-%d")
    station_daily_panel["pm25_daily_mean_ug_m3"] = (
        station_daily_panel["pm25_daily_mean_ug_m3"].round(3)
    )

    summary = {
        "station_id": station["station_id"],
        "station_name": station["station_name"],
        "city": station["city"],
        "state": station["state"],
        "audit_start": start.isoformat(),
        "audit_end": end.isoformat(),
        "total_raw_rows": total_rows,
        "expected_hours": expected_hours,
        "unique_valid_hourly_timestamps": unique_valid_hours,
        "missing_hours": int(expected_hours - unique_valid_hours),
        "hourly_coverage_pct": round(coverage * 100, 2),
        "monthly_coverage_months_at_least_80pct": monthly_pass_count,
        "months_in_audit_window": monthly_expected_count,
        "pooled_coverage_band": overall_band,
        "yearly_coverage_pass": bool(year_pass),
        "annual_coverage_min_pct": min(
            (row["coverage_pct"] for row in annual_rows), default=0
        ),
        "duplicate_timestamp_groups": duplicate_groups,
        "duplicate_excess_rows": duplicate_excess_rows,
        "conflicting_duplicate_groups": conflicting_duplicate_groups,
        "off_hour_timestamp_rows": off_hour_rows,
        "unparseable_timestamp_rows": bad_timestamp_rows,
        "missing_or_non_numeric_value_rows": bad_value_rows,
        "infinite_value_rows": infinite_value_rows,
        "negative_value_rows": negative_rows,
        "zero_value_rows": zero_rows,
        "zero_value_pct": round(zero_rows / total_rows * 100, 3) if total_rows else 0.0,
        "values_over_500": high_rows,
        "values_over_1000": extreme_rows,
        "max_consecutive_missing_hours": max_consecutive_missing_hours,
        "max_observed_interval_hours": (
            round(max_interval_hours, 2) if math.isfinite(max_interval_hours) else None
        ),
        "gaps_over_6h": gaps_over_6h,
        "gaps_over_24h": gaps_over_24h,
        "gaps_over_7d": gaps_over_7d,
        "wrong_station_rows": wrong_station_rows,
        "wrong_parameter_rows": wrong_parameter_rows,
        "duplicate_check": "pass" if duplicate_pass else "fail",
        "timestamp_check": "pass" if timestamp_pass else "fail",
        "value_check": "pass" if value_pass else "fail",
        "gap_check": "pass" if gap_pass else "review",
        "hourly_validation_status": "PASS" if strict_pass else "REVIEW",
        "daily_hours_required_per_day": 18,
        "eligible_daily_means": int(station_daily_panel["eligible_for_forecasting"].sum()),
        "expected_days": int(len(station_daily_panel)),
        "daily_series_coverage_pct": round(daily_coverage * 100, 2),
        "daily_minimum_annual_coverage_pct": round(min(daily_year_rates) * 100, 2) if daily_year_rates else 0.0,
        "daily_max_consecutive_missing_days": max_consecutive_missing_days,
        "daily_yearly_coverage_pass": bool(daily_year_pass),
        "daily_gap_check": "pass" if daily_gap_pass else "review",
        "daily_validation_status": "PASS" if daily_strict_pass else "REVIEW",
    }
    return summary, monthly_rows + annual_rows, station_daily_panel.to_dict("records")


def write_outputs(
    summaries: list[dict[str, Any]],
    detail_rows: list[dict[str, Any]],
    config: dict[str, Any],
    start: date,
    end: date,
    request_log: list[dict[str, Any]],
    daily_panel: list[dict[str, Any]],
) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    summary_frame = pd.DataFrame(summaries)
    detail_frame = pd.DataFrame(detail_rows)
    daily_panel_frame = pd.DataFrame(daily_panel)
    daily_panel_frame.to_csv(ROOT / "data" / "daily_pm25_panel.csv", index=False)

    # This is the stable, no-upload data source the Streamlit app can read.
    # It includes only stations that passed the daily-series quality rules;
    # under-covered individual days remain present with a blank target value.
    app_ready_stations = summary_frame[
        summary_frame["daily_validation_status"] == "PASS"
    ].copy()
    app_ready_ids = set(app_ready_stations["station_id"])
    app_panel_frame = daily_panel_frame[
        daily_panel_frame["station_id"].isin(app_ready_ids)
    ].sort_values(["city", "station_id", "date"]).reset_index(drop=True)
    app_panel_frame.to_csv(ROOT / "data" / "daily_pm25_app_panel.csv", index=False)
    app_ready_stations[[
        "station_id", "station_name", "city", "state", "hourly_coverage_pct",
        "daily_series_coverage_pct", "daily_minimum_annual_coverage_pct",
        "daily_max_consecutive_missing_days",
    ]].to_csv(REPORTS_DIR / "app_ready_stations.csv", index=False)

    summary_frame.to_csv(REPORTS_DIR / "hourly_station_validation.csv", index=False)
    detail_frame.to_csv(REPORTS_DIR / "hourly_coverage_detail.csv", index=False)
    pd.DataFrame(request_log).to_csv(REPORTS_DIR / "hourly_api_request_log.csv", index=False)

    statuses = summary_frame["hourly_validation_status"].value_counts().to_dict()
    daily_statuses = summary_frame["daily_validation_status"].value_counts().to_dict()
    city_summary = (
        summary_frame.groupby(["city", "state"], as_index=False)
        .agg(
            stations_tested=("station_id", "nunique"),
            stations_passed=("hourly_validation_status", lambda s: int((s == "PASS").sum())),
            mean_hourly_coverage_pct=("hourly_coverage_pct", "mean"),
            minimum_annual_coverage_pct=("annual_coverage_min_pct", "min"),
            max_consecutive_missing_hours=("max_consecutive_missing_hours", "max"),
            daily_stations_passed=("daily_validation_status", lambda s: int((s == "PASS").sum())),
            mean_daily_series_coverage_pct=("daily_series_coverage_pct", "mean"),
            max_consecutive_missing_days=("daily_max_consecutive_missing_days", "max"),
        )
        .sort_values(["stations_passed", "mean_hourly_coverage_pct"], ascending=False)
    )
    city_summary.to_csv(REPORTS_DIR / "hourly_city_summary.csv", index=False)

    summary = {
        "source": config["source"],
        "network": config["network"],
        "parameter": config["parameter"],
        "audit_start": start.isoformat(),
        "audit_end": end.isoformat(),
        "station_count": len(summaries),
        "cities": sorted({station["city"] for station in config["stations"]}),
        "states": sorted({station["state"] for station in config["stations"]}),
        "validation_statuses": {str(k): int(v) for k, v in statuses.items()},
        "daily_validation_statuses": {str(k): int(v) for k, v in daily_statuses.items()},
        "stations_meeting_daily_validation": int((summary_frame["daily_validation_status"] == "PASS").sum()),
        "daily_hours_required_per_day": 18,
        "daily_validation_rules": "Each year >=90% of days have >=18 valid hourly readings; no run of missing/ineligible days >7; no duplicates, off-hour timestamps, invalid/negative values or wrong station/parameter rows.",
        "stations_meeting_yearly_coverage_rule": int(summary_frame["yearly_coverage_pass"].sum()),
        "stations_with_zero_duplicate_rows": int((summary_frame["duplicate_excess_rows"] == 0).sum()),
        "stations_with_no_off_hour_timestamps": int((summary_frame["off_hour_timestamp_rows"] == 0).sum()),
        "stations_with_no_negative_values": int((summary_frame["negative_value_rows"] == 0).sum()),
        "max_consecutive_missing_hours_over_all_stations": int(
            summary_frame["max_consecutive_missing_hours"].max()
        ),
        "api_requests": len(request_log),
        "api_truncated_responses": sum(bool(x["truncated"]) for x in request_log),
        "daily_panel_path": "data/daily_pm25_panel.csv",
        "daily_panel_rows": int(len(daily_panel_frame)),
        "daily_panel_eligible_rows": int(daily_panel_frame["eligible_for_forecasting"].sum()),
        "streamlit_panel_path": "data/daily_pm25_app_panel.csv",
        "streamlit_panel_rows": int(len(app_panel_frame)),
        "streamlit_ready_stations": int(app_ready_stations["station_id"].nunique()),
        "streamlit_ready_cities": sorted(app_ready_stations["city"].unique().tolist()),
        "streamlit_ready_states": sorted(app_ready_stations["state"].unique().tolist()),
        "caveat": (
            "The API reports raw source readings without calibration, gap filling or outlier removal. "
            "This validation checks timestamp structure, duplicates, missingness and suspicious values; "
            "it cannot independently establish sensor calibration or measurement accuracy."
        ),
    }
    (REPORTS_DIR / "hourly_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    md = f"""# AirPulseIndia — raw hourly PM2.5 validation

**Audit period:** {start.isoformat()} to {end.isoformat()}  
**Stations tested:** {len(summaries)} across {len(summary['cities'])} cities and {len(summary['states'])} states/UTs  
**Hourly API requests:** {len(request_log)}  
**Hourly validation results:** {json.dumps(summary['validation_statuses'], sort_keys=True)}  
**Daily-series validation results:** {json.dumps(summary['daily_validation_statuses'], sort_keys=True)}  
**Daily means:** eligible only when at least 18 of 24 hourly readings are present.  
**Streamlit-ready panel:** {len(app_ready_ids)} stations, {app_ready_stations['city'].nunique()} cities, {app_ready_stations['state'].nunique()} states/UTs.

The app-ready panel is `data/daily_pm25_app_panel.csv`. It contains only stations passing the daily-series rules, with ineligible individual days retained as blank values.

## Station results

{summary_frame.to_string(index=False)}

## City summary

{city_summary.to_string(index=False)}

## Strict hourly PASS criteria

- Each calendar year in the audit window has >=80% unique valid hourly timestamps.
- Each year has >=80% coverage in at least ceil(10/12 × months-in-that-year) months.
- No duplicate timestamps, off-hour timestamps, invalid/negative values or wrong station/parameter rows.
- No run of consecutive missing hours longer than 72.

## Daily forecast-series PASS criteria

- A daily mean is retained only when at least 18 of 24 hourly readings are available.
- At least 90% of days in every calendar year meet that threshold.
- No run of consecutive missing/ineligible days longer than 7.
- No duplicate timestamps, off-hour timestamps, invalid/negative values or wrong station/parameter rows.

Values above 500 and 1,000 µg/m³ are flagged for review, not automatically removed. The generated daily panel leaves ineligible daily means blank; it never imputes them.

## Interpretation

Coverage uses unique, on-the-hour timestamps with finite, non-negative values divided by the full expected hourly grid. Duplicate rows do not inflate coverage. Missing periods are counted explicitly. CPCB timestamps are stored as naive India Standard Time (IST) and are not timezone-shifted.

Source: India Air Quality Database, XKDR Forum; underlying CPCB CAAQM network. CC BY 4.0. The source readings are preliminary and not independently calibrated or validated by XKDR.
"""
    (REPORTS_DIR / "hourly_validation_summary.md").write_text(md, encoding="utf-8")
    return summary


def run_validation() -> dict[str, Any]:
    config = load_config()
    start, end = audit_dates(config)
    session = make_session()
    readings, request_log = fetch_all_readings(
        session, config["stations"], start, end
    )
    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    daily_panel: list[dict[str, Any]] = []
    for station in config["stations"]:
        summary, rows, daily_rows = analyse_station(
            station, readings[station["station_id"]], start, end
        )
        summaries.append(summary)
        details.extend(rows)
        daily_panel.extend(daily_rows)

    result = write_outputs(
        summaries, details, config, start, end, request_log, daily_panel
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_validation()
