from __future__ import annotations

import io
import json
import math
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

API_BASE = "https://airquality.xkdr.org"
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"
TIMEOUT_SECONDS = 90
REQUIRED_RAW_COLUMNS = {"station_id", "parameter_name", "unit", "collected_at", "value"}


def load_config() -> dict[str, Any]:
    config = json.loads(
        (ROOT / "config" / "frequency_candidate_stations.json").read_text(encoding="utf-8")
    )
    if not config.get("stations"):
        raise ValueError("Frequency candidate station list is empty")
    return config


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("AQI_API_KEY is required; never commit the key.")
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/0.4 (raw timestamp validation for PM2.5 candidate stations)",
    })
    return session


def fetch_raw_candidates(
    session: requests.Session,
    stations: list[dict[str, Any]],
    end: date,
    batch_size: int,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    pieces: dict[str, list[pd.DataFrame]] = {s["station_id"]: [] for s in stations}
    request_log: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for station in stations:
        start = date.fromisoformat(station["history_start"])
        groups[start.isoformat()].append(station)

    for start_text, group in sorted(groups.items()):
        group_start = date.fromisoformat(start_text)
        for year in range(group_start.year, end.year + 1):
            year_start = max(group_start, date(year, 1, 1))
            year_end = min(end, date(year, 12, 31))
            if year_start > year_end:
                continue
            active = [
                station for station in group
                if date.fromisoformat(station["history_start"]) <= year_end
            ]
            for offset in range(0, len(active), batch_size):
                batch = active[offset:offset + batch_size]
                ids = [station["station_id"] for station in batch]
                params: list[tuple[str, str]] = [("station", station_id) for station_id in ids]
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
                        f"Truncated raw response for {year_start} to {year_end}, stations {ids}. "
                        "Reduce config batch_size before retrying."
                    )
                if response.text.strip():
                    frame = pd.read_csv(io.StringIO(response.text))
                else:
                    frame = pd.DataFrame(columns=sorted(REQUIRED_RAW_COLUMNS))
                missing = REQUIRED_RAW_COLUMNS.difference(frame.columns)
                if missing:
                    raise ValueError(
                        f"Raw API response missing {sorted(missing)}; got {list(frame.columns)}"
                    )
                frame["station_id"] = frame["station_id"].astype(str).str.strip()
                unexpected = set(frame["station_id"]) - set(ids)
                if unexpected:
                    raise ValueError(f"API returned unexpected station IDs: {sorted(unexpected)}")
                for station_id, part in frame.groupby("station_id", sort=False):
                    pieces[str(station_id)].append(part.reset_index(drop=True))
                request_log.append({
                    "period_start": year_start.isoformat(),
                    "period_end": year_end.isoformat(),
                    "stations_requested": len(ids),
                    "stations_returned": int(frame["station_id"].nunique()),
                    "rows_returned": int(len(frame)),
                    "http_status": response.status_code,
                    "row_count_header": response.headers.get("X-Row-Count"),
                    "truncated": truncated,
                })
                print(
                    f"Raw {year_start} to {year_end}: {len(frame):,} rows, "
                    f"{frame['station_id'].nunique()}/{len(ids)} stations",
                    flush=True,
                )

    readings: dict[str, pd.DataFrame] = {}
    for station_id, station_pieces in pieces.items():
        readings[station_id] = (
            pd.concat(station_pieces, ignore_index=True)
            if station_pieces else pd.DataFrame(columns=sorted(REQUIRED_RAW_COLUMNS))
        )
    return readings, request_log


def longest_false_run(values: list[bool]) -> int:
    longest = current = 0
    for value in values:
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def _expected_daily_frame(
    valid_hourly: pd.DataFrame, start: date, end: date
) -> pd.DataFrame:
    dates = pd.date_range(start=start, end=end, freq="D")
    if valid_hourly.empty:
        stats = pd.DataFrame(columns=["date", "hours_observed", "pm25_mean"])
    else:
        hourly = valid_hourly.copy()
        hourly["date"] = hourly["collected_at"].dt.normalize()
        stats = (
            hourly.groupby("date", as_index=False)
            .agg(hours_observed=("value", "count"), pm25_mean=("value", "mean"))
        )
    result = pd.DataFrame({"date": dates}).merge(stats, on="date", how="left")
    result["hours_observed"] = result["hours_observed"].fillna(0).astype(int)
    result["eligible"] = (result["hours_observed"] >= 18) & result["pm25_mean"].notna()
    result.loc[~result["eligible"], "pm25_mean"] = np.nan
    return result


def _annual_minimum_coverage(
    panel: pd.DataFrame, date_col: str, eligible_col: str, start: date, end: date
) -> float:
    rates: list[float] = []
    for year in range(start.year, end.year + 1):
        lo = pd.Timestamp(max(start, date(year, 1, 1)))
        hi = pd.Timestamp(min(end, date(year, 12, 31)))
        yearly = panel[(panel[date_col] >= lo) & (panel[date_col] <= hi)]
        if not yearly.empty:
            rates.append(float(yearly[eligible_col].mean()))
    return min(rates) if rates else 0.0


def build_frequency_panel(
    valid_hourly: pd.DataFrame,
    station: dict[str, Any],
    assignment: dict[str, str],
    end: date,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frequency = assignment["frequency"]
    start = date.fromisoformat(assignment["start"])
    daily = _expected_daily_frame(valid_hourly, start, end)
    if frequency == "daily":
        panel = daily.rename(columns={
            "date": "period_start",
            "pm25_mean": "pm25_mean_ug_m3",
            "hours_observed": "raw_hourly_observations",
        })
        eligible = panel["eligible"].tolist()
        required_min = 700
        annual_required = 0.90
        max_gap_allowed = 7

    elif frequency == "weekly":
        daily["week_start"] = daily["date"] - pd.to_timedelta(
            daily["date"].dt.weekday, unit="D"
        )
        first_week = pd.Timestamp(start) + pd.Timedelta(days=(7 - start.weekday()) % 7)
        last_week = pd.Timestamp(end) - pd.Timedelta(days=6)
        week_starts = (
            pd.date_range(first_week, last_week, freq="7D")
            if first_week <= last_week else pd.DatetimeIndex([])
        )
        weekly_source = daily.assign(
            eligible_days=daily["eligible"].astype(int),
            eligible_n=daily["hours_observed"].where(daily["eligible"], 0),
            weighted_value=(daily["pm25_mean"] * daily["hours_observed"]).where(
                daily["eligible"], 0
            ),
        )
        weekly_stats = weekly_source.groupby("week_start", as_index=False).agg(
            eligible_days=("eligible_days", "sum"),
            raw_hourly_observations=("eligible_n", "sum"),
            weighted_value=("weighted_value", "sum"),
        )
        panel = pd.DataFrame({"period_start": week_starts}).merge(
            weekly_stats, left_on="period_start", right_on="week_start", how="left"
        )
        panel["eligible_days"] = panel["eligible_days"].fillna(0).astype(int)
        panel["raw_hourly_observations"] = panel["raw_hourly_observations"].fillna(0)
        panel["eligible"] = panel["eligible_days"] >= 5
        panel["pm25_mean_ug_m3"] = (
            panel["weighted_value"]
            / panel["raw_hourly_observations"].replace(0, np.nan)
        )
        panel.loc[~panel["eligible"], "pm25_mean_ug_m3"] = np.nan
        eligible = panel["eligible"].tolist()
        required_min = 104
        annual_required = 0.85
        max_gap_allowed = 2

    elif frequency == "monthly":
        daily["month"] = daily["date"].dt.to_period("M")
        monthly_stats = daily.assign(
            weighted_value=daily["pm25_mean"] * daily["hours_observed"]
        ).groupby("month", as_index=False).agg(
            raw_hourly_observations=("hours_observed", "sum"),
            weighted_value=("weighted_value", "sum"),
        )
        month_range = pd.period_range(
            start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M"
        )
        panel = pd.DataFrame({"month": month_range}).merge(
            monthly_stats, on="month", how="left"
        )
        panel["period_start"] = panel["month"].dt.to_timestamp()
        panel["expected_hours"] = panel["month"].apply(lambda p: p.days_in_month * 24)
        panel["raw_hourly_observations"] = panel["raw_hourly_observations"].fillna(0)
        panel["eligible"] = (
            panel["raw_hourly_observations"] >= 0.80 * panel["expected_hours"]
        )
        panel["pm25_mean_ug_m3"] = (
            panel["weighted_value"]
            / panel["raw_hourly_observations"].replace(0, np.nan)
        )
        panel.loc[~panel["eligible"], "pm25_mean_ug_m3"] = np.nan
        eligible = panel["eligible"].tolist()
        required_min = 60
        annual_required = 10 / 12
        max_gap_allowed = 2
    else:
        raise ValueError(f"Unknown frequency: {frequency}")

    coverage = float(panel["eligible"].mean()) if len(panel) else 0.0
    annual_min = _annual_minimum_coverage(
        panel, "period_start", "eligible", start, end
    )
    max_gap = longest_false_run(eligible)
    enough = int(sum(eligible)) >= required_min
    frequency_pass = (
        annual_min >= annual_required
        and max_gap <= max_gap_allowed
        and enough
    )

    panel.insert(0, "station_id", station["station_id"])
    panel.insert(1, "station_name", station["station_name"])
    panel.insert(2, "city", station["city"])
    panel.insert(3, "state", station["state"])
    panel.insert(4, "frequency", frequency)
    panel.insert(5, "window", assignment["window"])
    panel["period_start"] = pd.to_datetime(panel["period_start"]).dt.strftime("%Y-%m-%d")
    if "pm25_mean_ug_m3" not in panel.columns and "pm25_mean" in panel.columns:
        panel = panel.rename(columns={"pm25_mean": "pm25_mean_ug_m3"})

    result = {
        "station_id": station["station_id"],
        "station_name": station["station_name"],
        "city": station["city"],
        "state": station["state"],
        "frequency": frequency,
        "window": assignment["window"],
        "audit_start": start.isoformat(),
        "audit_end": end.isoformat(),
        "eligible_periods": int(sum(eligible)),
        "expected_periods": int(len(panel)),
        "coverage_pct": round(coverage * 100, 2),
        "minimum_annual_coverage_pct": round(annual_min * 100, 2),
        "max_consecutive_missing_periods": int(max_gap),
        "minimum_periods_required": required_min,
        "raw_frequency_screen_pass": bool(frequency_pass),
    }
    return result, panel


def analyse_raw_station(
    station: dict[str, Any], raw: pd.DataFrame, end: date
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, pd.DataFrame]]:
    data = raw.copy()
    if data.empty:
        data = pd.DataFrame(columns=sorted(REQUIRED_RAW_COLUMNS))
    data["station_id"] = data.get("station_id", pd.Series(dtype=str)).astype(str)
    data["parameter_name"] = data.get("parameter_name", pd.Series(dtype=str)).astype(str)
    data["unit"] = data.get("unit", pd.Series(dtype=str)).astype(str)
    data["collected_at"] = pd.to_datetime(data.get("collected_at"), errors="coerce")
    data["value"] = pd.to_numeric(data.get("value"), errors="coerce")

    start = date.fromisoformat(station["history_start"])
    total_rows = int(len(data))
    bad_timestamp = int(data["collected_at"].isna().sum())
    bad_value = int(data["value"].isna().sum())
    values = data["value"].to_numpy(dtype=float, na_value=np.nan)
    infinite = int(np.isinf(values).sum())
    negative = int((data["value"] < 0).sum())
    zero = int((data["value"] == 0).sum())
    high_500 = int((data["value"] > 500).sum())
    high_1000 = int((data["value"] > 1000).sum())
    wrong_station = int((data["station_id"] != station["station_id"]).sum())
    wrong_parameter = int((data["parameter_name"].str.upper() != "PM2.5").sum())

    unit_values = sorted(
        u for u in data["unit"].dropna().unique().tolist()
        if u and u.lower() not in {"nan", "none"}
    )
    unit_consistent = len(unit_values) <= 1

    period_end = pd.Timestamp(end) + pd.Timedelta(hours=23)
    in_period_mask = (
        data["collected_at"].notna()
        & (data["collected_at"] >= pd.Timestamp(start))
        & (data["collected_at"] <= period_end)
    )
    in_period = data.loc[in_period_mask].copy()
    off_hour = (
        (in_period["collected_at"].dt.minute != 0)
        | (in_period["collected_at"].dt.second != 0)
        | (in_period["collected_at"].dt.microsecond != 0)
    )
    off_hour_rows = int(off_hour.sum())
    duplicate_counts = in_period.groupby("collected_at").size()
    duplicate_groups = int((duplicate_counts > 1).sum())
    duplicate_excess = int((duplicate_counts - 1).clip(lower=0).sum())
    conflicting = 0
    if not in_period.empty:
        distinct = in_period.groupby("collected_at")["value"].nunique(dropna=True)
        conflicting = int((distinct > 1).sum())
    duplicate_timestamps = set(duplicate_counts[duplicate_counts > 1].index)

    valid_mask = (
        in_period["value"].notna()
        & np.isfinite(in_period["value"].to_numpy(dtype=float, na_value=np.nan))
        & (in_period["value"] >= 0)
        & (in_period["collected_at"].dt.minute == 0)
        & (in_period["collected_at"].dt.second == 0)
        & (in_period["collected_at"].dt.microsecond == 0)
        & (~in_period["collected_at"].isin(duplicate_timestamps))
        & (in_period["parameter_name"].str.upper() == "PM2.5")
    )
    valid = in_period.loc[valid_mask, ["collected_at", "value"]].copy()
    valid = valid.sort_values("collected_at").drop_duplicates("collected_at")

    expected = pd.date_range(
        start=pd.Timestamp(start),
        end=period_end,
        freq="h",
    )
    observed = pd.DatetimeIndex(valid["collected_at"]).intersection(expected)
    hourly_coverage = len(observed) / len(expected) if len(expected) else 0.0
    missing = expected.difference(observed)
    missing_mask = pd.Series(expected.isin(missing), index=expected)
    run_ids = missing_mask.ne(missing_mask.shift()).cumsum()
    missing_runs = missing_mask[missing_mask].groupby(run_ids[missing_mask]).size()
    max_missing_hours = int(missing_runs.max()) if not missing_runs.empty else 0

    # Check each selected frequency from raw timestamp records, not aggregate counts.
    frequency_results: list[dict[str, Any]] = []
    panels: dict[str, list[pd.DataFrame]] = {"daily": [], "weekly": [], "monthly": []}
    for assignment in station["assignments"]:
        metrics, panel = build_frequency_panel(valid, station, assignment, end)
        metrics["raw_quality_pass"] = bool(
            duplicate_excess == 0
            and off_hour_rows == 0
            and bad_timestamp == 0
            and bad_value == 0
            and infinite == 0
            and negative == 0
            and wrong_station == 0
            and wrong_parameter == 0
            and unit_consistent
        )
        metrics["final_candidate_pass"] = bool(
            metrics["raw_quality_pass"] and metrics["raw_frequency_screen_pass"]
        )
        frequency_results.append(metrics)
        panels[assignment["frequency"]].append(panel)

    station_summary = {
        "station_id": station["station_id"],
        "station_name": station["station_name"],
        "city": station["city"],
        "state": station["state"],
        "history_start": station["history_start"],
        "audit_end": end.isoformat(),
        "assignments": len(station["assignments"]),
        "raw_rows": total_rows,
        "valid_unique_hourly_timestamps": int(len(observed)),
        "raw_hourly_coverage_pct": round(hourly_coverage * 100, 2),
        "max_consecutive_missing_hours": max_missing_hours,
        "duplicate_timestamp_groups": duplicate_groups,
        "duplicate_excess_rows": duplicate_excess,
        "conflicting_duplicate_groups": conflicting,
        "off_hour_rows": off_hour_rows,
        "unparseable_timestamp_rows": bad_timestamp,
        "missing_or_non_numeric_value_rows": bad_value,
        "infinite_value_rows": infinite,
        "negative_value_rows": negative,
        "zero_value_rows": zero,
        "values_over_500": high_500,
        "values_over_1000": high_1000,
        "wrong_station_rows": wrong_station,
        "wrong_parameter_rows": wrong_parameter,
        "units_found": "|".join(unit_values),
        "unit_consistent": bool(unit_consistent),
        "raw_quality_pass": all(x["raw_quality_pass"] for x in frequency_results),
    }
    return station_summary, frequency_results, {
        key: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for key, parts in panels.items()
    }


def run_audit() -> dict[str, Any]:
    config = load_config()
    end = date.fromisoformat(config["audit_end"])
    session = make_session()
    readings, request_log = fetch_raw_candidates(
        session, config["stations"], end, int(config.get("batch_size", 12))
    )

    station_summaries = []
    frequency_summaries = []
    panel_parts = {"daily": [], "weekly": [], "monthly": []}
    for station in config["stations"]:
        station_summary, frequency_rows, panels = analyse_raw_station(
            station, readings[station["station_id"]], end
        )
        station_summaries.append(station_summary)
        frequency_summaries.extend(frequency_rows)
        for frequency, panel in panels.items():
            if not panel.empty:
                panel_parts[frequency].append(panel)

    station_frame = pd.DataFrame(station_summaries)
    frequency_frame = pd.DataFrame(frequency_summaries)
    station_frame.to_csv(REPORTS_DIR / "raw_candidate_station_validation.csv", index=False)
    frequency_frame.to_csv(REPORTS_DIR / "raw_candidate_frequency_validation.csv", index=False)
    pd.DataFrame(request_log).to_csv(REPORTS_DIR / "raw_candidate_api_request_log.csv", index=False)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    panel_counts = {}
    panel_passes = {}
    for frequency, parts in panel_parts.items():
        panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if not panel.empty:
            panel = panel.sort_values(["station_id", "period_start"]).reset_index(drop=True)
        panel.to_csv(DATA_DIR / f"raw_validated_{frequency}_candidate_panel.csv", index=False)
        panel_counts[frequency] = int(len(panel))
        panel_passes[frequency] = int(
            frequency_frame.loc[
                frequency_frame["frequency"] == frequency, "final_candidate_pass"
            ].sum()
        )

    summary = {
        "source": "India Air Quality Database, XKDR Forum",
        "network": "CPCB CAAQM only",
        "parameter": "PM2.5",
        "audit_end": end.isoformat(),
        "unique_candidate_stations": len(config["stations"]),
        "candidate_assignments": int(len(frequency_frame)),
        "api_requests": len(request_log),
        "api_rows_returned": int(sum(x["rows_returned"] for x in request_log)),
        "api_truncated_responses": int(sum(bool(x["truncated"]) for x in request_log)),
        "raw_quality_clean_stations": int(station_frame["raw_quality_pass"].sum()),
        "stations_with_duplicate_rows": int((station_frame["duplicate_excess_rows"] > 0).sum()),
        "stations_with_off_hour_rows": int((station_frame["off_hour_rows"] > 0).sum()),
        "stations_with_negative_values": int((station_frame["negative_value_rows"] > 0).sum()),
        "frequency_candidate_passes": panel_passes,
        "frequency_panel_rows": panel_counts,
        "limitations": [
            "Aggregate completeness is rechecked against raw observations, but this does not validate sensor calibration.",
            "Values above 500 and 1000 micrograms per cubic metre are reported for review and are not automatically deleted.",
            "The candidate panels include only the geographically balanced shortlists, not every aggregate-screen passer.",
            "All invalid or under-covered periods remain marked ineligible; no gap filling is performed.",
        ],
        "attribution": {
            "citation": "Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180",
            "underlying_network": "Central Pollution Control Board (CPCB), CAAQM",
            "license": "CC BY 4.0",
            "api_key": "Private AQI_API_KEY repository secret; not stored in code, reports or generated panels.",
        },
    }
    (REPORTS_DIR / "raw_candidate_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    md = f"""# Raw timestamp validation of balanced PM2.5 candidate panels

**Period end:** {end.isoformat()}  
**Unique candidate stations:** {len(config['stations'])}  
**Frequency-specific assignments:** {len(frequency_frame)}  
**Raw API requests:** {len(request_log)}  
**Raw rows retrieved:** {summary['api_rows_returned']:,}  
**Raw-quality-clean stations:** {summary['raw_quality_clean_stations']}

## Frequency candidates passing the raw recheck

{frequency_frame.groupby('frequency')['final_candidate_pass'].sum().to_string()}

## Station-level raw checks

{station_frame.to_string(index=False)}

## Frequency-specific validation checks

{frequency_frame.to_string(index=False)}

Duplicate timestamps, off-hour timestamps, invalid timestamps or values, negative values, wrong station/parameter rows and inconsistent units cause the corresponding station-frequency assignment to fail. Missing periods are assessed separately for each aggregation frequency. High PM2.5 readings are flagged, not automatically removed.

## Forecasting panel files

- \`data/raw_validated_daily_candidate_panel.csv\`
- \`data/raw_validated_weekly_candidate_panel.csv\`
- \`data/raw_validated_monthly_candidate_panel.csv\`

Each period includes an eligibility flag. Missing or ineligible periods remain blank; no interpolation or imputation is performed.

## Attribution

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180  
Underlying network: CPCB CAAQM. Licence: CC BY 4.0. The private API key is a credential, not a citation, and is excluded from source control and reports.
"""
    (REPORTS_DIR / "raw_candidate_validation_summary.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_audit()
