from __future__ import annotations

import io
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import sys

API_BASE = "https://airquality.xkdr.org"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.hourly_validation import analyse_station
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "config"
TIMEOUT_SECONDS = 90
AUDIT_END = date.fromisoformat(os.getenv("FREQUENCY_RAW_AUDIT_END", "2026-10-31"))
PANEL_WINDOWS = {
    ("daily", "3y"): date(2024, 1, 1),
    ("weekly", "5y"): date(2022, 1, 1),
    ("monthly", "7y"): date(2020, 1, 1),
}
MAX_STATIONS_PER_STATE = 3


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "AQI_API_KEY is required. Store it in the local environment or GitHub Actions secret; "
            "never commit or print the key."
        )
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/0.4 (frequency-specific raw timestamp audit)",
    })
    return session


def select_balanced_candidates(scores: pd.DataFrame) -> pd.DataFrame:
    """Select one station per city and at most three per state in each panel."""
    selected_rows: list[dict[str, Any]] = []
    for (frequency, window_name), start in PANEL_WINDOWS.items():
        subset = scores[
            (scores["frequency"].astype(str) == frequency)
            & (scores["window_name"].astype(str) == window_name)
            & scores["frequency_screen_pass"].astype(str).str.lower().isin(["true", "1"])
        ].copy()
        if subset.empty:
            continue
        subset["minimum_annual_coverage_pct"] = pd.to_numeric(
            subset["minimum_annual_coverage_pct"], errors="coerce"
        )
        subset["coverage_pct"] = pd.to_numeric(subset["coverage_pct"], errors="coerce")
        subset["max_consecutive_missing_periods"] = pd.to_numeric(
            subset["max_consecutive_missing_periods"], errors="coerce"
        )
        subset = subset.sort_values(
            ["minimum_annual_coverage_pct", "coverage_pct", "max_consecutive_missing_periods"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        used_cities: set[tuple[str, str]] = set()
        state_counts: dict[str, int] = defaultdict(int)
        for row in subset.to_dict("records"):
            city = str(row.get("city_name") or "").strip()
            state = str(row.get("state_name") or "").strip()
            if not city or not state:
                continue
            city_key = (state, city)
            if city_key in used_cities or state_counts[state] >= MAX_STATIONS_PER_STATE:
                continue
            used_cities.add(city_key)
            state_counts[state] += 1
            selected_rows.append({
                "station_id": str(row["station_id"]),
                "station_name": row.get("station_name"),
                "city": city,
                "state": state,
                "source": "cpcb_caaqm",
                "frequency": frequency,
                "window_name": window_name,
                "frequency_start": start.isoformat(),
                "frequency_end": AUDIT_END.isoformat(),
                "aggregate_coverage_pct": float(row["coverage_pct"]),
                "aggregate_minimum_annual_coverage_pct": float(
                    row["minimum_annual_coverage_pct"]
                ),
                "aggregate_max_missing_periods": int(
                    row["max_consecutive_missing_periods"]
                ),
            })
    selected = pd.DataFrame(selected_rows)
    if not selected_rows:
        raise ValueError("Balanced station selection returned no candidates")
    return selected.sort_values(
        ["frequency", "state", "city", "station_id"]
    ).reset_index(drop=True)


def consolidate_station_config(selected: pd.DataFrame) -> list[dict[str, Any]]:
    """Merge frequency memberships and use each station's earliest required start."""
    stations: dict[str, dict[str, Any]] = {}
    for row in selected.to_dict("records"):
        station_id = str(row["station_id"])
        stations.setdefault(station_id, {
            "station_id": station_id,
            "station_name": row["station_name"],
            "city": row["city"],
            "state": row["state"],
            "source": "cpcb_caaqm",
            "frequency_windows": {},
        })
        stations[station_id]["frequency_windows"][row["frequency"]] = {
            "window_name": row["window_name"],
            "start": row["frequency_start"],
            "end": row.get("frequency_end") or AUDIT_END.isoformat(),
        }
    for item in stations.values():
        item["raw_audit_start"] = min(
            date.fromisoformat(w["start"])
            for w in item["frequency_windows"].values()
        ).isoformat()
    return sorted(
        stations.values(),
        key=lambda x: (x["raw_audit_start"], x["state"], x["city"], x["station_id"]),
    )


def fetch_raw_by_start(
    session: requests.Session,
    stations: list[dict[str, Any]],
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Fetch all selected stations in batches sharing the same earliest start."""
    by_start: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for station in stations:
        by_start[station["raw_audit_start"]].append(station)

    pieces_by_station: dict[str, list[pd.DataFrame]] = {
        str(station["station_id"]): [] for station in stations
    }
    request_log: list[dict[str, Any]] = []

    for start_text, group in sorted(by_start.items()):
        group_start = date.fromisoformat(start_text)
        station_ids = [str(x["station_id"]) for x in group]
        for year in range(group_start.year, AUDIT_END.year + 1):
            year_start = max(group_start, date(year, 1, 1))
            year_end = min(AUDIT_END, date(year, 12, 31))
            params: list[tuple[str, str]] = [
                ("station", station_id) for station_id in station_ids
            ]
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
                    f"Raw response truncated for {year_start} to {year_end} "
                    f"({len(station_ids)} stations). Reduce batch size."
                )
            frame = (
                pd.read_csv(io.StringIO(response.text))
                if response.text.strip()
                else pd.DataFrame(columns=[
                    "station_id", "parameter_name", "unit", "collected_at", "value"
                ])
            )
            required = {"station_id", "parameter_name", "unit", "collected_at", "value"}
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"{year}: raw response is missing {sorted(missing)}")
            frame["station_id"] = frame["station_id"].astype(str)
            unexpected = sorted(set(frame["station_id"]) - set(station_ids))
            if unexpected:
                raise ValueError(f"{year}: API returned unrequested station IDs: {unexpected}")
            for station_id, part in frame.groupby("station_id", sort=False):
                pieces_by_station[str(station_id)].append(part.reset_index(drop=True))
            info = {
                "batch_start": start_text,
                "year_start": year_start.isoformat(),
                "year_end": year_end.isoformat(),
                "stations_requested": len(station_ids),
                "stations_returned": int(frame["station_id"].nunique()),
                "http_status": response.status_code,
                "row_count_header": response.headers.get("X-Row-Count"),
                "parsed_rows": int(len(frame)),
                "truncated": truncated,
            }
            request_log.append(info)
            print(
                f"Raw fetch {year_start} to {year_end}: {len(frame):,} rows "
                f"for {frame['station_id'].nunique()}/{len(station_ids)} stations",
                flush=True,
            )

    readings: dict[str, pd.DataFrame] = {}
    for station_id, parts in pieces_by_station.items():
        readings[station_id] = (
            pd.concat(parts, ignore_index=True)
            if parts else pd.DataFrame(columns=[
                "station_id", "parameter_name", "unit", "collected_at", "value"
            ])
        )
    return readings, request_log


def raw_integrity_pass(summary: dict[str, Any]) -> bool:
    return bool(
        summary["duplicate_excess_rows"] == 0
        and summary["off_hour_timestamp_rows"] == 0
        and summary["unparseable_timestamp_rows"] == 0
        and summary["missing_or_non_numeric_value_rows"] == 0
        and summary["infinite_value_rows"] == 0
        and summary["negative_value_rows"] == 0
        and summary["wrong_station_rows"] == 0
        and summary["wrong_parameter_rows"] == 0
    )


def build_frequency_panel(
    station: dict[str, Any],
    raw: pd.DataFrame,
    frequency: str,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Aggregate valid raw hourly observations; never impute missing periods."""
    columns = [
        "station_id", "station_name", "city", "state", "frequency",
        "period_start", "period_end", "pm25_mean_ug_m3",
        "hourly_observations", "expected_hourly_observations", "eligible",
    ]
    data = raw.copy()
    if data.empty:
        data = pd.DataFrame(columns=["collected_at", "value"])
    data["collected_at"] = pd.to_datetime(data.get("collected_at"), errors="coerce")
    data["value"] = pd.to_numeric(data.get("value"), errors="coerce")
    mask = (
        data["collected_at"].notna()
        & (data["collected_at"] >= pd.Timestamp(start))
        & (data["collected_at"] <= pd.Timestamp(end) + pd.Timedelta(hours=23))
        & data["value"].notna()
        & np.isfinite(data["value"].to_numpy(dtype=float, na_value=np.nan))
        & (data["value"] >= 0)
        & (data["collected_at"].dt.minute == 0)
        & (data["collected_at"].dt.second == 0)
        & (data["collected_at"].dt.microsecond == 0)
    )
    hourly = data.loc[mask, ["collected_at", "value"]].copy()
    hourly["date"] = hourly["collected_at"].dt.floor("D")
    daily_stats = hourly.groupby("date", as_index=False).agg(
        hourly_observations=("value", "count"),
        pm25_mean_ug_m3=("value", "mean"),
    )
    expected_dates = pd.date_range(start=start, end=end, freq="D")
    daily = pd.DataFrame({"period_start": expected_dates}).merge(
        daily_stats, left_on="period_start", right_on="date", how="left"
    ).drop(columns=["date"])
    daily["hourly_observations"] = daily["hourly_observations"].fillna(0).astype(int)
    daily["expected_hourly_observations"] = 24
    daily["eligible"] = daily["hourly_observations"] >= 18
    daily.loc[~daily["eligible"], "pm25_mean_ug_m3"] = np.nan

    if frequency == "daily":
        result = daily.copy()
        result["period_end"] = result["period_start"]
    elif frequency == "weekly":
        first_week = pd.Timestamp(start) + pd.Timedelta(
            days=(7 - pd.Timestamp(start).weekday()) % 7
        )
        last_week = pd.Timestamp(end) - pd.Timedelta(days=6)
        weeks = (
            pd.date_range(first_week, last_week, freq="7D")
            if first_week <= last_week else pd.DatetimeIndex([])
        )
        daily["week_start"] = daily["period_start"] - pd.to_timedelta(
            daily["period_start"].dt.weekday, unit="D"
        )
        valid_daily = daily[daily["eligible"]].copy()
        valid_daily["weighted_value"] = (
            valid_daily["pm25_mean_ug_m3"] * valid_daily["hourly_observations"]
        )
        weekly_stats = valid_daily.groupby("week_start", as_index=False).agg(
            eligible_days=("period_start", "count"),
            hourly_observations=("hourly_observations", "sum"),
            weighted_value=("weighted_value", "sum"),
        )
        result = pd.DataFrame({"period_start": weeks}).merge(
            weekly_stats, left_on="period_start", right_on="week_start", how="left"
        )
        result["eligible_days"] = result["eligible_days"].fillna(0).astype(int)
        result["hourly_observations"] = result["hourly_observations"].fillna(0).astype(int)
        result["pm25_mean_ug_m3"] = (
            result["weighted_value"] / result["hourly_observations"].replace(0, np.nan)
        )
        result["eligible"] = result["eligible_days"] >= 5
        result.loc[~result["eligible"], "pm25_mean_ug_m3"] = np.nan
        result["expected_hourly_observations"] = 168
        result["period_end"] = result["period_start"] + pd.Timedelta(days=6)
    elif frequency == "monthly":
        hourly["month"] = hourly["date"].dt.to_period("M")
        monthly_stats = hourly.groupby("month", as_index=False).agg(
            hourly_observations=("value", "count"),
            weighted_value=("value", "sum"),
        )
        months = pd.period_range(
            start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M"
        )
        result = pd.DataFrame({"month": months}).merge(
            monthly_stats, on="month", how="left"
        )
        result["period_start"] = result["month"].dt.to_timestamp()
        result["expected_hourly_observations"] = result["month"].apply(
            lambda month: month.days_in_month * 24
        )
        result["hourly_observations"] = result["hourly_observations"].fillna(0).astype(int)
        result["pm25_mean_ug_m3"] = (
            result["weighted_value"] / result["hourly_observations"].replace(0, np.nan)
        )
        result["eligible"] = (
            result["hourly_observations"] >= 0.80 * result["expected_hourly_observations"]
        )
        result.loc[~result["eligible"], "pm25_mean_ug_m3"] = np.nan
        result["period_end"] = result["month"].dt.to_timestamp(how="end").dt.normalize()
    else:
        raise ValueError(f"Unsupported frequency: {frequency}")

    result.insert(0, "state", station["state"])
    result.insert(0, "city", station["city"])
    result.insert(0, "station_name", station["station_name"])
    result.insert(0, "station_id", station["station_id"])
    result.insert(4, "frequency", frequency)
    result["pm25_mean_ug_m3"] = result["pm25_mean_ug_m3"].round(3)
    result["period_start"] = pd.to_datetime(result["period_start"]).dt.strftime("%Y-%m-%d")
    result["period_end"] = pd.to_datetime(result["period_end"]).dt.strftime("%Y-%m-%d")
    return result.reindex(columns=columns)


def score_frequency_panel(
    panel: pd.DataFrame,
    frequency: str,
    start: date,
    end: date,
) -> dict[str, Any]:
    """Recheck frequency-specific completeness using the raw-derived target panel."""
    frame = panel.copy()
    frame["period_start"] = pd.to_datetime(frame["period_start"], errors="coerce")
    frame["eligible"] = frame["eligible"].fillna(False).astype(bool)
    flags = frame["eligible"].tolist()
    thresholds = {
        "daily": (700, 0.90, 7),
        "weekly": (104, 0.85, 2),
        "monthly": (60, 10 / 12, 2),
    }
    if frequency not in thresholds:
        raise ValueError(f"Unsupported frequency: {frequency}")
    minimum_points, annual_threshold, maximum_gap = thresholds[frequency]

    annual_rates = []
    for year in range(start.year, end.year + 1):
        lower = pd.Timestamp(max(start, date(year, 1, 1)))
        upper = pd.Timestamp(min(end, date(year, 12, 31)))
        yearly = frame[
            frame["period_start"].notna()
            & (frame["period_start"] >= lower)
            & (frame["period_start"] <= upper)
        ]
        if not yearly.empty:
            annual_rates.append(float(yearly["eligible"].mean()))
    minimum_annual = min(annual_rates) if annual_rates else 0.0

    longest_gap = current_gap = 0
    for flag in flags:
        current_gap = 0 if flag else current_gap + 1
        longest_gap = max(longest_gap, current_gap)
    eligible_count = int(sum(flags))
    coverage = float(frame["eligible"].mean()) if len(frame) else 0.0
    passed = (
        minimum_annual >= annual_threshold
        and longest_gap <= maximum_gap
        and eligible_count >= minimum_points
    )
    return {
        "raw_frequency_eligible_periods": eligible_count,
        "raw_frequency_expected_periods": int(len(frame)),
        "raw_frequency_coverage_pct": round(coverage * 100, 2),
        "raw_frequency_minimum_annual_coverage_pct": round(minimum_annual * 100, 2),
        "raw_frequency_max_consecutive_missing_periods": int(longest_gap),
        "raw_frequency_minimum_periods_required": minimum_points,
        "raw_frequency_screen_pass": bool(passed),
    }


def run_audit() -> dict[str, Any]:
    score_path = REPORTS_DIR / "frequency_station_scores.csv"
    if not score_path.exists():
        raise FileNotFoundError(
            "reports/frequency_station_scores.csv is missing. Run frequency_audit.py first."
        )
    scores = pd.read_csv(score_path)
    selected = select_balanced_candidates(scores)
    stations = consolidate_station_config(selected)

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "source": "XKDR India Air Quality Database",
        "network": "cpcb_caaqm",
        "parameter": "PM2.5",
        "audit_end": AUDIT_END.isoformat(),
        "selection_rule": "one station per city and at most three per state per frequency, ranked by weakest-year coverage, total coverage and missing streak",
        "stations": stations,
    }
    (CONFIG_DIR / "frequency_validation_stations.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    selected.to_csv(REPORTS_DIR / "frequency_candidate_shortlist.csv", index=False)

    readings, request_log = fetch_raw_by_start(make_session(), stations)
    results: list[dict[str, Any]] = []
    panels: dict[str, list[pd.DataFrame]] = {
        "daily": [], "weekly": [], "monthly": []
    }
    station_by_id = {str(s["station_id"]): s for s in stations}

    for selected_row in selected.to_dict("records"):
        station_id = str(selected_row["station_id"])
        station = station_by_id[station_id]
        frequency = str(selected_row["frequency"])
        start = date.fromisoformat(str(selected_row["frequency_start"]))
        raw = readings[station_id].copy()
        if not raw.empty:
            raw["collected_at"] = pd.to_datetime(raw["collected_at"], errors="coerce")
            raw = raw[
                raw["collected_at"].notna()
                & (raw["collected_at"] >= pd.Timestamp(start))
                & (raw["collected_at"] <= pd.Timestamp(AUDIT_END) + pd.Timedelta(hours=23))
            ].copy()
        diagnostic_station = {
            "station_id": station_id,
            "station_name": station["station_name"],
            "city": station["city"],
            "state": station["state"],
        }
        summary, _, _ = analyse_station(diagnostic_station, raw, start, AUDIT_END)
        panel = build_frequency_panel(station, raw, frequency, start, AUDIT_END)
        frequency_score = score_frequency_panel(panel, frequency, start, AUDIT_END)
        units = sorted(
            str(value) for value in raw.get("unit", pd.Series(dtype=str)).dropna().unique()
        )
        unit_consistent = len(units) <= 1
        integrity_pass = bool(raw_integrity_pass(summary) and unit_consistent)
        frequency_specific_pass = frequency_score["raw_frequency_screen_pass"]
        final_pass = bool(integrity_pass and frequency_specific_pass)
        results.append({
            **selected_row,
            "raw_audit_start": start.isoformat(),
            "raw_audit_end": AUDIT_END.isoformat(),
            "raw_rows": summary["total_raw_rows"],
            "raw_hourly_coverage_pct": summary["hourly_coverage_pct"],
            "raw_minimum_annual_coverage_pct": summary["annual_coverage_min_pct"],
            "raw_max_consecutive_missing_hours": summary["max_consecutive_missing_hours"],
            "duplicate_excess_rows": summary["duplicate_excess_rows"],
            "off_hour_timestamp_rows": summary["off_hour_timestamp_rows"],
            "unparseable_timestamp_rows": summary["unparseable_timestamp_rows"],
            "invalid_value_rows": summary["missing_or_non_numeric_value_rows"],
            "infinite_value_rows": summary["infinite_value_rows"],
            "negative_value_rows": summary["negative_value_rows"],
            "zero_value_rows": summary["zero_value_rows"],
            "values_over_500": summary["values_over_500"],
            "values_over_1000": summary["values_over_1000"],
            "wrong_station_rows": summary["wrong_station_rows"],
            "wrong_parameter_rows": summary["wrong_parameter_rows"],
            "daily_raw_series_coverage_pct": summary["daily_series_coverage_pct"],
            "daily_max_consecutive_missing_days": summary["daily_max_consecutive_missing_days"],
            "daily_series_pass": summary["daily_validation_status"] == "PASS",
            "raw_integrity_pass": integrity_pass,
            "raw_units_found": "|".join(units),
            "raw_units_consistent": unit_consistent,
            "frequency_specific_raw_pass": frequency_specific_pass,
            **frequency_score,
            "final_raw_validation_status": "PASS" if final_pass else "REVIEW",
        })
        if final_pass:
            panels[frequency].append(panel)

    result_frame = pd.DataFrame(results)
    result_frame.to_csv(REPORTS_DIR / "frequency_raw_station_audit.csv", index=False)
    pd.DataFrame(request_log).to_csv(
        REPORTS_DIR / "frequency_raw_request_log.csv", index=False
    )

    panel_stats = {}
    for frequency, parts in panels.items():
        path = DATA_DIR / f"frequency_{frequency}_model_panel.csv"
        panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        panel.to_csv(path, index=False)
        candidate = result_frame[result_frame["frequency"] == frequency]
        passing = result_frame[
            (result_frame["frequency"] == frequency)
            & (result_frame["final_raw_validation_status"] == "PASS")
        ]
        panel_stats[frequency] = {
            "candidate_stations": int(candidate["station_id"].nunique()),
            "raw_validated_stations": int(passing["station_id"].nunique()),
            "cities": int(passing["city"].nunique()),
            "states": int(passing["state"].nunique()),
            "rows_in_model_panel": int(len(panel)),
            "eligible_target_periods": int(panel["eligible"].sum()) if not panel.empty else 0,
            "panel_path": str(path.relative_to(ROOT)),
        }

    summary = {
        "source": "India Air Quality Database, XKDR Forum",
        "network": "CPCB CAAQM",
        "parameter": "PM2.5",
        "audit_end": AUDIT_END.isoformat(),
        "candidate_stations_unique": int(selected["station_id"].nunique()),
        "candidate_station_frequency_pairs": int(len(selected)),
        "raw_api_requests": len(request_log),
        "raw_api_rows": int(sum(x["parsed_rows"] for x in request_log)),
        "truncated_responses": int(sum(bool(x["truncated"]) for x in request_log)),
        "frequency_panels": panel_stats,
        "value_handling": (
            "Negative, non-numeric and non-finite values fail raw integrity. Zero readings are retained. "
            "Values above 500 and 1000 µg/m3 are flagged for inspection, never auto-deleted."
        ),
        "limitations": [
            "Raw timestamp checks validate data structure and continuity, not instrument calibration.",
            "A station may pass one frequency and fail another; eligibility is frequency-specific.",
            "No missing target period is imputed in the published model panels.",
        ],
        "attribution": {
            "citation": "Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180",
            "underlying_network": "Central Pollution Control Board (CPCB), Continuous Ambient Air Quality Monitoring (CAAQM)",
            "license": "CC BY 4.0",
            "api_key": "Private AQI_API_KEY secret; not included in reports or repository files.",
        },
    }
    (REPORTS_DIR / "frequency_raw_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Frequency-balanced raw timestamp validation",
        "",
        f"**Audit end:** {AUDIT_END.isoformat()}",
        f"**Unique candidate stations:** {summary['candidate_stations_unique']}",
        f"**Station-frequency candidates:** {summary['candidate_station_frequency_pairs']}",
        f"**Raw API calls:** {len(request_log)}",
        f"**Raw rows fetched:** {summary['raw_api_rows']:,}",
        "",
        "## Validated frequency panels",
        "",
        "| Frequency | Candidates | Raw-valid stations | Cities | States/UTs | Eligible target periods |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for frequency, stats in panel_stats.items():
        lines.append(
            f"| {frequency.title()} | {stats['candidate_stations']} | "
            f"{stats['raw_validated_stations']} | {stats['cities']} | {stats['states']} | "
            f"{stats['eligible_target_periods']} |"
        )
    lines.extend([
        "",
        "## Raw checks",
        "",
        "- Duplicate timestamp rows: zero required.",
        "- Off-hour timestamps: zero required.",
        "- Unparseable timestamps, invalid numeric readings, infinities and negative values: zero required.",
        "- Daily candidates additionally must pass the daily completeness rule on raw readings.",
        "- Weekly and monthly candidates use their own aggregate-frequency completeness screens.",
        "- Zeros are retained. Values above 500 and 1000 µg/m3 are flagged, not automatically removed.",
        "",
        "## Published modelling panels",
        "",
        "data/frequency_daily_model_panel.csv",
        "data/frequency_weekly_model_panel.csv",
        "data/frequency_monthly_model_panel.csv",
        "",
        "Only raw-valid station-frequency combinations are included. Missing or ineligible periods remain blank; no imputation is performed.",
        "",
        "## Attribution",
        "",
        summary["attribution"]["citation"],
        "",
        "Underlying network: CPCB CAAQM. Licence: CC BY 4.0. The private API key is a credential and is not part of the citation or report.",
        "",
        "Raw consistency checks do not independently establish monitor calibration or measurement accuracy.",
        "",
    ])
    (REPORTS_DIR / "frequency_raw_audit_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_audit()
