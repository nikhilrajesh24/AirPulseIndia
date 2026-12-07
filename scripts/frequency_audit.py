from __future__ import annotations

import io
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

API_BASE = "https://airquality.xkdr.org"
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
TIMEOUT_SECONDS = 90
FETCH_START = date(2016, 1, 1)
AUDIT_END = date.fromisoformat(os.getenv("FREQUENCY_AUDIT_END", "2026-10-31"))
WINDOWS = {
    "3y": date(2024, 1, 1),
    "5y": date(2022, 1, 1),
    "7y": date(2020, 1, 1),
    "9y": date(2018, 1, 1),
    "11y": date(2016, 1, 1),
}
FREQUENCIES = ("daily", "weekly", "monthly")


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "AQI_API_KEY is required. Store it in your local environment or GitHub Actions secret. "
            "Never commit or publish the key."
        )
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/0.3 (frequency-balanced PM2.5 coverage audit)",
    })
    return session


def fetch_inventory(session: requests.Session) -> pd.DataFrame:
    response = session.get(f"{API_BASE}/v1/stations?source=cpcb_caaqm&format=csv",
                           timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    required = {"station_id"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Station endpoint is missing station_id: {list(frame.columns)}")
    aliases = {
        "station_name": ("station_name", "name"),
        "city_name": ("city_name", "city"),
        "state_name": ("state_name", "state"),
        "first_seen": ("first_seen",),
        "last_seen": ("last_seen",),
        "latitude": ("latitude", "lat"),
        "longitude": ("longitude", "lon", "long"),
        "parameters": ("parameters", "available_parameters"),
        "source": ("source", "network"),
    }
    result = pd.DataFrame({"station_id": frame["station_id"].astype(str)})
    for target, names in aliases.items():
        column = next((name for name in names if name in frame.columns), None)
        result[target] = frame[column] if column else None
    if "parameters" in result and result["parameters"].notna().any():
        mask = result["parameters"].astype(str).str.contains(r"PM2\.5", case=False, regex=True)
        if mask.any():
            result = result[mask].copy()
    return result.drop_duplicates("station_id").reset_index(drop=True)


def fetch_daily_aggregates(
    session: requests.Session, start: date, end: date
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    chunks: list[pd.DataFrame] = []
    request_log: list[dict[str, Any]] = []
    # Quarter-sized calls keep each query comfortably below the API's 90-second
    # execution limit while retrieving the full national CPCB PM2.5 panel.
    for quarter in pd.period_range(start=start.isoformat(), end=end.isoformat(), freq="Q"):
        q_start = max(start, quarter.start_time.date())
        q_end = min(end, quarter.end_time.date())
        params = {
            "source": "cpcb_caaqm",
            "parameter": "PM2.5",
            "start": q_start.isoformat(),
            "end": q_end.isoformat(),
            "agg": "daily",
            "format": "csv",
        }
        response = session.get(
            f"{API_BASE}/v1/measurements",
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        truncated = response.headers.get("X-Truncated", "false").lower() == "true"
        if truncated:
            raise RuntimeError(
                f"Daily aggregate query was truncated for {q_start} to {q_end}; "
                "split the period into smaller requests."
            )
        row_count = 0
        if response.text.strip():
            frame = pd.read_csv(io.StringIO(response.text))
            row_count = len(frame)
            if not frame.empty:
                chunks.append(frame)
        request_log.append({
            "period_start": q_start.isoformat(),
            "period_end": q_end.isoformat(),
            "http_status": response.status_code,
            "row_count_header": response.headers.get("X-Row-Count"),
            "parsed_rows": int(row_count),
            "truncated": truncated,
        })
        print(f"Fetched daily aggregates {q_start} to {q_end}: {row_count:,} rows",
              flush=True)

    if not chunks:
        raise ValueError("No daily PM2.5 aggregates returned by the API")
    data = pd.concat(chunks, ignore_index=True)
    if "station_id" not in data.columns:
        raise ValueError(f"Daily aggregate data has no station_id: {list(data.columns)}")

    period_col = next(
        (c for c in ("period_start", "period", "day", "date", "collected_at") if c in data.columns),
        None,
    )
    count_col = next((c for c in ("n", "count", "observations") if c in data.columns), None)
    mean_col = next((c for c in ("mean", "avg", "value") if c in data.columns), None)
    if not period_col or not count_col or not mean_col:
        raise ValueError(
            "Daily API response must contain station_id, period_start, mean and n; "
            f"received columns: {list(data.columns)}"
        )

    data["station_id"] = data["station_id"].astype(str).str.strip()
    data["date"] = pd.to_datetime(data[period_col], errors="coerce").dt.normalize()
    data["n"] = pd.to_numeric(data[count_col], errors="coerce").fillna(0)
    data["mean"] = pd.to_numeric(data[mean_col], errors="coerce")
    data = data.dropna(subset=["date"])
    if (data["n"] < 0).any():
        raise ValueError("API returned negative observation counts")

    # Collapse any duplicate aggregate keys without changing the weighted mean.
    data["weighted_value"] = data["mean"] * data["n"]
    data = (
        data.groupby(["station_id", "date"], as_index=False)
        .agg(n=("n", "sum"), weighted_value=("weighted_value", "sum"))
    )
    data["mean"] = data["weighted_value"] / data["n"].replace(0, float("nan"))
    return data[["station_id", "date", "n", "mean"]], request_log


def longest_false_run(valid: list[bool]) -> int:
    longest = current = 0
    for item in valid:
        if item:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def _annual_minimum(
    frame: pd.DataFrame, date_col: str, valid_col: str, start: date, end: date
) -> float:
    rates = []
    for year in range(start.year, end.year + 1):
        lo = max(start, date(year, 1, 1))
        hi = min(end, date(year, 12, 31))
        part = frame[(frame[date_col] >= pd.Timestamp(lo)) &
                     (frame[date_col] <= pd.Timestamp(hi))]
        if len(part):
            rates.append(float(part[valid_col].mean()))
    return min(rates) if rates else 0.0


def score_station_frequency(
    station_daily: pd.DataFrame, start: date, end: date, frequency: str
) -> dict[str, Any]:
    if frequency not in FREQUENCIES:
        raise ValueError(f"Unsupported frequency: {frequency}")
    dates = pd.date_range(start=start, end=end, freq="D")
    frame = pd.DataFrame({"date": dates})
    source = station_daily[["date", "n", "mean"]].copy()
    frame = frame.merge(source, on="date", how="left")
    frame["n"] = frame["n"].fillna(0).astype(float)
    frame["mean"] = pd.to_numeric(frame["mean"], errors="coerce")
    frame["daily_valid"] = (
        (frame["n"] >= 18) & frame["mean"].notna() & (frame["mean"] >= 0)
    )

    if frequency == "daily":
        valid = frame["daily_valid"].tolist()
        coverage = float(frame["daily_valid"].mean()) if len(frame) else 0.0
        annual_min = _annual_minimum(frame, "date", "daily_valid", start, end)
        max_gap = longest_false_run(valid)
        count = int(sum(valid))
        expected = len(frame)
        pass_rule = annual_min >= 0.90 and max_gap <= 7
        required_min_obs = 700
        metric = "eligible_days"
        unit = "days"
        threshold = ">=90% of days in each year; no missing run >7 days; day requires >=18/24 hourly readings"

    elif frequency == "weekly":
        frame["week_start"] = frame["date"] - pd.to_timedelta(frame["date"].dt.weekday, unit="D")
        first_full_week = pd.Timestamp(start) + pd.Timedelta(
            days=(7 - pd.Timestamp(start).weekday()) % 7
        )
        last_full_week = pd.Timestamp(end) - pd.Timedelta(days=6)
        if first_full_week <= last_full_week:
            week_starts = pd.date_range(first_full_week, last_full_week, freq="7D")
        else:
            week_starts = pd.DatetimeIndex([])
        weekly_source = frame.assign(
            valid_day=frame["daily_valid"].astype(int),
            valid_n=frame["n"].where(frame["daily_valid"], 0.0),
            weighted_value=(frame["mean"] * frame["n"]).where(frame["daily_valid"], 0.0),
        )
        weekly_stats = (
            weekly_source.groupby("week_start", as_index=False)
            .agg(
                valid_days=("valid_day", "sum"),
                n=("valid_n", "sum"),
                weighted_value=("weighted_value", "sum"),
            )
        )
        weekly = pd.DataFrame({"period_start": week_starts}).merge(
            weekly_stats, left_on="period_start", right_on="week_start", how="left"
        )
        weekly["valid_days"] = weekly["valid_days"].fillna(0).astype(int)
        weekly["n"] = weekly["n"].fillna(0.0)
        weekly["valid"] = weekly["valid_days"] >= 5
        weekly["mean"] = weekly["weighted_value"] / weekly["n"].replace(0, float("nan"))
        valid = weekly["valid"].tolist() if len(weekly) else []
        coverage = float(weekly["valid"].mean()) if len(weekly) else 0.0
        annual_min = _annual_minimum(weekly, "period_start", "valid", start, end) if len(weekly) else 0.0
        max_gap = longest_false_run(valid)
        count = int(sum(valid))
        expected = len(weekly)
        pass_rule = annual_min >= 0.85 and max_gap <= 2
        required_min_obs = 104
        metric = "eligible_weeks"
        unit = "weeks"
        threshold = ">=85% of complete weeks in each year; no missing run >2 weeks; week requires >=5 eligible days"

    else:
        frame["month"] = frame["date"].dt.to_period("M")
        # Recombine daily means with hourly counts to obtain observation-weighted
        # monthly means without rescanning the daily records month by month.
        weighted = frame.assign(
            weighted_value=frame["mean"] * frame["n"]
        ).groupby("month", as_index=False).agg(
            n=("n", "sum"), weighted_value=("weighted_value", "sum")
        )
        month_range = pd.period_range(start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M")
        monthly = pd.DataFrame({"month": month_range}).merge(
            weighted, on="month", how="left"
        )
        monthly["period_start"] = monthly["month"].dt.to_timestamp()
        monthly["expected_hours"] = monthly["month"].apply(lambda p: p.days_in_month * 24)
        monthly["valid"] = monthly["n"] >= 0.80 * monthly["expected_hours"]
        monthly["valid"] = monthly["valid"].fillna(False).astype(bool)
        monthly["period_start"] = monthly["month"].dt.to_timestamp()
        valid = monthly["valid"].tolist()
        coverage = float(monthly["valid"].mean()) if len(monthly) else 0.0
        annual_min = _annual_minimum(monthly, "period_start", "valid", start, end)
        max_gap = longest_false_run(valid)
        count = int(sum(valid))
        expected = len(monthly)
        pass_rule = annual_min >= (10 / 12) and max_gap <= 2
        required_min_obs = 60
        metric = "eligible_months"
        unit = "months"
        threshold = ">=10/12 months in each year at >=80% hourly count coverage; no missing run >2 months"

    sufficient_length = count >= required_min_obs
    passed = bool(pass_rule and sufficient_length)
    return {
        "frequency": frequency,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "observations_expected": int(expected),
        "observations_eligible": int(count),
        "coverage_pct": round(coverage * 100, 2),
        "minimum_annual_coverage_pct": round(annual_min * 100, 2),
        "max_consecutive_missing_periods": int(max_gap),
        "minimum_observations_required": required_min_obs,
        "sufficient_series_length": bool(sufficient_length),
        "frequency_screen_pass": passed,
        "metric_name": metric,
        "period_unit": unit,
        "screen_rule": threshold,
    }


def run_audit() -> dict[str, Any]:
    session = make_session()
    inventory = fetch_inventory(session)
    data, request_log = fetch_daily_aggregates(session, FETCH_START, AUDIT_END)
    data = data.merge(inventory, on="station_id", how="inner", validate="many_to_one")
    if data.empty:
        raise ValueError("No daily aggregates matched the CPCB station inventory")

    rows: list[dict[str, Any]] = []
    for station_id, station_group in data.groupby("station_id", sort=False):
        meta = station_group.iloc[0]
        history_start = pd.to_datetime(meta.get("first_seen"), errors="coerce")
        history_end = pd.to_datetime(meta.get("last_seen"), errors="coerce")
        for window_name, window_start in WINDOWS.items():
            if window_start > AUDIT_END:
                continue
            for frequency in FREQUENCIES:
                score = score_station_frequency(
                    station_group, window_start, AUDIT_END, frequency
                )
                rows.append({
                    "station_id": station_id,
                    "station_name": meta.get("station_name"),
                    "city_name": meta.get("city_name"),
                    "state_name": meta.get("state_name"),
                    "source": meta.get("source"),
                    "first_seen": history_start.isoformat() if pd.notna(history_start) else None,
                    "last_seen": history_end.isoformat() if pd.notna(history_end) else None,
                    "window_name": window_name,
                    **score,
                })

    scores = pd.DataFrame(rows)
    scores = scores.sort_values(
        ["frequency", "window_start", "frequency_screen_pass", "coverage_pct"],
        ascending=[True, True, False, False],
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(REPORTS_DIR / "frequency_station_scores.csv", index=False)

    city = (
        scores.dropna(subset=["city_name"])
        .groupby(["frequency", "window_name", "window_start", "city_name", "state_name"], as_index=False)
        .agg(
            stations_audited=("station_id", "nunique"),
            stations_passing=("frequency_screen_pass", "sum"),
            mean_coverage_pct=("coverage_pct", "mean"),
            median_coverage_pct=("coverage_pct", "median"),
            minimum_annual_coverage_pct=("minimum_annual_coverage_pct", "min"),
        )
    )
    state = (
        scores.dropna(subset=["state_name"])
        .groupby(["frequency", "window_name", "window_start", "state_name"], as_index=False)
        .agg(
            stations_audited=("station_id", "nunique"),
            stations_passing=("frequency_screen_pass", "sum"),
            cities_audited=("city_name", "nunique"),
            mean_coverage_pct=("coverage_pct", "mean"),
        )
    )
    city.to_csv(REPORTS_DIR / "frequency_city_summary.csv", index=False)
    state.to_csv(REPORTS_DIR / "frequency_state_summary.csv", index=False)

    counts = (
        scores.groupby(["frequency", "window_name", "window_start"], as_index=False)
        .agg(
            stations_audited=("station_id", "nunique"),
            stations_passing=("frequency_screen_pass", "sum"),
            cities_passing=("city_name", lambda x: int(
                scores.loc[x.index].loc[scores.loc[x.index, "frequency_screen_pass"], "city_name"].nunique()
            )),
            states_passing=("state_name", lambda x: int(
                scores.loc[x.index].loc[scores.loc[x.index, "frequency_screen_pass"], "state_name"].nunique()
            )),
            median_coverage_pct=("coverage_pct", "median"),
        )
    )
    summary = {
        "source": "India Air Quality Database, XKDR Forum",
        "api_base": API_BASE,
        "parameter": "PM2.5",
        "network": "CPCB CAAQM",
        "aggregation_retrieved": "daily",
        "weekly_method": "Monday-Sunday from daily means, weighted by hourly observation count; requires at least five eligible days",
        "monthly_method": "daily means recombined with their hourly observation counts to calculate observation-weighted monthly means",
        "fetch_start": FETCH_START.isoformat(),
        "audit_end": AUDIT_END.isoformat(),
        "windows": {name: start.isoformat() for name, start in WINDOWS.items()},
        "stations_with_daily_aggregates": int(data["station_id"].nunique()),
        "cities_with_daily_aggregates": int(data["city_name"].nunique()),
        "states_with_daily_aggregates": int(data["state_name"].nunique()),
        "api_requests": len(request_log),
        "api_truncated_responses": int(sum(bool(x["truncated"]) for x in request_log)),
        "api_rows_returned": int(sum(x["parsed_rows"] for x in request_log)),
        "attribution": {
            "citation": "Patnaik, A. (2026). India Air Quality Database. XKDR Forum. https://doi.org/10.5281/zenodo.24869180",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "underlying_sources": [
                "Central Pollution Control Board, Continuous Ambient Air Quality Monitoring (CAAQM) network"
            ],
            "credential_handling": "AQI_API_KEY is a private access credential stored in the runtime/GitHub Actions secret; it is not written to reports or committed.",
        },
        "limitations": [
            "This is an aggregate-level screening audit; API daily aggregates cannot reveal duplicate raw timestamps or off-hour records.",
            "Stations passing this screen require a second raw-timestamp audit before modelling.",
            "No source readings are imputed, smoothed or silently deleted.",
            "Hourly aggregate n is used to determine completeness; it is not a substitute for instrument calibration or reference-monitor validation.",
        ],
    }
    (REPORTS_DIR / "frequency_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    counts.to_csv(REPORTS_DIR / "frequency_audit_summary.csv", index=False)

    count_table = counts.sort_values(["frequency", "window_start"])
    md = f"""# PM2.5 frequency and history-window audit

**Data source:** XKDR India Air Quality Database; CPCB CAAQM only  
**Daily aggregates retrieved:** {int(summary['api_rows_returned']):,}  
**Station histories retrieved:** {summary['stations_with_daily_aggregates']:,} across {summary['cities_with_daily_aggregates']} cities and {summary['states_with_daily_aggregates']} states/UTs  
**Period pulled:** {FETCH_START.isoformat()} to {AUDIT_END.isoformat()}

## Frequency/window comparison

{count_table.to_string(index=False)}

## Screening rules

- Daily: each year has at least 90% of days with at least 18 of 24 hourly readings; no missing run longer than 7 days; at least 700 usable days.
- Weekly: complete Monday-Sunday weeks only; at least 5 daily-eligible days per week; each year has at least 85% valid weeks; no missing run longer than 2 weeks; at least 104 usable weeks.
- Monthly: at least 80% of expected hourly readings in a month; each year has at least 10 of 12 valid months (scaled for partial years); no missing run longer than 2 months; at least 60 usable months.

These are candidate-screen rules, not claims of forecast accuracy. The final station pool must also pass raw timestamp checks. A passing aggregate station does not guarantee every point is valid.

## Aggregation and modelling interpretation

The source is hourly. Daily is its directly supported daily aggregation. Weekly is derived from Monday-Sunday daily aggregates using observation-count weighting and a five-of-seven-valid-days rule. Monthly means are reconstructed from daily means weighted by the number of hourly observations, so partial days contribute in proportion to their observed readings.

A shorter daily history may admit more recently commissioned stations, while a longer monthly history requires older continuous records. The final choice should balance (a) number of stations, (b) states/cities, (c) valid points per station, and (d) a long enough common validation period. Do not select a cadence solely because it produces the largest station count.

## Attribution and access credential

{summary['attribution']['citation']}

Licence: {summary['attribution']['license']}. Underlying source: CPCB CAAQM. The API key is a private access credential, not a citation; it is intentionally excluded from this report and source control.

## Required next step

Re-audit the selected station pool at raw timestamp level. Then benchmark statistical, machine-learning and deep-learning models with the same station-specific target dates, chronological folds, forecast horizon and missing-target mask. Fit all preprocessing inside each training fold.
"""
    (REPORTS_DIR / "frequency_audit_summary.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_audit()
