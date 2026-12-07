from __future__ import annotations

import io
import json
import math
import os
from calendar import monthrange
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

API_BASE = "https://airquality.xkdr.org"
TIMEOUT_SECONDS = 90
ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"


def audit_period() -> tuple[date, date]:
    start = date.fromisoformat(os.getenv("AUDIT_START", "2024-01-01"))
    end = date.fromisoformat(os.getenv("AUDIT_END", "2024-12-31"))
    if start > end:
        raise ValueError("AUDIT_START must be on or before AUDIT_END")
    return start, end


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "AQI_API_KEY is required. Store it in your local environment or GitHub Actions secret; "
            "never commit or publish the key."
        )
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/0.1 (academic data coverage audit)",
    })
    return session


def fetch_metadata(session: requests.Session) -> dict[str, Any]:
    response = session.get(f"{API_BASE}/v1/meta", timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("The metadata endpoint did not return a JSON object")
    return payload


def fetch_station_inventory(session: requests.Session) -> pd.DataFrame:
    url = f"{API_BASE}/v1/files/v1/stations.parquet"
    response = session.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    source = pd.read_parquet(io.BytesIO(response.content))

    if "station_id" not in source.columns:
        raise ValueError("Station inventory has no station_id column")

    aliases = {
        "station_name": ("station_name", "name"),
        "city_name": ("city_name", "city"),
        "state_name": ("state_name", "state"),
        "source": ("source", "network"),
        "latitude": ("latitude", "lat"),
        "longitude": ("longitude", "lon", "long"),
        "first_seen": ("first_seen",),
        "last_seen": ("last_seen",),
        "parameters": ("parameters", "available_parameters"),
    }
    inventory = pd.DataFrame({"station_id": source["station_id"].astype(str)})
    for target, candidates in aliases.items():
        found = next((col for col in candidates if col in source.columns), None)
        inventory[target] = source[found] if found else None

    if inventory["source"].notna().any():
        source_names = (
            inventory["source"].fillna("").astype(str).str.lower()
            .str.replace(r"[^a-z]", "", regex=True)
        )
        cpcb_mask = source_names.str.contains("cpcb|caaqm", regex=True)
        if cpcb_mask.any():
            inventory = inventory[cpcb_mask].copy()

    inventory["station_id"] = inventory["station_id"].astype(str).str.strip()
    inventory = inventory.drop_duplicates("station_id").reset_index(drop=True)
    if inventory.empty:
        raise ValueError("No CPCB stations were found in the source inventory")
    return inventory


def fetch_monthly_pm25(
    session: requests.Session, start: date, end: date
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for year in range(start.year, end.year + 1):
        year_start = max(start, date(year, 1, 1))
        year_end = min(end, date(year, 12, 31))
        params = {
            "source": "cpcb_caaqm",
            "parameter": "PM2.5",
            "start": year_start.isoformat(),
            "end": year_end.isoformat(),
            "agg": "monthly",
            "format": "csv",
        }
        response = session.get(
            f"{API_BASE}/v1/measurements",
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        if response.headers.get("X-Truncated", "false").lower() == "true":
            raise RuntimeError(
                f"The {year} response was truncated. Use a personal API key "
                "or split the request by state."
            )
        if response.text.strip():
            frame = pd.read_csv(io.StringIO(response.text))
            if not frame.empty:
                chunks.append(frame)

    if not chunks:
        raise ValueError("No CPCB PM2.5 observations were returned for the audit period")

    data = pd.concat(chunks, ignore_index=True)
    period_col = next(
        (col for col in ("period_start", "period", "month", "collected_at") if col in data.columns),
        None,
    )
    count_col = next(
        (col for col in ("n", "count", "observations") if col in data.columns),
        None,
    )
    if "station_id" not in data.columns or period_col is None or count_col is None:
        raise ValueError(
            "Monthly API data must contain station_id, a period field and n/count. "
            f"Received columns: {list(data.columns)}"
        )

    data["station_id"] = data["station_id"].astype(str)
    data["period_start"] = pd.to_datetime(data[period_col], errors="coerce")
    data["n"] = pd.to_numeric(data[count_col], errors="coerce").fillna(0)
    data = data.dropna(subset=["period_start"])
    data["month_key"] = data["period_start"].dt.to_period("M").astype(str)
    if (data["n"] < 0).any():
        raise ValueError("The API returned negative observation counts")
    return data[["station_id", "month_key", "n"]]


def _contains_pm25(value: Any) -> bool:
    if isinstance(value, (list, tuple, set)):
        values = [str(item) for item in value]
    elif value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    else:
        text = str(value)
        try:
            parsed = json.loads(text)
            values = [str(item) for item in parsed] if isinstance(parsed, list) else [text]
        except (json.JSONDecodeError, TypeError):
            values = [part.strip() for part in text.replace(";", ",").split(",")]
    return any(item.strip().upper() == "PM2.5" for item in values)


def calculate_station_coverage(
    stations: pd.DataFrame,
    monthly: pd.DataFrame,
    start: date,
    end: date,
) -> pd.DataFrame:
    if stations.empty or monthly.empty:
        raise ValueError("Station inventory and monthly measurements must both be non-empty")

    station_frame = stations.copy()
    monthly_frame = monthly.copy()
    station_frame["station_id"] = station_frame["station_id"].astype(str)
    monthly_frame["station_id"] = monthly_frame["station_id"].astype(str)

    if "parameters" in station_frame.columns and station_frame["parameters"].notna().any():
        pm25_mask = station_frame["parameters"].apply(_contains_pm25)
        # The PM2.5 measurement query is authoritative. Some inventory exports
        # serialize the parameter list differently; only apply the metadata
        # pre-filter when it successfully identifies at least one PM2.5 station.
        if pm25_mask.any():
            station_frame = station_frame[pm25_mask].copy()

    observed_ids = set(monthly_frame["station_id"].astype(str).str.strip())
    station_ids_before_join = len(station_frame)
    station_frame["station_id"] = station_frame["station_id"].astype(str).str.strip()
    station_frame = station_frame[
        station_frame["station_id"].isin(observed_ids)
    ].drop_duplicates("station_id")

    if station_frame.empty:
        print("Station-inventory diagnostic:")
        print("Inventory rows after CPCB filter:", station_ids_before_join)
        print("Inventory source labels:", stations.get("source", pd.Series(dtype=str)).dropna().astype(str).unique()[:20].tolist())
        print("Inventory station IDs:", stations["station_id"].astype(str).head(10).tolist())
        print("Measurement station IDs:", monthly_frame["station_id"].astype(str).head(10).tolist())
        print("Inventory parameter examples:", stations.get("parameters", pd.Series(dtype=object)).head(5).tolist())
        raise ValueError("No station IDs from the measurement response matched the CPCB station inventory")

    periods = pd.period_range(start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M")
    expected_hours = {
        str(period): period.days_in_month * 24
        for period in periods
    }
    monthly_frame = (
        monthly_frame.groupby(["station_id", "month_key"], as_index=False)["n"].sum()
    )

    rows: list[dict[str, Any]] = []
    for station in station_frame.to_dict("records"):
        station_id = str(station["station_id"])
        counts = monthly_frame.loc[
            monthly_frame["station_id"] == station_id
        ].set_index("month_key")["n"]

        total = 0.0
        months_present = 0
        months_80 = 0
        months_60 = 0
        monthly_rates: list[float] = []

        for month_key, hours in expected_hours.items():
            count = float(counts.get(month_key, 0.0))
            rate = count / hours if hours else 0.0
            total += count
            monthly_rates.append(rate)
            months_present += int(count > 0)
            months_80 += int(rate >= 0.80)
            months_60 += int(rate >= 0.60)

        hours_expected = sum(expected_hours.values())
        annual_rate = total / hours_expected if hours_expected else 0.0
        required_80_months = math.ceil((10 / 12) * len(periods))
        required_60_months = math.ceil((9 / 12) * len(periods))
        if annual_rate >= 0.80 and months_80 >= required_80_months:
            band = "strong"
        elif annual_rate >= 0.65 and months_60 >= required_60_months:
            band = "usable"
        else:
            band = "weak"

        # Expose year-by-year stability as well as the pooled period score.
        years = sorted({period.year for period in periods})
        strong_years = 0
        years_with_data = 0
        annual_rates = []
        for year in years:
            year_months = [str(period) for period in periods if period.year == year]
            year_expected = sum(expected_hours[key] for key in year_months)
            year_observed = sum(float(counts.get(key, 0.0)) for key in year_months)
            year_months_80 = sum(
                float(counts.get(key, 0.0)) / expected_hours[key] >= 0.80
                for key in year_months
            )
            year_rate = year_observed / year_expected if year_expected else 0.0
            annual_rates.append(year_rate)
            years_with_data += int(year_observed > 0)
            strong_years += int(
                year_rate >= 0.80
                and year_months_80 >= math.ceil((10 / 12) * len(year_months))
            )

        row = {
            "station_id": station_id,
            "station_name": station.get("station_name"),
            "city_name": station.get("city_name"),
            "state_name": station.get("state_name"),
            "source": station.get("source"),
            "latitude": station.get("latitude"),
            "longitude": station.get("longitude"),
            "first_seen": station.get("first_seen"),
            "last_seen": station.get("last_seen"),
            "audit_start": start.isoformat(),
            "audit_end": end.isoformat(),
            "expected_hours": hours_expected,
            "observed_readings": int(total),
            "audit_window_coverage_pct": round(annual_rate * 100, 2),
            "months_with_data": months_present,
            "months_at_least_80pct": months_80,
            "months_at_least_60pct": months_60,
            "years_in_audit_window": len(years),
            "years_with_data": years_with_data,
            "years_meeting_strong_threshold": strong_years,
            "minimum_annual_coverage_pct": round(min(annual_rates) * 100, 2),
            "minimum_monthly_coverage_pct": round(min(monthly_rates) * 100, 2),
            "quality_band": band,
        }
        for year, rate in zip(years, annual_rates):
            row[f"coverage_year_{year}_pct"] = round(rate * 100, 2)
        for month_key, rate in zip(expected_hours, monthly_rates):
            row[f"coverage_{month_key}"] = round(rate * 100, 2)
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No stations with PM2.5 observations were found in this period")
    return result.sort_values(
        ["quality_band", "state_name", "city_name", "station_name"],
        na_position="last",
    ).reset_index(drop=True)


def grouped_summary(audit: pd.DataFrame, field: str) -> pd.DataFrame:
    frame = audit.dropna(subset=[field])
    if frame.empty:
        return pd.DataFrame(columns=[field, "stations_with_pm25", "strong", "usable", "weak"])
    return (
        frame.groupby(field)
        .agg(
            stations_with_pm25=("station_id", "nunique"),
            strong=("quality_band", lambda values: int((values == "strong").sum())),
            usable=("quality_band", lambda values: int((values == "usable").sum())),
            weak=("quality_band", lambda values: int((values == "weak").sum())),
            stations_with_3plus_strong_years=("years_meeting_strong_threshold", lambda values: int((values >= 3).sum())),
            mean_audit_window_coverage_pct=("audit_window_coverage_pct", "mean"),
        )
        .reset_index()
        .sort_values(
            ["strong", "usable", "stations_with_pm25"],
            ascending=False,
        )
    )


def write_reports(
    audit: pd.DataFrame,
    by_state: pd.DataFrame,
    by_city: pd.DataFrame,
    metadata: dict[str, Any],
    start: date,
    end: date,
) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    audit.to_csv(REPORTS_DIR / "station_coverage.csv", index=False)
    by_state.to_csv(REPORTS_DIR / "state_summary.csv", index=False)
    by_city.to_csv(REPORTS_DIR / "city_summary.csv", index=False)

    bands = audit["quality_band"].value_counts().to_dict()
    total_months = len(pd.period_range(start=start.isoformat()[:7], end=end.isoformat()[:7], freq="M"))
    strong_months_required = math.ceil((10 / 12) * total_months)
    usable_months_required = math.ceil((9 / 12) * total_months)
    summary = {
        "source": "XKDR India Air Quality Database",
        "network": "CPCB CAAQM only",
        "parameter": "PM2.5",
        "audit_start": start.isoformat(),
        "audit_end": end.isoformat(),
        "source_metadata": metadata,
        "stations_with_pm25_observations": int(audit["station_id"].nunique()),
        "states_with_pm25_observations": int(audit["state_name"].nunique()),
        "cities_with_pm25_observations": int(audit["city_name"].nunique()),
        "quality_bands": {str(key): int(value) for key, value in bands.items()},
        "states_with_strong_stations": int((by_state["strong"] > 0).sum()),
        "cities_with_strong_stations": int((by_city["strong"] > 0).sum()),
        "thresholds": {
            "strong": f"audit-window coverage >=80% and >={strong_months_required}/{total_months} months with >=80% coverage",
            "usable": f"audit-window coverage >=65% and >={usable_months_required}/{total_months} months with >=60% coverage",
            "weak": "below usable threshold",
        },
        "coverage_caveat": (
            "Monthly observation count is treated as hourly readings. This is a screening estimate; "
            "it does not validate sensor calibration, timestamp uniqueness or source-network quality."
        ),
    }
    (REPORTS_DIR / "coverage_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    state_text = by_state.head(20).to_string(index=False) if not by_state.empty else "No state records."
    city_text = by_city.head(25).to_string(index=False) if not by_city.empty else "No city records."
    markdown = f"""# AirPulseIndia — PM2.5 station coverage audit

Period: {start.isoformat()} to {end.isoformat()}  
Network: CPCB CAAQM  
Stations with PM2.5 observations: {summary['stations_with_pm25_observations']}  
States: {summary['states_with_pm25_observations']}  
Cities: {summary['cities_with_pm25_observations']}

## Quality bands

{json.dumps(summary['quality_bands'], indent=2)}

## State summary

{state_text}

## City summary

{city_text}

## Screening thresholds

- Strong: audit-window hourly coverage >=80% and at least {strong_months_required}/{total_months} included months with >=80% coverage.
- Usable: audit-window hourly coverage >=65% and at least {usable_months_required}/{total_months} included months with >=60% coverage.
- Weak: below the usable threshold.

Year-by-year coverage is reported separately; `minimum_annual_coverage_pct` is the lowest annual coverage across the included years.

These are screening rules only. Before modelling, inspect timestamp duplicates, long gaps, outliers,
sensor changes and station-specific reporting patterns.

Source: XKDR Forum, India Air Quality Database; underlying CPCB CAAQM network.
"""
    (REPORTS_DIR / "coverage_summary.md").write_text(markdown, encoding="utf-8")
    return summary


def run_audit() -> dict[str, Any]:
    start, end = audit_period()
    session = make_session()
    metadata = fetch_metadata(session)
    stations = fetch_station_inventory(session)
    monthly = fetch_monthly_pm25(session, start, end)
    audit = calculate_station_coverage(stations, monthly, start, end)
    by_state = grouped_summary(audit, "state_name")
    by_city = grouped_summary(audit, "city_name")
    summary = write_reports(audit, by_state, by_city, metadata, start, end)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    run_audit()
