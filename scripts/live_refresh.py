from __future__ import annotations

import io
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.frequency_raw_audit import build_frequency_panel
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
CONFIG_PATH = ROOT / "config" / "frequency_validation_stations.json"
API_BASE = "https://airquality.xkdr.org"
TIMEOUT_SECONDS = 90
BATCH_SIZE = 8
IST = ZoneInfo("Asia/Kolkata")

FREQUENCIES = {
    "daily": {
        "live_file": "frequency_daily_live_panel.csv",
        "baseline_file": "frequency_daily_model_panel.csv",
        "overlap_days": 7,
    },
    "weekly": {
        "live_file": "frequency_weekly_live_panel.csv",
        "baseline_file": "frequency_weekly_model_panel.csv",
        "overlap_days": 14,
    },
    "monthly": {
        "live_file": "frequency_monthly_live_panel.csv",
        "baseline_file": "frequency_monthly_model_panel.csv",
        "overlap_months": 2,
    },
}
PANEL_COLUMNS = [
    "station_id", "station_name", "city", "state", "frequency",
    "period_start", "period_end", "pm25_mean_ug_m3",
    "hourly_observations", "expected_hourly_observations", "eligible",
]
RAW_COLUMNS = ["station_id", "parameter_name", "unit", "collected_at", "value"]


def make_session() -> requests.Session:
    key = os.getenv("AQI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "AQI_API_KEY is missing. Add it as a GitHub Actions repository secret."
        )
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {key}",
        "User-Agent": "AirPulseIndia/1.0 (incremental PM2.5 refresh)",
    })
    return session


def load_frequency_panel(frequency: str) -> tuple[pd.DataFrame, Path, bool]:
    """Load the live panel, or use the frozen benchmark panel for first-time seeding."""
    spec = FREQUENCIES[frequency]
    live_path = DATA_DIR / spec["live_file"]
    if live_path.exists():
        path = live_path
        seeded = False
    else:
        path = DATA_DIR / spec["baseline_file"]
        seeded = True
    if not path.exists():
        raise FileNotFoundError(f"Neither live nor baseline panel exists for {frequency}")
    frame = pd.read_csv(path, parse_dates=["period_start", "period_end"])
    missing = set(PANEL_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    frame["station_id"] = frame["station_id"].astype(str)
    frame["eligible"] = frame["eligible"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes"}
    )
    frame["pm25_mean_ug_m3"] = pd.to_numeric(frame["pm25_mean_ug_m3"], errors="coerce")
    frame.loc[~frame["eligible"], "pm25_mean_ug_m3"] = np.nan
    return frame.sort_values(["station_id", "period_start"]).reset_index(drop=True), live_path, seeded


def refresh_start(panel: pd.DataFrame, frequency: str) -> date:
    """Go back far enough to catch late uploads and revisions to recent periods."""
    earliest = pd.to_datetime(panel["period_start"]).min().date()
    latest = pd.to_datetime(panel["period_start"]).max()
    if frequency == "daily":
        proposed = (latest - pd.Timedelta(days=FREQUENCIES[frequency]["overlap_days"])).date()
    elif frequency == "weekly":
        proposed = (latest - pd.Timedelta(days=FREQUENCIES[frequency]["overlap_days"])).date()
        proposed -= timedelta(days=proposed.weekday())
    else:
        period = latest.to_period("M") - FREQUENCIES[frequency]["overlap_months"]
        proposed = period.start_time.date()
    if frequency == "monthly":
        proposed = proposed.replace(day=1)
    return max(earliest, proposed)


def completed_period_end(frequency: str, latest_observation: date) -> date:
    """Do not publish unfinished weekly or monthly averages."""
    if frequency == "daily":
        return latest_observation
    if frequency == "weekly":
        days_since_sunday = (latest_observation.weekday() + 1) % 7
        return latest_observation - timedelta(days=days_since_sunday)
    month_end = (pd.Timestamp(latest_observation).to_period("M").end_time).date()
    if month_end > latest_observation:
        month_end = (pd.Timestamp(latest_observation).to_period("M") - 1).end_time.date()
    return month_end


def fetch_batch(
    session: requests.Session,
    station_ids: list[str],
    start: date,
    end: date,
) -> tuple[pd.DataFrame | None, str]:
    """Fetch one small station batch; None means XKDR has no data available right now."""
    params: list[tuple[str, str]] = [("station", sid) for sid in station_ids]
    params.extend([
        ("source", "cpcb_caaqm"),
        ("parameter", "PM2.5"),
        ("start", start.isoformat()),
        ("end", end.isoformat()),
        ("agg", "raw"),
        ("format", "csv"),
    ])
    for attempt in range(3):
        try:
            response = session.get(
                f"{API_BASE}/v1/measurements",
                params=params,
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
            continue

        if response.status_code == 503:
            return None, "XKDR has not published data for this query or its source is temporarily unavailable."
        if response.status_code == 504 and len(station_ids) > 1:
            midpoint = len(station_ids) // 2
            left, left_note = fetch_batch(session, station_ids[:midpoint], start, end)
            if left is None:
                return None, left_note
            right, right_note = fetch_batch(session, station_ids[midpoint:], start, end)
            if right is None:
                return None, right_note
            return pd.concat([left, right], ignore_index=True), "Fetched using smaller batches after a timeout."

        response.raise_for_status()
        truncated = response.headers.get("X-Truncated", "false").lower() == "true"
        if truncated:
            if len(station_ids) == 1:
                raise RuntimeError(
                    f"XKDR truncated the response for station {station_ids[0]}; "
                    "refusing to publish an incomplete update."
                )
            midpoint = len(station_ids) // 2
            left, left_note = fetch_batch(session, station_ids[:midpoint], start, end)
            if left is None:
                return None, left_note
            right, right_note = fetch_batch(session, station_ids[midpoint:], start, end)
            if right is None:
                return None, right_note
            return pd.concat([left, right], ignore_index=True), "Fetched using smaller batches after truncation."

        if not response.text.strip():
            return pd.DataFrame(columns=RAW_COLUMNS), "The API returned an empty result."
        frame = pd.read_csv(io.StringIO(response.text))
        missing = set(RAW_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"XKDR raw response is missing columns: {sorted(missing)}")
        frame["station_id"] = frame["station_id"].astype(str)
        unexpected = sorted(set(frame["station_id"]) - set(station_ids))
        if unexpected:
            raise ValueError(f"XKDR returned unrequested station IDs: {unexpected}")
        return frame[RAW_COLUMNS], f"HTTP {response.status_code}"
    raise RuntimeError("Could not retrieve an incremental data batch.")


def fetch_frequency(
    session: requests.Session,
    station_ids: list[str],
    start: date,
    end: date,
) -> tuple[pd.DataFrame | None, list[str]]:
    pieces: list[pd.DataFrame] = []
    notes: list[str] = []
    for offset in range(0, len(station_ids), BATCH_SIZE):
        batch = station_ids[offset:offset + BATCH_SIZE]
        frame, note = fetch_batch(session, batch, start, end)
        notes.append(note)
        if frame is None:
            return None, notes
        pieces.append(frame)
    if not pieces:
        return pd.DataFrame(columns=RAW_COLUMNS), notes
    return pd.concat(pieces, ignore_index=True), notes


def clean_station_readings(
    raw: pd.DataFrame,
    station_id: str,
) -> tuple[pd.DataFrame, str | None]:
    """Reject a station's refresh slice if its new rows fail core integrity checks."""
    if raw.empty:
        return pd.DataFrame(columns=RAW_COLUMNS), None
    data = raw.loc[raw["station_id"].astype(str) == str(station_id)].copy()
    if data.empty:
        return pd.DataFrame(columns=RAW_COLUMNS), None

    data["parameter_name"] = data["parameter_name"].astype(str)
    if not data["parameter_name"].str.upper().eq("PM2.5").all():
        return pd.DataFrame(columns=RAW_COLUMNS), "unexpected pollutant in response"

    data["collected_at"] = pd.to_datetime(data["collected_at"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    values = data["value"].to_numpy(dtype=float, na_value=np.nan)
    stamps = data["collected_at"]
    bad_timestamp = stamps.isna()
    bad_value = ~np.isfinite(values) | (values < 0)
    off_hour = (
        stamps.notna()
        & (
            (stamps.dt.minute != 0)
            | (stamps.dt.second != 0)
            | (stamps.dt.microsecond != 0)
        )
    )
    duplicates = stamps.notna() & stamps.duplicated(keep=False)
    units = data["unit"].dropna().astype(str).unique()
    if bad_timestamp.any():
        return pd.DataFrame(columns=RAW_COLUMNS), "unparseable timestamp"
    if bad_value.any():
        return pd.DataFrame(columns=RAW_COLUMNS), "invalid or negative measurement"
    if off_hour.any():
        return pd.DataFrame(columns=RAW_COLUMNS), "off-hour timestamp"
    if duplicates.any():
        return pd.DataFrame(columns=RAW_COLUMNS), "duplicate hourly timestamp"
    if len(units) > 1:
        return pd.DataFrame(columns=RAW_COLUMNS), "mixed measurement units"
    return data[RAW_COLUMNS].sort_values("collected_at").reset_index(drop=True), None


def merge_recent_rows(
    old: pd.DataFrame,
    new: pd.DataFrame,
    start: date,
    end: date,
    rejected_stations: set[str] | None = None,
) -> pd.DataFrame:
    """Replace the refreshed time window but retain old rows for stations rejected by QA."""
    rejected_stations = rejected_stations or set()
    old = old.copy()
    new = new.copy()
    old["period_start"] = pd.to_datetime(old["period_start"])
    new["period_start"] = pd.to_datetime(new["period_start"])
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    outside = old[
        (old["period_start"] < start_ts) | (old["period_start"] > end_ts)
    ]
    rejected_overlap = old[
        old["station_id"].astype(str).isin(rejected_stations)
        & old["period_start"].between(start_ts, end_ts)
    ]

    # A partial new day/week/month must not blank out a previously complete period.
    old_eligible = old.set_index(["station_id", "period_start"])["eligible"].to_dict()
    old_counts = pd.to_numeric(
        old.set_index(["station_id", "period_start"])["hourly_observations"],
        errors="coerce",
    ).to_dict()
    preserve_keys = set()
    for sid, period, is_eligible, new_count in zip(
        new["station_id"].astype(str),
        new["period_start"],
        new["eligible"].astype(bool),
        pd.to_numeric(new["hourly_observations"], errors="coerce").fillna(0),
    ):
        key = (str(sid), period)
        previous_was_eligible = bool(old_eligible.get(key, False))
        previous_count = float(old_counts.get(key, 0) or 0)
        # Keep a previously usable value when the new API response is partial
        # or contains fewer source observations than the stored average.
        if previous_was_eligible and (
            not is_eligible or float(new_count) < previous_count
        ):
            preserve_keys.add(key)
    preserved_complete_overlap = old[
        [
            (str(sid), period) in preserve_keys
            for sid, period in zip(old["station_id"], old["period_start"])
        ]
    ]

    rejected_new_dates = new[
        new["station_id"].astype(str).isin(rejected_stations)
        & (new["period_start"] > old["period_start"].max())
    ]
    accepted_new = new[
        ~new["station_id"].astype(str).isin(rejected_stations)
        & [
            (str(sid), period) not in preserve_keys
            for sid, period in zip(new["station_id"], new["period_start"])
        ]
    ]
    merged = pd.concat(
        [outside, rejected_overlap, preserved_complete_overlap, accepted_new, rejected_new_dates],
        ignore_index=True,
    )
    merged["station_id"] = merged["station_id"].astype(str)
    merged["eligible"] = merged["eligible"].astype(bool)
    merged["pm25_mean_ug_m3"] = pd.to_numeric(
        merged["pm25_mean_ug_m3"], errors="coerce"
    )
    merged = merged.drop_duplicates(["station_id", "period_start"], keep="last")
    return merged.sort_values(["station_id", "period_start"]).reset_index(drop=True)


def has_common_calendar(panel: pd.DataFrame) -> bool:
    calendars = [
        tuple(pd.to_datetime(group["period_start"]).tolist())
        for _, group in panel.groupby("station_id", sort=True)
    ]
    return bool(calendars) and all(calendar == calendars[0] for calendar in calendars[1:])


def write_panel(path: Path, panel: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    panel.to_csv(temporary, index=False)
    temporary.replace(path)


def run_refresh(today: date | None = None) -> dict[str, Any]:
    today = today or datetime.now(IST).date()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    stations_config = {
        str(item["station_id"]): item for item in config.get("stations", [])
    }
    if not stations_config:
        raise ValueError("No stations are configured for incremental refresh.")

    session = make_session()
    changes: dict[str, pd.DataFrame] = {}
    update_details: dict[str, Any] = {}
    latest_source_timestamp: pd.Timestamp | None = None
    all_notes: dict[str, Any] = {}

    for frequency, spec in FREQUENCIES.items():
        old, live_path, seeded = load_frequency_panel(frequency)
        station_meta = (
            old[["station_id", "station_name", "city", "state"]]
            .drop_duplicates("station_id")
            .sort_values("station_id")
        )
        station_ids = station_meta["station_id"].astype(str).tolist()
        start = refresh_start(old, frequency)
        raw, notes = fetch_frequency(session, station_ids, start, today)
        all_notes[frequency] = notes
        if raw is None:
            update_details[frequency] = {
                "status": "source_unavailable",
                "reason": notes[-1] if notes else "No response from source.",
                "seeded_from_benchmark": seeded,
            }
            continue
        if raw.empty:
            update_details[frequency] = {
                "status": "no_observations_returned",
                "seeded_from_benchmark": seeded,
            }
            continue

        cleaned: dict[str, pd.DataFrame] = {}
        rejected: dict[str, str] = {}
        for station_id in station_ids:
            station_raw, problem = clean_station_readings(raw, station_id)
            if problem:
                rejected[station_id] = problem
            elif station_raw.empty:
                # Do not erase a station's last good overlap when the source returns
                # no rows for it. New calendar periods will still be added as blank.
                rejected[station_id] = "no observations returned in refresh window"
            else:
                cleaned[station_id] = station_raw
                observed_max = station_raw["collected_at"].max()
                if latest_source_timestamp is None or observed_max > latest_source_timestamp:
                    latest_source_timestamp = observed_max

        if latest_source_timestamp is None and not any(not frame.empty for frame in cleaned.values()):
            update_details[frequency] = {
                "status": "no_valid_observations",
                "rejected_stations": rejected,
                "seeded_from_benchmark": seeded,
            }
            continue

        valid_dates = [
            frame["collected_at"].max().date()
            for frame in cleaned.values() if not frame.empty
        ]
        if not valid_dates:
            update_details[frequency] = {
                "status": "no_valid_observations",
                "rejected_stations": rejected,
                "seeded_from_benchmark": seeded,
            }
            continue
        latest_date = max(valid_dates)
        panel_end = completed_period_end(frequency, latest_date)
        if panel_end < start:
            update_details[frequency] = {
                "status": "no_completed_period_to_add",
                "latest_source_date": latest_date.isoformat(),
                "seeded_from_benchmark": seeded,
            }
            continue

        if frequency == "weekly":
            panel_start = start - timedelta(days=start.weekday())
        elif frequency == "monthly":
            panel_start = start.replace(day=1)
        else:
            panel_start = start

        new_parts = []
        for row in station_meta.to_dict("records"):
            station_id = str(row["station_id"])
            station_raw = cleaned.get(station_id, pd.DataFrame(columns=RAW_COLUMNS))
            # Stations that failed a new-data integrity check are excluded from replacement.
            build_raw = (
                pd.DataFrame(columns=RAW_COLUMNS)
                if station_id in rejected else station_raw
            )
            new_parts.append(build_frequency_panel(
                row, build_raw, frequency, panel_start, panel_end
            ))
        new_panel = pd.concat(new_parts, ignore_index=True)
        merged = merge_recent_rows(
            old, new_panel, panel_start, panel_end, set(rejected)
        )
        if not has_common_calendar(merged):
            raise ValueError(
                f"{frequency}: refreshed panel would no longer share the same calendar "
                "for every station. No files have been written."
            )
        old_csv = old[PANEL_COLUMNS].to_csv(index=False)
        new_csv = merged[PANEL_COLUMNS].to_csv(index=False)
        changed = seeded or old_csv != new_csv
        if changed:
            changes[frequency] = merged[PANEL_COLUMNS]
        update_details[frequency] = {
            "status": "updated" if changed else "no_new_changes",
            "seeded_from_benchmark": seeded,
            "stations": len(station_ids),
            "latest_source_date": latest_date.isoformat(),
            "latest_panel_period": panel_end.isoformat(),
            "rows_in_panel": int(len(merged)),
            "eligible_periods": int(
                (merged["eligible"] & merged["pm25_mean_ug_m3"].notna()).sum()
            ),
            "rejected_stations": rejected,
        }

    if changes:
        for frequency, panel in changes.items():
            write_panel(DATA_DIR / FREQUENCIES[frequency]["live_file"], panel)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        status = {
            "status": "updated",
            "refreshed_at_ist": datetime.now(IST).isoformat(timespec="seconds"),
            "latest_source_observation_ist": (
                latest_source_timestamp.isoformat(sep=" ") if latest_source_timestamp is not None else None
            ),
            "scheduled_check_interval_hours": 6,
            "source": "XKDR India Air Quality Database",
            "network": "CPCB CAAQM",
            "parameter": "PM2.5",
            "frequency_results": update_details,
        }
        (REPORTS_DIR / "live_data_refresh.json").write_text(
            json.dumps(status, indent=2, default=str), encoding="utf-8"
        )
        result = {
            "status": "updated",
            "changed_frequencies": sorted(changes),
            "frequency_results": update_details,
            "latest_source_observation_ist": status["latest_source_observation_ist"],
        }
        print(json.dumps(result, indent=2), flush=True)
        return result

    result = {
        "status": "no_changes",
        "message": (
            "The source returned no new validated periods. Existing live panels were "
            "left untouched, so the app continues to use its last successful data."
        ),
        "frequency_results": update_details,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run_refresh()
