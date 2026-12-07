from datetime import date

import pandas as pd

from scripts.live_refresh import (
    clean_station_readings,
    completed_period_end,
    has_common_calendar,
    merge_recent_rows,
    refresh_start,
)


def _panel_rows():
    rows = []
    for station in ["a", "b"]:
        for day in range(1, 4):
            rows.append({
                "station_id": station,
                "station_name": station,
                "city": "Test city",
                "state": "Test state",
                "frequency": "daily",
                "period_start": pd.Timestamp(2026, 11, day),
                "period_end": pd.Timestamp(2026, 11, day),
                "pm25_mean_ug_m3": float(day),
                "hourly_observations": 24,
                "expected_hourly_observations": 24,
                "eligible": True,
            })
    return pd.DataFrame(rows)


def test_incremental_windows_overlap_recent_history_and_align_calendar_periods():
    daily = pd.DataFrame({"period_start": pd.date_range("2026-11-01", periods=10, freq="D")})
    weekly = pd.DataFrame({"period_start": pd.date_range("2026-10-05", periods=5, freq="7D")})
    monthly = pd.DataFrame({"period_start": pd.date_range("2026-06-01", periods=5, freq="MS")})

    assert refresh_start(daily, "daily") == date(2026, 11, 3)
    assert refresh_start(weekly, "weekly") == date(2026, 10, 19)
    assert refresh_start(monthly, "monthly") == date(2026, 8, 1)


def test_only_completed_week_and_month_are_published():
    assert completed_period_end("daily", date(2026, 11, 24)) == date(2026, 11, 24)
    assert completed_period_end("weekly", date(2026, 11, 24)) == date(2026, 11, 22)
    assert completed_period_end("monthly", date(2026, 11, 24)) == date(2026, 10, 31)
    assert completed_period_end("monthly", date(2026, 11, 30)) == date(2026, 11, 30)


def test_incremental_raw_validation_rejects_duplicate_timestamps():
    raw = pd.DataFrame({
        "station_id": ["a", "a"],
        "parameter_name": ["PM2.5", "PM2.5"],
        "unit": ["µg/m³", "µg/m³"],
        "collected_at": ["2026-11-24 10:00:00", "2026-11-24 10:00:00"],
        "value": [10.0, 12.0],
    })
    cleaned, issue = clean_station_readings(raw, "a")
    assert cleaned.empty
    assert issue == "duplicate hourly timestamp"


def test_incremental_raw_validation_keeps_valid_hourly_rows():
    raw = pd.DataFrame({
        "station_id": ["a", "a"],
        "parameter_name": ["PM2.5", "PM2.5"],
        "unit": ["µg/m³", "µg/m³"],
        "collected_at": ["2026-11-24 10:00:00", "2026-11-24 11:00:00"],
        "value": [10.0, 12.0],
    })
    cleaned, issue = clean_station_readings(raw, "a")
    assert issue is None
    assert len(cleaned) == 2
    assert cleaned["value"].tolist() == [10.0, 12.0]


def test_partial_period_does_not_erase_a_previously_complete_average():
    old = _panel_rows()
    new_rows = []
    for station in ["a", "b"]:
        for day in range(2, 5):
            new_rows.append({
                "station_id": station,
                "station_name": station,
                "city": "Test city",
                "state": "Test state",
                "frequency": "daily",
                "period_start": pd.Timestamp(2026, 11, day),
                "period_end": pd.Timestamp(2026, 11, day),
                "pm25_mean_ug_m3": float(day * 10) if station == "a" else float("nan"),
                "hourly_observations": 24 if station == "a" else 4,
                "expected_hourly_observations": 24,
                "eligible": station == "a",
            })
    merged = merge_recent_rows(
        old, pd.DataFrame(new_rows), date(2026, 11, 2), date(2026, 11, 4)
    )
    b_day_2 = merged[
        (merged["station_id"] == "b")
        & (merged["period_start"] == pd.Timestamp("2026-11-02"))
    ]
    b_day_4 = merged[
        (merged["station_id"] == "b")
        & (merged["period_start"] == pd.Timestamp("2026-11-04"))
    ]
    assert b_day_2.iloc[0]["pm25_mean_ug_m3"] == 2.0
    assert pd.isna(b_day_4.iloc[0]["pm25_mean_ug_m3"])


def test_lower_coverage_refresh_does_not_replace_a_better_supported_value():
    old = _panel_rows()
    new = old.copy()
    new.loc[
        (new["station_id"] == "a")
        & (new["period_start"] == pd.Timestamp("2026-11-02")),
        ["pm25_mean_ug_m3", "hourly_observations"],
    ] = [99.0, 18]

    merged = merge_recent_rows(
        old, new, date(2026, 11, 2), date(2026, 11, 2)
    )
    saved = merged[
        (merged["station_id"] == "a")
        & (merged["period_start"] == pd.Timestamp("2026-11-02"))
    ].iloc[0]
    assert saved["pm25_mean_ug_m3"] == 2.0
    assert saved["hourly_observations"] == 24


def test_merge_replaces_good_station_rows_but_preserves_rejected_station_history():
    old = _panel_rows()
    new_rows = []
    for station in ["a", "b"]:
        for day in range(2, 5):
            new_rows.append({
                "station_id": station,
                "station_name": station,
                "city": "Test city",
                "state": "Test state",
                "frequency": "daily",
                "period_start": pd.Timestamp(2026, 11, day),
                "period_end": pd.Timestamp(2026, 11, day),
                "pm25_mean_ug_m3": float(day * 10) if station == "a" else float("nan"),
                "hourly_observations": 24,
                "expected_hourly_observations": 24,
                "eligible": station == "a",
            })
    new = pd.DataFrame(new_rows)

    merged = merge_recent_rows(
        old, new, date(2026, 11, 2), date(2026, 11, 4), {"b"}
    )
    a_day_2 = merged[(merged["station_id"] == "a") & (merged["period_start"] == pd.Timestamp("2026-11-02"))]
    b_day_2 = merged[(merged["station_id"] == "b") & (merged["period_start"] == pd.Timestamp("2026-11-02"))]
    b_day_4 = merged[(merged["station_id"] == "b") & (merged["period_start"] == pd.Timestamp("2026-11-04"))]

    assert a_day_2.iloc[0]["pm25_mean_ug_m3"] == 20.0
    assert b_day_2.iloc[0]["pm25_mean_ug_m3"] == 2.0
    assert pd.isna(b_day_4.iloc[0]["pm25_mean_ug_m3"])
    assert has_common_calendar(merged)
