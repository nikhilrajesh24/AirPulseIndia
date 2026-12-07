from datetime import date

import pandas as pd

from scripts.hourly_validation import analyse_station


STATION = {
    "station_id": "site_test",
    "station_name": "Test station",
    "city": "Test city",
    "state": "Test state",
}


def _raw(times, values=None):
    values = values or [25.0] * len(times)
    return pd.DataFrame({
        "station_id": ["site_test"] * len(times),
        "parameter_name": ["PM2.5"] * len(times),
        "unit": ["µg/m³"] * len(times),
        "collected_at": times,
        "value": values,
    })


def test_hourly_validation_counts_unique_hours_and_passes_clean_data():
    times = pd.date_range("2024-01-01 00:00:00", periods=24 * 31, freq="h")
    raw = _raw(times)
    summary, details, daily_panel = analyse_station(STATION, raw, date(2024, 1, 1), date(2024, 1, 31))

    assert summary["total_raw_rows"] == 744
    assert summary["unique_valid_hourly_timestamps"] == 744
    assert summary["hourly_coverage_pct"] == 100.0
    assert summary["duplicate_excess_rows"] == 0
    assert summary["max_consecutive_missing_hours"] == 0
    assert summary["hourly_validation_status"] == "PASS"
    assert len([x for x in details if "month" in x]) == 1
    assert len(daily_panel) == 31
    assert all(row["eligible_for_forecasting"] for row in daily_panel)
    assert summary["daily_validation_status"] == "PASS"


def test_duplicate_and_off_hour_timestamps_are_flagged():
    times = list(pd.date_range("2024-01-01 00:00:00", periods=24 * 31, freq="h"))
    times += [pd.Timestamp("2024-01-01 00:00:00"), pd.Timestamp("2024-01-01 00:30:00")]
    raw = _raw(times)
    summary, _, _ = analyse_station(STATION, raw, date(2024, 1, 1), date(2024, 1, 31))

    assert summary["duplicate_excess_rows"] == 1
    assert summary["off_hour_timestamp_rows"] == 1
    assert summary["hourly_validation_status"] == "REVIEW"


def test_negative_and_extreme_values_are_flagged_without_deleting_extremes():
    times = pd.date_range("2024-01-01 00:00:00", periods=24 * 31, freq="h")
    values = [25.0] * len(times)
    values[0] = -1.0
    values[1] = 1100.0
    raw = _raw(times, values)
    summary, _, _ = analyse_station(STATION, raw, date(2024, 1, 1), date(2024, 1, 31))

    assert summary["negative_value_rows"] == 1
    assert summary["values_over_1000"] == 1
    assert summary["hourly_validation_status"] == "REVIEW"


def test_long_consecutive_gaps_are_detected():
    times = pd.date_range("2024-01-01 00:00:00", periods=24 * 31, freq="h")
    missing = set(times[100:100 + 100])
    kept = [t for t in times if t not in missing]
    raw = _raw(kept)
    summary, _, _ = analyse_station(STATION, raw, date(2024, 1, 1), date(2024, 1, 31))

    assert summary["max_consecutive_missing_hours"] == 100
    assert summary["gap_check"] == "review"
    assert summary["hourly_validation_status"] == "REVIEW"



def test_daily_means_are_blank_when_fewer_than_18_hours_are_available():
    times = list(pd.date_range("2024-01-01 00:00:00", periods=24 * 31, freq="h"))
    # Remove 8 consecutive hours from a day so it has only 16 valid hourly values.
    remove = set(pd.date_range("2024-01-10 00:00:00", periods=8, freq="h"))
    kept = [t for t in times if t not in remove]
    raw = _raw(kept)
    summary, _, daily_panel = analyse_station(
        STATION, raw, date(2024, 1, 1), date(2024, 1, 31)
    )

    affected = next(row for row in daily_panel if row["date"] == "2024-01-10")
    assert affected["hours_observed"] == 16
    assert affected["eligible_for_forecasting"] is False
    assert pd.isna(affected["pm25_daily_mean_ug_m3"])
    assert summary["daily_series_coverage_pct"] < 100
