from datetime import date

import numpy as np
import pandas as pd

from scripts.raw_candidate_validation import build_frequency_panel, longest_false_run, analyse_raw_station


STATION = {
    "station_id": "site_test",
    "station_name": "Test station",
    "city": "Test city",
    "state": "Test state",
    "history_start": "2020-01-01",
    "assignments": [],
}


def test_longest_false_run():
    assert longest_false_run([True, False, False, True, False]) == 2
    assert longest_false_run([True, True]) == 0


def test_daily_panel_requires_18_valid_hours():
    timestamps = list(pd.date_range("2024-01-01", periods=24 * 365, freq="h"))
    values = [25.0] * len(timestamps)
    # Make one day ineligible by removing 8 observations.
    remove = set(pd.date_range("2024-04-01", periods=8, freq="h"))
    hourly = pd.DataFrame({
        "collected_at": [x for x in timestamps if x not in remove],
        "value": [25.0] * (len(timestamps) - 8),
    })
    metrics, panel = build_frequency_panel(
        hourly, STATION,
        {"frequency": "daily", "window": "test", "start": "2024-01-01"},
        date(2024, 12, 31),
    )
    affected = panel.loc[panel["period_start"] == "2024-04-01"].iloc[0]
    assert affected["eligible"] == False
    assert np.isnan(affected["pm25_mean_ug_m3"])
    assert metrics["max_consecutive_missing_periods"] == 1


def test_weekly_panel_uses_five_of_seven_eligible_days():
    timestamps = pd.date_range("2020-01-06", "2020-12-27 23:00", freq="h")
    hourly = pd.DataFrame({"collected_at": timestamps, "value": 30.0})
    metrics, panel = build_frequency_panel(
        hourly, STATION,
        {"frequency": "weekly", "window": "test", "start": "2020-01-06"},
        date(2020, 12, 27),
    )
    assert metrics["eligible_periods"] == 51
    assert metrics["expected_periods"] == 51
    assert metrics["raw_frequency_screen_pass"] == False  # 51 < 104 weeks


def test_monthly_panel_checks_hour_count_not_only_days_with_data():
    timestamps = pd.date_range("2020-01-01", "2020-12-31 23:00", freq="h")
    # Remove 25% of observations in January, but retain valid values on all days.
    remove = set(pd.date_range("2020-01-01", periods=6, freq="h"))
    kept = [x for x in timestamps if x not in remove]
    hourly = pd.DataFrame({"collected_at": kept, "value": 30.0})
    metrics, panel = build_frequency_panel(
        hourly, STATION,
        {"frequency": "monthly", "window": "test", "start": "2020-01-01"},
        date(2020, 12, 31),
    )
    jan = panel.loc[panel["period_start"] == "2020-01-01"].iloc[0]
    assert jan["raw_hourly_observations"] == len(pd.date_range("2020-01-01", periods=744, freq="h")) - 6
    assert jan["eligible"] == True
    assert metrics["eligible_periods"] == 12


def test_duplicate_off_hour_and_negative_values_fail_raw_quality():
    times = list(pd.date_range("2024-01-01", periods=24 * 31, freq="h"))
    times += [pd.Timestamp("2024-01-01 00:00:00"), pd.Timestamp("2024-01-01 00:30:00")]
    values = [25.0] * (24 * 31) + [25.0, -1.0]
    raw = pd.DataFrame({
        "station_id": ["site_test"] * len(times),
        "parameter_name": ["PM2.5"] * len(times),
        "unit": ["µg/m³"] * len(times),
        "collected_at": times,
        "value": values,
    })
    station = {
        **STATION,
        "history_start": "2024-01-01",
        "assignments": [
            {"frequency": "daily", "window": "test", "start": "2024-01-01"}
        ],
    }
    summary, frequency_rows, _ = analyse_raw_station(station, raw, date(2024, 1, 31))
    assert summary["duplicate_excess_rows"] == 1
    assert summary["off_hour_rows"] == 1
    assert summary["negative_value_rows"] == 1
    assert frequency_rows[0]["raw_quality_pass"] == False
    assert frequency_rows[0]["final_candidate_pass"] == False
