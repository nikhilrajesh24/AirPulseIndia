from datetime import date

import pandas as pd

from scripts.frequency_audit import score_station_frequency, longest_false_run


def test_longest_false_run():
    assert longest_false_run([True, False, False, True, False]) == 2
    assert longest_false_run([True, True]) == 0


def test_daily_weekly_monthly_full_year_pass():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    daily = pd.DataFrame({
        "date": dates,
        "n": [24] * len(dates),
        "mean": [30.0] * len(dates),
    })
    for frequency in ("daily", "weekly", "monthly"):
        result = score_station_frequency(daily, date(2024, 1, 1), date(2024, 12, 31), frequency)
        assert result["frequency_screen_pass"] is True
        assert result["coverage_pct"] == 100.0


def test_daily_long_gap_fails_even_when_overall_coverage_is_high():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    daily = pd.DataFrame({
        "date": dates,
        "n": [0 if 50 <= i < 60 else 24 for i in range(len(dates))],
        "mean": [None if 50 <= i < 60 else 30.0 for i in range(len(dates))],
    })
    result = score_station_frequency(daily, date(2024, 1, 1), date(2024, 12, 31), "daily")
    assert result["max_consecutive_missing_periods"] == 10
    assert result["frequency_screen_pass"] is False


def test_monthly_requires_hourly_count_coverage_and_enough_months():
    dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    # First 3 months are below 80% of expected hours.
    ns = [10 if d.month <= 3 else 24 for d in dates]
    daily = pd.DataFrame({"date": dates, "n": ns, "mean": [30.0] * len(dates)})
    result = score_station_frequency(daily, date(2020, 1, 1), date(2020, 12, 31), "monthly")
    assert result["observations_eligible"] == 9
    assert result["frequency_screen_pass"] is False
