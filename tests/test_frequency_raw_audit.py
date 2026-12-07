from datetime import date

import pandas as pd

from scripts.frequency_raw_audit import (
    build_frequency_panel,
    consolidate_station_config,
    select_balanced_candidates,
)


def _score(station_id, city, state, frequency, window, coverage=95, min_annual=92, gap=1):
    return {
        "station_id": station_id,
        "station_name": station_id,
        "city_name": city,
        "state_name": state,
        "source": "cpcb_caaqm",
        "frequency": frequency,
        "window_name": window,
        "frequency_screen_pass": True,
        "coverage_pct": coverage,
        "minimum_annual_coverage_pct": min_annual,
        "max_consecutive_missing_periods": gap,
    }


def test_balanced_selection_limits_one_station_per_city_and_three_per_state():
    rows = [
        _score(f"delhi_{i}", f"DelhiCity{i}", "Delhi", "daily", "3y",
               coverage=99-i, min_annual=98-i, gap=i)
        for i in range(6)
    ]
    rows.extend([
        _score("same_city_1", "Patna", "Bihar", "daily", "3y"),
        _score("same_city_2", "Patna", "Bihar", "daily", "3y", coverage=90, min_annual=90),
        _score("kolkata_1", "Kolkata", "West Bengal", "daily", "3y"),
    ])
    selected = select_balanced_candidates(pd.DataFrame(rows))
    daily = selected[selected["frequency"] == "daily"]
    assert daily["city"].nunique() == len(daily)
    assert daily.groupby("state")["station_id"].nunique().max() <= 3
    assert "same_city_1" in set(daily["station_id"])
    assert "same_city_2" not in set(daily["station_id"])


def test_station_config_merges_frequency_memberships_and_uses_earliest_start():
    frame = pd.DataFrame([
        {"station_id": "a", "station_name": "A", "city": "Delhi", "state": "Delhi",
         "source": "cpcb_caaqm", "frequency": "daily", "window_name": "3y",
         "frequency_start": "2024-01-01"},
        {"station_id": "a", "station_name": "A", "city": "Delhi", "state": "Delhi",
         "source": "cpcb_caaqm", "frequency": "monthly", "window_name": "7y",
         "frequency_start": "2020-01-01"},
    ])
    stations = consolidate_station_config(frame)
    assert len(stations) == 1
    assert stations[0]["raw_audit_start"] == "2020-01-01"
    assert set(stations[0]["frequency_windows"]) == {"daily", "monthly"}


def _raw_hourly(start, days, missing_by_day=None):
    missing_by_day = missing_by_day or {}
    records = []
    for day in range(days):
        stamp = pd.Timestamp(start) + pd.Timedelta(days=day)
        missing = set(missing_by_day.get(day, []))
        for hour in range(24):
            if hour in missing:
                continue
            records.append({
                "collected_at": stamp + pd.Timedelta(hours=hour),
                "value": 10.0 + day + hour / 10,
            })
    return pd.DataFrame(records)


def test_daily_panel_requires_18_hours_and_keeps_ineligible_day_blank():
    station = {"station_id": "x", "station_name": "X", "city": "Delhi", "state": "Delhi"}
    raw = _raw_hourly("2024-01-01", 2, {1: list(range(8))})
    panel = build_frequency_panel(station, raw, "daily", date(2024, 1, 1), date(2024, 1, 2))
    assert panel.iloc[0]["eligible"]
    assert not panel.iloc[1]["eligible"]
    assert panel.iloc[1]["hourly_observations"] == 16
    assert pd.isna(panel.iloc[1]["pm25_mean_ug_m3"])


def test_weekly_panel_requires_five_eligible_days():
    station = {"station_id": "x", "station_name": "X", "city": "Delhi", "state": "Delhi"}
    raw = _raw_hourly(
        "2024-01-01", 14,
        {5: list(range(8)), 6: list(range(8)), 11: list(range(8)),
         12: list(range(8)), 13: list(range(8))},
    )
    panel = build_frequency_panel(station, raw, "weekly", date(2024, 1, 1), date(2024, 1, 14))
    assert len(panel) == 2
    assert panel.iloc[0]["eligible"]
    assert not panel.iloc[1]["eligible"]


def test_monthly_panel_requires_80_percent_of_expected_hourly_counts():
    station = {"station_id": "x", "station_name": "X", "city": "Delhi", "state": "Delhi"}
    raw = _raw_hourly("2024-01-01", 31)
    raw = raw[(raw["collected_at"].dt.day > 6) & (raw["collected_at"].dt.day < 31)]
    panel = build_frequency_panel(station, raw, "monthly", date(2024, 1, 1), date(2024, 1, 31))
    assert len(panel) == 1
    assert panel.iloc[0]["hourly_observations"] == 24 * 24
    assert panel.iloc[0]["eligible"]
