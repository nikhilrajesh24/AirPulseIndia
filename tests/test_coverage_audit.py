from datetime import date

import pandas as pd

from scripts.coverage_audit import calculate_station_coverage, grouped_summary


def _month_count(year: int, month: int, share: float) -> dict:
    period = pd.Period(f"{year}-{month:02d}", freq="M")
    return {
        "station_id": "unused",
        "month_key": str(period),
        "n": round(period.days_in_month * 24 * share),
    }


def _fixture():
    stations = pd.DataFrame([
        {
            "station_id": "strong_1",
            "station_name": "Strong station",
            "city_name": "City A",
            "state_name": "State A",
            "source": "cpcb_caaqm",
            "parameters": ["PM2.5", "PM10"],
        },
        {
            "station_id": "usable_1",
            "station_name": "Usable station",
            "city_name": "City B",
            "state_name": "State B",
            "source": "cpcb_caaqm",
            "parameters": ["PM2.5"],
        },
        {
            "station_id": "weak_1",
            "station_name": "Weak station",
            "city_name": "City C",
            "state_name": "State C",
            "source": "cpcb_caaqm",
            "parameters": ["PM2.5"],
        },
    ])

    rows = []
    for month in range(1, 13):
        strong_share = 1.0 if month <= 11 else 0.0
        usable_share = 1.0 if month <= 9 else 0.0
        weak_share = 1.0 if month <= 6 else 0.0
        for station_id, share in (
            ("strong_1", strong_share),
            ("usable_1", usable_share),
            ("weak_1", weak_share),
        ):
            row = _month_count(2024, month, share)
            row["station_id"] = station_id
            rows.append(row)
    monthly = pd.DataFrame(rows)
    return stations, monthly


def test_classifies_stations_using_annual_and_monthly_coverage():
    stations, monthly = _fixture()
    result = calculate_station_coverage(
        stations, monthly, date(2024, 1, 1), date(2024, 12, 31)
    ).set_index("station_id")

    assert result.loc["strong_1", "quality_band"] == "strong"
    assert result.loc["strong_1", "months_at_least_80pct"] == 11
    assert result.loc["usable_1", "quality_band"] == "usable"
    assert result.loc["usable_1", "months_at_least_60pct"] == 9
    assert result.loc["weak_1", "quality_band"] == "weak"


def test_missing_months_are_counted_as_zero_coverage():
    stations, monthly = _fixture()
    result = calculate_station_coverage(
        stations, monthly, date(2024, 1, 1), date(2024, 12, 31)
    ).set_index("station_id")

    assert result.loc["strong_1", "coverage_2024-12"] == 0
    assert result.loc["strong_1", "minimum_monthly_coverage_pct"] == 0


def test_summary_counts_states_and_quality_bands():
    stations, monthly = _fixture()
    result = calculate_station_coverage(
        stations, monthly, date(2024, 1, 1), date(2024, 12, 31)
    )
    summary = grouped_summary(result, "state_name").set_index("state_name")

    assert summary.loc["State A", "strong"] == 1
    assert summary.loc["State B", "usable"] == 1
    assert summary.loc["State C", "weak"] == 1


def test_stations_without_pm25_are_excluded():
    stations, monthly = _fixture()
    stations.loc[len(stations)] = {
        "station_id": "no_pm25",
        "station_name": "PM10 only",
        "city_name": "City D",
        "state_name": "State D",
        "source": "cpcb_caaqm",
        "parameters": ["PM10", "NO2"],
    }
    rows = []
    for month in range(1, 13):
        row = _month_count(2024, month, 1.0)
        row["station_id"] = "no_pm25"
        rows.append(row)
    monthly = pd.concat([monthly, pd.DataFrame(rows)], ignore_index=True)

    result = calculate_station_coverage(
        stations, monthly, date(2024, 1, 1), date(2024, 12, 31)
    )
    assert "no_pm25" not in set(result["station_id"])



def test_multiyear_screening_does_not_accept_one_good_year_and_one_missing_year():
    stations = pd.DataFrame([{
        "station_id": "multi_year",
        "station_name": "Multi-year station",
        "city_name": "City",
        "state_name": "State",
        "source": "cpcb_caaqm",
        "parameters": ["PM2.5"],
    }])
    rows = []
    for year in (2023, 2024):
        for month in range(1, 13):
            row = _month_count(year, month, 1.0 if year == 2023 else 0.0)
            row["station_id"] = "multi_year"
            rows.append(row)
    result = calculate_station_coverage(
        stations, pd.DataFrame(rows), date(2023, 1, 1), date(2024, 12, 31)
    ).iloc[0]

    assert result["quality_band"] == "weak"
    assert result["years_with_data"] == 1
    assert result["years_meeting_strong_threshold"] == 1
    assert result["minimum_annual_coverage_pct"] == 0
