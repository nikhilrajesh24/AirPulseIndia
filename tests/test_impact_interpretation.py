import pandas as pd
import pytest

from scripts.impact_interpretation import (
    classify_pm25,
    daily_forecast_outlook,
    daily_history_context,
    longer_period_history_context,
    longer_term_forecast_context,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "Good"),
        (30, "Good"),
        (30.1, "Satisfactory"),
        (60, "Satisfactory"),
        (60.1, "Moderately polluted"),
        (90, "Moderately polluted"),
        (90.1, "Poor"),
        (120, "Poor"),
        (120.1, "Very Poor"),
        (250, "Very Poor"),
        (250.1, "Severe"),
    ],
)
def test_pm25_category_uses_cpcb_concentration_bands(value, expected):
    assert classify_pm25(value) == expected


@pytest.mark.parametrize("value", [-1, None, float("nan"), float("inf"), "not a number"])
def test_pm25_category_rejects_invalid_values(value):
    assert classify_pm25(value) is None


def test_daily_history_context_reports_latest_band_and_recent_elevated_days():
    result = daily_history_context([20, 35, 65, 80, 95, 100, 110, 70])

    assert result["category"] == "Moderately polluted"
    assert result["recent_elevated_days"] == 5
    assert result["recent_days"] == 7
    assert "local advisories" in result["planning_text"]


def test_daily_forecast_outlook_summarises_per_day_median_and_model_agreement():
    forecast = pd.DataFrame([
        {"target_date": "2026-12-01", "model": model, "forecast_pm25_ug_m3": value}
        for model, value in zip(
            ["a", "b", "c", "d", "e"], [25, 27, 29, 35, 80]
        )
    ] + [
        {"target_date": "2026-12-02", "model": model, "forecast_pm25_ug_m3": value}
        for model, value in zip(
            ["a", "b", "c", "d", "e"], [95, 100, 105, 110, 115]
        )
    ])

    result = daily_forecast_outlook(forecast)

    assert result["forecast_days"] == 2
    assert result["elevated_days"] == 1
    assert result["majority_agreement_days"] == 2
    assert list(result["table"]["Indicative PM2.5 category"]) == [
        "Satisfactory", "Poor"
    ]
    assert "not a probability" in result["caveat"]


def test_weekly_and_monthly_interpretations_do_not_assign_daily_categories():
    text = longer_period_history_context([10, 12, 14, 18], "Monthly")
    assert "not assigned daily CPCB PM2.5 categories" in text

    forecast = pd.DataFrame({
        "target_date": pd.date_range("2026-01-01", periods=3, freq="MS"),
        "model": ["a", "a", "a"],
        "forecast_pm25_ug_m3": [25, 28, 30],
    })
    longer = longer_term_forecast_context(forecast, "Monthly", 20)
    assert "higher longer-term outlook" in longer
    assert "do not apply daily CPCB PM2.5 categories" in longer
