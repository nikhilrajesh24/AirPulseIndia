"""Plain-language context for PM2.5 history and forecasts.

This module deliberately does not calculate India's overall National AQI. It only
maps daily PM2.5 concentrations to CPCB's published PM2.5 concentration bands and
adds transparent, descriptive summaries to the app.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


# CPCB PM2.5 concentration bands for the 24-hour sub-index (µg/m³).
# The app labels these as indicative because an eligible daily panel row can
# contain 18-23 valid hourly readings, rather than a complete 24-hour record.
PM25_BANDS = (
    ("Good", 30.0),
    ("Satisfactory", 60.0),
    ("Moderately polluted", 90.0),
    ("Poor", 120.0),
    ("Very Poor", 250.0),
    ("Severe", math.inf),
)

CATEGORY_GUIDANCE = {
    "Good": (
        "CPCB describes this band as having minimal health impact."
    ),
    "Satisfactory": (
        "CPCB notes that unusually sensitive people may experience minor breathing discomfort."
    ),
    "Moderately polluted": (
        "People with lung or heart conditions, children and older adults may experience "
        "breathing discomfort, particularly during prolonged outdoor exertion."
    ),
    "Poor": (
        "Prolonged exposure may cause breathing discomfort, including among people without "
        "known health conditions."
    ),
    "Very Poor": (
        "Prolonged exposure can increase the risk of respiratory illness; the effect may be "
        "more pronounced for people with lung or heart conditions."
    ),
    "Severe": (
        "This is a very high PM2.5 band. Respiratory effects can occur even in otherwise "
        "healthy people, with more serious effects for people with existing lung or heart disease."
    ),
}

CATEGORY_ORDER = [name for name, _ in PM25_BANDS]


def classify_pm25(value: Any) -> str | None:
    """Return an indicative CPCB PM2.5 concentration band for a daily value."""
    try:
        concentration = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(concentration) or concentration < 0:
        return None
    for label, upper_bound in PM25_BANDS:
        if concentration <= upper_bound:
            return label
    return "Severe"


def _clean_values(values: Any) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 0:
            cleaned.append(number)
    return cleaned


def daily_history_context(values: Any) -> dict[str, Any]:
    """Summarise the latest daily category, recent persistence and practical context."""
    cleaned = _clean_values(values)
    if not cleaned:
        return {}

    latest = cleaned[-1]
    category = classify_pm25(latest)
    recent = cleaned[-7:]
    elevated = sum(
        1 for value in recent
        if CATEGORY_ORDER.index(classify_pm25(value)) >= CATEGORY_ORDER.index("Moderately polluted")
    )
    recent_text = (
        f"Of the latest {len(recent)} usable daily readings, {elevated} were in the "
        "Moderately polluted band or higher."
    )

    trend_text = ""
    if len(cleaned) >= 14:
        previous_mean = float(np.mean(cleaned[-14:-7]))
        recent_mean = float(np.mean(cleaned[-7:]))
        tolerance = max(1.0, abs(previous_mean) * 0.05)
        if recent_mean > previous_mean + tolerance:
            trend_text = (
                f"The average across the latest seven usable days is {recent_mean:.1f} µg/m³, "
                f"up from {previous_mean:.1f} µg/m³ across the seven before that."
            )
        elif recent_mean < previous_mean - tolerance:
            trend_text = (
                f"The average across the latest seven usable days is {recent_mean:.1f} µg/m³, "
                f"down from {previous_mean:.1f} µg/m³ across the seven before that."
            )
        else:
            trend_text = (
                f"The latest seven usable days average {recent_mean:.1f} µg/m³, broadly in line "
                f"with the seven before them ({previous_mean:.1f} µg/m³)."
            )

    if elevated:
        planning = (
            "For schools, employers and teams with outdoor work, this pattern is a prompt to "
            "check the latest local advisories, keep outdoor-heavy plans flexible and consider "
            "ways to reduce prolonged exertion for people who may be more sensitive. It is not "
            "an instruction to close a school or stop work."
        )
    else:
        planning = (
            "The latest usable readings do not show a Moderately polluted-or-higher day. "
            "Schools, employers and outdoor-work teams should still follow local advisories; "
            "a short run of readings cannot guarantee that conditions will stay the same."
        )

    return {
        "category": category,
        "health_context": CATEGORY_GUIDANCE[category],
        "recent_text": recent_text,
        "trend_text": trend_text,
        "planning_text": planning,
        "recent_elevated_days": elevated,
        "recent_days": len(recent),
    }


def longer_period_history_context(values: Any, frequency: str) -> str:
    """Explain weekly/monthly readings as persistence and trend, not daily categories."""
    cleaned = _clean_values(values)
    if not cleaned:
        return (
            f"No usable {frequency.lower()} averages are available for a longer-term "
            "interpretation yet."
        )

    latest = cleaned[-1]
    median = float(np.median(cleaned))
    if latest > median * 1.05:
        comparison = (
            f"The latest {frequency.lower()} average ({latest:.1f} µg/m³) is above this "
            f"station's historical median ({median:.1f} µg/m³)."
        )
        planning = (
            "For organisations with sustained outdoor activity, that is a reason to keep an "
            "eye on daily local advisories and review existing exposure precautions."
        )
    elif latest < median * 0.95:
        comparison = (
            f"The latest {frequency.lower()} average ({latest:.1f} µg/m³) is below this "
            f"station's historical median ({median:.1f} µg/m³)."
        )
        planning = (
            "That is an improvement against this station's own history, but short pollution "
            "spikes can be hidden inside a longer average. Daily advisories still matter."
        )
    else:
        comparison = (
            f"The latest {frequency.lower()} average ({latest:.1f} µg/m³) is close to this "
            f"station's historical median ({median:.1f} µg/m³)."
        )
        planning = (
            "For schools, employers and outdoor-work teams, use this as background context; "
            "check daily local advisories before making decisions about outdoor activity."
        )

    return " ".join([
        comparison,
        planning,
        "Weekly and monthly averages show whether levels are persisting or shifting over time. "
        "They are not assigned daily CPCB PM2.5 categories.",
    ])


def daily_forecast_outlook(forecast: pd.DataFrame) -> dict[str, Any]:
    """Summarise daily forecast categories using the median model output per date."""
    required = {"target_date", "model", "forecast_pm25_ug_m3"}
    if forecast.empty or not required.issubset(forecast.columns):
        return {"summary_text": "A daily category outlook is not available for these forecasts.",
                "planning_text": "", "table": pd.DataFrame()}

    data = forecast[list(required)].copy()
    data["target_date"] = pd.to_datetime(data["target_date"], errors="coerce")
    data["forecast_pm25_ug_m3"] = pd.to_numeric(
        data["forecast_pm25_ug_m3"], errors="coerce"
    )
    data = data.dropna(subset=["target_date", "forecast_pm25_ug_m3"])
    data = data[np.isfinite(data["forecast_pm25_ug_m3"]) & (data["forecast_pm25_ug_m3"] >= 0)]
    rows = []

    for target_date, group in data.groupby("target_date", sort=True):
        values = group["forecast_pm25_ug_m3"].astype(float).tolist()
        categories = [classify_pm25(value) for value in values]
        categories = [value for value in categories if value is not None]
        if not categories:
            continue
        central_value = float(np.median(values))
        central_category = classify_pm25(central_value)
        agreement = sum(category == central_category for category in categories)
        rank_values = [CATEGORY_ORDER.index(category) for category in categories]
        rows.append({
            "Forecast date": target_date.strftime("%d %b %Y"),
            "Median across model forecasts (µg/m³)": round(central_value, 1),
            "Indicative PM2.5 category": central_category,
            "Methods in this category": f"{agreement} of {len(categories)}",
            "Category spread across methods": (
                CATEGORY_ORDER[min(rank_values)]
                if min(rank_values) == max(rank_values)
                else f"{CATEGORY_ORDER[min(rank_values)]} to {CATEGORY_ORDER[max(rank_values)]}"
            ),
            "_category_rank": CATEGORY_ORDER.index(central_category),
            "_agreement": agreement,
            "_model_count": len(categories),
            "_spread": min(rank_values) != max(rank_values),
        })

    table = pd.DataFrame(rows)
    if table.empty:
        return {"summary_text": "The available model outputs could not be classified.",
                "planning_text": "", "table": pd.DataFrame()}

    elevated_days = int(
        (table["_category_rank"] >= CATEGORY_ORDER.index("Moderately polluted")).sum()
    )
    majority_days = int((table["_agreement"] > table["_model_count"] / 2).sum())
    spread_days = int(table["_spread"].sum())
    total_days = int(len(table))

    if elevated_days:
        summary_text = (
            f"Using the median of the available model forecasts for each date, "
            f"{elevated_days} of {total_days} forecast days fall in the Moderately polluted "
            "band or higher. This is a model-based outlook, not a measurement."
        )
        planning_text = (
            "For schools, employers and businesses with outdoor teams, use this as an early "
            "planning signal: check local official advisories, keep outdoor-heavy activities "
            "flexible and review existing exposure precautions. The forecast does not, by "
            "itself, mean that schools should close or operations should stop."
        )
    else:
        summary_text = (
            f"The median of the available model forecasts stays below the Moderately polluted "
            f"band on all {total_days} forecast days. That is an encouraging model outlook, "
            "not a guarantee of safe conditions."
        )
        planning_text = (
            "Schools, employers and outdoor-work teams can continue routine monitoring and "
            "should still check local official advisories, particularly before prolonged "
            "outdoor activity."
        )

    agreement_text = (
        f"More than half of the available methods fall in the same category as that day's "
        f"median forecast on {majority_days} of {total_days} days."
    )
    if spread_days:
        agreement_text += (
            f" On {spread_days} days, the methods span more than one category, so the exact "
            "band is less settled."
        )
    caveat = (
        "The daily category is based on the median of the model outputs for each date. "
        "The agreement count is not a probability or confidence interval. CPCB's PM2.5 "
        "breakpoints refer to 24-hour concentrations; AirPulse accepts daily averages with "
        "at least 18 valid hourly readings, so these labels are indicative. This is not the "
        "official National AQI, which uses multiple pollutants."
    )

    display_table = table.drop(
        columns=["_category_rank", "_agreement", "_model_count", "_spread"]
    )
    return {
        "summary_text": summary_text,
        "agreement_text": agreement_text,
        "planning_text": planning_text,
        "caveat": caveat,
        "table": display_table,
        "elevated_days": elevated_days,
        "forecast_days": total_days,
        "majority_agreement_days": majority_days,
    }


def longer_term_forecast_context(
    forecast: pd.DataFrame, frequency: str, latest_observation: float
) -> str:
    """Give weekly/monthly forecasts trend context without daily AQI categories."""
    if forecast.empty:
        return ""

    grouped = forecast.copy()
    grouped["target_date"] = pd.to_datetime(grouped["target_date"], errors="coerce")
    grouped["forecast_pm25_ug_m3"] = pd.to_numeric(
        grouped["forecast_pm25_ug_m3"], errors="coerce"
    )
    grouped = grouped.dropna(subset=["target_date", "forecast_pm25_ug_m3"])
    if grouped.empty:
        return ""

    period_centre = grouped.groupby("target_date")["forecast_pm25_ug_m3"].median()
    horizon_centre = float(period_centre.median())
    latest = float(latest_observation)
    tolerance = max(1.0, abs(latest) * 0.05)

    if horizon_centre > latest + tolerance:
        direction = (
            f"The middle of the forecast horizon is around {horizon_centre:.1f} µg/m³, "
            f"above the latest usable {frequency.lower()} average of {latest:.1f} µg/m³."
        )
        planning = (
            "That points to a higher longer-term outlook. Organisations with outdoor-facing "
            "activities can use it as a reason to monitor daily advisories more closely and "
            "review exposure precautions."
        )
    elif horizon_centre < latest - tolerance:
        direction = (
            f"The middle of the forecast horizon is around {horizon_centre:.1f} µg/m³, "
            f"below the latest usable {frequency.lower()} average of {latest:.1f} µg/m³."
        )
        planning = (
            "That points to a lower longer-term outlook, although individual days can still "
            "be worse. Use daily local advisories for decisions about outdoor activity."
        )
    else:
        direction = (
            f"The middle of the forecast horizon is around {horizon_centre:.1f} µg/m³, "
            f"broadly in line with the latest usable {frequency.lower()} average of "
            f"{latest:.1f} µg/m³."
        )
        planning = (
            "For schools, employers and outdoor-work teams, this is a signal to keep normal "
            "monitoring in place rather than assume conditions will change materially."
        )

    return " ".join([
        direction,
        planning,
        "We do not apply daily CPCB PM2.5 categories to weekly or monthly forecasts; these "
        "averages are used to describe the longer-term direction, not day-specific exposure.",
    ])
