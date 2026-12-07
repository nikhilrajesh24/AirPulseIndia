# AirPulseIndia

A reproducible data-quality and coverage audit for India's hourly air-quality monitoring network, followed by a focused PM2.5 forecasting project if the station histories pass validation.

## Phase 1: station coverage audit

The first deliverable is deliberately **not** a forecasting app. It checks whether PM2.5 observations are sufficiently complete across multiple Indian states before any modelling begins.

The audit uses the [XKDR India Air Quality Database](https://airquality.xkdr.org/), which provides station metadata and hourly CPCB observations through an API and monthly Parquet files.

### What it checks

- Actual dataset metadata and available export period
- CPCB station inventory and station-level PM2.5 availability
- Monthly observation counts and estimated hourly completeness
- Number of stations meeting the same consistency thresholds
- Geographic breadth: states and cities represented by strong stations
- Truncated API responses, missing months and suspicious over-counts

### Run locally

Python 3.11+ is recommended.

```bash
pip install -r requirements.txt
python scripts/coverage_audit.py
```

All audits require a private personal key from [XKDR signup](https://airquality.xkdr.org/signup). The public demo key is intentionally not used by the project scripts, to prevent silently auditing only its restricted 2024 data. Set:

**PowerShell**
```powershell
$env:AQI_API_KEY = "your_key_here"
$env:AUDIT_START = "2022-01-01"
$env:AUDIT_END = "2025-09-30"
python scripts/coverage_audit.py
```

Do not commit your personal API key. In GitHub Actions, add it under **Settings → Secrets and variables → Actions → New repository secret** with the name `AQI_API_KEY`.

For a multi-year coverage audit, set repository variables `AUDIT_START` and `AUDIT_END`. For the frequency-balanced audit, the workflow evaluates fixed daily, weekly and monthly history windows ending at the last complete published month. Then open **Actions → AirPulseIndia frequency-balanced audit → Run workflow**. The workflow reads the private secret automatically.

The script splits measurement requests by calendar year and stops if any response is truncated. It does not fill missing readings or silently repair records.

### Coverage bands

The first-pass thresholds are intentionally explicit and can be reviewed with the project guide:

- **Strong:** at least 80% estimated hourly coverage across the full audit window and at least 10/12 of included months with at least 80% coverage.
- **Usable:** at least 65% estimated hourly coverage and at least 9/12 of included months with at least 60% coverage.
- **Weak:** below the usable threshold.

For multi-year windows, the monthly counts are scaled proportionally to the number of included months. The station file distinguishes `audit_window_coverage_pct` (pooled over the entire selected period) from year-specific coverage and `minimum_annual_coverage_pct` (the weakest calendar year). For candidate selection, we additionally require at least three years meeting the strong annual threshold and a minimum annual coverage of 80%.

These are screening thresholds, not proof that the data are unbiased or suitable for health decisions. The final modelling panel will also be checked for long gaps, timestamp duplicates, outliers, station changes and consistent pollutant reporting.

### Outputs

The basic monthly-count coverage audit writes to `reports/`:

- `station_coverage.csv` — station-wise completeness and geographic metadata
- `state_summary.csv` — station counts by state and quality band
- `city_summary.csv` — station counts by city and quality band
- `coverage_summary.json` — source metadata, audit period and overall results
- `coverage_summary.md` — readable summary for project review

### Data source and attribution

Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Underlying sources: Central Pollution Control Board (CAAQM) and, where separately identified, the US Department of State via AirNow. This first audit filters to CPCB CAAQM stations for consistency. The compilation is released under CC BY 4.0; cite XKDR Forum and the source monitoring network.

The source publishes readings as received and does not perform gap filling, outlier removal or calibration. It is not validated for regulatory, legal or health decisions.

## Frequency-balanced coverage audit

Run `python scripts/frequency_audit.py` after setting `AQI_API_KEY`. This fetches daily PM2.5 aggregates for CPCB stations in quarter-sized date requests and compares daily, weekly and monthly candidate series over multiple history windows (3, 5, 7, 9 and 11 years). Weekly values are derived by AirPulseIndia from daily aggregates; weekly is not a native API aggregation frequency. Outputs include station-, city- and state-level frequency scores. The screening rules are published in `reports/frequency_audit_summary.md`.

A station passing aggregate screening is only a candidate. Before modelling, selected stations must also pass raw timestamp uniqueness, timestamp alignment, value and gap checks. The aggregate API does not expose enough detail to test these conditions.

## Project scope after the audit

Proceed only if the data support a geographically broad and sufficiently complete panel. The intended forecasting comparison is a small, explainable set of statistical, machine-learning and deep-learning approaches on one target: PM2.5. All models will use chronological rolling-origin evaluation, with transformations fitted only on each training window.


## Streamlit-ready daily panel

The raw hourly audit is strict by design. The app should initially use the daily PM2.5 panel, not raw hourly rows.

- `data/daily_pm25_app_panel.csv` — curated daily panel containing only stations that pass the daily completeness checks. It retains blank days rather than imputing them.
- `reports/app_ready_stations.csv` — exact station shortlist and quality metrics.
- `data/daily_pm25_panel.csv` — full 16-station diagnostic panel, including stations marked for review.

Daily means are calculated only when at least 18 of 24 hourly readings are valid. The daily station screen requires at least 90% eligible days in each year and no run of more than 7 ineligible days, with no duplicate timestamps, off-hour timestamps, invalid or negative values. The app-ready list currently contains six stations across Delhi, West Bengal, Bihar, Telangana and Uttar Pradesh (five cities).

For Streamlit Community Cloud, the app can read the curated CSV from the repository's raw GitHub URL. The app does not need the XKDR API key to read this committed panel. The private API key remains a GitHub Actions secret used by the audit and refresh workflows only.

See [DATA_SOURCES.md](DATA_SOURCES.md) for the full academic citation, underlying monitoring-network credit, CC BY 4.0 licence and credential-handling rules.
