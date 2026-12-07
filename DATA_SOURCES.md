# Data sources, API access and attribution

## Primary data compilation

The project uses the **India Air Quality Database**, maintained by **XKDR Forum**, accessed through the XKDR India Air Quality API.

Recommended citation:

> Patnaik, A. (2026). *India Air Quality Database*. XKDR Forum. https://doi.org/10.5281/zenodo.24869180

Project API: https://airquality.xkdr.org/

API documentation: https://github.com/xKDR/Air-Quality-Database/blob/main/docs/PUBLIC_API.md

## Underlying monitoring network

The current AirPulseIndia modelling audit filters to the **Central Pollution Control Board (CPCB) Continuous Ambient Air Quality Monitoring (CAAQM) network** for a consistent India-wide station population. The XKDR compilation also documents US Department of State monitors via AirNow, but those are not mixed into the CPCB station panel in this audit.

When describing or redistributing the dataset, credit both:
- India Air Quality Database, XKDR Forum
- Central Pollution Control Board (CPCB), CAAQM network

## Licence and limitations

The XKDR compilation is released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Provide attribution, link to the licence, indicate any aggregation or processing, and do not imply XKDR or CPCB endorses the project.

The source publishes monitoring observations as received. The compilation does not independently calibrate sensors or remove all outliers, and it is not validated for regulatory, legal or health decisions. AirPulseIndia performs project-specific completeness and timestamp checks but does not certify instrument accuracy.

## API key is a credential, not a citation

The `AQI_API_KEY` is an access credential issued by XKDR for API authentication. It is **not** the academic/data citation and must not appear in source files, reports, screenshots, application output or Git history.

Store it only as:
- a GitHub Actions repository secret named `AQI_API_KEY`, or
- a local environment variable with the same name.

The reports intentionally record the API provider, endpoint, source network, audit dates and citation, but never record the credential itself. The deployed Streamlit app should read validated, committed data and should not need the private API key.

## What the project does to the data

- The source's hourly PM2.5 observations are retrieved through XKDR API aggregation endpoints.
- Daily means are calculated by the source API from underlying hourly observations.
- Weekly means are derived by AirPulseIndia from daily means using the associated hourly observation counts as weights.
- Monthly means can be reconstructed from daily means weighted by hourly observation counts, or retrieved from the API's monthly aggregate endpoint.
- Completeness filters and aggregation rules are published in the audit reports.
- Missing periods are not silently filled. Forecast-model preprocessing, where needed, must be fitted within each training fold only.
