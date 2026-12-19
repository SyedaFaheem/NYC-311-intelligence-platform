# Testing and Validation Guide

## Project

NYC 311 Intelligence Platform

## Automated Testing

Run the full project regression suite:

    python -m pytest -q

Run the frontend test suite:

    python -m pytest -q tests/test_frontend_analytics.py tests/test_frontend_anomaly.py tests/test_frontend_api_client.py tests/test_frontend_forecasting.py tests/test_frontend_foundation.py tests/test_frontend_integration.py tests/test_frontend_layout.py tests/test_frontend_performance.py tests/test_frontend_resolution.py tests/test_frontend_system_status.py

These commands are documented for future execution.

Task 10.5 did not rerun the regression suites.

## Test Inventory

- Test files: 23
- Frontend test files: 10

- `tests/test_anomaly_inference.py`
- `tests/test_api_anomaly.py`
- `tests/test_api_documentation.py`
- `tests/test_api_errors.py`
- `tests/test_api_forecast.py`
- `tests/test_api_foundation.py`
- `tests/test_api_registry.py`
- `tests/test_api_resolution.py`
- `tests/test_api_schemas.py`
- `tests/test_api_system.py`
- `tests/test_features.py`
- `tests/test_forecast_inference.py`
- `tests/test_frontend_analytics.py`
- `tests/test_frontend_anomaly.py`
- `tests/test_frontend_api_client.py`
- `tests/test_frontend_forecasting.py`
- `tests/test_frontend_foundation.py`
- `tests/test_frontend_integration.py`
- `tests/test_frontend_layout.py`
- `tests/test_frontend_performance.py`
- `tests/test_frontend_resolution.py`
- `tests/test_frontend_system_status.py`
- `tests/test_resolution_inference.py`

## Previous Automated Results

| Validation | Expected | Passed |
|---|---:|---:|
| Full regression | 1569 | 1569 |
| Frontend regression | 813 | 813 |

The latest full regression was completed in Task 10.3.

- Failed tests: 0
- Test errors: 0
- Skipped tests: 0
- Warnings: 143

The separate frontend regression warning count
has not been established in this documentation task.

## Manual Acceptance

The consolidated acceptance register contains
15 verified observations.

Eight observations were retained from earlier
frontend validation.

Seven outstanding observations were reported as
verified by the project developer during Task 10.3:

1. Historical CSV downloads
2. Resolution prediction batch workflow
3. Anomaly detection batch workflow
4. System Status model metadata
5. Narrow-window readability
6. Alternate theme readability
7. No unintended backend requests during observation

The seven confirmations were developer-reported.
Independent detailed browser evidence was limited.

All fifteen checks were not freshly retested
together in one browser session.

## Preservation Validation

Before and after reproduction activities, verify
the reference project artifacts.

The original permanent preservation baseline
contains 143 files.

Previous validation established:

- Exact fingerprint matches: 142
- Authorized notebook exceptions: 1
- Unresolved preservation issues: 0

The notebook exception was structurally reconciled.
Historical byte identity was not established.

A prospective fingerprint is now available for
future notebook preservation validation.

## Acceptance Limitations

Passing automated tests and manual acceptance
checks does not establish production readiness,
scientific generalization or public deployment safety.

The project remains a research and portfolio
demonstration application.
