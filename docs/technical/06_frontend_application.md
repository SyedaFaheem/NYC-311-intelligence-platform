# Streamlit Frontend - Technical Documentation

## Frontend Overview

The Streamlit frontend integrates historical analytics,
experimental prediction workflows, model performance
information and backend system status.

The existing application contains six functional pages.

The entry point is src/frontend/app.py.

## Application Architecture

| component | responsibility |
| --- | --- |
| Application entry | Application configuration and navigation |
| Session state | Preserve application interaction state |
| Page catalog | Define the six application destinations |
| Shared layout | Consistent sidebar, headings and footer |
| Historical analytics | Present validated historical results |
| API communication | Communicate with the local backend |
| Prediction pages | Present experimental modeling results |
| System status | Expose backend and model availability |
| Research warnings | Communicate usage restrictions |

## Application Pages

| page_id | page_title | responsibility | default_page |
| --- | --- | --- | --- |
| overview | Historical Overview | Historical KPIs, filters, analytics and exports | True |
| forecasting | Demand Forecasting | Historical demand and experimental forecasts | False |
| resolution | Resolution Prediction | Single and batch resolution estimates | False |
| anomaly | Anomaly Detection | Anomaly scores, flags and benchmark comparison | False |
| performance | Model Performance | Recorded evaluation results and limitations | False |
| system_status | System Status | Backend connectivity and model availability | False |

## Navigation Design

The Historical Overview is the default application page.

The project introduction is presented within the existing
Historical Overview page rather than a separate home page.

The application retains the six-page architecture
completed during Day 9.

## Entry-Point Functions

| function | available |
| --- | --- |
| render_foundation | True |
| render_project_introduction | True |
| make_page_renderer | True |
| build_navigation_pages | True |
| main | True |

These functions were checked through static inspection
of the existing application entry point.

## Source Module Inventory

| module | syntax_valid | functions |
| --- | --- | --- |
| src/frontend/__init__.py | True | 0 |
| src/frontend/api_client.py | True | 33 |
| src/frontend/app.py | True | 6 |
| src/frontend/components/__init__.py | True | 0 |
| src/frontend/components/charts.py | True | 6 |
| src/frontend/components/feedback.py | True | 4 |
| src/frontend/components/forms.py | True | 6 |
| src/frontend/components/layout.py | True | 6 |
| src/frontend/components/metrics.py | True | 3 |
| src/frontend/components/performance_charts.py | True | 5 |
| src/frontend/components/presentation.py | True | 8 |
| src/frontend/config.py | True | 7 |
| src/frontend/pages/__init__.py | True | 0 |
| src/frontend/pages/anomaly.py | True | 10 |
| src/frontend/pages/forecasting.py | True | 4 |
| src/frontend/pages/overview.py | True | 8 |
| src/frontend/pages/performance.py | True | 8 |
| src/frontend/pages/resolution.py | True | 6 |
| src/frontend/pages/system_status.py | True | 7 |
| src/frontend/services/__init__.py | True | 0 |
| src/frontend/services/analytics_service.py | True | 16 |
| src/frontend/services/anomaly_service.py | True | 11 |
| src/frontend/services/forecast_service.py | True | 6 |
| src/frontend/services/performance_service.py | True | 11 |
| src/frontend/services/resolution_service.py | True | 11 |
| src/frontend/services/system_status_service.py | True | 9 |
| src/frontend/state.py | True | 4 |

## Historical Analytics

The Historical Overview presents previously validated
service request metrics and analytical summaries.

Historical filters and exports support interactive
exploration of the preserved 2025 snapshot.

## Experimental Prediction Workflows

The Demand Forecasting, Resolution Prediction and Anomaly
Detection pages expose the existing experimental workflows.

The frontend communicates with the local backend through
the existing API integration.

Prediction results must be interpreted together with
their scientific limitations and research warnings.

## Model Performance

The Model Performance page presents previously recorded
evaluation results.

Displayed evaluation metrics are not evidence of live
production monitoring or continuous model retraining.

## Backend Connectivity

The System Status page provides backend connectivity,
model availability and system information.

Backend failure and recovery behavior were previously
included in the project's manual acceptance process.

The frontend must not treat unavailable backend responses
as successful predictions.

## Local Frontend Execution

After starting the existing local backend, launch the
frontend from the project root:

    python -m streamlit run src/frontend/app.py

Use the local application address reported by Streamlit.

The application is not launched during this documentation task.

## Validation Scope

Previous frontend regression and manual acceptance evidence
is retained.

Static source inspection in this task does not constitute
a new browser acceptance test.

## Research and Deployment Restrictions

The frontend remains a research and portfolio application.

Production readiness and public deployment remain disabled.
