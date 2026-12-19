# Application Execution Guide

## Project

NYC 311 Intelligence Platform

Version: 1.0.0

## Prerequisites

- A compatible Python environment
- Project dependencies
- Preserved historical data artifacts
- Required local model artifacts
- Existing application configuration

Run the following commands from the project root.

## Backend Execution

Start the FastAPI backend:

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Local backend:

http://127.0.0.1:8000/

Interactive API documentation:

http://127.0.0.1:8000/docs

OpenAPI specification:

http://127.0.0.1:8000/openapi.json

## Frontend Execution

In a separate terminal session, start Streamlit:

    python -m streamlit run src/frontend/app.py

Open the local application URL reported by Streamlit.

The conventional default is:

http://localhost:8501/

The actual URL may differ according to the existing
application configuration.

## Application Pages

| Page | Identifier |
|---|---|
| Historical Overview | `overview` |
| Demand Forecasting | `forecasting` |
| Resolution Prediction | `resolution` |
| Anomaly Detection | `anomaly` |
| Model Performance | `performance` |
| System Status | `system_status` |

## API Operations

| Method | Endpoint |
|---|---|
| GET | `/` |
| POST | `/api/v1/forecast/predict` |
| POST | `/api/v1/resolution/predict` |
| POST | `/api/v1/resolution/predict/batch` |
| POST | `/api/v1/anomaly/predict` |
| POST | `/api/v1/anomaly/predict/batch` |
| GET | `/health` |
| GET | `/ready` |
| GET | `/api/v1/models` |
| GET | `/api/v1/models/{model_name}` |

## Execution Verification

1. Confirm that the backend starts without exceptions.
2. Confirm that the frontend opens successfully.
3. Verify the project introduction and historical overview.
4. Navigate to System Status.
5. Verify backend connectivity and model availability.
6. Evaluate research workflows using appropriate inputs.

An HTTP success response alone does not establish
scientific model readiness.

## Backend Unavailability

If the backend is unavailable:

- Review the application status messages.
- Confirm that the local backend is running.
- Verify the configured backend destination.
- Refresh System Status.
- Do not interpret missing predictions as valid results.

## Model Artifact Safety

Only load trusted model artifacts.

Serialized Python model files can execute code during
deserialization and should not be loaded from
untrusted sources.

## Research Restrictions

- Production ready: No
- Public deployment enabled: No
- Models are experimental.
- Public repository publication remains unauthorized.

## Validation Scope

Task 10.5 verified the entry points, page inventory
and OpenAPI operation inventory.

No new live server session was started during this
documentation task.

Previous manual and automated acceptance evidence
remains available in the project reports.
