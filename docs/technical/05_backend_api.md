# FastAPI Backend - Technical Documentation

## Backend Overview

The FastAPI backend provides the application interface for
experimental prediction services, model metadata and
system information.

The backend entry point is src/api/main.py.

## Backend Responsibilities

| component | responsibility |
| --- | --- |
| Application foundation | FastAPI application configuration |
| Request validation | Validate supported request inputs |
| Response contracts | Return structured API responses |
| Forecast inference | Expose experimental demand forecasts |
| Resolution inference | Expose single and batch estimates |
| Anomaly inference | Expose single and batch anomaly results |
| Model registry | Provide model availability and metadata |
| System endpoints | Expose health and readiness information |
| Error handling | Provide structured failure information |

## Source Module Inventory

| module | syntax_valid | classes | functions |
| --- | --- | --- | --- |
| src/api/__init__.py | True | 0 | 0 |
| src/api/config.py | True | 1 | 5 |
| src/api/dependencies.py | True | 0 | 4 |
| src/api/documentation.py | True | 0 | 3 |
| src/api/exceptions.py | True | 0 | 9 |
| src/api/lifecycle.py | True | 0 | 1 |
| src/api/logging_config.py | True | 1 | 2 |
| src/api/main.py | True | 1 | 3 |
| src/api/middleware.py | True | 1 | 5 |
| src/api/routers/__init__.py | True | 0 | 0 |
| src/api/routers/anomaly.py | True | 0 | 2 |
| src/api/routers/forecast.py | True | 0 | 1 |
| src/api/routers/health.py | True | 0 | 2 |
| src/api/routers/metadata.py | True | 0 | 3 |
| src/api/routers/resolution.py | True | 0 | 3 |
| src/api/schemas/__init__.py | True | 0 | 0 |
| src/api/schemas/anomaly.py | True | 4 | 0 |
| src/api/schemas/common.py | True | 4 | 1 |
| src/api/schemas/errors.py | True | 3 | 0 |
| src/api/schemas/forecast.py | True | 2 | 0 |
| src/api/schemas/metadata.py | True | 3 | 0 |
| src/api/schemas/resolution.py | True | 5 | 0 |
| src/api/schemas/system.py | True | 3 | 0 |
| src/api/services/__init__.py | True | 0 | 0 |
| src/api/services/anomaly_service.py | True | 0 | 4 |
| src/api/services/forecast_service.py | True | 0 | 2 |
| src/api/services/metadata_service.py | True | 0 | 5 |
| src/api/services/model_registry.py | True | 4 | 11 |
| src/api/services/resolution_service.py | True | 0 | 3 |

Source modules were inspected using Python abstract syntax
tree parsing. No backend application was started.

## API Operations

| method | path | purpose |
| --- | --- | --- |
| GET | / | Application overview |
| GET | /health | Health information |
| GET | /ready | Readiness information |
| GET | /api/v1/models | Model inventory |
| GET | /api/v1/models/{model_name} | Model metadata |
| POST | /api/v1/forecast/predict | Demand forecasting |
| POST | /api/v1/resolution/predict | Single resolution prediction |
| POST | /api/v1/resolution/predict/batch | Batch resolution prediction |
| POST | /api/v1/anomaly/predict | Single anomaly detection |
| POST | /api/v1/anomaly/predict/batch | Batch anomaly detection |

The ten operations reconcile with the previously validated
Task 10.5 API operation inventory.

Framework-generated documentation routes are not included
in this count.

## Request and Response Contracts

The API uses structured request and response validation.

Prediction requests must follow the existing API schemas.

Single and batch operations are documented separately.

The exact field-level contracts are defined by the existing
backend implementation and generated OpenAPI specification.

This document does not introduce replacement request schemas.

## Local Backend Execution

From the project root, use the existing command:

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

The local API address is:

    http://127.0.0.1:8000

Interactive API documentation is available through the
existing FastAPI documentation route when the backend is running:

    http://127.0.0.1:8000/docs

The OpenAPI specification is available through:

    http://127.0.0.1:8000/openapi.json

These commands are documented but are not executed in this task.

## Health and Readiness

Health information and readiness information serve different
purposes.

A successful health response does not establish model
availability, scientific validity or production readiness.

Readiness and model inventory responses should be examined
before submitting prediction requests.

## Model Artifact Safety

The backend relies on existing local modeling artifacts.

Serialized model artifacts must originate from trusted
and reviewed sources.

No model artifacts are deserialized by this documentation task.

## Error Handling

The backend includes existing validation and error handling
workflows.

Invalid requests, unavailable artifacts and connectivity
failures should not be interpreted as valid predictions.

## Deployment Restrictions

The backend is documented for local research use.

Public deployment, production certification and operational
municipal integration are outside the approved project scope.
