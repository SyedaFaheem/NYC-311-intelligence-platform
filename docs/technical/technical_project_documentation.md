# NYC 311 Intelligence Platform - Final Technical Documentation

Project version: 1.0.0

Historical analysis period: 2025

Development stage: Day 10 - Final project documentation

Document status: Local technical documentation

Publication status: Not approved

## Executive Technical Summary

The NYC 311 Intelligence Platform integrates historical
data engineering, descriptive analytics, feature engineering,
three experimental modeling systems, a FastAPI backend and
a six-page Streamlit application.

The project is based on 3,655,041 historical service requests.

The previously recorded full automated regression contains
1,569 passed tests.

The platform remains a research and portfolio demonstration
project rather than a production municipal service.

## Contents

1. Project Technical Overview
2. Data Engineering and Analytics
3. Feature Engineering
4. Machine Learning Systems
5. Backend API
6. Frontend Application
7. Testing and Reproducibility
8. Limitations and Responsible Use

## Chapter 1 - Project Technical Overview

## NYC 311 Intelligence Platform - Technical Overview

### Project Identity

The NYC 311 Intelligence Platform is an end-to-end data
engineering, analytics and experimental machine learning
project developed using historical 2025 NYC 311 service requests.

The platform combines historical analysis with experimental
predictive modeling and an interactive application.

It is intended for research, education and portfolio
demonstration rather than operational municipal decision-making.

### Technical Specifications

| specification | value |
| --- | --- |
| Project | NYC 311 Intelligence Platform |
| Version | 1.0.0 |
| Historical year | 2025 |
| Historical requests | 3655041 |
| Monthly source files | 12 |
| Raw dataset columns | 14 |
| Cleaned dataset columns | 21 |
| Complaint categories | 190 |
| Agencies | 15 |
| Borough categories | 6 |
| Modeling systems | 3 |
| Application pages | 6 |
| API operations | 10 |
| Recorded automated tests | 1569 |
| Recorded frontend tests | 813 |
| Production ready | No |

### Project Objectives

The project establishes a validated historical data pipeline,
explores service request patterns, evaluates complaint resolution,
investigates demand forecasting and anomaly detection, and
integrates analytical and modeling capabilities into a local
application.

### System Architecture

The following diagram describes the conceptual data and
application flow.

    Historical NYC 311 CSV files
                |
                v
    Data ingestion and validation
                |
                v
    DuckDB and cleaned Parquet dataset
                |
                +------> Historical analytics and dashboard
                |
                v
    Feature engineering
                |
                v
    Experimental modeling systems
                |
                v
    Saved modeling artifacts
                |
                v
    FastAPI inference and system endpoints
                |
                v
    Streamlit application

Historical analytical functionality also uses the existing
analytical data and reporting layer.

This diagram describes the logical architecture rather than
an exact runtime call graph.

### Architecture Components

| layer | relative_path | available |
| --- | --- | --- |
| Data acquisition | data/raw | True |
| Data processing | data/processed | True |
| Feature engineering | data/processed/features | True |
| Analytical SQL | sql | True |
| Machine learning artifacts | models | True |
| Backend API | src/api | True |
| Frontend application | src/frontend | True |
| Automated testing | tests | True |
| Technical documentation | docs | True |
| Analytical reporting | reports | True |

### Development Lifecycle

| day | development_stage |
| --- | --- |
| 1 | Project initialization |
| 2 | Data engineering and validation |
| 3 | Exploratory analysis and SQL analytics |
| 4 | Feature engineering |
| 5 | Demand forecasting |
| 6 | Resolution prediction |
| 7 | Anomaly detection |
| 8 | FastAPI backend development |
| 9 | Streamlit frontend development |
| 10 | Final validation and documentation |

### Project Scope

The project includes historical descriptive analytics,
three experimental modeling systems, a local backend,
a six-page frontend and automated validation.

The platform is not a live NYC government service,
production forecasting system or emergency response system.

### Evidence Scope

The documented metrics originate from previously recorded
project validation and evaluation results.

No fresh model evaluation, data regeneration or production
certification is performed during this documentation task.

### Publication Status

Repository publication remains blocked pending completion
of the existing security review requirements.

---

## Chapter 2 - Data Engineering and Analytics

## Data Engineering and Analytical Documentation

### Historical Data Source

The project uses twelve monthly NYC 311 service request
CSV files representing requests created during 2025.

Source portal: https://opendata.cityofnewyork.us/

The exact historical export query and acquisition timestamp
have not been independently reconstructed.

The preserved local snapshot is the basis of the reported
analytical and modeling results.

### Monthly Data Inventory

| month | filename | recorded_requests | available |
| --- | --- | --- | --- |
| January | jan.csv | 348180 | True |
| February | feb.csv | 255364 | True |
| March | march.csv | 281221 | True |
| April | april.csv | 272549 | True |
| May | may.csv | 295059 | True |
| June | june.csv | 306442 | True |
| July | july.csv | 315883 | True |
| August | aug.csv | 304039 | True |
| September | sep.csv | 302684 | True |
| October | oct.csv | 336612 | True |
| November | nov.csv | 304905 | True |
| December | dec.csv | 332103 | True |

The monthly record counts are previously validated results.
This documentation task checks file availability without
recounting the complete raw CSV files.

### Data Engineering Pipeline

| stage | description |
| --- | --- |
| 1 | Monthly CSV acquisition |
| 2 | Source inventory and schema inspection |
| 3 | DuckDB staging and integration |
| 4 | Complaint identifier validation |
| 5 | Timestamp parsing and temporal validation |
| 6 | Missing value assessment and normalization |
| 7 | Resolution duration and validity flags |
| 8 | Coordinate validation |
| 9 | Cleaned dataset and Parquet export |
| 10 | SQL analytics and quality verification |

DuckDB provides analytical staging and processing.
Parquet provides typed columnar storage for the cleaned
dataset and feature artifacts.

The original request identifiers are preserved.

### Data Cleaning and Validation

The pipeline validates complaint identifiers, parses dates,
normalizes missing categorical values and creates indicators
for closure status, resolution validity and coordinates.

Negative durations are identified rather than treated as
valid non-negative resolution targets.

Zero-duration observations are explicitly flagged.

Requests created during 2025 may have closure dates outside
2025. Closure statistics therefore describe the preserved
snapshot rather than an end-of-2025 closure rate.

### Data Quality Results

| quality_metric | recorded_value |
| --- | --- |
| Total requests | 3655041 |
| Unique complaint identifiers | 3655041 |
| Duplicate complaint identifiers | 0 |
| Invalid complaint identifiers | 0 |
| Missing creation dates | 0 |
| Invalid creation dates | 0 |
| Missing closure dates | 55062 |
| Negative duration flags | 916 |
| Zero duration flags | 64694 |
| Valid resolution records | 3595837 |
| Missing resolution hours | 59204 |
| Valid coordinate records | 3604893 |
| Invalid coordinate records | 50148 |
| Unknown descriptors | 84294 |
| Unknown location types | 430487 |
| Unknown cities | 156009 |

These quality results originate from previous data engineering
and integrity validation tasks.

### Cleaned Dataset Schema

The existing cleaned Parquet metadata reports
3,655,041 rows and
21 columns.

| column | data_type | nullable |
| --- | --- | --- |
| unique_key | int64 | False |
| created_date | timestamp[us] | False |
| closed_date | timestamp[us] | True |
| agency | string | False |
| complaint_type | string | False |
| descriptor | string | False |
| location_type | string | False |
| incident_zip | string | True |
| status | string | False |
| borough | string | False |
| city | string | False |
| latitude | double | True |
| longitude | double | True |
| open_data_channel_type | string | False |
| filename | string | False |
| resolution_hours | double | True |
| is_closed | bool | False |
| has_valid_resolution | bool | False |
| is_negative_duration | bool | False |
| is_zero_duration | bool | False |
| has_valid_coordinates | bool | False |

The metadata inspection does not regenerate the dataset.

### Analytical Results

| metric | recorded_value |
| --- | --- |
| Total requests | 3,655,041 |
| Complaint categories | 190 |
| Agencies | 15 |
| Borough categories | 6 |
| Closed requests | 3,601,938 |
| Non-closed requests | 53,103 |
| Recorded closure rate | 98.55% |
| Valid resolution records | 3,595,837 |
| Median resolution hours | 6.61 |
| Mean resolution hours | 235.82 |

### Leading Complaint Categories

| complaint_type | requests | share_percent |
| --- | --- | --- |
| Illegal Parking | 577257 | 15.79 |
| Noise - Residential | 463349 | 12.68 |
| Heat/Hot Water | 315946 | 8.64 |
| Noise - Street/Sidewalk | 173049 | 4.73 |
| Blocked Driveway | 172723 | 4.73 |

Illegal Parking and Noise - Residential are the two largest
recorded complaint categories.

The substantial difference between mean and median resolution
duration indicates a strongly right-skewed distribution.

Agency comparisons require consideration of complaint mix,
operational responsibilities and closure practices.

### Analytical Limitations

Recorded 311 requests represent reported service demand.
They do not directly measure every underlying municipal issue.

A closed request is not necessarily evidence that the
resident's underlying problem was fully resolved.

Resolution-duration statistics apply to records satisfying
the project's validity rules.

The six borough categories must not be interpreted as six
geographical NYC boroughs.

### Data Publication Restrictions

Raw and processed datasets remain local project artifacts.
Publication requires separate review and authorization.

---

## Chapter 3 - Feature Engineering

## Feature Engineering Documentation

### Objective

The feature engineering stage transforms validated historical
records into structured datasets supporting analytical and
experimental modeling workflows.

### Feature Dataset Inventory

| dataset | purpose | exists | expected_rows | actual_rows | expected_columns | actual_columns | dimensions_match |
| --- | --- | --- | --- | --- | --- | --- | --- |
| daily_demand.parquet | Daily demand aggregation | True | 365 | 365 | 2 | 2 | True |
| forecast_features.parquet | Demand forecasting | True | 337 | 337 | 37 | 37 | True |
| resolution_features.parquet | Resolution prediction | True | 3595837 | 3595837 | 35 | 35 | True |
| anomaly_features.parquet | Anomaly detection | True | 337 | 337 | 31 | 31 | True |

The reported dimensions were checked using existing Parquet
metadata.

### Feature Engineering Principles

| principle | description |
| --- | --- |
| Daily aggregation | Convert request-level events into daily demand. |
| Temporal representation | Represent calendar and historical demand patterns. |
| Resolution target | Use valid non-negative resolution durations. |
| Categorical representation | Represent request and agency characteristics. |
| Historical anomaly context | Represent observations relative to historical patterns. |
| Schema consistency | Preserve expected feature names and data types. |
| Leakage control | Avoid unavailable future information during inference. |
| Reproducibility | Preserve existing feature artifacts and model schemas. |

These principles describe the intended design of the
existing feature engineering and inference workflows.

They do not constitute a new feature-level leakage audit.

### Daily Demand Representation

The daily demand dataset contains 365 daily observations
for the historical 2025 period.

The forecasting and anomaly feature datasets each contain
337 observations following the existing feature preparation
process.

### Resolution Prediction Representation

The resolution feature dataset contains 3,595,837 observations
associated with valid resolution targets.

Request-level categorical and temporal information supports
the existing resolution modeling workflow.

Feature availability at prediction time remains an important
requirement for valid prospective evaluation.

### Existing Feature Schemas

#### daily_demand.parquet

| feature | data_type | nullable |
| --- | --- | --- |
| request_date | timestamp[us] | True |
| total_requests | int64 | True |

#### forecast_features.parquet

| feature | data_type | nullable |
| --- | --- | --- |
| request_date | timestamp[us] | True |
| total_requests | int64 | True |
| month | int32 | True |
| quarter | int32 | True |
| day_of_month | int32 | True |
| day_of_week | int32 | True |
| day_of_year | int32 | True |
| week_of_year | int64 | True |
| is_weekend | int64 | True |
| is_month_start | int64 | True |
| is_month_end | int64 | True |
| month_sin | double | True |
| month_cos | double | True |
| day_of_week_sin | double | True |
| day_of_week_cos | double | True |
| lag_1 | double | True |
| lag_2 | double | True |
| lag_3 | double | True |
| lag_7 | double | True |
| lag_14 | double | True |
| lag_28 | double | True |
| rolling_mean_7 | double | True |
| rolling_std_7 | double | True |
| rolling_min_7 | double | True |
| rolling_max_7 | double | True |
| rolling_mean_14 | double | True |
| rolling_std_14 | double | True |
| rolling_min_14 | double | True |
| rolling_max_14 | double | True |
| rolling_mean_28 | double | True |
| rolling_std_28 | double | True |
| rolling_min_28 | double | True |
| rolling_max_28 | double | True |
| demand_change_1 | double | True |
| demand_change_7 | double | True |
| demand_trend_7_28 | double | True |
| demand_ratio_7_28 | double | True |

#### resolution_features.parquet

| feature | data_type | nullable |
| --- | --- | --- |
| unique_key | int64 | False |
| created_date | timestamp[us] | False |
| closed_date | timestamp[us] | False |
| agency | string | False |
| complaint_type | string | False |
| descriptor | string | False |
| location_type | string | False |
| incident_zip | string | True |
| borough | string | False |
| city | string | False |
| open_data_channel_type | string | False |
| season | string | False |
| time_of_day | string | False |
| latitude | double | True |
| longitude | double | True |
| month | int64 | False |
| quarter | int64 | False |
| day_of_month | int64 | False |
| day_of_week | int64 | False |
| week_of_year | int64 | False |
| hour | int64 | False |
| is_weekend | int32 | False |
| hour_sin | double | True |
| hour_cos | double | True |
| day_of_week_sin | double | True |
| day_of_week_cos | double | True |
| month_sin | double | True |
| month_cos | double | True |
| has_coordinates | int32 | False |
| has_zip | int32 | False |
| has_known_borough | int32 | False |
| has_known_city | int32 | False |
| has_descriptor | int32 | False |
| has_location_type | int32 | False |
| resolution_hours | double | False |

#### anomaly_features.parquet

| feature | data_type | nullable |
| --- | --- | --- |
| request_date | timestamp[us] | True |
| total_requests | int64 | True |
| month | int32 | True |
| day_of_week | int32 | True |
| is_weekend | int64 | True |
| day_of_week_sin | double | True |
| day_of_week_cos | double | True |
| rolling_mean_7 | double | True |
| rolling_std_7 | double | True |
| rolling_mean_14 | double | True |
| rolling_std_14 | double | True |
| rolling_mean_28 | double | True |
| rolling_std_28 | double | True |
| deviation_7 | double | True |
| deviation_14 | double | True |
| deviation_28 | double | True |
| zscore_7 | double | True |
| zscore_14 | double | True |
| zscore_28 | double | True |
| demand_ratio_7 | double | True |
| demand_ratio_14 | double | True |
| demand_ratio_28 | double | True |
| lag_1 | double | True |
| lag_7 | double | True |
| demand_change_1 | double | True |
| demand_change_7 | double | True |
| demand_pct_change_1 | double | True |
| demand_pct_change_7 | double | True |
| historical_trend_7_28 | double | True |
| upper_bound_28 | double | True |
| lower_bound_28 | double | True |

### Feature Integrity and Preservation

The documentation records the actual field names and data
types from the existing Parquet metadata.

No feature values are regenerated, imputed or transformed
during this documentation task.

### Scientific Limitations

Metadata validation establishes schema and dimension
consistency but does not independently prove feature
correctness or absence of leakage.

The existing feature engineering notebooks and modeling
evaluations provide the implementation history.

---

## Chapter 4 - Machine Learning Systems

## Machine Learning Systems - Technical Documentation

### Modeling Architecture

| system | method | benchmark | output | research_only |
| --- | --- | --- | --- | --- |
| Demand forecasting | XGBoost regression | Naive forecasting baseline | Daily request demand | True |
| Resolution prediction | Complaint median and XGBoost | Median-based baselines | Estimated resolution hours | True |
| Anomaly detection | Isolation Forest | Statistical anomaly benchmark | Anomaly score and flag | True |

The platform contains three experimental modeling systems.
Existing trained artifacts and inference implementations
are preserved.

### Demand Forecasting

The demand forecasting system uses XGBoost regression to
estimate daily service request demand.

A naive forecasting baseline provides a comparison point.

The previously recorded held-out MAE is 1,173.06 requests,
RMSE is 1,567.08 requests and MAPE is 11.70 percent.

The recorded MAE improvement over the naive baseline is
5.39 percent.

The training MAE is 287.54 requests. The difference between
training and held-out MAE is
885.52 requests.

The improvement over the baseline is encouraging but the
generalization gap and limited historical period restrict
claims about future forecasting reliability.

### Resolution Prediction

The resolution prediction system estimates complaint
resolution duration in hours.

The complaint median baseline is the existing default
prediction method.

Its recorded held-out MAE is 163.82 hours compared with
180.22 hours for experimental XGBoost.

The XGBoost MAE exceeds the complaint median MAE by
16.40 hours.

The recorded held-out evaluation contains 627,209 requests.

Both approaches have limitations when estimating long
resolution durations.

Selection of the default method using recorded evaluation
results requires independent future confirmation.

Predictions are experimental estimates rather than
service-level commitments or guaranteed closure times.

### Anomaly Detection

The anomaly detection system uses Isolation Forest to
identify observations that differ from historical patterns.

A statistical anomaly benchmark provides a comparison.

The recorded held-out alert rate is 64.71 percent.

This is an alert frequency, not classification accuracy,
precision, recall or evidence that all flagged observations
represent real operational incidents.

The high alert rate requires further calibration and
independent validation.

### Recorded Model Performance

| system | model | metric | value | unit | freshly_evaluated |
| --- | --- | --- | --- | --- | --- |
| Forecasting | XGBoost | Held-out MAE | 1173.06 | requests | False |
| Forecasting | XGBoost | Held-out RMSE | 1567.08 | requests | False |
| Forecasting | XGBoost | Held-out MAPE | 11.7 | percent | False |
| Forecasting | XGBoost | MAE improvement over naive | 5.39 | percent | False |
| Forecasting | XGBoost | Training MAE | 287.54 | requests | False |
| Forecasting | XGBoost | Generalization gap | 885.52 | requests | False |
| Resolution | Complaint median | Held-out MAE | 163.82 | hours | False |
| Resolution | XGBoost | Held-out MAE | 180.22 | hours | False |
| Anomaly | Isolation Forest | Held-out alert rate | 64.71 | percent | False |

MAE measures average absolute prediction error.

RMSE applies greater weight to larger prediction errors.

MAPE expresses percentage-based prediction error and can
be sensitive to small observed values.

### Model Artifact Inventory

| artifact | exists | non_empty | artifact_loaded |
| --- | --- | --- | --- |
| models/forecasting/xgboost_forecaster.json | True | True | False |
| models/forecasting/forecast_feature_schema.json | True | True | False |
| models/forecasting/forecast_model_metadata.json | True | True | False |
| models/resolution/xgboost_resolution.json | True | True | False |
| models/resolution/resolution_preprocessor.joblib | True | True | False |
| models/resolution/resolution_baselines.json | True | True | False |
| models/resolution/resolution_feature_schema.json | True | True | False |
| models/resolution/resolution_model_metadata.json | True | True | False |
| models/resolution/resolution_artifact_manifest.json | True | True | False |
| models/anomaly/isolation_forest.joblib | True | True | False |
| models/anomaly/anomaly_feature_schema.json | True | True | False |
| models/anomaly/anomaly_model_metadata.json | True | True | False |
| models/anomaly/anomaly_artifact_manifest.json | True | True | False |

Artifact availability is checked without deserializing
or executing model artifacts.

### Scientific Limitations

| system | limitation |
| --- | --- |
| Forecasting | Limited historical observation period |
| Forecasting | Training-to-held-out generalization gap |
| Forecasting | Independent future validation required |
| Resolution | Complaint median outperformed XGBoost on recorded MAE |
| Resolution | Long resolution durations remain difficult to estimate |
| Resolution | Default selection requires independent confirmation |
| Anomaly | High held-out alert rate requires calibration |
| Anomaly | Alert rate does not establish detection accuracy |
| All systems | Not validated for production municipal decisions |

### Model Usage Restrictions

The models are intended for research and portfolio
demonstration.

They must not be used as the sole basis for emergency
response, public resource allocation, enforcement or
individual service decisions.

### Evaluation Evidence

The reported performance metrics are previously recorded
project results.

No new train-test split, model fitting, tuning, inference
benchmark or held-out evaluation is performed here.

---

## Chapter 5 - Backend API

## FastAPI Backend - Technical Documentation

### Backend Overview

The FastAPI backend provides the application interface for
experimental prediction services, model metadata and
system information.

The backend entry point is src/api/main.py.

### Backend Responsibilities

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

### Source Module Inventory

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

### API Operations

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

### Request and Response Contracts

The API uses structured request and response validation.

Prediction requests must follow the existing API schemas.

Single and batch operations are documented separately.

The exact field-level contracts are defined by the existing
backend implementation and generated OpenAPI specification.

This document does not introduce replacement request schemas.

### Local Backend Execution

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

### Health and Readiness

Health information and readiness information serve different
purposes.

A successful health response does not establish model
availability, scientific validity or production readiness.

Readiness and model inventory responses should be examined
before submitting prediction requests.

### Model Artifact Safety

The backend relies on existing local modeling artifacts.

Serialized model artifacts must originate from trusted
and reviewed sources.

No model artifacts are deserialized by this documentation task.

### Error Handling

The backend includes existing validation and error handling
workflows.

Invalid requests, unavailable artifacts and connectivity
failures should not be interpreted as valid predictions.

### Deployment Restrictions

The backend is documented for local research use.

Public deployment, production certification and operational
municipal integration are outside the approved project scope.

---

## Chapter 6 - Frontend Application

## Streamlit Frontend - Technical Documentation

### Frontend Overview

The Streamlit frontend integrates historical analytics,
experimental prediction workflows, model performance
information and backend system status.

The existing application contains six functional pages.

The entry point is src/frontend/app.py.

### Application Architecture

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

### Application Pages

| page_id | page_title | responsibility | default_page |
| --- | --- | --- | --- |
| overview | Historical Overview | Historical KPIs, filters, analytics and exports | True |
| forecasting | Demand Forecasting | Historical demand and experimental forecasts | False |
| resolution | Resolution Prediction | Single and batch resolution estimates | False |
| anomaly | Anomaly Detection | Anomaly scores, flags and benchmark comparison | False |
| performance | Model Performance | Recorded evaluation results and limitations | False |
| system_status | System Status | Backend connectivity and model availability | False |

### Navigation Design

The Historical Overview is the default application page.

The project introduction is presented within the existing
Historical Overview page rather than a separate home page.

The application retains the six-page architecture
completed during Day 9.

### Entry-Point Functions

| function | available |
| --- | --- |
| render_foundation | True |
| render_project_introduction | True |
| make_page_renderer | True |
| build_navigation_pages | True |
| main | True |

These functions were checked through static inspection
of the existing application entry point.

### Source Module Inventory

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

### Historical Analytics

The Historical Overview presents previously validated
service request metrics and analytical summaries.

Historical filters and exports support interactive
exploration of the preserved 2025 snapshot.

### Experimental Prediction Workflows

The Demand Forecasting, Resolution Prediction and Anomaly
Detection pages expose the existing experimental workflows.

The frontend communicates with the local backend through
the existing API integration.

Prediction results must be interpreted together with
their scientific limitations and research warnings.

### Model Performance

The Model Performance page presents previously recorded
evaluation results.

Displayed evaluation metrics are not evidence of live
production monitoring or continuous model retraining.

### Backend Connectivity

The System Status page provides backend connectivity,
model availability and system information.

Backend failure and recovery behavior were previously
included in the project's manual acceptance process.

The frontend must not treat unavailable backend responses
as successful predictions.

### Local Frontend Execution

After starting the existing local backend, launch the
frontend from the project root:

    python -m streamlit run src/frontend/app.py

Use the local application address reported by Streamlit.

The application is not launched during this documentation task.

### Validation Scope

Previous frontend regression and manual acceptance evidence
is retained.

Static source inspection in this task does not constitute
a new browser acceptance test.

### Research and Deployment Restrictions

The frontend remains a research and portfolio application.

Production readiness and public deployment remain disabled.

---

## Chapter 7 - Testing and Reproducibility

## Testing and Reproducibility - Technical Documentation

### Validation Strategy

The project uses automated tests, historical data validation,
artifact integrity checks and manual application acceptance.

### Recorded Testing Evidence

| validation | expected | accepted | evidence_task | freshly_executed |
| --- | --- | --- | --- | --- |
| Full automated regression | 1569 | 1569 | Task 10.3 | False |
| Frontend automated regression | 813 | 813 | Task 10.2 | False |
| Consolidated manual acceptance | 15 | 15 | Task 10.3 | False |
| Declared dependency compatibility | 185 | 185 | Task 10.5 | False |
| Core dependency availability | 12 | 12 | Task 10.5 | False |

The full regression result is 1,569 passed tests.

The frontend regression result is 813 passed tests.

The frontend suite is part of the project testing scope.
These counts must not be added together as distinct tests.

No fresh regression suite is executed in this task.

### Test File Inventory

| test_file | test_group |
| --- | --- |
| tests/test_anomaly_inference.py | Other project tests |
| tests/test_api_anomaly.py | Other project tests |
| tests/test_api_documentation.py | Other project tests |
| tests/test_api_errors.py | Other project tests |
| tests/test_api_forecast.py | Other project tests |
| tests/test_api_foundation.py | Other project tests |
| tests/test_api_registry.py | Other project tests |
| tests/test_api_resolution.py | Other project tests |
| tests/test_api_schemas.py | Other project tests |
| tests/test_api_system.py | Other project tests |
| tests/test_features.py | Other project tests |
| tests/test_forecast_inference.py | Other project tests |
| tests/test_frontend_analytics.py | Frontend |
| tests/test_frontend_anomaly.py | Frontend |
| tests/test_frontend_api_client.py | Frontend |
| tests/test_frontend_forecasting.py | Frontend |
| tests/test_frontend_foundation.py | Frontend |
| tests/test_frontend_integration.py | Frontend |
| tests/test_frontend_layout.py | Frontend |
| tests/test_frontend_performance.py | Frontend |
| tests/test_frontend_resolution.py | Frontend |
| tests/test_frontend_system_status.py | Frontend |
| tests/test_resolution_inference.py | Other project tests |

### Manual Acceptance

The consolidated manual acceptance record contains
15 accepted checks.

Eight observations originated from earlier validation.
Seven additional checks were recorded during Task 10.3.

The later confirmations were user-reported.

The complete set was not freshly retested together, and
not every confirmation has independently reviewed browser
evidence.

### Recorded Regression Warnings

| warning_category | recorded_count | classification | resolved_in_task107 |
| --- | --- | --- | --- |
| Pandas4Warning | 142 | Future compatibility review | False |
| StarletteDeprecationWarning | 1 | Dependency compatibility review | False |

The previous full regression recorded 143 warnings.

The warnings remain documented rather than suppressed.

### Dependency Compatibility

Task 10.5 recorded 185 declared requirements,
185 compatible active requirements and zero conflicts.

All twelve core dependencies were available.

The installed dependency consistency check passed.

The existing requirements file remains unchanged.

### Reproducibility Documentation

| document | relative_path | available | non_empty |
| --- | --- | --- | --- |
| data_acquisition.md | docs/reproducibility/data_acquisition.md | True | True |
| processing_and_modeling_workflow.md | docs/reproducibility/processing_and_modeling_workflow.md | True | True |
| application_execution.md | docs/reproducibility/application_execution.md | True | True |
| dependency_setup.md | docs/reproducibility/dependency_setup.md | True | True |
| testing_and_validation.md | docs/reproducibility/testing_and_validation.md | True | True |

The candidate dependency snapshot documents observed
dependency versions.

It is not a complete independently validated lockfile.

### Reproduction Instructions

Follow the existing dependency setup, data acquisition,
processing workflow and application execution guides.

Any fresh environment installation or complete pipeline
reproduction should be conducted separately with approval.

The following command documents the existing automated
testing workflow:

    python -m pytest -q

The command is not executed during this task.

### Reproducibility Limitations

Fresh environment reproduction has not been verified.

The exact historical source export query and acquisition
timestamp have not been independently reconstructed.

Previously recorded model evaluation results should not
be interpreted as independently reproduced results.

### Preservation Controls

The project retains its original preservation baseline,
previously authorized notebook exception and Git checkpoints.

Technical documentation is created without modifying
existing model, data or application artifacts.

---

## Chapter 8 - Limitations and Responsible Use

## Limitations and Responsible Use

### Research Scope

The NYC 311 Intelligence Platform is an educational,
research and portfolio demonstration project.

It is not an official NYC government application.

It has not been certified for production municipal use.

### Scientific and Analytical Limitations

| category | limitation |
| --- | --- |
| Historical coverage | Results describe the preserved 2025 snapshot. |
| Reporting bias | Reported requests do not represent every municipal issue. |
| Closure interpretation | Closed status does not guarantee underlying issue resolution. |
| Agency comparisons | Complaint mix and agency responsibilities affect comparisons. |
| Forecasting | Independent future validation remains necessary. |
| Forecast generalization | Training and held-out errors differ substantially. |
| Resolution prediction | Long resolution durations remain difficult to estimate. |
| Model selection | Default resolution method requires independent confirmation. |
| Anomaly detection | High alert frequency requires further calibration. |
| Anomaly interpretation | Alert frequency is not classification accuracy. |
| Dependency compatibility | Previously recorded compatibility warnings remain unresolved. |
| Reproducibility | Fresh environment reproduction has not been verified. |
| Manual acceptance | Some confirmations are user-reported. |
| Publication security | Repository-wide publication clearance is not established. |
| Production readiness | The platform remains research-only. |

### Responsible Use

| use_case | scope |
| --- | --- |
| Historical analytical exploration | Within scope |
| Educational data science research | Within scope |
| Local portfolio demonstration | Within scope |
| Experimental model comparison | Within scope |
| Emergency response decisions | Outside approved scope |
| Automated municipal resource allocation | Outside approved scope |
| Guaranteed service resolution estimates | Outside approved scope |
| Production municipal deployment | Outside approved scope |

Experimental predictions should be interpreted alongside
their evaluation limitations and the historical data context.

The platform should not be used as a substitute for
official emergency or municipal service channels.

### Privacy and Artifact Handling

Historical data artifacts, model files, development
notebooks and analytical reports require appropriate
review before public distribution.

Serialized modeling artifacts should only be loaded
from trusted sources.

Preliminary screening is not proof that a repository
contains no sensitive information.

### Publication Controls

| control | value |
| --- | --- |
| Pending publication review categories | 12 |
| High-priority review categories | 7 |
| Security remediation completed | False |
| Publication approved | False |
| Production ready | False |
| Public deployment enabled | False |
| Publication status | BLOCKED_PENDING_SECURITY_REVIEW |

The existing repository security review identified
unresolved publication review categories.

Technical documentation does not resolve those findings.

The corrected README candidate and newly created technical
documents remain subject to final publication review.

### Production Readiness

Production readiness remains disabled.

The project has not established independent prospective
model validation, operational monitoring, production
security certification or deployment approval.

### Reproducibility and Validation Scope

The documentation relies on previously recorded project
results and current static artifact inspection.

Fresh environment reproduction and new model evaluation
are not performed during this task.

### Future Review Requirements

Future work may include independent temporal validation,
model calibration, dependency compatibility assessment
and publication security remediation.

Such work is not performed or authorized by this
documentation task.
