# NYC 311 Intelligence Platform

> **Repository distribution notice**
>
> This project is a research and portfolio implementation
> developed using 2025 NYC 311 service request data.
>
> The complete local development environment includes
> datasets, trained model artifacts and generated analytical
> reports that may not be distributed in the public repository.
>
> Running the complete application and test suite may require
> acquiring the source data and reproducing the required
> processing, modeling and reporting artifacts.
>
> Recorded development test results describe the original
> validated development environment. They do not establish
> that every test passes immediately after a fresh clone.
>
> The application is not production-ready and is not
> presented as a live municipal prediction service.


**Version 1.0.0 | Data Engineering |
Data Analytics | Machine Learning | FastAPI | Streamlit**

An end-to-end data science and engineering project
built around 3.65 million New York City 311 service
requests created during 2025.

## Project Overview

The NYC 311 Intelligence Platform combines historical
municipal service request analysis, experimental
machine learning and interactive application
development in a unified research platform.

The project integrates data ingestion, data quality
validation, analytical storage, exploratory analysis,
feature engineering, model evaluation, API development
and interactive visualization.

It demonstrates a complete data science development
lifecycle rather than an isolated machine learning
notebook.

The platform is intended for research, educational
analysis and portfolio demonstration. It is not an
official NYC government service or an operational
municipal decision-making system.

## Project Objectives

- Build a validated historical data engineering pipeline.
- Analyze municipal service request patterns and trends.
- Evaluate complaint resolution and agency performance.
- Develop experimental service demand forecasting.
- Estimate complaint resolution durations.
- Investigate unusual service demand patterns.
- Expose analytical and modeling workflows through FastAPI.
- Deliver an interactive Streamlit application.
- Establish automated testing and reproducibility documentation.

## Key Results

| Metric | Result |
|---|---:|
| Total historical requests | 3,655,041 |
| Unique request identifiers | 3,655,041 |
| Monthly source files | 12 |
| Raw dataset columns | 14 |
| Cleaned dataset columns | 21 |
| Complaint categories | 190 |
| Agencies | 15 |
| Borough categories | 6 |
| Closed requests | 3,601,938 |
| Non-closed requests | 53,103 |
| Valid resolution records | 3,595,837 |
| Median resolution hours | 6.61 |
| Mean resolution hours | 235.82 |
| Recorded closure rate | 98.55% |

These figures describe the preserved historical
project snapshot and are not live city statistics.

## Dataset

The project uses NYC 311 service request records
created between January and December 2025.

The historical source snapshot consists of 12 monthly
CSV files containing 14 original columns.

The cleaned dataset contains 21 columns, including
derived resolution durations and data quality flags.

Source portal: [NYC Open Data](https://opendata.cityofnewyork.us/)

Historical exports may differ from subsequent
downloads because source records can be updated.

The six borough categories include the five NYC
boroughs and an additional recorded category.

Raw data, processed databases and large analytical
artifacts are maintained locally and are not
automatically approved for repository publication.

## Data Engineering Pipeline

1. Monthly CSV ingestion
2. Schema and data type validation
3. Duplicate and identifier validation
4. Temporal consistency validation
5. Missing value treatment
6. Resolution duration calculation
7. Data quality flag generation
8. DuckDB analytical storage
9. Parquet dataset export
10. Feature engineering and analytical aggregation

The pipeline preserves unique request identifiers
and separates valid resolution targets from
invalid or unavailable duration values.

DuckDB supports analytical queries, while Parquet
provides columnar storage for processed datasets
and engineered features.

The historical dataset contains no duplicate
request identifiers according to prior validation.

## Exploratory Data Analysis

### Leading complaint categories

| Complaint category | Requests | Share |
|---|---:|---:|
| Illegal Parking | 577,257 | 15.79% |
| Noise - Residential | 463,349 | 12.68% |
| Heat/Hot Water | 315,946 | 8.64% |
| Noise - Street/Sidewalk | 173,049 | 4.73% |
| Blocked Driveway | 172,723 | 4.73% |

### Major analytical observations

- Illegal parking represents the largest individual
  complaint category in the historical snapshot.

- Residential noise is another major source of
  recorded service demand.

- Recorded service resolution durations exhibit
  substantial right-skew.

- The mean resolution duration is considerably
  higher than the median.

- Resolution patterns vary substantially across
  agencies and complaint categories.

The recorded closure rate reflects request status
in the preserved snapshot. It does not independently
establish service quality or citizen satisfaction.

Complaint volumes represent reported service
requests, not the complete prevalence of underlying
municipal conditions.

## Machine Learning Systems

### 1. Service Demand Forecasting

The demand forecasting system investigates future
daily service request volumes using historical
demand features and XGBoost regression.

The experimental model is evaluated against a naive
forecasting benchmark using chronological
evaluation evidence.

Evaluation metrics include mean absolute error,
root mean squared error and mean absolute
percentage error.

### 2. Complaint Resolution Prediction

The resolution prediction system estimates
service request resolution duration in hours.

The project evaluates median-based baselines
and experimental machine learning approaches.

The complaint-level median is retained as the
default prediction approach because it achieved
lower recorded held-out MAE than the evaluated
XGBoost model.

The experimental XGBoost model remains available
for research comparison.

### 3. Anomaly Detection

The anomaly detection system investigates unusual
historical service demand patterns using Isolation
Forest and a statistical comparison benchmark.

Anomaly scores and flags indicate deviations
according to the experimental model.

They do not establish that an actual emergency,
service disruption or operational incident occurred.

## Model Performance

| System | Model | Metric | Result |
|---|---|---|---:|
| Demand forecasting | XGBoost | Held-out MAE | 1,173.06 requests |
| Demand forecasting | XGBoost | Held-out RMSE | 1,567.08 requests |
| Demand forecasting | XGBoost | Held-out MAPE | 11.70 percent |
| Demand forecasting | XGBoost | MAE improvement over naive | 5.39 percent |
| Demand forecasting | XGBoost | Training MAE | 287.54 requests |
| Resolution prediction | Complaint median | Held-out MAE | 163.82 hours |
| Resolution prediction | XGBoost | Held-out MAE | 180.22 hours |
| Anomaly detection | Isolation Forest | Held-out alert rate | 64.71 percent |

### Forecasting interpretation

The XGBoost forecasting model recorded a 5.39%
MAE improvement over the naive benchmark.

However, its held-out MAE was substantially higher
than its training MAE, indicating a significant
generalization gap.

### Resolution prediction interpretation

The complaint median achieved a held-out MAE of
163.82 hours, compared with 180.22 hours for the
experimental XGBoost model.

The recorded evaluation included 627,209
held-out requests.

Both approaches exhibit limitations in estimating
long resolution durations.

The selection of the default approach using final
evaluation evidence requires confirmation on
independent future data.

### Anomaly detection interpretation

The Isolation Forest recorded a held-out alert
rate of 64.71%.

This high alert rate limits its suitability for
operational alerting without further calibration
and independent validation.

The alert rate is not a classification accuracy
metric.

### Scientific readiness

The three modeling systems remain experimental.

No production readiness, guaranteed prediction
accuracy or operational effectiveness is claimed.

## System Architecture

The platform integrates historical data engineering,
analytical processing, experimental modeling and
application development.

### Conceptual architecture

    NYC 311 historical CSV files
                |
                v
    Data ingestion and quality validation
                |
                v
    DuckDB and cleaned Parquet datasets
                |
                +----------------------+
                |                      |
                v                      v
    Historical analytics       Feature engineering
                |                      |
                |                      v
                |              Experimental models
                |                      |
                |                      v
                |                 FastAPI API
                |                      |
                +----------+-----------+
                           |
                           v
                   Streamlit frontend

Automated tests and validation reports support
the development lifecycle across these components.

Historical analytical workflows and model inference
workflows remain distinct within the application.

This diagram represents the logical architecture,
not a production deployment topology.

## Technology Stack

| Technology | Purpose |
|---|---|
| pandas | Data processing and analysis |
| numpy | Numerical computation |
| duckdb | Analytical database |
| pyarrow | Parquet processing |
| scikit-learn | Machine learning |
| xgboost | Gradient boosting |
| joblib | Model serialization |
| fastapi | Backend API |
| uvicorn | ASGI server |
| streamlit | Interactive frontend |
| pydantic | Data and configuration validation |
| pytest | Automated testing |

Additional project technologies include Python,
SQL, Jupyter notebooks, CSV, JSON, Parquet and Git.

The existing dependency declarations remain in
requirements.txt.

## Application Features

The Streamlit application provides six integrated
functional pages.

| Page | Features |
|---|---|
| Historical Overview | Historical KPIs, complaint analysis, filters and exports |
| Demand Forecasting | Historical demand and experimental forecasting |
| Resolution Prediction | Single and batch resolution duration estimates |
| Anomaly Detection | Experimental anomaly scores and benchmark comparisons |
| Model Performance | Recorded evaluation metrics and model limitations |
| System Status | Backend connectivity and model availability |

The Historical Overview is the default application
page and includes the project introduction.

The application communicates research limitations
and backend availability through its existing
interface.

## Repository Structure

The complete local reference project is organized
as follows:

    configs/             Project configuration
    dashboard/           Historical dashboard
    data/                Local historical and processed data
    docs/                Technical documentation
    examples/            Example application inputs
    models/              Local model artifacts
    notebooks/           Development notebooks
    reports/             Analytical and validation reports
    scripts/             Project scripts
    sql/                 Analytical SQL
    src/                 Application and pipeline source
    tests/               Automated test suite
    requirements.txt     Dependency declarations
    README.md            Project documentation

The eventual public repository may contain a
reviewed subset of this structure.

Local data, serialized models, development outputs
and internal validation reports require separate
publication approval.

## Installation and Setup

These instructions apply to the complete local
reference project.

A reviewed public source snapshot may require
additional authorized data and model artifacts.

### Prerequisites

- A compatible Python environment.
- Existing project dependency declarations.
- Required historical data and feature artifacts.
- Trusted local model artifacts.
- Project configuration files.

### Environment setup

Create a separate isolated environment:

    python -m venv .venv

Activate the environment using the appropriate
activation procedure for the target platform.

Review the declared dependencies before installation:

    python -m pip install -r requirements.txt

Check installed dependency consistency:

    python -m pip check

The existing requirements have been validated
in the reference environment.

Fresh environment installation and cross-platform
reproduction have not been established.

## Running the Application

Run the following commands from the project root.

### Start the FastAPI backend

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Backend application:

http://127.0.0.1:8000/

Interactive API documentation:

http://127.0.0.1:8000/docs

### Start the Streamlit frontend

In a separate terminal session:

    python -m streamlit run src/frontend/app.py

Open the local application address reported
by Streamlit.

The conventional default is:

http://localhost:8501/

The actual address may differ according to
the existing application configuration.

These commands are intended for local research
and demonstration, not public deployment.

## API Operations

The backend exposes ten documented API operations.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application overview |
| GET | `/health` | Health information |
| GET | `/ready` | Readiness information |
| GET | `/api/v1/models` | Model inventory |
| GET | `/api/v1/models/{model_name}` | Model metadata |
| POST | `/api/v1/forecast/predict` | Demand forecasting |
| POST | `/api/v1/resolution/predict` | Resolution prediction |
| POST | `/api/v1/resolution/predict/batch` | Batch resolution prediction |
| POST | `/api/v1/anomaly/predict` | Anomaly detection |
| POST | `/api/v1/anomaly/predict/batch` | Batch anomaly detection |

The API provides model inference and system
information for the research application.

An HTTP success response does not independently
establish scientific model readiness.

## Testing and Validation

The project includes automated validation for
data processing, feature engineering, model
inference, API behavior and frontend integration.

| Validation | Recorded result |
|---|---:|
| Full automated regression | 1,569/1,569 |
| Frontend automated regression | 813/813 |
| Consolidated manual acceptance | 15/15 |
| Declared dependency compatibility | 185/185 |
| Core dependency availability | 12/12 |
| Reproducibility documentation | 5/5 |

The latest user-shared full regression completed
with 1,569 passing tests and 143 warnings.

The documented warning categories are
Pandas4Warning and StarletteDeprecationWarning.

The frontend test count is included within the
full project regression count and should not be
added to it.

The manual acceptance register combines eight
earlier observations and seven additional
developer-reported confirmations.

All fifteen observations were not freshly retested
together in a single browser session.

### Run automated tests

    python -m pytest -q

These tests require the relevant project
dependencies and local reference artifacts.

README development does not rerun the test suite.

## Reproducibility

The project includes documented procedures for
data acquisition, dependency setup, analytical
processing, model development, application
execution and testing.

The existing requirements contain 185 exact
version declarations.

All declared requirements were compatible with
the reference environment during Task 10.5.

A candidate observed dependency snapshot was
prepared for local reference.

It is not a complete transitive lockfile.

Exact reproduction may depend on access to the
historical data snapshot, compatible dependencies
and required model artifacts.

A fresh environment reproduction has not been
verified.

## Limitations and Responsible Use

- **Historical data:** Results describe a preserved 2025 snapshot.
- **Reporting bias:** Recorded requests do not represent all municipal conditions.
- **Forecasting:** Independent future validation remains necessary.
- **Resolution prediction:** Long resolution durations remain difficult to estimate.
- **Anomaly detection:** High alert rates require further calibration.
- **Dependency compatibility:** Future compatibility warnings remain documented.
- **Reproducibility:** Fresh environment reproduction has not been verified.
- **Manual acceptance:** Observations combine earlier and user-reported evidence.
- **Production readiness:** The platform is research-only.
- **Publication security:** Repository publication requires additional security review.

The platform must not be treated as an official
municipal forecasting service, an emergency
detection system or an automated operational
decision-making authority.

## Project Status

| Component | Status |
|---|---|
| Historical data engineering | Completed |
| Exploratory data analysis | Completed |
| Feature engineering | Completed |
| Experimental modeling systems | Implemented |
| FastAPI backend | Implemented |
| Streamlit frontend | Implemented |
| Automated regression | Previously passed |
| Reproducibility documentation | Completed |
| Scientific production readiness | Not established |
| Public application deployment | Disabled |
| Repository publication | Pending security clearance |

## Documentation

Additional documentation for the complete local
reference project:

- [Data Acquisition](docs/reproducibility/data_acquisition.md)
- [Processing and Modeling Workflow](docs/reproducibility/processing_and_modeling_workflow.md)
- [Application Execution](docs/reproducibility/application_execution.md)
- [Dependency Setup](docs/reproducibility/dependency_setup.md)
- [Testing and Validation](docs/reproducibility/testing_and_validation.md)

Documentation links are intended for the repository
root. Their availability must be revalidated against
the final approved publication contents.

### Historical dashboard

[Historical NYC 311 dashboard (PDF)](dashboard/FINAL%20NYC311.pdf)

Static export of the historical 2025 analysis.
The PDF does not provide interactive filtering.
