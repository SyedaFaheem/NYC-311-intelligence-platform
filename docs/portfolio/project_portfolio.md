# NYC 311 Intelligence Platform

## Project Overview

An end-to-end data analytics and experimental machine
learning platform built around 3,655,041 NYC 311 service
requests created during 2025.

The project integrates data engineering, exploratory
analysis, SQL analytics, feature engineering, experimental
modeling, API development, interactive visualization and
automated testing.

## Project Objectives

- Analyze historical municipal service request demand.
- Examine complaint categories and agency performance.
- Develop experimental demand forecasts.
- Estimate service request resolution durations.
- Identify unusual historical demand observations.
- Integrate analytical and modeling results into a
  functional local application.

## Key Project Results

| metric | recorded_value |
| --- | --- |
| Historical year | 2025 |
| Historical requests | 3,655,041 |
| Monthly source files | 12 |
| Cleaned dataset columns | 21 |
| Complaint categories | 190 |
| Agencies | 15 |
| Recorded closure rate | 98.55% |
| Median resolution hours | 6.61 |
| Modeling systems | 3 |
| Application pages | 6 |
| API operations | 10 |
| Recorded automated tests passed | 1,569 |
| Recorded frontend tests passed | 813 |

## Technical Architecture

The platform follows a layered architecture:

Monthly CSV files -> DuckDB processing -> Cleaned Parquet
-> Feature engineering -> Experimental models
-> FastAPI backend -> Streamlit frontend.

## Technology Stack

| technology | purpose |
| --- | --- |
| Python | Project implementation |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical processing |
| DuckDB | Analytical database processing |
| SQL | Historical analytical queries |
| PyArrow and Parquet | Typed columnar storage |
| Scikit-learn | Modeling and evaluation |
| XGBoost | Experimental regression modeling |
| FastAPI | Backend inference API |
| Streamlit | Interactive frontend application |
| Pytest | Automated testing |
| Git | Version control |

## Modeling Results

Demand forecasting achieved a recorded held-out MAE
of 1,173.06 requests and MAPE of 11.70 percent.

The recorded forecasting MAE improved by 5.39 percent
relative to the naive benchmark.

For resolution prediction, the complaint median method
achieved a lower recorded held-out MAE than XGBoost:
163.82 hours compared with 180.22 hours.

The Isolation Forest anomaly detection system recorded
a held-out alert rate of 64.71 percent, indicating the
need for further calibration and independent validation.

## Testing and Validation

The project recorded 1,569 passing automated tests,
including 813 frontend tests.

These are previously recorded results, not fresh tests
executed during portfolio preparation.

The previous regression run recorded 143 compatibility
and deprecation warnings.

Fresh-environment reproduction has not been established.

## Responsible Use

This project is intended for historical analytical
exploration, educational research and local portfolio
demonstration.

The experimental predictions are not guaranteed future
demand or resolution outcomes.

The anomaly alert rate is not classification accuracy.

## Project Status

Local application development and documented validation
have been completed under the recorded project scope.

Production readiness: No.

Public deployment: No.

Repository publication remains subject to security review
and explicit authorization.
