# Data Processing and Modeling Workflow

## Project

NYC 311 Intelligence Platform

## Development Sequence

| Day | Development stage |
|---:|---|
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

## Development Notebooks

- `notebooks/01_exploratory_data_analysis.ipynb`
- `notebooks/02_feature_engineering.ipynb`
- `notebooks/03_demand_forecasting.ipynb`
- `notebooks/04_resolution_prediction.ipynb`
- `notebooks/05_anomaly_detection.ipynb`
- `notebooks/06_api_development.ipynb`
- `notebooks/07_streamlit_development.ipynb`

The notebooks document the original implementation
and validation workflow.

Review notebook instructions before execution.
Some cells may generate or overwrite artifacts.

Do not execute all notebooks automatically against
the preserved reference project.

## Data Engineering

The twelve monthly CSV files are integrated into
a validated historical dataset.

The workflow includes:

- Schema validation
- Identifier uniqueness checks
- Timestamp validation
- Missing value assessment
- Resolution duration validation
- Coordinate quality assessment
- DuckDB analytical processing
- Parquet artifact generation

## Historical Dataset

- Total requests: 3,655,041
- Unique requests: 3,655,041
- Complaint categories: 190
- Agencies: 15
- Borough categories: 6
- Closed requests: 3,601,938
- Non-closed requests: 53,103
- Valid resolution records: 3,595,837
- Median resolution time: 6.61 hours

## Feature Engineering

The previously validated feature datasets include:

| Dataset | Records | Columns |
|---|---:|---:|
| Daily demand | 365 | 2 |
| Forecast features | 337 | 37 |
| Resolution features | 3,595,837 | 35 |
| Anomaly features | 337 | 31 |

## Demand Forecasting

The project includes an experimental XGBoost
forecasting system and benchmark evaluation.

Previously recorded held-out results include:

- MAE: 1,173.06 requests
- RMSE: 1,567.08 requests
- MAPE: 11.70 percent
- Improvement over naive benchmark: 5.39 percent

The training-to-evaluation performance gap
requires consideration before operational use.

## Resolution Prediction

The complaint-median baseline is the default
prediction method.

The experimental XGBoost model is retained
for research and comparison.

Previously recorded held-out MAE:

- Complaint median: 163.82 hours
- XGBoost: 180.22 hours

Both approaches have limitations for long-duration
requests. Independent future evaluation is needed.

## Anomaly Detection

The experimental anomaly detection system uses
an Isolation Forest model and statistical comparison.

The previously recorded held-out alert rate
was 64.71 percent.

Anomaly alerts should not be interpreted as
confirmed incidents or validated operational events.

## Required Workflow Artifacts

- `data/processed/nyc311.duckdb` — Analytical database
- `data/processed/nyc_311_cleaned.parquet` — Cleaned historical dataset
- `data/processed/features/daily_demand.parquet` — Daily demand features
- `data/processed/features/forecast_features.parquet` — Demand forecasting features
- `data/processed/features/resolution_features.parquet` — Resolution prediction features
- `data/processed/features/anomaly_features.parquet` — Anomaly detection features
- `models/forecasting/xgboost_forecaster.json` — Demand forecasting model
- `models/forecasting/forecast_feature_schema.json` — Forecast feature schema
- `models/forecasting/forecast_model_metadata.json` — Forecast model metadata
- `models/resolution/xgboost_resolution.json` — Experimental resolution model
- `models/resolution/resolution_preprocessor.joblib` — Resolution preprocessing artifact
- `models/resolution/resolution_baselines.json` — Resolution prediction baselines
- `models/resolution/resolution_feature_schema.json` — Resolution feature schema
- `models/resolution/resolution_model_metadata.json` — Resolution model metadata
- `models/resolution/resolution_artifact_manifest.json` — Resolution artifact manifest
- `models/anomaly/isolation_forest.joblib` — Anomaly detection model
- `models/anomaly/anomaly_feature_schema.json` — Anomaly feature schema
- `models/anomaly/anomaly_model_metadata.json` — Anomaly model metadata
- `models/anomaly/anomaly_artifact_manifest.json` — Anomaly artifact manifest

## Reproduction Strategy

### Existing Artifact Execution

Use the preserved datasets, feature files and
approved local model artifacts to execute the
existing application.

### Full Research Reproduction

Obtain the original data snapshot, review the
development notebooks and execute the documented
workflow in a separate authorized research workspace.

Full reproduction may require model training,
feature regeneration and additional resources.

No such regeneration was performed during Task 10.5.

## Scientific Limitations

- Historical data represents the original project snapshot.
- Predictive models remain experimental.
- Model performance is not guaranteed on future data.
- Production readiness has not been established.
- Public deployment remains disabled.
