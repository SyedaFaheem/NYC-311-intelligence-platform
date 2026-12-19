# Application Demonstration Guide

## Demonstration Objective

Present the completed NYC 311 Intelligence Platform
as an end-to-end analytical and experimental machine
learning portfolio project.

## Local Application Execution

Start the backend from the project root:

    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

Start the frontend in a separate terminal:

    python -m streamlit run src/frontend/app.py

## Demonstration Sequence

| step | demonstration_stage | duration_seconds | objective |
| --- | --- | --- | --- |
| 1 | Project introduction | 30 | Explain the problem and project scope |
| 2 | Historical Overview | 60 | Demonstrate KPIs, charts and filters |
| 3 | Demand Forecasting | 45 | Explain historical demand and forecasting |
| 4 | Resolution Prediction | 45 | Demonstrate single and batch estimates |
| 5 | Anomaly Detection | 45 | Demonstrate scores and benchmark comparison |
| 6 | Model Performance | 45 | Explain evaluation metrics and limitations |
| 7 | System Status | 30 | Demonstrate connectivity and error handling |
| 8 | Technical conclusion | 30 | Summarize architecture, testing and scope |

The planned demonstration duration is
5.5 minutes.

Actual demonstration duration has not been measured.

## Historical Analytics

Introduce the historical dataset containing 3,655,041
service requests and demonstrate interactive filtering.

## Demand Forecasting

Show historical demand and generate an experimental
forecast using the supported application workflow.

Explain that recorded evaluation results do not establish
guaranteed future forecasting performance.

## Resolution Prediction

Demonstrate single and batch estimates.

Explain why the complaint median method is the default
recorded method.

## Anomaly Detection

Demonstrate an anomaly score, threshold and statistical
benchmark comparison.

Explain the limitations of unsupervised anomaly flags.

## Model Performance

Present recorded model evaluation results, including
the forecasting generalization gap, resolution model
comparison and anomaly calibration limitations.

## System Status

Show backend connectivity and available modeling systems.

Explain that functional local connectivity does not
establish production readiness.

## Conclusion

Summarize the data pipeline, analytical architecture,
experimental modeling, API integration, frontend
application and automated testing.

## Publication Restrictions

This guide describes a local portfolio demonstration.

Public deployment and GitHub publication are not approved
by this documentation task.
