# Machine Learning Systems - Technical Documentation

## Modeling Architecture

| system | method | benchmark | output | research_only |
| --- | --- | --- | --- | --- |
| Demand forecasting | XGBoost regression | Naive forecasting baseline | Daily request demand | True |
| Resolution prediction | Complaint median and XGBoost | Median-based baselines | Estimated resolution hours | True |
| Anomaly detection | Isolation Forest | Statistical anomaly benchmark | Anomaly score and flag | True |

The platform contains three experimental modeling systems.
Existing trained artifacts and inference implementations
are preserved.

## Demand Forecasting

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

## Resolution Prediction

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

## Anomaly Detection

The anomaly detection system uses Isolation Forest to
identify observations that differ from historical patterns.

A statistical anomaly benchmark provides a comparison.

The recorded held-out alert rate is 64.71 percent.

This is an alert frequency, not classification accuracy,
precision, recall or evidence that all flagged observations
represent real operational incidents.

The high alert rate requires further calibration and
independent validation.

## Recorded Model Performance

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

## Model Artifact Inventory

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

## Scientific Limitations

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

## Model Usage Restrictions

The models are intended for research and portfolio
demonstration.

They must not be used as the sole basis for emergency
response, public resource allocation, enforcement or
individual service decisions.

## Evaluation Evidence

The reported performance metrics are previously recorded
project results.

No new train-test split, model fitting, tuning, inference
benchmark or held-out evaluation is performed here.
