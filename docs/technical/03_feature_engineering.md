# Feature Engineering Documentation

## Objective

The feature engineering stage transforms validated historical
records into structured datasets supporting analytical and
experimental modeling workflows.

## Feature Dataset Inventory

| dataset | purpose | exists | expected_rows | actual_rows | expected_columns | actual_columns | dimensions_match |
| --- | --- | --- | --- | --- | --- | --- | --- |
| daily_demand.parquet | Daily demand aggregation | True | 365 | 365 | 2 | 2 | True |
| forecast_features.parquet | Demand forecasting | True | 337 | 337 | 37 | 37 | True |
| resolution_features.parquet | Resolution prediction | True | 3595837 | 3595837 | 35 | 35 | True |
| anomaly_features.parquet | Anomaly detection | True | 337 | 337 | 31 | 31 | True |

The reported dimensions were checked using existing Parquet
metadata.

## Feature Engineering Principles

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

## Daily Demand Representation

The daily demand dataset contains 365 daily observations
for the historical 2025 period.

The forecasting and anomaly feature datasets each contain
337 observations following the existing feature preparation
process.

## Resolution Prediction Representation

The resolution feature dataset contains 3,595,837 observations
associated with valid resolution targets.

Request-level categorical and temporal information supports
the existing resolution modeling workflow.

Feature availability at prediction time remains an important
requirement for valid prospective evaluation.

## Existing Feature Schemas

### daily_demand.parquet

| feature | data_type | nullable |
| --- | --- | --- |
| request_date | timestamp[us] | True |
| total_requests | int64 | True |

### forecast_features.parquet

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

### resolution_features.parquet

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

### anomaly_features.parquet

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

## Feature Integrity and Preservation

The documentation records the actual field names and data
types from the existing Parquet metadata.

No feature values are regenerated, imputed or transformed
during this documentation task.

## Scientific Limitations

Metadata validation establishes schema and dimension
consistency but does not independently prove feature
correctness or absence of leakage.

The existing feature engineering notebooks and modeling
evaluations provide the implementation history.
