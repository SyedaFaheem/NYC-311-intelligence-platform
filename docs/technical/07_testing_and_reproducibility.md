# Testing and Reproducibility - Technical Documentation

## Validation Strategy

The project uses automated tests, historical data validation,
artifact integrity checks and manual application acceptance.

## Recorded Testing Evidence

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

## Test File Inventory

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

## Manual Acceptance

The consolidated manual acceptance record contains
15 accepted checks.

Eight observations originated from earlier validation.
Seven additional checks were recorded during Task 10.3.

The later confirmations were user-reported.

The complete set was not freshly retested together, and
not every confirmation has independently reviewed browser
evidence.

## Recorded Regression Warnings

| warning_category | recorded_count | classification | resolved_in_task107 |
| --- | --- | --- | --- |
| Pandas4Warning | 142 | Future compatibility review | False |
| StarletteDeprecationWarning | 1 | Dependency compatibility review | False |

The previous full regression recorded 143 warnings.

The warnings remain documented rather than suppressed.

## Dependency Compatibility

Task 10.5 recorded 185 declared requirements,
185 compatible active requirements and zero conflicts.

All twelve core dependencies were available.

The installed dependency consistency check passed.

The existing requirements file remains unchanged.

## Reproducibility Documentation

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

## Reproduction Instructions

Follow the existing dependency setup, data acquisition,
processing workflow and application execution guides.

Any fresh environment installation or complete pipeline
reproduction should be conducted separately with approval.

The following command documents the existing automated
testing workflow:

    python -m pytest -q

The command is not executed during this task.

## Reproducibility Limitations

Fresh environment reproduction has not been verified.

The exact historical source export query and acquisition
timestamp have not been independently reconstructed.

Previously recorded model evaluation results should not
be interpreted as independently reproduced results.

## Preservation Controls

The project retains its original preservation baseline,
previously authorized notebook exception and Git checkpoints.

Technical documentation is created without modifying
existing model, data or application artifacts.
