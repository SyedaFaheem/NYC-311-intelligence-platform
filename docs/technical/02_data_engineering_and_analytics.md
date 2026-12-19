# Data Engineering and Analytical Documentation

## Historical Data Source

The project uses twelve monthly NYC 311 service request
CSV files representing requests created during 2025.

Source portal: https://opendata.cityofnewyork.us/

The exact historical export query and acquisition timestamp
have not been independently reconstructed.

The preserved local snapshot is the basis of the reported
analytical and modeling results.

## Monthly Data Inventory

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

## Data Engineering Pipeline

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

## Data Cleaning and Validation

The pipeline validates complaint identifiers, parses dates,
normalizes missing categorical values and creates indicators
for closure status, resolution validity and coordinates.

Negative durations are identified rather than treated as
valid non-negative resolution targets.

Zero-duration observations are explicitly flagged.

Requests created during 2025 may have closure dates outside
2025. Closure statistics therefore describe the preserved
snapshot rather than an end-of-2025 closure rate.

## Data Quality Results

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

## Cleaned Dataset Schema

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

## Analytical Results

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

## Leading Complaint Categories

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

## Analytical Limitations

Recorded 311 requests represent reported service demand.
They do not directly measure every underlying municipal issue.

A closed request is not necessarily evidence that the
resident's underlying problem was fully resolved.

Resolution-duration statistics apply to records satisfying
the project's validity rules.

The six borough categories must not be interpreted as six
geographical NYC boroughs.

## Data Publication Restrictions

Raw and processed datasets remain local project artifacts.
Publication requires separate review and authorization.
