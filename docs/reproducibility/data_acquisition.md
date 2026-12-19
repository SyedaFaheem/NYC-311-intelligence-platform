# Data Acquisition Guide

## Project

NYC 311 Intelligence Platform

## Data Source

NYC Open Data — NYC 311 Service Requests.

Source portal:
https://opendata.cityofnewyork.us/

Use the official NYC 311 service request dataset
covering the 2025 observation period.

The exact original export query and extraction
timestamp must be recovered from the original
acquisition records if exact replication is required.

## Historical Scope

- Observation year: 2025
- Monthly files: 12
- Original columns: 14
- Historical requests: 3,655,041

The observation year is defined by the creation date
of each service request.

## Monthly File Inventory

| Month | Filename | Expected records |
|---|---|---:|
| 1 | jan.csv | 348,180 |
| 2 | feb.csv | 255,364 |
| 3 | march.csv | 281,221 |
| 4 | april.csv | 272,549 |
| 5 | may.csv | 295,059 |
| 6 | june.csv | 306,442 |
| 7 | july.csv | 315,883 |
| 8 | aug.csv | 304,039 |
| 9 | sep.csv | 302,684 |
| 10 | oct.csv | 336,612 |
| 11 | nov.csv | 304,905 |
| 12 | dec.csv | 332,103 |

## Expected Raw Schema

- `unique_key`
- `created_date`
- `closed_date`
- `agency`
- `complaint_type`
- `descriptor`
- `location_type`
- `incident_zip`
- `status`
- `borough`
- `city`
- `latitude`
- `longitude`
- `open_data_channel_type`

## Acquisition Procedure

1. Locate the official NYC 311 service request dataset.
2. Select requests created during 2025.
3. Export each calendar month separately.
4. Retain the fourteen required columns.
5. Match the documented monthly filenames.
6. Place the files in `data/raw/`.
7. Validate record counts, identifiers and date ranges
   before processing.

These instructions describe the required input
structure, not a verified recreation of the original
download query.

## Snapshot Reproducibility

NYC 311 records may be updated after their creation.

New exports can therefore differ from the original
project snapshot, particularly for request status,
closure dates and subsequently corrected records.

The original monthly files are the reference inputs
for reproducing the reported project results.

## Data Quality

Previous project validation established:

- Total requests: 3,655,041
- Unique complaint identifiers: 3,655,041
- Exact duplicate records: 0
- Valid resolution records: 3,595,837

## Publication Restrictions

Raw and processed datasets are not approved for
publication as part of this repository.

Review the applicable source terms and privacy
requirements before distributing any data.

## Validation Scope

Task 10.5 checked file availability and raw schemas.

Historical record counts were retained from previous
data integrity validation rather than recalculated.
