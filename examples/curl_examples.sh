#!/usr/bin/env bash
set -euo pipefail

# Run from the project root.
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

# GET /
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/"
printf '\\n'

# GET /health
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/health"
printf '\\n'

# GET /ready
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/ready"
printf '\\n'

# GET /api/v1/models
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/api/v1/models"
printf '\\n'

# GET /api/v1/models/forecasting
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/api/v1/models/forecasting"
printf '\\n'

# GET /api/v1/models/resolution
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/api/v1/models/resolution"
printf '\\n'

# GET /api/v1/models/anomaly
curl --fail-with-body --silent --show-error -X GET "$BASE_URL/api/v1/models/anomaly"
printf '\\n'

# POST /api/v1/forecast/predict
curl --fail-with-body --silent --show-error -X POST "$BASE_URL/api/v1/forecast/predict" -H "Content-Type: application/json" --data-binary "@examples/payloads/forecast.json"
printf '\\n'

# POST /api/v1/resolution/predict
curl --fail-with-body --silent --show-error -X POST "$BASE_URL/api/v1/resolution/predict" -H "Content-Type: application/json" --data-binary "@examples/payloads/resolution.json"
printf '\\n'

# POST /api/v1/resolution/predict/batch
curl --fail-with-body --silent --show-error -X POST "$BASE_URL/api/v1/resolution/predict/batch" -H "Content-Type: application/json" --data-binary "@examples/payloads/resolution_batch.json"
printf '\\n'

# POST /api/v1/anomaly/predict
curl --fail-with-body --silent --show-error -X POST "$BASE_URL/api/v1/anomaly/predict" -H "Content-Type: application/json" --data-binary "@examples/payloads/anomaly.json"
printf '\\n'

# POST /api/v1/anomaly/predict/batch
curl --fail-with-body --silent --show-error -X POST "$BASE_URL/api/v1/anomaly/predict/batch" -H "Content-Type: application/json" --data-binary "@examples/payloads/anomaly_batch.json"
printf '\\n'
