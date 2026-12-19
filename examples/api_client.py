"""Example Python client for the NYC 311 research API."""

import argparse
import json

from pathlib import Path

import httpx


DEFAULT_BASE_URL = "http://127.0.0.1:8000"

PAYLOAD_DIR = Path(__file__).resolve().parent / "payloads"


class APIClientError(RuntimeError):
    """Represents an unsuccessful HTTP API response."""

    def __init__(self, status_code, code, message, request_id):

        self.status_code = status_code
        self.code = code
        self.request_id = request_id

        super().__init__(
            f"HTTP {status_code}: {code}: {message}"
        )


class NYC311Client:
    """Small synchronous client for the documented API."""

    def __init__(
        self,
        base_url=DEFAULT_BASE_URL,
        timeout=30.0,
        client=None,
    ):

        self._owns_client = client is None

        self._client = (
            client if client is not None
            else httpx.Client(
                base_url=base_url,
                timeout=timeout,
            )
        )

    def close(self):

        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def request(self, method, path, payload=None):

        kwargs = {}

        if payload is not None:
            kwargs["json"] = payload

        response = self._client.request(
            method, path, **kwargs
        )

        if response.is_error:

            try:
                body = response.json()
            except ValueError:
                body = {}

            if not isinstance(body, dict):
                body = {}

            error = body.get("error", {})

            if not isinstance(error, dict):
                error = {}

            raise APIClientError(
                status_code=response.status_code,
                code=error.get("code", "HTTP_ERROR"),
                message=error.get(
                    "message",
                    "The API returned an unsuccessful response.",
                ),
                request_id=response.headers.get(
                    "X-Request-ID"
                ),
            )

        return response.json()

    def overview(self):
        return self.request("GET", "/")

    def health(self):
        return self.request("GET", "/health")

    def readiness(self):
        return self.request("GET", "/ready")

    def models(self):
        return self.request("GET", "/api/v1/models")

    def model_metadata(self, model_name):

        if model_name not in {
            "forecasting", "resolution", "anomaly"
        }:
            raise ValueError("Unsupported model name.")

        return self.request(
            "GET",
            f"/api/v1/models/{model_name}",
        )

    def forecast(self, payload):
        return self.request(
            "POST", "/api/v1/forecast/predict", payload
        )

    def resolution(self, payload):
        return self.request(
            "POST", "/api/v1/resolution/predict", payload
        )

    def resolution_batch(self, payload):
        return self.request(
            "POST",
            "/api/v1/resolution/predict/batch",
            payload,
        )

    def anomaly(self, payload):
        return self.request(
            "POST", "/api/v1/anomaly/predict", payload
        )

    def anomaly_batch(self, payload):
        return self.request(
            "POST",
            "/api/v1/anomaly/predict/batch",
            payload,
        )


def load_payload(filename):

    return json.loads(
        (PAYLOAD_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="NYC 311 API client examples."
    )

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
    )

    parser.add_argument(
        "--operation",
        choices=[
            "overview",
            "health",
            "readiness",
            "models",
            "metadata",
            "forecast",
            "resolution",
            "resolution_batch",
            "anomaly",
            "anomaly_batch",
        ],
        default="health",
    )

    parser.add_argument(
        "--model",
        choices=[
            "forecasting", "resolution", "anomaly"
        ],
        default="forecasting",
    )

    args = parser.parse_args()

    with NYC311Client(args.base_url) as client:

        if args.operation == "metadata":

            result = client.model_metadata(args.model)

        elif args.operation in {
            "forecast",
            "resolution",
            "resolution_batch",
            "anomaly",
            "anomaly_batch",
        }:

            payload = load_payload(
                args.operation + ".json"
            )

            result = getattr(
                client, args.operation
            )(payload)

        else:

            result = getattr(
                client, args.operation
            )()

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
