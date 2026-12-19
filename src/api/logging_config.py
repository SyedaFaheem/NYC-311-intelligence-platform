import json
import logging

from datetime import datetime, timezone


class JSONLogFormatter(logging.Formatter):
    """Format approved operational fields as JSON."""

    def format(self, record):

        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }

        allowed_fields = (
            "request_id",
            "method",
            "route",
            "status_code",
            "duration_ms",
        )

        for field in allowed_fields:

            if hasattr(record, field):
                payload[field] = getattr(
                    record,
                    field
                )

        return json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False
        )


def configure_api_logging():
    logger = logging.getLogger("nyc311.api")

    logger.setLevel(logging.INFO)

    existing = [
        handler
        for handler in logger.handlers
        if getattr(
            handler,
            "_nyc311_json_handler",
            False
        )
    ]

    if not existing:

        handler = logging.StreamHandler()
        handler.setFormatter(JSONLogFormatter())

        handler._nyc311_json_handler = True

        logger.addHandler(handler)

    logger.propagate = False

    return logger
