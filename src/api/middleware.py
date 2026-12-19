import logging
import time

from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request

from src.api.exceptions import build_error_response


logger = logging.getLogger("nyc311.api.access")


class RequestProtectionMiddleware:
    """Request correlation, body limits and access logging."""

    def __init__(
        self,
        app,
        max_request_body_bytes,
    ):
        self.app = app
        self.max_request_body_bytes = (
            max_request_body_bytes
        )

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()

        request_id = uuid4().hex

        scope.setdefault("state", {})
        scope["state"]["request_id"] = request_id

        status_code = 500
        response_started = False

        request = Request(scope)

        async def tracked_send(message):

            nonlocal status_code
            nonlocal response_started

            if message["type"] == "http.response.start":

                status_code = message["status"]
                response_started = True

                headers = MutableHeaders(
                    scope=message
                )

                headers["X-Request-ID"] = request_id

            await send(message)

        async def reject(status):

            response = build_error_response(
                request,
                status
            )

            await response(
                scope,
                receive,
                tracked_send
            )

        try:

            headers = Headers(scope=scope)

            declared_length = headers.get(
                "content-length"
            )

            if declared_length is not None:

                try:
                    declared_length = int(
                        declared_length
                    )
                except ValueError:
                    await reject(400)
                    return

                if declared_length < 0:
                    await reject(400)
                    return

                if (
                    declared_length
                    > self.max_request_body_bytes
                ):
                    await reject(413)
                    return

            body = bytearray()

            while True:

                message = await receive()

                if message["type"] == "http.disconnect":
                    return

                if message["type"] != "http.request":
                    continue

                chunk = message.get("body", b"")

                if (
                    len(body) + len(chunk)
                    > self.max_request_body_bytes
                ):
                    await reject(413)
                    return

                body.extend(chunk)

                if not message.get("more_body", False):
                    break

            if (
                declared_length is not None
                and declared_length != len(body)
            ):
                await reject(400)
                return

            buffered_body = bytes(body)
            del body

            delivered = False

            async def replay_receive():

                nonlocal delivered

                if not delivered:

                    delivered = True

                    return {
                        "type": "http.request",
                        "body": buffered_body,
                        "more_body": False,
                    }

                return await receive()

            await self.app(
                scope,
                replay_receive,
                tracked_send
            )

        except Exception:

            if response_started:
                raise

            logger.error(
                "unexpected_request_failure",
                extra={
                    "request_id": request_id,
                    "status_code": 500,
                },
            )

            await reject(500)

        finally:

            route = scope.get("route")

            route_template = getattr(
                route,
                "path",
                None
            ) or "<unmatched>"

            duration_ms = (
                time.perf_counter() - started
            ) * 1000

            logger.info(
                "request_completed",
                extra={
                    "request_id": request_id,
                    "method": scope.get("method", ""),
                    "route": route_template,
                    "status_code": status_code,
                    "duration_ms": round(
                        duration_ms,
                        3
                    ),
                },
            )
