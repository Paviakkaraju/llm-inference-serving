import time
import logging
from contextlib import suppress

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from starlette.responses import Response
from starlette.types import ASGIApp, Scope, Receive, Send, Message


logger = logging.getLogger(__name__)


# ==========================================
# Prometheus metric definitions
# ==========================================

REQUESTS_RECEIVED = Counter(
    "gateway_requests_received_total",
    "Total inference requests received by the gateway",
)

REQUESTS_COMPLETED = Counter(
    "gateway_requests_completed_total",
    "Total inference requests finished by outcome",
    ["outcome", "status_code"],
)

REQUESTS_IN_FLIGHT = Gauge(
    "gateway_requests_in_flight",
    "Number of inference requests currently in progress",
)

REQUEST_DURATION = Histogram(
    "gateway_request_duration_seconds",
    "Full inference request duration at the gateway",
    ["outcome"],
    buckets=(
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        5.0,
        7.5,
        10.0,
        15.0,
        20.0,
        30.0,
        45.0,
        60.0,
        90.0,
        120.0,
        180.0,
        300.0,
    ),
)

BACKEND_TIMEOUTS = Counter(
    "gateway_backend_timeouts_total",
    "Backend timeouts returned as HTTP 504",
)

INTERRUPTED_STREAMS = Counter(
    "gateway_interrupted_streams_total",
    "Streaming HTTP responses that did not finish",
)


# ==========================================
# ASGI metrics middleware
# ==========================================

class MetricsMiddleware:
    """Collect metrics across the HTTP response lifecycle."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:

        # Only monitor inference requests
        if (
            scope["type"] != "http"
            or scope.get("path") != "/v1/chat/completions"
            or scope.get("method") != "POST"
        ):
            await self.app(scope, receive, send)
            return

        start_time = time.perf_counter()

        status_code = None
        response_completed = False
        is_streaming = False
        client_disconnected = False
        request_failed = False

        REQUESTS_RECEIVED.inc()
        REQUESTS_IN_FLIGHT.inc()

        async def wrapped_receive() -> Message:
            nonlocal client_disconnected

            message = await receive()

            if message["type"] == "http.disconnect":
                client_disconnected = True

            return message

        async def wrapped_send(message: Message):
            nonlocal status_code
            nonlocal response_completed
            nonlocal is_streaming

            if message["type"] == "http.response.start":

                status_code = message["status"]

                headers = dict(
                    message.get("headers", [])
                )

                content_type = headers.get(
                    b"content-type", b""
                )

                is_streaming = (
                    content_type.lower().startswith(
                        b"text/event-stream"
                    )
                )

            # Forward the message without buffering
            await send(message)

            if message["type"] == "http.response.body":

                if not message.get("more_body", False):
                    response_completed = True

        try:
            await self.app(
                scope,
                wrapped_receive,
                wrapped_send,
            )

        except BaseException:
            request_failed = True
            raise

        finally:
            duration = time.perf_counter() - start_time

            if response_completed and status_code is not None:
                if 200 <= status_code < 300:
                    outcome = "success"
                else:
                    outcome = "error"

            elif client_disconnected:
                outcome = "disconnected"

            elif is_streaming:
                outcome = "interrupted"

            elif request_failed:
                outcome = "error"

            else:
                outcome = "incomplete"

            REQUESTS_COMPLETED.labels(
                outcome=outcome,
                status_code=(
                    str(status_code)
                    if status_code is not None
                    else "none"
                ),
            ).inc()

            REQUEST_DURATION.labels(
                outcome=outcome
            ).observe(duration)

            if status_code == 504:
                BACKEND_TIMEOUTS.inc()

            if is_streaming and not response_completed:
                INTERRUPTED_STREAMS.inc()

            REQUESTS_IN_FLIGHT.dec()


# ==========================================
# Prometheus endpoint
# ==========================================

async def metrics_endpoint():
    """Expose metrics in Prometheus exposition format."""

    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST,
        },
    )