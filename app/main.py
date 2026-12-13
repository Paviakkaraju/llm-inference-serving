import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.config import get_settings
from app.schemas import ChatCompletionRequest
from app.inference import InferenceClient, InferenceError

from app.metrics import (
    MetricsMiddleware,
    metrics_endpoint,
)


settings = get_settings()

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    logger.info("Starting inference gateway")

    app.state.inference_client = InferenceClient(
        settings=settings
    )

    try:
        yield

    finally:
        logger.info("Closing inference client")

        await app.state.inference_client.close()

        logger.info("Inference gateway stopped")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)


if settings.enable_metrics:

    app.add_middleware(MetricsMiddleware)

    app.add_api_route(
        "/metrics",
        metrics_endpoint,
        methods=["GET"],
        include_in_schema=False,
    )


@app.exception_handler(InferenceError)
async def inference_error_handler(
    request: Request,
    exc: InferenceError,
):
    """Handle errors originating from the inference backend."""

    logger.warning(
        "Inference error | endpoint=%s | status=%s | error=%s",
        request.url.path,
        exc.status_code,
        exc.message,
    )

    error_messages = {
        400: "Invalid inference request",
        404: "Requested resource not found",
        429: "Inference request limit exceeded",
        500: "Inference backend encountered an error",
        502: "Unable to communicate with inference backend",
        503: "Inference service temporarily unavailable",
        504: "Inference backend timed out",
    }

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": error_messages.get(
                    exc.status_code,
                    "Inference request failed",
                ),
                "type": "inference_error",
                "code": exc.status_code,
            }
        },
    )


@app.get("/health")
async def health():
    """Check gateway liveness."""

    return {
        "status": "healthy",
        "service": settings.app_name,
    }


@app.get("/ready")
async def readiness(request: Request):
    """Check inference backend readiness."""

    client: InferenceClient = (
        request.app.state.inference_client
    )

    backend_ready = await client.health_check()

    if not backend_ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "inference_backend": "unavailable",
            },
        )

    return {
        "status": "ready",
        "inference_backend": "available",
        "model": settings.model_name,
    }


@app.get("/v1/models")
async def list_models(request: Request):
    """Retrieve available models from the inference backend."""

    client: InferenceClient = (
        request.app.state.inference_client
    )

    return await client.list_models()


@app.post("/v1/chat/completions")
async def chat_completion(
    payload: ChatCompletionRequest,
    request: Request,
):
    """Execute streaming or non-streaming inference."""

    client: InferenceClient = (
        request.app.state.inference_client
    )

    # Validate requested model
    if payload.model != settings.model_name:
        raise HTTPException(
            status_code=400,
            detail="Requested model is not supported",
        )

    # Non-streaming inference
    if not payload.stream:
        return await client.generate(payload)

    # Establish and validate the backend stream
    backend_response = await client.open_stream(payload)

    # Forward streamed data to the client
    return StreamingResponse(
        content=client.iter_stream(backend_response),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(
            backend_response.aclose
        ),
    )