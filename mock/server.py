import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.schemas import ChatCompletionRequest


settings = get_settings()

MODEL_NAME = settings.model_name

# Artificial inference timing
PREFILL_DELAY = float(
    os.getenv("MOCK_PREFILL_DELAY", "0.2")
)

TOKEN_DELAY = float(
    os.getenv("MOCK_TOKEN_DELAY", "0.02")
)

MOCK_INPUT_TOKENS = int(
    os.getenv("MOCK_INPUT_TOKENS", "512")
)

# Failure simulation
MOCK_FAILURE_MODE = os.getenv(
    "MOCK_FAILURE_MODE", "none"
)

MOCK_FAIL_AFTER_TOKENS = int(
    os.getenv("MOCK_FAIL_AFTER_TOKENS", "5")
)


app = FastAPI(
    title="Mock Inference Server",
    version="0.1.0",
)


MOCK_WORDS = (
    "This is a simulated response from the mock "
    "inference server. The purpose of this response "
    "is to validate streaming, concurrency, token "
    "usage reporting and latency measurement."
).split()


def generate_mock_tokens(count: int) -> list[str]:
    """Generate synthetic output units."""

    return [
        MOCK_WORDS[i % len(MOCK_WORDS)]
        + (" " if i < count - 1 else "")
        for i in range(count)
    ]


def build_usage(output_tokens: int) -> dict:
    """Return synthetic token usage."""

    return {
        "prompt_tokens": MOCK_INPUT_TOKENS,
        "completion_tokens": output_tokens,
        "total_tokens": MOCK_INPUT_TOKENS + output_tokens,
    }


def format_sse(data: dict | str) -> str:
    """Convert data into an SSE event."""

    if isinstance(data, dict):
        data = json.dumps(data)

    return f"data: {data}\n\n"


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": 0,
                "owned_by": "mock",
            }
        ],
    }


async def generate_stream(
    request: ChatCompletionRequest,
    tokens: list[str],
    completion_id: str,
    created: int,
) -> AsyncIterator[str]:
    """Simulate an OpenAI-compatible SSE response."""

    include_usage = bool(
        request.stream_options
        and request.stream_options.include_usage
    )

    def build_chunk(choices: list) -> dict:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_NAME,
            "choices": choices,
        }

        if include_usage:
            chunk["usage"] = None

        return chunk

    # Initial role chunk; no generated content yet
    yield format_sse(
        build_chunk([
            {
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": None,
            }
        ])
    )

    # Simulate prefill and first-token computation
    await asyncio.sleep(PREFILL_DELAY)

    # Simulate token-by-token generation
    for index, token in enumerate(tokens):

        if (
            MOCK_FAILURE_MODE == "interrupted_stream"
            and index >= MOCK_FAIL_AFTER_TOKENS
        ):
            raise RuntimeError(
                "Simulated inference stream interruption"
            )

        if index > 0:
            await asyncio.sleep(TOKEN_DELAY)

        yield format_sse(
            build_chunk([
                {
                    "index": 0,
                    "delta": {"content": token},
                    "finish_reason": None,
                }
            ])
        )

    # Indicate generation completion
    yield format_sse(
        build_chunk([
            {
                "index": 0,
                "delta": {},
                "finish_reason": "length",
            }
        ])
    )

    # Include token usage when requested
    if include_usage:
        usage_chunk = build_chunk([])
        usage_chunk["usage"] = build_usage(len(tokens))

        yield format_sse(usage_chunk)

    # End-of-stream marker
    yield format_sse("[DONE]")


async def generate_non_streaming(
    tokens: list[str],
    completion_id: str,
    created: int,
) -> dict:
    """Simulate a complete inference response."""

    await asyncio.sleep(PREFILL_DELAY)

    # First token is included in PREFILL_DELAY
    await asyncio.sleep(
        max(0, len(tokens) - 1) * TOKEN_DELAY
    )

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(tokens),
                },
                "finish_reason": "length",
            }
        ],
        "usage": build_usage(len(tokens)),
    }


@app.post("/v1/chat/completions")
async def chat_completion(
    request: ChatCompletionRequest,
):
    if request.model != MODEL_NAME:
        raise HTTPException(
            status_code=400,
            detail="Requested model is not supported",
        )

    # Simulate a backend failure before streaming starts
    if MOCK_FAILURE_MODE == "http_error":
        raise HTTPException(
            status_code=500,
            detail="Simulated inference backend failure",
        )

    # Simulate a backend timeout
    if MOCK_FAILURE_MODE == "timeout":
        await asyncio.sleep(300)

    completion_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())

    tokens = generate_mock_tokens(request.max_tokens)

    if request.stream:
        return StreamingResponse(
            generate_stream(
                request,
                tokens,
                completion_id,
                created,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return await generate_non_streaming(
        tokens,
        completion_id,
        created,
    )