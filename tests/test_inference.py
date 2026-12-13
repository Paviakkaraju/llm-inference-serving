import json

import httpx
import pytest

from app.config import Settings
from app.inference import InferenceClient, InferenceError
from app.schemas import ChatCompletionRequest


def create_request(stream=False):
    return ChatCompletionRequest(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        max_tokens=256,
        temperature=0.0,
        stream=stream,
        ignore_eos=True,
        stream_options=(
            {"include_usage": True}
            if stream
            else None
        ),
    )


@pytest.fixture
def settings():
    return Settings(
        inference_url="http://test-backend:8001",
    )


@pytest.mark.asyncio
async def test_health_check(settings):

    def handler(request):
        assert request.url.path == "/health"

        return httpx.Response(200)

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        assert await client.health_check() is True

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_unhealthy_backend(settings):

    def handler(request):
        return httpx.Response(503)

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        assert await client.health_check() is False

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_list_models(settings):

    def handler(request):
        assert request.url.path == "/v1/models"

        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "Qwen/Qwen2.5-7B-Instruct"
                    }
                ]
            },
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        result = await client.list_models()

        assert result["data"][0]["id"] == (
            "Qwen/Qwen2.5-7B-Instruct"
        )

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_non_streaming_generation(settings):

    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"

        payload = json.loads(request.content)

        assert payload["stream"] is False
        assert payload["max_tokens"] == 256
        assert payload["ignore_eos"] is True

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello!",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 512,
                    "completion_tokens": 256,
                    "total_tokens": 768,
                },
            },
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        result = await client.generate(create_request())

        assert (
            result["choices"][0]["message"]["content"]
            == "Hello!"
        )

        assert result["usage"]["total_tokens"] == 768

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_backend_http_error(settings):

    def handler(request):
        return httpx.Response(
            400,
            json={"error": "Invalid request"},
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        with pytest.raises(InferenceError) as exc:

            await client.generate(create_request())

        assert exc.value.status_code == 400

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_backend_timeout(settings):

    def handler(request):
        raise httpx.ReadTimeout(
            "Backend timed out",
            request=request,
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        with pytest.raises(InferenceError) as exc:

            await client.generate(create_request())

        assert exc.value.status_code == 504

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_backend_connection_error(settings):

    def handler(request):
        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        with pytest.raises(InferenceError) as exc:

            await client.generate(create_request())

        assert exc.value.status_code == 502

    finally:
        await client.close()


class MockSSEStream(httpx.AsyncByteStream):

    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield (
            b'data: {"choices":[{"delta":'
            b'{"content":"Hello"}}]}\n\n'
        )

        yield (
            b'data: {"choices":[{"delta":'
            b'{"content":" world"}}]}\n\n'
        )

        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_streaming_generation(settings):

    mock_stream = MockSSEStream()

    def handler(request):
        payload = json.loads(request.content)

        assert payload["stream"] is True
        assert payload["stream_options"]["include_usage"]

        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/event-stream"
            },
            stream=mock_stream,
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        response = await client.open_stream(
            create_request(stream=True)
        )

        chunks = []

        async for chunk in client.iter_stream(response):
            chunks.append(chunk)

        content = b"".join(chunks)

        assert b"Hello" in content
        assert b"world" in content
        assert b"[DONE]" in content

        assert mock_stream.closed is True
        assert response.is_closed is True

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_streaming_backend_error(settings):

    def handler(request):
        return httpx.Response(
            500,
            json={"error": "Inference failed"},
        )

    client = InferenceClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    try:
        with pytest.raises(InferenceError) as exc:

            await client.open_stream(
                create_request(stream=True)
            )

        assert exc.value.status_code == 500

    finally:
        await client.close()