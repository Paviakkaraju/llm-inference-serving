from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.inference import InferenceError
from app.metrics import (
    REQUESTS_RECEIVED,
    REQUESTS_COMPLETED,
    REQUESTS_IN_FLIGHT,
    REQUEST_DURATION,
    BACKEND_TIMEOUTS,
)


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


@pytest.fixture
def mock_inference_client():

    client = AsyncMock()

    client.health_check.return_value = True

    client.generate.return_value = {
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
    }

    return client


@pytest.fixture
def api_client(mock_inference_client):

    with patch(
        "app.main.InferenceClient",
        return_value=mock_inference_client,
    ):
        with TestClient(app) as client:
            yield client


def create_payload():

    return {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        "max_tokens": 256,
        "stream": False,
    }


def test_metrics_endpoint(api_client):

    response = api_client.get("/metrics")

    assert response.status_code == 200

    assert (
        "gateway_requests_received_total"
        in response.text
    )

    assert (
        "gateway_requests_in_flight"
        in response.text
    )


def test_request_counter(api_client):

    before = REQUESTS_RECEIVED._value.get()

    response = api_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 200

    after = REQUESTS_RECEIVED._value.get()

    assert after == before + 1


def test_success_counter(api_client):

    metric = REQUESTS_COMPLETED.labels(
        outcome="success",
        status_code="200",
    )

    before = metric._value.get()

    response = api_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 200

    assert metric._value.get() == before + 1


def test_error_counter(
    api_client,
    mock_inference_client,
):

    mock_inference_client.generate.side_effect = (
        InferenceError(
            message="Backend failure",
            status_code=500,
        )
    )

    metric = REQUESTS_COMPLETED.labels(
        outcome="error",
        status_code="500",
    )

    before = metric._value.get()

    response = api_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 500

    assert metric._value.get() == before + 1


def test_timeout_counter(
    api_client,
    mock_inference_client,
):

    mock_inference_client.generate.side_effect = (
        InferenceError(
            message="Backend timeout",
            status_code=504,
        )
    )

    before = BACKEND_TIMEOUTS._value.get()

    response = api_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 504

    assert BACKEND_TIMEOUTS._value.get() == before + 1


def test_in_flight_returns_to_zero(api_client):

    response = api_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 200

    assert REQUESTS_IN_FLIGHT._value.get() == 0


def test_health_not_counted_as_inference(api_client):

    before = REQUESTS_RECEIVED._value.get()

    api_client.get("/health")
    api_client.get("/ready")
    api_client.get("/metrics")

    assert REQUESTS_RECEIVED._value.get() == before