from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.inference import InferenceError


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


@pytest.fixture
def mock_inference_client():
    client = AsyncMock()

    client.health_check.return_value = True

    client.list_models.return_value = {
        "data": [
            {"id": MODEL_NAME}
        ]
    }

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


def valid_payload():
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


def test_health(api_client):

    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_readiness(api_client):

    response = api_client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_backend_unavailable(
    api_client,
    mock_inference_client,
):
    mock_inference_client.health_check.return_value = False

    response = api_client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_list_models(api_client):

    response = api_client.get("/v1/models")

    assert response.status_code == 200

    assert response.json()["data"][0]["id"] == MODEL_NAME


def test_chat_completion(api_client):

    response = api_client.post(
        "/v1/chat/completions",
        json=valid_payload(),
    )

    assert response.status_code == 200

    assert (
        response.json()["choices"][0]["message"]["content"]
        == "Hello!"
    )

    assert response.json()["usage"]["total_tokens"] == 768


def test_unsupported_model(api_client):

    payload = valid_payload()
    payload["model"] = "unsupported-model"

    response = api_client.post(
        "/v1/chat/completions",
        json=payload,
    )

    assert response.status_code == 400


def test_invalid_request(api_client):

    payload = valid_payload()
    payload["max_tokens"] = -10

    response = api_client.post(
        "/v1/chat/completions",
        json=payload,
    )

    assert response.status_code == 422


def test_backend_timeout(
    api_client,
    mock_inference_client,
):
    mock_inference_client.generate.side_effect = (
        InferenceError(
            message="Backend timeout",
            status_code=504,
        )
    )

    response = api_client.post(
        "/v1/chat/completions",
        json=valid_payload(),
    )

    assert response.status_code == 504

    assert (
        response.json()["error"]["message"]
        == "Inference backend timed out"
    )


def test_application_lifespan(mock_inference_client):

    with patch(
        "app.main.InferenceClient",
        return_value=mock_inference_client,
    ) as constructor:

        with TestClient(app) as client:

            client.get("/health")
            client.get("/health")

            constructor.assert_called_once()

        mock_inference_client.close.assert_awaited_once()