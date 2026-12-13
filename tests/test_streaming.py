import json

import pytest
from fastapi.testclient import TestClient

from mock.server import app as mock_app


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


def create_payload(
    stream=True,
    include_usage=True,
):

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        "max_tokens": 5,
        "stream": stream,
    }

    if stream:
        payload["stream_options"] = {
            "include_usage": include_usage,
        }

    return payload


@pytest.fixture
def mock_client(monkeypatch):

    monkeypatch.setattr(
        "mock.server.PREFILL_DELAY", 0
    )

    monkeypatch.setattr(
        "mock.server.TOKEN_DELAY", 0
    )

    monkeypatch.setattr(
        "mock.server.MOCK_INPUT_TOKENS", 512
    )

    monkeypatch.setattr(
        "mock.server.MOCK_FAILURE_MODE", "none"
    )

    with TestClient(mock_app) as client:
        yield client


def parse_events(response):

    events = []

    for line in response.text.splitlines():

        if not line.startswith("data:"):
            continue

        data = line[len("data:"):].strip()

        if data == "[DONE]":
            events.append(data)

        else:
            events.append(json.loads(data))

    return events


def test_mock_health(mock_client):

    response = mock_client.get("/health")

    assert response.status_code == 200


def test_mock_list_models(mock_client):

    response = mock_client.get("/v1/models")

    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == MODEL_NAME


def test_mock_non_streaming(mock_client):

    response = mock_client.post(
        "/v1/chat/completions",
        json=create_payload(stream=False),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["usage"]["completion_tokens"] == 5
    assert body["usage"]["total_tokens"] == 517


def test_mock_streaming_protocol(mock_client):

    response = mock_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 200

    assert response.headers[
        "content-type"
    ].startswith("text/event-stream")

    events = parse_events(response)

    assert events[-1] == "[DONE]"

    first_event = events[0]

    assert first_event["choices"][0]["delta"] == {
        "role": "assistant"
    }

    content_events = [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("choices")
        and event["choices"][0]["delta"].get("content")
    ]

    assert len(content_events) == 5


def test_mock_streaming_usage(mock_client):

    response = mock_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    events = parse_events(response)

    usage_events = [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("usage") is not None
    ]

    assert len(usage_events) == 1

    assert usage_events[0]["usage"] == {
        "prompt_tokens": 512,
        "completion_tokens": 5,
        "total_tokens": 517,
    }


def test_streaming_without_usage(mock_client):

    response = mock_client.post(
        "/v1/chat/completions",
        json=create_payload(include_usage=False),
    )

    events = parse_events(response)

    assert events[-1] == "[DONE]"

    assert not any(
        event.get("usage") is not None
        for event in events
        if isinstance(event, dict)
    )


def test_mock_backend_failure(
    mock_client,
    monkeypatch,
):

    monkeypatch.setattr(
        "mock.server.MOCK_FAILURE_MODE",
        "http_error",
    )

    response = mock_client.post(
        "/v1/chat/completions",
        json=create_payload(),
    )

    assert response.status_code == 500


def test_mock_interrupted_stream(
    mock_client,
    monkeypatch,
):

    monkeypatch.setattr(
        "mock.server.MOCK_FAILURE_MODE",
        "interrupted_stream",
    )

    monkeypatch.setattr(
        "mock.server.MOCK_FAIL_AFTER_TOKENS",
        2,
    )

    with TestClient(
        mock_app,
        raise_server_exceptions=False,
    ) as client:

        response = client.post(
            "/v1/chat/completions",
            json=create_payload(),
        )

    assert response.status_code == 200
    assert "data: [DONE]" not in response.text

