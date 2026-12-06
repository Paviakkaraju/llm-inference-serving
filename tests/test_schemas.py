import pytest
from pydantic import ValidationError

from app.schemas import ChatCompletionRequest


def valid_payload():
    return {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [
            {
                "role": "user",
                "content": "Hello"
            }
        ]
    }


def test_valid_request():
    request = ChatCompletionRequest(**valid_payload())

    assert request.max_tokens == 256
    assert request.stream is False
    assert request.ignore_eos is False


def test_valid_streaming_request():
    payload = valid_payload()

    payload.update({
        "stream": True,
        "stream_options": {
            "include_usage": True
        }
    })

    request = ChatCompletionRequest(**payload)

    assert request.stream is True
    assert request.stream_options.include_usage is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_tokens", -100),
        ("max_tokens", 0),
        ("temperature", -1),
        ("temperature", 3),
        ("top_p", 2),
        ("messages", []),
    ]
)
def test_invalid_parameters(field, value):
    payload = valid_payload()
    payload[field] = value

    with pytest.raises(ValidationError):
        ChatCompletionRequest(**payload)


def test_invalid_message_role():
    payload = valid_payload()

    payload["messages"][0]["role"] = "invalid"

    with pytest.raises(ValidationError):
        ChatCompletionRequest(**payload)


def test_stream_options_without_streaming():
    payload = valid_payload()

    payload["stream_options"] = {
        "include_usage": True
    }

    with pytest.raises(ValidationError):
        ChatCompletionRequest(**payload)


def test_unknown_parameter():
    payload = valid_payload()

    payload["unknown_parameter"] = 123

    with pytest.raises(ValidationError):
        ChatCompletionRequest(**payload)