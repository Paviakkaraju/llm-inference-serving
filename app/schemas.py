from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChatMessage(BaseModel):
    """A single message in a conversation."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]

    content: str = Field(min_length=1)


class StreamOptions(BaseModel):
    """Options for streaming inference responses."""

    model_config = ConfigDict(extra="forbid")

    include_usage: bool = True


class ChatCompletionRequest(BaseModel):
    """Request schema for the chat completions endpoint."""

    model_config = ConfigDict(extra="forbid")

    # Model and conversation
    model: str = Field(min_length=1)

    messages: list[ChatMessage] = Field(min_length=1)

    # Generation parameters
    max_tokens: int = Field(default=256, gt=0)

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    top_p: float = Field(default=1.0, gt=0.0, le=1.0)

    seed: int | None = None

    # Streaming configuration
    stream: bool = False

    stream_options: StreamOptions | None = None

    # vLLM-specific parameters
    ignore_eos: bool = False

    @model_validator(mode="after")
    def validate_stream_options(self):
        if not self.stream and self.stream_options is not None:
            raise ValueError(
                "stream_options requires stream=True"
            )

        return self


class TokenUsage(BaseModel):
    """Token consumption for an inference request."""

    prompt_tokens: int = Field(ge=0)

    completion_tokens: int = Field(ge=0)

    total_tokens: int = Field(ge=0)