from functools import lru_cache
from typing import Literal

from pydantic import Field, HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration settings for the inference gateway."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application settings
    app_name: str = "LLM Inference Gateway"
    app_version: str = "0.1.0"

    environment: Literal["development", "production"] = "development"

    # Inference backend
    inference_url: HttpUrl = "http://127.0.0.1:8001"

    model_name: str = "Qwen/Qwen2.5-7B-Instruct"

    # HTTP timeout configuration (seconds)
    connect_timeout: float = Field(default=5.0, gt=0)
    read_timeout: float = Field(default=180.0, gt=0)
    write_timeout: float = Field(default=30.0, gt=0)
    pool_timeout: float = Field(default=10.0, gt=0)

    # HTTP connection pool
    max_connections: int = Field(default=256, gt=0)
    max_keepalive_connections: int = Field(default=128, ge=0)

    # Logging
    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR"
    ] = "INFO"

    # Observability
    enable_metrics: bool = True


@lru_cache
def get_settings() -> Settings:
    """Load and cache application settings."""
    return Settings()