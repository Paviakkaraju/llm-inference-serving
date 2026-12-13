import logging
from collections.abc import AsyncIterator

import httpx

from app.config import Settings, get_settings
from app.schemas import ChatCompletionRequest


logger = logging.getLogger(__name__)


class InferenceError(Exception):
    """Represents an error from the inference backend."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class InferenceClient:
    """Asynchronous client for vLLM and mock inference backends."""

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings or get_settings()

        self.base_url = str(
            self.settings.inference_url
        ).rstrip("/")

        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=self.settings.connect_timeout,
                read=self.settings.read_timeout,
                write=self.settings.write_timeout,
                pool=self.settings.pool_timeout,
            ),
            limits=httpx.Limits(
                max_connections=self.settings.max_connections,
                max_keepalive_connections=(
                    self.settings.max_keepalive_connections
                ),
            ),
            headers={
                "Content-Type": "application/json",
            },
            transport=transport,
            trust_env=False,
        )

    async def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs,
    ) -> httpx.Response:
        """Send a non-streaming request to the backend."""

        try:
            response = await self.client.request(
                method,
                endpoint,
                **kwargs,
            )

            response.raise_for_status()

            return response

        except httpx.HTTPStatusError as exc:
            raise InferenceError(
                message=exc.response.text,
                status_code=exc.response.status_code,
            ) from exc

        except httpx.PoolTimeout as exc:
            raise InferenceError(
                message="Gateway connection pool exhausted",
                status_code=503,
            ) from exc

        except httpx.TimeoutException as exc:
            raise InferenceError(
                message="Inference backend timed out",
                status_code=504,
            ) from exc

        except httpx.RequestError as exc:
            raise InferenceError(
                message="Unable to reach inference backend",
                status_code=502,
            ) from exc

    async def health_check(self) -> bool:
        """Check whether the inference backend is healthy."""

        try:
            await self._request(
                "GET",
                "/health",
                timeout=5.0,
            )

            return True

        except InferenceError:
            return False

    async def list_models(self) -> dict:
        """Retrieve the list of models available in the backend."""

        response = await self._request(
            "GET",
            "/v1/models",
        )

        return response.json()

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> dict:
        """Execute a non-streaming chat completion."""

        payload = request.model_dump(
            mode="json",
            exclude_none=True,
        )

        payload["stream"] = False
        payload.pop("stream_options", None)

        response = await self._request(
            "POST",
            "/v1/chat/completions",
            json=payload,
        )

        return response.json()

    async def open_stream(
        self,
        request: ChatCompletionRequest,
    ) -> httpx.Response:
        """Open a streaming request to the inference backend."""

        payload = request.model_dump(
            mode="json",
            exclude_none=True,
        )

        payload["stream"] = True

        backend_request = self.client.build_request(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers={
                "Accept": "text/event-stream",
            },
        )

        response = None

        try:
            response = await self.client.send(
                backend_request,
                stream=True,
            )

            if not response.is_success:
                await response.aread()

                raise InferenceError(
                    message=response.text,
                    status_code=response.status_code,
                )

            content_type = response.headers.get(
                "content-type", ""
            )

            if not content_type.lower().startswith(
                "text/event-stream"
            ):
                raise InferenceError(
                    message="Backend returned an invalid stream",
                    status_code=502,
                )

            return response

        except httpx.PoolTimeout as exc:
            raise InferenceError(
                message="Gateway connection pool exhausted",
                status_code=503,
            ) from exc

        except httpx.TimeoutException as exc:
            raise InferenceError(
                message="Inference backend timed out",
                status_code=504,
            ) from exc

        except httpx.RequestError as exc:
            raise InferenceError(
                message="Unable to reach inference backend",
                status_code=502,
            ) from exc

        finally:
            if response is not None:
                if (
                    not response.is_success
                    or not response.headers.get(
                        "content-type", ""
                    ).lower().startswith("text/event-stream")
                ):
                    await response.aclose()

    async def iter_stream(
        self,
        response: httpx.Response,
    ) -> AsyncIterator[bytes]:
        """Forward SSE bytes without buffering the full response."""

        try:
            async for chunk in response.aiter_bytes():
                if chunk:
                    yield chunk

        except httpx.RequestError:
            logger.exception(
                "Inference stream interrupted"
            )
            raise

        finally:
            await response.aclose()

    async def close(self) -> None:
        """Close the shared HTTP client and connection pool."""

        await self.client.aclose()