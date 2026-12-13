import asyncio
import json
import time

import httpx


URL = "http://127.0.0.1:8000/v1/chat/completions"

PAYLOAD = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
        {
            "role": "user",
            "content": "Explain continuous batching.",
        }
    ],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": True,
    "stream_options": {
        "include_usage": True,
    },
    "ignore_eos": True,
}


async def check_streaming():

    first_token_time = None
    last_token_time = None
    usage = None
    done_received = False

    async with httpx.AsyncClient(
        timeout=180.0,
        trust_env=False,
    ) as client:

        start_time = time.perf_counter()

        async with client.stream(
            "POST",
            URL,
            json=PAYLOAD,
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "content-type", ""
            )

            assert content_type.startswith(
                "text/event-stream"
            )

            async for line in response.aiter_lines():

                if not line.startswith("data:"):
                    continue

                data = line[len("data:"):].strip()

                if data == "[DONE]":
                    done_received = True
                    break

                event = json.loads(data)

                if event.get("error"):
                    raise RuntimeError(
                        "Backend returned a streaming error"
                    )

                if event.get("usage") is not None:
                    usage = event["usage"]

                for choice in event.get("choices", []):

                    delta = choice.get("delta", {})
                    content = delta.get("content")

                    if content:

                        now = time.perf_counter()

                        if first_token_time is None:
                            first_token_time = now

                        last_token_time = now

                        print(
                            content,
                            end="",
                            flush=True,
                        )

        end_time = time.perf_counter()

    assert done_received, "Missing [DONE] marker"
    assert usage is not None, "Missing token usage"
    assert first_token_time is not None, "No content"
    assert last_token_time is not None

    ttft = first_token_time - start_time
    e2e = end_time - start_time

    output_tokens = usage["completion_tokens"]

    tpot = (
        (last_token_time - first_token_time)
        / (output_tokens - 1)
        if output_tokens > 1
        else None
    )

    print("\n\n--- Streaming Metrics ---")

    print(f"TTFT: {ttft * 1000:.2f} ms")
    print(f"E2E latency: {e2e:.3f} s")

    if tpot is not None:
        print(f"TPOT: {tpot * 1000:.2f} ms")
        if tpot > 0:
            print(f"Decode speed: {1 / tpot:.2f} tokens/s")

    print(f"Input tokens: {usage['prompt_tokens']}")
    print(f"Output tokens: {output_tokens}")
    print(f"Total tokens: {usage['total_tokens']}")

    print(f"Stream completed: {done_received}")


if __name__ == "__main__":
    asyncio.run(check_streaming())