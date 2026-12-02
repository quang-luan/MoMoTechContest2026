"""Async client for the multi-LoRA vLLM OpenAI-compatible server."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import os
from typing import Any

import httpx


class VLLMClient:
    """Thin async wrapper around vLLM's `/v1/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 900.0,
    ) -> None:
        raw_url = (base_url or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.base_url = raw_url if raw_url.endswith("/v1") else f"{raw_url}/v1"
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")
        self.timeout = httpx.Timeout(timeout_seconds, connect=15.0)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.1,
        top_p: float = 0.5,
        repetition_penalty: float = 1.05,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Run a chat completion against a vLLM LoRA adapter.

        Uses SSE streaming internally and accumulates chunks so Cloudflare
        Tunnel does not hit its 100-second non-streaming origin timeout (524).
        """
        chunks = [
            token
            async for token in self.stream_chat_completion(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                json_schema=json_schema,
            )
        ]
        return "".join(chunks).strip()

    async def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 8192,
        temperature: float = 0.1,
        top_p: float = 0.5,
        repetition_penalty: float = 1.05,
        json_schema: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Stream text tokens from vLLM `/v1/chat/completions`."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
            "stream": True,
        }
        if json_schema is not None:
            payload["structured_outputs"] = {"json": json_schema}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    chunk_str = line[len("data: "):].strip()
                    if chunk_str == "[DONE]":
                        break
                    chunk = json.loads(chunk_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
