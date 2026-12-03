"""Minimal async client for an OpenAI-compatible (vLLM) chat server."""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

logger = logging.getLogger(__name__)


class ModelRequestError(RuntimeError):
    """The model server rejected or failed a request."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class ChatClient:
    """``/v1/chat/completions`` plus vLLM's ``/tokenize`` for exact prompt counts.

    Retries only transport failures and 5xx/429 (twice, with backoff); a 4xx is
    returned to the caller immediately because the request itself is wrong.
    """

    def __init__(self, base_url: str, model: str, api_key: str | None, timeout_s: float,
                 trust_env: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        parts = urlsplit(self.base_url)
        root_path = parts.path[: -len("/v1")] if parts.path.endswith("/v1") else parts.path
        self.server_root = urlunsplit((parts.scheme, parts.netloc, root_path, "", "")).rstrip("/")
        headers = {"Content-Type": "application/json"}
        key = api_key or os.environ.get("VIDEOPKG_API_KEY")
        if key and key != "EMPTY":
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=30),
            trust_env=trust_env,   # the model server is usually local; never via HTTP(S)_PROXY
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
        )
        self.tokenize_supported: bool | None = None

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _post(self, url: str, body: dict, timeout_s: float | None) -> dict:
        last: Exception | None = None
        for attempt in range(3):
            try:
                kwargs: dict[str, Any] = {"json": body}
                if timeout_s is not None:
                    kwargs["timeout"] = httpx.Timeout(max(1.0, timeout_s), connect=30)
                resp = await self._http.post(url, **kwargs)
            except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
                # The request may already be running on the server: never resend it.
                raise asyncio.TimeoutError(f"model request timed out: {url}") from exc
            except httpx.TransportError as exc:
                # Connection-level failure: the request was not processed, safe to retry.
                last = exc
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise ModelRequestError(f"cannot reach model server at {url}: {type(exc).__name__}: {exc}") from exc
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last = ModelRequestError(f"HTTP {resp.status_code}", resp.status_code, resp.text[:2000])
                await asyncio.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                raise ModelRequestError(
                    f"model server returned HTTP {resp.status_code}: {resp.text[:500]}",
                    resp.status_code, resp.text[:4000],
                )
            return resp.json()
        raise ModelRequestError(f"model request failed: {last}")

    async def list_models(self) -> list[str]:
        resp = await self._http.get(f"{self.base_url}/models", timeout=30)
        resp.raise_for_status()
        return [m.get("id") for m in (resp.json().get("data") or [])]

    async def count_tokens(self, messages: list[dict], tools: list[dict] | None,
                           *, continue_final_message: bool = False) -> tuple[int, int | None] | None:
        """``(prompt_tokens, max_model_len)`` via vLLM ``/tokenize``; ``None`` if unsupported."""
        if self.tokenize_supported is False:
            return None
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "add_generation_prompt": not continue_final_message,
            "continue_final_message": continue_final_message,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
        try:
            data = await self._post(f"{self.server_root}/tokenize", body, None)
        except ModelRequestError as exc:
            if exc.status in (404, 405):
                logger.warning("server has no /tokenize endpoint; token budget falls back to max_model_len")
                self.tokenize_supported = False
                return None
            raise
        self.tokenize_supported = True
        return int(data["count"]), data.get("max_model_len")

    async def chat(self, messages: list[dict], tools: list[dict] | None, *, max_tokens: int,
                   sampling: dict, timeout_s: float | None, continue_final_message: bool = False,
                   stop: list[str] | None = None) -> dict:
        """One chat completion.  Tool calls are NOT parsed server-side.

        ``tool_choice="none"`` keeps the tool definitions in the rendered
        prompt (vLLM's default ``--exclude-tools-when-tool-choice-none`` is
        off) while returning the raw text, so the history we send back is the
        model's own text.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(sampling.get("temperature", 0.0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if sampling.get("top_k") is not None:
            body["top_k"] = int(sampling["top_k"])
        if sampling.get("seed") is not None:
            body["seed"] = int(sampling["seed"])
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "none"
        if continue_final_message:
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        if stop:
            body["stop"] = stop
            body["include_stop_str_in_output"] = True
        data = await self._post(f"{self.base_url}/chat/completions", body, timeout_s)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "text": message.get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage") or {},
        }
