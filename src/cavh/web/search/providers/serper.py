"""Serper search API provider."""

from __future__ import annotations

import json as _json
import logging
from typing import Any

from cavh.config import get_settings
from cavh.utils.error import sanitize_upstream_message
from cavh.utils.http import HttpClient
from cavh.utils.retry import TransientError, is_retriable_status, retry_async

logger = logging.getLogger(__name__)


class SearchError(RuntimeError):
    """User-facing search error with implementation details stripped."""

    def __init__(self, message: str) -> None:
        super().__init__(message)

    @classmethod
    def from_response(cls, status_code: int, body: str) -> SearchError:
        if status_code == 401 or status_code == 403:
            return cls("Search service authentication failed. Please check your credentials.")
        if status_code == 429:
            return cls("Search rate limit exceeded. Please try again later.")

        try:
            data = _json.loads(body)
            raw_msg = data.get("message", "") or data.get("error", {}).get("message", "")
        except Exception:
            raw_msg = ""

        if "placeId" in raw_msg or "cid" in raw_msg or "fid" in raw_msg:
            return cls(
                "reviews search requires a valid cid (place ID) as the query. "
                "Use places search first to obtain a cid, then pass it as the query."
            )

        # Query-length error — Serper caps queries at 2048 chars; beyond
        # that it returns 400 with ``{"message":"Query too long. Max 2048
        # characters."}``.  Surface this explicitly so the agent knows to
        # SHORTEN the query rather than blindly retry it (the generic
        # fallback below doesn't give it that hint).
        low = raw_msg.lower()
        if "too long" in low or ("max" in low and "character" in low):
            return cls(
                "Search query is too long. Please shorten the query "
                "(typical max is 2048 characters) and try again."
            )

        if status_code >= 500:
            return cls("Search service is temporarily unavailable. Please try again later.")

        # Unknown 4xx — pass the upstream message through a sanitizer
        # (strips HTTP numbers, backend names, URLs, JSON delimiters)
        # so the agent LLM sees the real hint ("Invalid date format",
        # "Location not supported", whatever Serper happens to send)
        # instead of a fuzzy "something went wrong".  This means we
        # DON'T need an ``if "too long" in raw_msg`` for every new
        # wording — the sanitized upstream hint already carries the
        # signal.  We still keep high-value, agent-action-specific
        # handlers above (auth / rate / cid / too-long) so those get
        # hand-crafted messages, not just a passthrough.
        detail = sanitize_upstream_message(raw_msg)
        if detail:
            return cls(f"Search request failed: {detail}")
        return cls("Search request failed. Please check your query and try again.")


class SerperProvider:
    """Serper search API (https://google.serper.dev), header ``X-API-KEY``."""

    def __init__(
        self,
        *,
        retry_max: int | None = None,
        retry_base_delay_s: float | None = None,
        retry_jitter_s: float | None = None,
    ) -> None:
        settings = get_settings()
        self._api_key = settings.serper_api_key
        self._base_url = settings.serper_base_url.rstrip("/")
        self._http = HttpClient(timeout=settings.http_timeout)
        self._retry_max = settings.serper_retry_max if retry_max is None else retry_max
        self._retry_base_delay_s = (settings.serper_retry_base_delay_s
                                    if retry_base_delay_s is None else retry_base_delay_s)
        self._retry_jitter_s = settings.serper_retry_jitter_s if retry_jitter_s is None else retry_jitter_s
        if not self.configured:
            logger.warning("SerperProvider: CAVH_SERPER_API_KEY is not set; searches will fail")

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "X-API-KEY": self._api_key}

    async def search(self, query: str, search_type: str, num: int) -> dict[str, Any]:
        return await self._post(f"{self._base_url}/{search_type}", {"q": query, "num": num})

    async def lens(self, image_url: str, num: int) -> dict[str, Any]:
        """Reverse image search.  Upstream ignores ``num``; the tool truncates."""
        return await self._post(f"{self._base_url}/lens", {"url": image_url, "num": num})

    async def reviews(self, cid: str, num: int) -> dict[str, Any]:
        return await self._post(f"{self._base_url}/reviews", {"cid": cid, "num": num})

    async def _post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        async def attempt(_n: int) -> dict[str, Any]:
            resp = await self._http.post(url, json=body, headers=self._headers())
            if resp.status_code >= 400:
                log = logger.error if resp.status_code >= 500 else logger.warning
                log("Search backend HTTP %s: %s", resp.status_code, resp.text[:300])
                err = SearchError.from_response(resp.status_code, resp.text)
                if is_retriable_status(resp.status_code):
                    raise TransientError(str(err)) from err
                raise err
            return resp.json()

        return await retry_async(attempt, max_retries=self._retry_max,
                                 base_delay_s=self._retry_base_delay_s, jitter_s=self._retry_jitter_s)

    async def close(self) -> None:
        await self._http.close()
