"""Jina reader provider (``POST {base_url}/``, ``Authorization: Bearer <key>``).

Owns transport, status-code -> user-safe error classification, detection of
"HTTP 200 but logical failure" bodies, and one ``X-Engine: auto`` retry when
the default engine returns empty content (typical of WAF-protected sites).
"""

from __future__ import annotations

import json as _json
import logging
from typing import Any

from cavh.config import get_settings
from cavh.utils.error import sanitize_upstream_message
from cavh.utils.http import HttpClient
from cavh.utils.retry import TransientError, is_retriable_status, retry_async

logger = logging.getLogger(__name__)

_FALLBACK_ENGINE = "auto"


class LinkReaderError(RuntimeError):
    """User-facing link-reader error with implementation details stripped.

    The message is safe to surface to end users or feed back to an LLM —
    no HTTP numbers, no raw JSON, no provider name.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)

    @classmethod
    def from_response(cls, status_code: int, body: str) -> LinkReaderError:
        """Translate a reader response into a user-safe error message.

        Priority is:
          1. explicit auth / rate-limit / size / render hints from the body
             (Jina wraps the upstream message under
             ``{"message": "..."}`` on both 200-with-error and 4xx),
          2. coarse status-code buckets for anything unrecognised.
        """
        raw_msg = cls._extract_message(body)
        lowered = raw_msg.lower()

        # Body-level hints take precedence — a 4xx with a clear "too large"
        # or "unable to render" is much more actionable than a generic
        # "client error" message.
        #
        # SSL / certificate errors come FIRST because they're permanent
        # (the target site has a broken cert; retrying won't help) —
        # an agent reading the error should hard-switch to a different
        # URL rather than waste a retry slot.  Chromium surfaces these
        # as ``net::ERR_CERT_COMMON_NAME_INVALID`` / ``net::ERR_CERT_*``,
        # which Jina wraps in an ``AssertionFailureError``
        # "Failed to goto ..." message.
        if "err_cert" in lowered or "ssl" in lowered or "certificate" in lowered:
            return cls(
                "The page has an invalid SSL certificate and cannot be "
                "read. This is usually permanent — try the canonical "
                "HTTPS domain, a mirror, or a different source."
            )
        if "unable to render" in lowered or "javascript" in lowered or "render" in lowered:
            return cls(
                "The page could not be rendered. JavaScript-heavy sites may "
                "fail — try the canonical or mobile URL."
            )
        if "too large" in lowered or "exceeds" in lowered or "size limit" in lowered:
            return cls(
                "The page exceeds the reader's size limit. "
                "Try a more specific sub-URL."
            )
        if "timeout" in lowered or "timed out" in lowered:
            return cls(
                "Link reader timed out while fetching the page. "
                "The URL may be unreachable or the page too large."
            )
        if "not found" in lowered or "dns" in lowered or "resolve" in lowered:
            return cls("The page was not found at the given URL.")

        if status_code in (401, 403):
            return cls(
                "Link reader authentication failed. "
                "Please check your credentials."
            )
        if status_code == 429:
            return cls(
                "Link reader rate limit exceeded. Please try again later."
            )
        if status_code in (404, 410):
            return cls("The page was not found at the given URL.")
        if status_code == 451:
            return cls(
                "The page is blocked or unavailable in this region."
            )
        if status_code in (408, 504):
            return cls(
                "Link reader timed out while fetching the page. "
                "Try a different URL."
            )
        if status_code >= 500:
            return cls(
                "Link reader is temporarily unavailable. "
                "Please try again later."
            )
        if 400 <= status_code < 500:
            # Unknown 4xx — pass the upstream wording through a sanitizer
            # so the agent has something concrete to react to (e.g.
            # "URL contains invalid characters", "Content-Type not
            # supported") instead of a fuzzy "please check the URL".
            # Specialised handlers above still claim their own (render /
            # too_large / SSL / not_found / auth / rate_limit) — this
            # only catches the long tail.
            detail = sanitize_upstream_message(raw_msg)
            if detail:
                return cls(f"The page could not be read: {detail}")
            return cls(
                "The page could not be read (client error). "
                "Please check the URL."
            )

        return cls(
            "Link reader request failed. Please try again."
        )

    @staticmethod
    def _extract_message(body: str) -> str:
        """Pull the human-readable message out of a reader error body.

        Accepts both ``{"message": "..."}`` and
        ``{"error": {"message": "..."}}`` shapes; falls back to ``""``
        for anything else (including plain text / truncated bodies).
        """
        if not body:
            return ""
        try:
            data = _json.loads(body)
        except Exception:
            return ""
        if not isinstance(data, dict):
            return ""
        if msg := data.get("message"):
            return str(msg)
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        return ""


class JinaProvider:
    def __init__(
        self,
        *,
        http: HttpClient | None = None,
        auto_fallback: bool | None = None,
        retry_max: int | None = None,
        retry_base_delay_s: float | None = None,
        retry_jitter_s: float | None = None,
    ) -> None:
        settings = get_settings()
        self._api_key = settings.jina_api_key
        self._base_url = settings.jina_base_url.rstrip("/")
        self._http = http if http is not None else HttpClient(timeout=settings.jina_timeout)
        self._auto_fallback = settings.jina_auto_fallback if auto_fallback is None else auto_fallback
        self._retry_max = settings.jina_retry_max if retry_max is None else retry_max
        self._retry_base_delay_s = (settings.jina_retry_base_delay_s
                                    if retry_base_delay_s is None else retry_base_delay_s)
        self._retry_jitter_s = settings.jina_retry_jitter_s if retry_jitter_s is None else retry_jitter_s
        if not self.configured:
            logger.warning("JinaProvider: CAVH_JINA_API_KEY is not set; link reader will fail")

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self, *, engine: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "X-Return-Format": "markdown",
        }
        if engine:
            headers["X-Engine"] = engine
        return headers

    async def _post(self, url: str, *, engine: str | None = None) -> dict[str, Any]:
        async def attempt(_n: int) -> dict[str, Any]:
            resp = await self._http.post(f"{self._base_url}/", json={"url": url},
                                         headers=self._headers(engine=engine))
            if resp.status_code >= 400:
                log = logger.error if resp.status_code >= 500 else logger.warning
                log("Jina reader HTTP %s for %s (engine=%s): %s",
                    resp.status_code, url, engine or "<default>", resp.text[:300])
                err = LinkReaderError.from_response(resp.status_code, resp.text)
                if is_retriable_status(resp.status_code):
                    raise TransientError(str(err)) from err
                raise err
            data = resp.json()
            if not isinstance(data, dict):
                logger.warning("Jina reader returned non-object body for %s: %s", url, resp.text[:300])
                raise LinkReaderError("Link reader returned an unexpected response. Please try again.")
            # HTTP 200 wrapping an upstream error: {"code": 5xx, "message": ...}
            code = data.get("code")
            if isinstance(code, int) and code not in (0, 200):
                logger.warning("Jina reader returned logical error for %s: code=%s body=%s",
                               url, code, resp.text[:300])
                raise LinkReaderError.from_response(code, resp.text)
            return data

        return await retry_async(attempt, max_retries=self._retry_max,
                                 base_delay_s=self._retry_base_delay_s, jitter_s=self._retry_jitter_s)

    @staticmethod
    def _has_content(data: dict[str, Any]) -> bool:
        inner = data.get("data", data) if isinstance(data, dict) else None
        if not isinstance(inner, dict):
            return False
        content = inner.get("content") or inner.get("text") or ""
        return bool(isinstance(content, str) and content.strip())

    async def read(self, url: str) -> dict[str, Any]:
        """Fetch *url*; retry once with ``X-Engine: auto`` if the page came back empty."""
        data = await self._post(url)
        if self._auto_fallback and not self._has_content(data):
            logger.info("Jina returned empty content for %s; retrying with X-Engine=%s", url, _FALLBACK_ENGINE)
            data = await self._post(url, engine=_FALLBACK_ENGINE)
        return data

    async def close(self) -> None:
        await self._http.close()
