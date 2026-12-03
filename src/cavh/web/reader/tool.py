"""LinkReaderClient — fetch a URL through the Jina reader and return the
cleaned page text (``mode="raw"``: validate URL -> fetch -> parse ->
rule-based preprocess -> assemble).

Any exception that reaches this layer is translated into a user-facing
``ToolResult(success=False, error=...)``.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from cavh.core import ToolResult
from cavh.web.reader.formatters import assemble_output, parse_jina_response
from cavh.web.reader.preprocessor import preprocess
from cavh.web.reader.providers.jina import JinaProvider, LinkReaderError
from cavh.web.reader.url_utils import InvalidURLError, normalize_url, validate_url

logger = logging.getLogger(__name__)

ReadMode = Literal["raw"]


def _clean_error(url: str, exc: Exception, *, phase: str = "fetch") -> str:
    """Translate *exc* from the fetch or extract phase into a user-safe
    message — no HTTP codes, no stack traces, no provider names.

    ``phase`` is ``"fetch"`` for errors from the reader service and
    ``"extract"`` for LLM-side failures. They use different fallbacks
    so we don't tell the user "try a different URL" when actually the
    LLM key was missing.

    Any ``LinkReaderError`` / ``InvalidURLError`` is already a clean
    message and is passed through verbatim.
    """
    if isinstance(exc, (LinkReaderError, InvalidURLError)):
        return str(exc)

    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        if phase == "extract":
            return "The extraction model timed out. Please try again."
        return "Link reader timed out while fetching the page. Please try again."
    if "connect" in msg or "network" in msg:
        if phase == "extract":
            return "Could not connect to the extraction service. Please try again later."
        return "Could not connect to the link reader service. Please try again later."

    if phase == "extract":
        # Common LLM-side failure modes; match against generic substrings
        # because we don't want to import / type-check the upstream SDK's
        # exception hierarchy here.
        if "auth" in msg or "api_key" in msg or "apikey" in msg or "unauthorized" in msg:
            return (
                "Extraction model authentication failed. "
                "Please check the LLM credentials."
            )
        if "rate" in msg and "limit" in msg:
            return "Extraction model rate limit exceeded. Please try again later."
        return "Extraction model failed to produce a response. Please try again."

    return (
        "The page could not be read. Please check the URL and try again."
    )


class LinkReaderClient:
    def __init__(self, *, provider: JinaProvider | None = None) -> None:
        self._provider = provider if provider is not None else JinaProvider()

    async def aclose(self) -> None:
        await self._provider.close()

    async def __aenter__(self) -> "LinkReaderClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def read(self, url: str, *, mode: ReadMode = "raw", max_output_chars: int = 0, **_ignored: Any) -> ToolResult:
        """Fetch *url* and return ``# {title}\nSource: {url}\n\n{body}``.

        ``max_output_chars``: cap on the cleaned body (0 = no cap).
        """
        if mode != "raw":
            return ToolResult(success=False, error=f"Invalid mode '{mode}'. Must be one of: raw")
        try:
            validated = validate_url(url)
        except InvalidURLError as exc:
            return ToolResult(success=False, error=str(exc))
        normalized = normalize_url(validated)
        try:
            raw_response = await self._provider.read(normalized)
        except LinkReaderError as exc:
            return ToolResult(success=False, error=str(exc))
        except Exception as exc:
            logger.warning("Link reader fetch failed for %s: %s", normalized, exc)
            return ToolResult(success=False, error=_clean_error(normalized, exc, phase="fetch"))

        title, raw_content, resolved_url = parse_jina_response(raw_response, fallback_url=normalized)
        if not raw_content.strip():
            return ToolResult(
                success=False,
                error=(
                    "The page was fetched but returned no readable content. "
                    "Try a different URL or a more specific sub-page."
                ),
            )
        source = resolved_url or normalized
        cleaned = preprocess(raw_content, url=source, max_chars=max_output_chars if max_output_chars > 0 else 0)
        if not cleaned.strip():
            return ToolResult(success=False, error="The page content was empty after cleaning.")
        return ToolResult(success=True, data=assemble_output(title=title, source=source, body=cleaned))
