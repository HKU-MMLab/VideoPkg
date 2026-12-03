"""WebSearchClient — a pure executor for Serper-backed web search.

This module intentionally contains **no LLM-facing metadata** (no name,
description, JSON schema, or OpenAI function-calling adapter).  Those
concerns belong to the downstream project that wires this client into a
specific agent framework.

The client handles:
- Serper API dispatch (normal / images / lens / reviews / ...)
- ``lens`` input normalization: public URL, ``data:image/...;base64,...``
  URI, or raw base64 bytes (the latter two are uploaded with ``cavh.web.image_host``, with a
  magic-byte-derived file suffix)
- Result formatting into LLM-friendly text, or multimodal
  text+image content for ``images`` / ``lens``
- User-facing error messages that do not leak implementation details
"""

from __future__ import annotations

import logging
from typing import Any, Literal, get_args

from cavh.config import get_settings
from cavh.core import ToolResult
from cavh.web.search.formatters import (
    FORMATTERS,
    fmt_fallback,
    fmt_images,
    fmt_images_per_chunk,
    fmt_lens_per_chunk,
    fmt_search,
)
from cavh.web.search.providers.serper import SearchError, SerperProvider
from cavh.web.image_host import ImageUploadFailed

logger = logging.getLogger(__name__)


SearchType = Literal[
    "search", "images", "videos", "news", "places",
    "maps", "reviews", "shopping", "lens", "scholar", "patents",
]

VALID_SEARCH_TYPES: frozenset[str] = frozenset(get_args(SearchType))

IMAGE_BEARING_TYPES: frozenset[str] = frozenset({"images", "lens"})


def _clean_error(search_type: str, exc: Exception) -> str:
    """Return a user-facing error message with no internal implementation details.

    Priority (most specific first):
      1. ``SearchError`` — already cleaned at the provider layer
         (auth / rate-limit / invalid-cid / 5xx etc.).  Pass through verbatim.
      2. Timeout / connection errors — normalize wording.
      3. Search-type-specific fallback (the operation failed but we don't
         know why, so provide the most likely hint for that search type).
      4. Generic fallback.
    """
    if isinstance(exc, SearchError):
        return str(exc)

    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return "Search request timed out. Please try again."
    if "connect" in msg or "network" in msg:
        return "Could not connect to search service. Please try again later."

    if search_type == "reviews":
        return (
            "reviews search failed. The query must be a valid cid (place ID). "
            "Use places search first to obtain a cid, then pass it as the query."
        )
    if search_type == "lens":
        return (
            "Reverse image search failed. The query must be a public image URL "
            "(http/https) or base64-encoded image bytes."
        )

    return "Search request failed. Please check your query and try again."


def _drop_failed_image_entries(
    chunks: list[str],
    aligned_images: list,
    attempted: int,
    failed: int,
) -> tuple[str, list[str], list]:
    """For ``images`` search, drop chunks whose image failed to download
    (``images`` is explicitly "give me pictures" — a text-only entry isn't
    what the user asked for) and rewrite the header to report the loss.

    When ``failed == 0`` this returns the original ``"Image search — N results"``
    header; otherwise ``"Image search — K of N results (J images could not be
    downloaded)"``.
    """
    surviving = [
        (c, img) for c, img in zip(chunks, aligned_images) if img is not None
    ]
    kept_chunks = [c for c, _ in surviving]
    kept_images = [img for _, img in surviving]

    k = len(kept_chunks)
    if failed == 0:
        new_header = f"Image search — {k} result{'s' if k != 1 else ''}"
    else:
        new_header = (
            f"Image search — {k} of {attempted} result{'s' if attempted != 1 else ''} "
            f"({failed} image{'s' if failed != 1 else ''} could not be downloaded)"
        )
    return new_header, kept_chunks, kept_images


def _mark_failed_lens_chunks(
    chunks: list[str],
    aligned_images: list,
    attempted: int,
) -> list[str]:
    """For ``lens`` search, tag the first ``attempted`` chunks whose image
    download failed with ``"(image unavailable)"`` so the LLM can tell them
    apart from chunks we never tried to download (indices >= ``max_images``).
    """
    marker = "\n   (image unavailable)"
    out: list[str] = []
    for i, (chunk, img) in enumerate(zip(chunks, aligned_images)):
        if i < attempted and img is None:
            out.append(chunk + marker)
        else:
            out.append(chunk)
    return out


class WebSearchClient:
    """Execute web searches via Serper and return parsed, LLM-ready results.

    This is a **pure execution primitive**.  It has no name, description,
    or parameters-schema attributes — those are LLM-tool concerns that
    belong in the project integrating this client into an agent framework.

    Configuration precedence (highest first):
      1. constructor keyword arguments
      2. environment variables (via ``get_settings()``, ``CAVH_*``)
      3. library defaults in ``cavh.config._defaults``

    Usage::

        client = WebSearchClient()                 # or
        client = WebSearchClient(max_images=10)    # per-instance override

        result = await client.search("capital of France", num=5)
        if result.success:
            print(result.data)                     # str for text results
        else:
            print("Error:", result.error)

        await client.aclose()

        # Or with context manager:
        async with WebSearchClient() as client:
            result = await client.search("golden retriever", search_type="images")
    """

    def __init__(
        self,
        *,
        max_images: int | None = None,
        max_image_pixels: int | None = None,
        provider: SerperProvider | None = None,
    ) -> None:
        settings = get_settings()
        self._provider = provider if provider is not None else SerperProvider()
        self._serpapi = None
        self._max_images = max_images if max_images is not None else settings.search_max_images
        self._max_image_pixels = (max_image_pixels if max_image_pixels is not None
                                  else settings.search_max_image_pixels)

    async def aclose(self) -> None:
        """Release the underlying HTTP client.  Safe to call multiple times."""
        await self._provider.close()
        if self._serpapi is not None:
            await self._serpapi.close()

    async def __aenter__(self) -> WebSearchClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def search(
        self,
        query: str,
        *,
        search_type: SearchType = "search",
        num: int = 10,
    ) -> ToolResult:
        """Run a Serper search.

        Args:
            query: The search query.  For ``search_type="lens"``, this can
                be an ``http(s)://`` image URL, a
                ``data:image/...;base64,...`` URI, or raw base64 image
                bytes.  For ``search_type="reviews"``, this must be a
                ``cid`` (place ID) obtained from a prior ``places`` search.
            search_type: Which Serper endpoint to hit.  Defaults to regular
                web search.
            num: Number of results to request (1–100).  Upstream may cap
                lower for specific endpoints.

        Returns:
            ``ToolResult(success=True, data=<str | list[dict]>)`` on success.
            ``data`` is a formatted ``str`` for text-only search types, and
            a list of OpenAI-compatible multimodal content blocks (text
            chunks interleaved with ``image_url`` blocks) for ``images`` and
            ``lens``.

            ``ToolResult(success=False, error=...)`` on any failure.  The
            error message is safe to surface to users / an LLM.
        """
        if not query:
            return ToolResult(success=False, error="query is required and cannot be empty.")

        if search_type not in VALID_SEARCH_TYPES:
            valid = ", ".join(sorted(VALID_SEARCH_TYPES))
            return ToolResult(
                success=False,
                error=f"Invalid search_type '{search_type}'. Must be one of: {valid}",
            )

        if not (1 <= num <= 100):
            return ToolResult(
                success=False,
                error=f"num must be between 1 and 100, got {num}.",
            )

        try:
            if search_type == "lens":
                data = await self._execute_lens(query, num)
            elif search_type == "reviews":
                data = await self._provider.reviews(cid=query, num=num)
            else:
                data = await self._provider.search(query, search_type, num)
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))
        except ImageUploadFailed as exc:
            logger.warning("lens upload failed: %s", exc)
            return ToolResult(success=False, error=f"{exc}. Lens on an image URL still works.")
        except Exception as exc:
            logger.warning(
                "Search failed (%s): %s",
                type(exc).__name__, str(exc) or "<no message>",
            )
            return ToolResult(success=False, error=_clean_error(search_type, exc))

        if search_type in IMAGE_BEARING_TYPES:
            return await self._format_with_images(search_type, data)

        formatter = FORMATTERS.get(search_type, fmt_fallback)
        text = formatter(data)
        return ToolResult(success=True, data=text)

    # ------------------------------------------------------------------
    # Lens (reverse image search)
    # ------------------------------------------------------------------

    async def _execute_lens(self, query: str, num: int) -> dict:
        """Lens on a URL / data URI / raw base64.

        Image bytes either go straight to SerpApi (``CAVH_LENS_UPLOAD=serpapi``,
        no public URL) or are first made fetchable by ``cavh.web.image_host``,
        because the Serper lens endpoint only accepts URLs."""
        from cavh.web.search.image_utils import parse_lens_query

        url, img_bytes, suffix = parse_lens_query(query)
        if url is None and (get_settings().lens_upload or "").strip().lower() == "serpapi":
            from cavh.web.search.providers.serpapi_lens import SerpApiLens

            if self._serpapi is None:
                self._serpapi = SerpApiLens()
            return self._truncate_lens(await self._serpapi.lens_bytes(img_bytes), num)
        if url is None:
            from cavh.web.image_host import upload_image

            url = await upload_image(img_bytes, suffix=suffix)
        return self._truncate_lens(await self._provider.lens(url, num), num)

    @staticmethod
    def _truncate_lens(data: dict, num: int) -> dict:
        """Trim a lens response to ``num`` entries to compensate for the
        fact that Google Lens upstream ignores ``num`` and always returns
        ~60 organic matches.

        Sections are truncated in confidence order (``exactMatches`` >
        ``visualMatches`` > ``organic``), matching ``fmt_lens_per_chunk``,
        so when a future Serper version exposes the higher-confidence
        sections a small ``num`` budget gets spent on the best matches
        first instead of being burned on page-context entries.

        Returns a shallow copy so cache contents stay intact.
        """
        sections = ("exactMatches", "visualMatches", "organic")
        # Avoid an allocation when no section needs trimming — the common
        # case is "no exact/visual sections, organic shorter than num".
        if all(len(data.get(s) or []) == 0 for s in sections[:2]) \
                and len(data.get("organic") or []) <= num:
            return data

        out = dict(data)
        remaining = num
        for sec in sections:
            items = data.get(sec)
            if not items:
                continue
            if remaining <= 0:
                out[sec] = []
            elif len(items) > remaining:
                out[sec] = items[:remaining]
                remaining = 0
            else:
                remaining -= len(items)
        return out

    # ------------------------------------------------------------------
    # Image-bearing result formatting
    # ------------------------------------------------------------------

    async def _format_with_images(self, search_type: str, data: dict) -> ToolResult:
        """Format image-bearing results: download images and interleave them
        with their corresponding text chunks in a multimodal content list.

        Behaviour differs slightly by search type:
          - ``images``: the user explicitly asked for images, so chunks whose
            image failed to download are *dropped*, and the header reports
            ``"K of N results"`` when any failed so the LLM knows.
          - ``lens``: chunks are kept regardless — the page context itself
            (what site the image appears on) is valuable — but chunks whose
            download was *attempted and failed* are flagged with
            ``"(image unavailable)"`` so the LLM can distinguish them from
            chunks we never tried to download for.
        """
        try:
            from cavh.web.search.image_utils import (
                build_multimodal_content,
                download_images,
            )
        except ImportError:
            logger.warning("Pillow not installed — returning text-only results")
            text = fmt_images(data) if search_type == "images" else fmt_search(data)
            return ToolResult(success=True, data=text)

        if search_type == "images":
            header, chunks, items, footer = fmt_images_per_chunk(data)
        else:  # lens
            header, chunks, items, footer = fmt_lens_per_chunk(data)

        aligned_images = await download_images(
            items, self._max_images, self._max_image_pixels,
        )

        # If nothing could be downloaded at all, fall back to text-only so
        # the LLM still gets the search results rather than an empty response.
        if not any(img is not None for img in aligned_images):
            text = fmt_images(data) if search_type == "images" else fmt_search(data)
            return ToolResult(success=True, data=text)

        attempted = min(len(items), self._max_images)
        failed = sum(1 for img in aligned_images[:attempted] if img is None)

        if search_type == "images":
            header, chunks, aligned_images = _drop_failed_image_entries(
                chunks, aligned_images, attempted, failed,
            )
        else:  # lens
            chunks = _mark_failed_lens_chunks(chunks, aligned_images, attempted)
            if failed:
                note = (
                    f"[Note] {failed} of {attempted} image"
                    f"{'s' if attempted != 1 else ''} could not be downloaded; "
                    f"page context is retained."
                )
                footer = f"{footer}\n\n{note}" if footer else note

        multimodal = build_multimodal_content(header, chunks, aligned_images, footer)
        return ToolResult(success=True, data=multimodal)
