from __future__ import annotations

import re
from typing import Any

from cavh.web.reader import LinkReaderClient
from cavh.core import ToolResult

from .base import BaseTool
from .registry import ToolErrorText
from .web_search import classify_client_error




_PAREN_BODY = r"(?:[^()]|\([^()]*\))*"

_WIKI_EDIT_LINK_RE = re.compile(
    rf"\[edit\]\({_PAREN_BODY}\)",
    re.IGNORECASE,
)

_WIKI_CITE_RE = re.compile(
    rf"\[\[(\d+)\]\]\({_PAREN_BODY}\)"
)

# Generic [text](url) — text disallows ``[`` and ``]`` so we don't
# accidentally swallow nested brackets like ``[[N]]``.
_INLINE_LINK_RE = re.compile(
    rf"\[([^\]\[]+)\]\({_PAREN_BODY}\)"
)

# Marker the upstream Jina crawler / cavh emit at the tail of
# a too-large page.  When we re-truncate post-strip we want to drop
# that marker first (it refers to the *pre-strip* size and is
# misleading once we've stripped links and re-truncated).
_UPSTREAM_TRUNC_MARKER_RE = re.compile(
    r"\n\n\[content truncated[^\]\n]*\]\s*$"
)


def strip_inline_links(text: str) -> str:
    """Strip markdown inline link URLs, keeping anchor text.

    Massively reduces the size of link-heavy pages (~50% on Wikipedia,
    ~50% on GitHub READMEs, ~35% on arxiv abs).  The regex handles
    URLs with one level of balanced parens, which covers Wikipedia's
    ``/Python_(programming_language)`` style URLs that break naive
    ``\\([^)]+\\)`` matching.

    Returns the text unchanged when there are no links to strip.
    """
    if not text or "](" not in text:
        return text
    text = _WIKI_EDIT_LINK_RE.sub("", text)
    text = _WIKI_CITE_RE.sub(r"[\1]", text)
    # Iterate up to 3 passes — handles the rare case where
    # link-anchor text contains another fully-formed link that the
    # first pass exposed (extremely rare in practice).
    for _ in range(3):
        new = _INLINE_LINK_RE.sub(r"\1", text)
        if new == text:
            break
        text = new
    # Collapse 3+ blank lines that sometimes result from removing
    # whole edit-link UI lines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _truncate_post_strip(text: str, max_chars: int) -> str:
    """Truncate *text* to *max_chars* at a paragraph boundary, replacing
    any leftover upstream truncation marker with a fresh one that
    refers to the post-strip length.
    """
    if max_chars <= 0:
        return text
    text = _UPSTREAM_TRUNC_MARKER_RE.sub("", text)
    if len(text) <= max_chars:
        return text
    marker = "\n\n[content truncated; remaining page text was not returned]"
    if max_chars <= len(marker):
        return text[:max_chars]
    end = max_chars - len(marker)
    lower = max(0, end - min(512, end // 10))
    cut = text.rfind("\n\n", lower, end)
    if cut < lower:
        cut = text.rfind("\n", lower, end)
    if cut < lower:
        cut = end
    return text[:cut].rstrip() + marker



_STRIP_HEADROOM_MULTIPLIER = 3.0
_STRIP_UPSTREAM_HARD_CAP = 400_000


class LinkReaderTool(BaseTool):
    """``link_reader``: fetch a page (Jina reader) and return the cleaned markdown.

    With ``strip_inline_links=True`` markdown ``[text](url)`` links are reduced
    to their anchor text (roughly halves link-heavy pages) and
    ``max_output_chars`` is the budget AFTER stripping: ~3x that much raw
    content (capped at ~400k) is requested so the result lands near the target.
    """

    def __init__(
        self,
        max_output_chars: int = 0,
        strip_inline_links: bool = False,
        unavailable_reason: str | None = None,
    ) -> None:
        self._unavailable_reason = unavailable_reason
        self._client = LinkReaderClient()
        self._strip_inline_links = bool(strip_inline_links)
        user_cap = int(max_output_chars or 0)
        if self._strip_inline_links and user_cap > 0:
            self._post_strip_cap = user_cap
            self._max_output_chars = min(int(user_cap * _STRIP_HEADROOM_MULTIPLIER), _STRIP_UPSTREAM_HARD_CAP)
        else:
            self._post_strip_cap = 0
            self._max_output_chars = user_cap

    @property
    def name(self) -> str:
        return "link_reader"

    @property
    def description(self) -> str:
        return "Fetch a web page and return its cleaned markdown content."

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Full http(s) URL of the page to read."}},
            "required": ["url"],
        }

    async def execute(self, url: str = "", **_kwargs: Any) -> str:
        if self._unavailable_reason:
            return ToolErrorText(f"[link_reader error] {self._unavailable_reason}", "unavailable")
        result: ToolResult = await self._client.read(url, mode="raw", max_output_chars=self._max_output_chars)
        if not result.success:
            return ToolErrorText(f"[link_reader error] {result.error}", classify_link_error(result.error))
        data = result.data
        if self._strip_inline_links and isinstance(data, str):
            data = strip_inline_links(data)
            if self._post_strip_cap > 0:
                data = _truncate_post_strip(data, self._post_strip_cap)
        return data

    async def aclose(self) -> None:
        await self._client.aclose()


def classify_link_error(message: str | None) -> str:
    """Release addition: failure kind from cavh's own error message."""
    text = (message or "").lower()
    if text.startswith("url ") or "invalid mode" in text:   # InvalidURLError messages all start with "url "
        return "model_error"
    if "returned no readable content" in text or "empty after cleaning" in text:
        # The page was fetched but is genuinely empty (e.g. login wall): not an
        # infrastructure failure, and not the model's fault either.
        return "empty_content"
    return classify_client_error(message)
