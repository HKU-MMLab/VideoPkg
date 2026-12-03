"""Parse the Jina reader response and assemble the final output string.

Two concerns live here:

- ``parse_jina_response`` extracts ``title`` / ``content`` / ``url``
  from the reader payload, tolerating both ``{"data": {...}}`` and
  flat shapes.
- ``assemble_output`` composes the header-plus-body envelope that is
  returned in ``ToolResult.data``.  The body is either the
  preprocessor's cleaned markdown (``raw`` mode) or the extractor's
  LLM answer — we format the envelope identically in both cases so the
  downstream LLM sees a predictable shape.
"""

from __future__ import annotations

from typing import Any


def parse_jina_response(
    data: Any,
    *,
    fallback_url: str | None = None,
) -> tuple[str, str, str]:
    """Extract ``(title, content, resolved_url)`` from a Jina response.

    The reader wraps its payload as ``{"data": {...}}`` on the happy
    path but occasionally returns the inner object directly — we accept
    both.  ``content`` falls back to the ``text`` field (older Jina
    versions used that key) and finally to an empty string so callers
    never get ``None`` back.

    *fallback_url* is used only when the reader response does not carry
    its own ``url`` field; that lets callers preserve the URL they
    originally asked for so the output header stays useful.
    """
    inner = data.get("data", data) if isinstance(data, dict) else data
    if not isinstance(inner, dict):
        return "", "", fallback_url or ""

    title = str(inner.get("title") or "").strip()
    content = inner.get("content") or inner.get("text") or ""
    if not isinstance(content, str):
        content = str(content)

    resolved_url = str(inner.get("url") or fallback_url or "").strip()
    return title, content, resolved_url


def assemble_output(
    *,
    title: str,
    source: str,
    body: str,
) -> str:
    """Compose the final ``ToolResult.data`` string.

    Layout::

        # {title}
        Source: {source}

        {body}

    Title and source are dropped when empty so a non-wiki reader
    response that lacks ``title`` doesn't produce an ugly ``# `` line.
    The trailing ``body`` is ``rstrip`` ed so we never return a response
    with a dangling blank line.
    """
    parts: list[str] = []
    if title:
        parts.append(f"# {title}")
    if source:
        parts.append(f"Source: {source}")
    if parts:
        parts.append("")
    parts.append(body.rstrip() if isinstance(body, str) else str(body))
    return "\n".join(parts).rstrip() + "\n" if parts else ""
