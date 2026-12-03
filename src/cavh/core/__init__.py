"""CAVH core types.

Home for framework-level types that the rest of the library shares.  This
package is deliberately LLM-agnostic: it does not know or care about
OpenAI function calling, tool schemas, agent frameworks, or prompt
engineering.  Downstream projects own all of that and call into the
sandbox / web clients directly.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Unified return type for every client operation.

    - ``success=True``  → ``data`` holds the operation output (type varies
      per client method — e.g. ``WebSearchClient.search`` returns ``str``
      for text search types and ``list[dict]`` for multimodal image/lens
      results).
    - ``success=False`` → ``error`` is a user-facing, implementation-detail-
      free message (safe to surface directly to an end user or feed back
      to an LLM).

    This type is intentionally simple.  It's a triple, not a
    framework-specific envelope — if downstream projects want to convert
    to an LLM-agent tool response, they do that conversion in their own
    code.
    """

    success: bool
    data: Any = None
    error: str | None = None


__all__ = ["ToolResult"]
