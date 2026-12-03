"""Tool registry for the VideoPkg inference release.

Three tool keys:

    key               model-facing name   implementation
    video_sandbox     python              cavh.video.video_sandbox_tool.VideoSandboxTool
    web_search        web_search          cavh.tools.web_search.WebSearchTool
    link_reader_raw   link_reader         cavh.tools.link_reader.LinkReaderTool (mode=raw)

The schema shown to the model comes from ONE file, ``schemas/tools.json`` (the
schema VideoPkg-2B expects), and constructor settings come from the run
config.  A provided schema overrides the class-level one and the registry is
keyed by ``schema["name"]``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .base import BaseTool
from .registry import ToolRegistry

logger = logging.getLogger(__name__)

TOOL_KEYS = {"video_sandbox": "python", "web_search": "web_search", "link_reader_raw": "link_reader"}


def _tool_class(key: str) -> type[BaseTool]:
    # Imported lazily so a video-only run never imports the web clients.
    if key == "video_sandbox":
        from cavh.video.video_sandbox_tool import VideoSandboxTool
        return VideoSandboxTool
    if key == "web_search":
        from .web_search import WebSearchTool
        return WebSearchTool
    if key == "link_reader_raw":
        from .link_reader import LinkReaderTool
        return LinkReaderTool
    raise ValueError(f"Unknown tool: {key!r}. Available: {sorted(TOOL_KEYS)}")


def load_schemas(path: str | Path) -> dict[str, dict]:
    """``{function_name: {"name","description","parameters"}}`` from an OpenAI tools list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {item["function"]["name"]: dict(item["function"]) for item in raw}


def create_tool_registry(
    tool_keys: list[str],
    schemas: dict[str, dict],
    settings: dict[str, dict] | None = None,
) -> ToolRegistry:
    """Build a :class:`ToolRegistry` for *tool_keys*.

    *schemas* maps the model-facing function name to its schema (see
    :func:`load_schemas`); *settings* maps a tool key to constructor kwargs.
    """
    registry = ToolRegistry()
    for key in tool_keys:
        cls = _tool_class(key)
        name = TOOL_KEYS[key]
        if name not in schemas:
            raise ValueError(f"schema file has no function named {name!r} (tool key {key!r})")
        tool = cls(**((settings or {}).get(key) or {}))
        registry.register(tool, schema=dict(schemas[name]))
    return registry
