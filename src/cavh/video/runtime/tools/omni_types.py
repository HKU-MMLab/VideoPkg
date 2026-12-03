"""Structured execution records shared by the CAVH wrappers."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def guess_mime(path: str, data: bytes | None = None) -> str:
    """Best-effort MIME detection without trusting a sandbox absolute path."""
    if data:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return "image/webp"
        if data[4:8] == b"ftyp":
            return "video/mp4"
        if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
            return "audio/wav"
        if data.startswith(b"ID3") or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
            return "audio/mpeg"
        if data.startswith(b"%PDF"):
            return "application/pdf"
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


def summarize_value(value: Any, *, limit: int = 1000) -> Any:
    """JSON-safe, bounded summary suitable for lightweight trajectories."""
    if isinstance(value, bytes):
        return {
            "bytes": len(value),
            "sha1": hashlib.sha1(value).hexdigest(),
        }
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "...[truncated]"
    if isinstance(value, dict):
        return {
            str(k): summarize_value(v, limit=limit)
            for k, v in list(value.items())[:100]
        }
    if isinstance(value, (list, tuple)):
        return [summarize_value(v, limit=limit) for v in value[:100]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return summarize_value(str(value), limit=limit)


@dataclass
class OmniToolEvent:
    """One complete python call, including the raw ToolResult."""

    tool_name: str
    sample_id: str
    arguments: dict[str, Any]
    started_at: str
    latency_ms: float
    success: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    infra_error: bool = False
    model_output: str | list[dict] | None = None
    call_index: int | None = None
    exported_files: list[dict[str, Any]] = field(default_factory=list)


