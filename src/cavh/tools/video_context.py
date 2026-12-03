"""Per-sample video context: which video the current sample is about.

``BaseTool.setup_sample`` only receives images and the sample id, so the
sample's videos and ``extra_info`` (e.g. ``source_video_path``, the original
video the tools must use) are pinned in a ``ContextVar`` before the agent loop
and read back by the tools.  Each asyncio Task (one per sample) has its own
copy, so concurrent samples never see each other's video.
"""

from __future__ import annotations

import contextvars
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class VideoContext:
    """The current sample's video inputs + extra_info, exposed to video tools.

    ``videos`` mirrors the parquet ``videos`` column: a list of dicts each like
    ``{"path": "/abs/clip.mp4", "id": "<video_id>", "url": "https://..."}``
    (``id`` / ``url`` optional).  ``extra_info`` is the full sample extra_info
    (question / answer / candidates / any grouping keys).
    """

    videos: list[dict] = field(default_factory=list)
    extra_info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience accessors used by the tools
    # ------------------------------------------------------------------

    @property
    def primary_path(self) -> str | None:
        """Local filesystem path of the first video with a usable ``path``.

        Returns ``None`` when the sample carries no video with a local path.
        """
        for v in self.videos:
            p = (v or {}).get("path")
            if p:
                return str(p)
        return None




_video_context_var: contextvars.ContextVar[VideoContext | None] = contextvars.ContextVar(
    "cavh_video_context", default=None
)


def set_video_context(
    videos: list[dict] | None,
    extra_info: dict | None = None,
) -> None:
    """Pin the current sample's video context for the running asyncio Task."""
    _video_context_var.set(
        VideoContext(videos=list(videos or []), extra_info=dict(extra_info or {}))
    )


def get_video_context() -> VideoContext | None:
    """Return the ``VideoContext`` for the current Task, or ``None`` if unset.

    ``None`` means nobody set the context (e.g. a unit test) — tools
    treat it the same as "no video available" and return an actionable error.
    """
    return _video_context_var.get()


def clear_video_context() -> None:
    """Reset the video context (called in the executor's per-sample finally)."""
    _video_context_var.set(None)
