"""Clip data object (doc §3.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Clip:
    id: str
    origin_start: float
    origin_end: float
    caption: str = ""
    subtitle: str = ""
    overview_ref: str | None = None

    parent_id: str | None = None
    active: bool = True
    created_by: str = "root"
    overview_frame_times: list[float] = field(default_factory=list)
    subtitle_segments: list[dict[str, Any]] = field(default_factory=list)

    @property
    def time_length(self) -> float:
        return self.origin_end - self.origin_start

    def to_agent_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "origin_start": round(self.origin_start, 3),
            "origin_end": round(self.origin_end, 3),
            "time_length": round(self.time_length, 3),
            "caption": self.caption,
            "subtitle": self.subtitle,
            "overview": "available" if self.overview_ref else "",
        }
