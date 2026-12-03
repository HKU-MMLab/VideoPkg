"""Expert interfaces (doc §6) and structured return types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class SearchHit:
    clip_id: str
    start: float
    end: float
    score: float
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"clip_id": self.clip_id, "start": round(self.start, 3), "end": round(self.end, 3),
                "score": round(self.score, 4), "evidence": self.evidence}


@dataclass
class Region:
    bbox: list[float]  # normalized [x1, y1, x2, y2]
    label: str = ""
    description: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"bbox": [round(v, 4) for v in self.bbox], "label": self.label,
                "description": self.description, "confidence": round(self.confidence, 3)}


@dataclass
class GroundingResult:
    clip_id: str
    frame_time: float
    answer: str
    regions: list[Region] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"clip_id": self.clip_id, "frame_time": round(self.frame_time, 3),
                "answer": self.answer, "regions": [r.to_dict() for r in self.regions]}


@dataclass
class Segment:
    start: float
    end: float


@dataclass
class SubtitleSegment:
    start: float
    end: float
    text: str


class CaptionExpert(ABC):
    @abstractmethod
    def describe(self, frames: list[Image.Image], frame_times: list[float],
                 video_mp4: bytes | None = None,
                 video_fps: float | None = None) -> str: ...


class SubtitleExpert(ABC):
    @abstractmethod
    def transcribe(self, audio_wav: bytes) -> list[SubtitleSegment]: ...


class SegmentationExpert(ABC):
    @abstractmethod
    def predict(self, source, start: float, end: float) -> list[Segment]: ...


class GroundingExpert(ABC):
    @abstractmethod
    def analyze(self, frame: Image.Image, query: str) -> tuple[str, list[Region]]: ...


class RetrievalExpert(ABC):
    @abstractmethod
    def rank(self, query, query_type: str, target: str, candidates: list, top_k: int) -> list[SearchHit]: ...

    def embed_clips(self, clips: list) -> None:
        """Explicitly build+cache visual embeddings for the given clips. Default no-op
        (stub retrievers rank everything without an embedding step)."""

    def embedded_clip_ids(self) -> set[str] | None:
        """Ids of clips that HAVE a visual embedding, or None to disable gating
        (i.e. search ranks all candidates). Default: no gating."""
        return None
