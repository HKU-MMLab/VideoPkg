"""ExpertBundle: groups the five experts. Swap implementations here by config."""

from __future__ import annotations

from dataclasses import dataclass

from .base import CaptionExpert, GroundingExpert, RetrievalExpert, SegmentationExpert, SubtitleExpert


@dataclass
class ExpertBundle:
    retrieval: RetrievalExpert
    caption: CaptionExpert
    subtitle: SubtitleExpert
    segmentation: SegmentationExpert
    grounding: GroundingExpert
