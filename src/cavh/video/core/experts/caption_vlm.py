"""describe_clip backend: caption a clip with the VLM expert."""

from __future__ import annotations

from PIL import Image

from ..config import LLMConfig
from ..session.errors import ExpertUnusableResponse
from .base import CaptionExpert
from .vlm_client import VLMClient, image_block_for, video_block

_PROMPT = (
    "Describe the VISUAL content of this video segment in detail: people, objects, actions, "
    "scene, state changes, spatial relations, and visible on-screen text. Do NOT transcribe "
    "speech. The segment spans global time {start:.1f}s to {end:.1f}s; refer to events by their "
    "approximate global time. Return a concise paragraph."
)


class VLMCaptionExpert(CaptionExpert):
    def __init__(self, cfg: LLMConfig, max_tokens: int | None = None):
        self.client = VLMClient(cfg)
        self.cfg = cfg
        self.max_tokens = max_tokens  # None -> cfg.expert_max_tokens

    def describe(self, frames: list[Image.Image], frame_times: list[float],
                 video_mp4: bytes | None = None,
                 video_fps: float | None = None) -> str:
        start = frame_times[0] if frame_times else 0.0
        end = frame_times[-1] if frame_times else 0.0
        blocks: list[dict] = [{"type": "text", "text": _PROMPT.format(start=start, end=end)}]
        if video_mp4:
            blocks.append(video_block(video_mp4))
        else:
            blocks.extend(image_block_for(self.cfg, f) for f in frames)
        caption = self.client.complete(blocks, max_tokens=self.max_tokens).strip()
        if not caption:
            raise ExpertUnusableResponse(
                "expert returned an empty caption (the token budget may have been "
                "consumed by reasoning; raise LLM_EXPERT_MAX_TOKENS)",
                "Survey the clip yourself with build_overview / watch_clip.",
            )
        return caption
