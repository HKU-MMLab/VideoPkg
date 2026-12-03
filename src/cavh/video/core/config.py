"""Configuration of the video tools (expert VLM endpoint + media limits).

describe_clip / inspect_frame call an OpenAI-compatible chat endpoint; by
default that is the model server itself (videopkg_infer sets the
``LLM_EXPERT_*`` variables from the run config).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Weights are local; never try to reach the Hugging Face Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _env(key: str, default: str | None = None) -> str | None:
    val = os.environ.get(key)
    return val if val not in (None, "") else default


@dataclass
class LLMConfig:
    """OpenAI-compatible endpoint for the expert calls (caption + frame QA)."""

    base_url: str = field(default_factory=lambda: _env("LLM_EXPERT_BASE_URL", "http://127.0.0.1:8000/v1"))
    model: str = field(default_factory=lambda: _env("LLM_EXPERT_MODEL", "VideoPkg-2B"))
    api_key: str | None = field(default_factory=lambda: _env("LLM_EXPERT_API_KEY"))
    timeout: float = field(default_factory=lambda: float(_env("LLM_EXPERT_TIMEOUT", "180")))
    max_retries: int = field(default_factory=lambda: int(_env("LLM_EXPERT_MAX_RETRIES", "2")))
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0
    # Reply budget of one expert call.
    expert_max_tokens: int = field(default_factory=lambda: int(_env("LLM_EXPERT_MAX_TOKENS", "4096")))
    # Frames are sent as JPEG data URIs, long edge capped.
    expert_image_max_edge: int = field(default_factory=lambda: int(_env("LLM_EXPERT_IMAGE_MAX_EDGE", "1920")))
    expert_image_format: str = "jpeg"
    expert_image_quality: int = 95
    disable_thinking: bool = field(
        default_factory=lambda: _env("LLM_EXPERT_DISABLE_THINKING", "1") in ("1", "true", "yes"))

    # Reported in describe_clip's result ("provider" field).
    provider: str = "openai"

    def generation_kwargs(self) -> dict:
        """Request parameters besides model/messages (no sampling params: the
        server's generation config applies)."""
        gk: dict = {"max_tokens": self.expert_max_tokens}
        if self.disable_thinking:
            gk["chat_template_kwargs"] = {"enable_thinking": False}
        return gk


@dataclass
class MediaConfig:
    cache_dir: Path = field(default_factory=lambda: Path(_env("VA_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cache"))))
    overview_k: int = field(default_factory=lambda: int(_env("VA_OVERVIEW_K", "12")))
    watch_max_frames: int = field(default_factory=lambda: int(_env("VA_WATCH_MAX_FRAMES", "16")))
    watch_max_seconds: float = field(default_factory=lambda: float(_env("VA_WATCH_MAX_SECONDS", "60")))
    watch_max_fps: float = field(default_factory=lambda: float(_env("VA_WATCH_MAX_FPS", "2")))
    # Width cap applied only when a native-video export is asked to downsample
    # (watch_clip(downsample=True) and the internal caption export).
    watch_max_width: int = field(default_factory=lambda: int(_env("VA_WATCH_MAX_WIDTH", "480")))
    index_window_seconds: float = 4.0

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    media: MediaConfig = field(default_factory=MediaConfig)
