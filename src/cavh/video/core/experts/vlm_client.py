"""Synchronous OpenAI-compatible chat client for the VLM experts
(caption / frame QA).  Images go as ``image_url`` data URIs, video as a
``video_url`` data URI."""

from __future__ import annotations

import base64
import logging
import random
import time
from io import BytesIO

import requests
from PIL import Image

from ..config import LLMConfig
from ..session.errors import ExpertConfigError, ExpertTransientError

logger = logging.getLogger(__name__)
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# Malformed request / wrong endpoint: retrying cannot help.
_CONFIG_STATUS = {400, 401, 403, 404, 422}


def image_block(img: Image.Image, *, max_edge: int = 0, quality: int = 95) -> dict:
    """Encode a frame as a JPEG ``image_url`` data-URI block (long edge <= max_edge)."""
    img = img.convert("RGB")
    if max_edge and max(img.size) > max_edge:
        scale = max_edge / float(max(img.size))
        img = img.resize(
            (max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale))),
            Image.LANCZOS,
        )
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def image_block_for(cfg: LLMConfig, img: Image.Image) -> dict:
    return image_block(img, max_edge=cfg.expert_image_max_edge, quality=cfg.expert_image_quality)


def video_block(mp4: bytes) -> dict:
    b64 = base64.b64encode(mp4).decode()
    return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}}


class VLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.trust_env = False      # the expert endpoint is normally local

    def _retry_delay(self, attempt: int, response=None) -> float:
        try:
            retry_after = float(response.headers.get("Retry-After", "")) if response is not None else None
        except Exception:  # noqa: BLE001
            retry_after = None
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, self.cfg.retry_max_delay)
        return min(self.cfg.retry_base_delay * (2 ** attempt) + random.uniform(0, 1), self.cfg.retry_max_delay)

    def complete(self, content_blocks: list[dict], *, max_tokens: int | None = None) -> str:
        gk = self.cfg.generation_kwargs()
        if max_tokens:
            gk["max_tokens"] = int(max_tokens)
        body = {"model": self.cfg.model, "messages": [{"role": "user", "content": content_blocks}], **gk}
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        for attempt in range(self.cfg.max_retries + 1):
            resp = None
            try:
                resp = self.session.post(f"{self.cfg.base_url.rstrip('/')}/chat/completions",
                                         headers=headers, json=body, timeout=self.cfg.timeout)
                resp.raise_for_status()
                data = resp.json()
                return (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                status = getattr(resp, "status_code", None)
                retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or status in _RETRYABLE_STATUS
                if not retryable or attempt >= self.cfg.max_retries:
                    logger.error("expert request failed status=%s after %d attempt(s): %s", status, attempt + 1, exc)
                    if retryable:
                        raise ExpertTransientError(
                            f"expert gateway exhausted retries (status={status}): {exc}",
                            "The expert backend is failing; use crop_frame / watch_clip "
                            "to read the frame yourself, or retry later.",
                        ) from exc
                    if status in _CONFIG_STATUS:
                        try:
                            body_hint = f" body={resp.text[:200]!r}"
                        except Exception:  # noqa: BLE001
                            body_hint = ""
                        raise ExpertConfigError(
                            f"expert gateway rejected the request (status={status}): {exc}{body_hint}",
                            "Expert LLM config/credentials are wrong — this will not "
                            "recover on retry. Use crop_frame / watch_clip instead.",
                        ) from exc
                    raise
                delay = self._retry_delay(attempt, resp)
                logger.warning("expert request retryable error status=%s attempt=%d/%d; retrying in %.1fs: %s",
                               status, attempt + 1, self.cfg.max_retries, delay, exc)
                time.sleep(delay)
        raise RuntimeError("unreachable")
