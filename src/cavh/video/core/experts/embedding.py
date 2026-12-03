"""Embedding backend: LanguageBind_Video_FT.

Release change: an earlier version also shipped a deterministic hash
"embedding" used as a silent fallback when LanguageBind could not load; it is
removed so visual search can never return rankings that are not real.
"""

from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image

_DIM = 256

# ABSOLUTE LanguageBind cache dir (NOT CWD-relative). Uses VA_CACHE_DIR when set (same
# root as MediaConfig.cache_dir), else falls back to v1/.cache — both resolve to
# dev/v1/.cache/languagebind, so the model is cached in ONE place regardless of CWD.
_LB_CACHE = str(Path(os.environ.get("VA_CACHE_DIR") or (Path(__file__).resolve().parents[2] / ".cache"))
                / "languagebind")


def _l2(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-8, None)


class EmbeddingBackend(ABC):
    dim: int
    video_native: bool = False

    @abstractmethod
    def embed_text(self, texts: list[str]) -> np.ndarray: ...

    def embed_image(self, images: list[Image.Image]) -> np.ndarray:
        raise NotImplementedError

    def embed_video(self, video_paths: list[str]) -> np.ndarray:
        raise NotImplementedError


class LanguageBindVideoBackend(EmbeddingBackend):
    video_native = True

    def __init__(self, clip_ckpt="LanguageBind_Video_FT", tokenizer_ckpt="lb203/LanguageBind_Image",
                 cache_dir=None, device=None):
        import torch
        from languagebind import LanguageBind, LanguageBindImageTokenizer, to_device, transform_dict
        cache_dir = cache_dir or _LB_CACHE   # absolute, CWD-independent (see _LB_CACHE)
        self.torch = torch
        self._to_device = to_device
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._ct = {"video": clip_ckpt}
        self.model = LanguageBind(clip_type=self._ct, cache_dir=cache_dir).to(self.device).eval()
        # VideoPkg release: transformers >= 5 materialises the model on the meta
        # device and leaves the NON-persistent ``position_ids`` buffers of the
        # CLIP-style embeddings uninitialised (observed: garbage in the text
        # encoder -> IndexError, or silently wrong embeddings when in range).
        # They are always ``arange(num_positions)``; restore them explicitly.
        with torch.no_grad():
            for name, buf in self.model.named_buffers():
                if name.endswith("position_ids"):
                    buf.copy_(torch.arange(buf.shape[-1], device=buf.device).expand_as(buf))
        self.tokenizer = LanguageBindImageTokenizer.from_pretrained(tokenizer_ckpt, cache_dir=f"{cache_dir}/tok")
        self._tf = {c: transform_dict[c](self.model.modality_config[c]) for c in self._ct}
        self.dim = 768
        # A shared singleton called from worker threads (asyncio.to_thread) needs a lock:
        # concurrent forward on one torch module / CUDA context is not safe. Different GPUs
        # (see MultiGPUEmbeddingBackend) run in parallel because each has its own instance+lock.
        self._lock = threading.Lock()

    def embed_text(self, texts):
        toks = self.tokenizer(texts, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
        with self._lock, self.torch.no_grad():
            emb = self.model({"language": self._to_device(toks, self.device)})["language"]
        arr = emb.cpu().numpy().astype(np.float32); self.dim = arr.shape[-1]
        return _l2(arr)

    def embed_video(self, video_paths):
        with self._lock, self.torch.no_grad():
            inp = {"video": self._to_device(self._tf["video"](video_paths), self.device)}
            emb = self.model(inp)["video"]
        arr = emb.cpu().numpy().astype(np.float32); self.dim = arr.shape[-1]
        return _l2(arr)
