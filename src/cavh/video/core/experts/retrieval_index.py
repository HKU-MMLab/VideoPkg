"""Retrieval expert — visual embeddings are built PER CLIP, EXPLICITLY, on the
clips the agent chooses (via the build_visual_embedding tool). No pre-sliced
whole-video index; granularity = whatever clips the agent created.

A clip's embedding is a single REPRESENTATIVE vector: 8 frames sampled uniformly
across the whole clip, one LanguageBind forward. This is deliberately coarse for
long clips — a single 8-frame vector can't faithfully summarize e.g. 60 min. That
is the AGENT's problem to manage: semantic_split / uniform_split into shorter
clips first, then embed, so 8 frames actually represent each clip. `search(
target="clip")` ranks only clips that have an embedding.
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..media.source import FileVideoSource, VideoSource
from .base import RetrievalExpert, SearchHit
from .embedding import EmbeddingBackend

_PREVIEW_FRAMES = 8
_PREVIEW_FPS = 2
_EMBED_CHUNK = 8
_EMBED_WORKERS = 8     # parallel embed_video forwards, dispatched across GPUs


def _preview_workers() -> int:
    """Parallel per-clip preview builds (each owns a private decord reader).

    This used to be a hardcoded 8, which does not scale with the OUTER sample
    concurrency: at ``max_concurrency=N`` the process runs N*8 concurrent decode
    sessions.  Each decord reader spawns ~25 ffmpeg threads on a many-core host
    (12 MB stack apiece) plus glibc malloc arenas, so the *virtual address space*
    grows far faster than physical memory and the process dies with
    ``std::bad_alloc`` inside decord's ffmpeg filter graph — twice, at N=32
    (37/100 done) and N=12 (57/100 done), while >1 TB of RAM sat free.

    ``VA_PREVIEW_WORKERS`` sets it explicitly; otherwise it is derived from the
    launcher's declared sample concurrency (``VA_SAMPLE_CONCURRENCY``) so the
    product ``concurrency * workers`` stays bounded at ~24 decode sessions.
    Fewer workers per sample only serialises that sample's preview encoding a
    little; the decoded frames are identical, so results cannot change.
    """
    explicit = os.environ.get("VA_PREVIEW_WORKERS")
    if explicit:
        try:
            return max(1, int(explicit))
        except ValueError:
            pass
    try:
        conc = max(1, int(os.environ.get("VA_SAMPLE_CONCURRENCY", "0")))
    except ValueError:
        conc = 0
    if conc <= 0:
        return 8   # unknown outer concurrency: keep the historical default
    return max(2, min(8, 24 // conc))


def _l2(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _encode_preview(source: VideoSource, start: float, end: float, path: str) -> None:
    import cv2
    _, frames = source.sample_uniform(start, end, _PREVIEW_FRAMES)
    w, h = frames[0].size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), _PREVIEW_FPS, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(np.asarray(f.convert("RGB")), cv2.COLOR_RGB2BGR))
    vw.release()


def _empty_cache() -> None:
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


class DefaultRetrievalExpert(RetrievalExpert):
    def __init__(self, source: VideoSource, backend: EmbeddingBackend):
        self.source = source
        # Release: an explicit backend is required (no implicit/hash fallback).
        self.backend = backend
        self._cache: dict[str, np.ndarray] = {}  # clip_id -> representative embedding

    # -------------------------------------------------- explicit build
    def embed_clips(self, clips: list) -> None:
        """One representative embedding per clip (8 frames across the whole clip).

        Preview mp4s are built in PARALLEL (a private decord reader per worker, so the
        shared session reader is never touched concurrently) and the LanguageBind
        forwards are dispatched CONCURRENTLY across GPUs. Each forward is OOM-safe:
        it halves the sub-batch on CUDA OOM and skips a single clip that still can't
        fit, rather than failing the whole build."""
        todo = [c for c in clips if c.id not in self._cache]
        if not todo:
            return
        video_native = getattr(self.backend, "video_native", False)

        if not video_native:
            frames = [self.source.frame_at((c.origin_start + c.origin_end) / 2) for c in todo]
            for c, v in zip(todo, self.backend.embed_image(frames)):
                self._cache[c.id] = _l2(v)
            return

        # 1) one 8-frame preview mp4 per clip, built in parallel. Each worker uses its
        #    own FileVideoSource (decord reader) because a decord reader is not safe to
        #    seek from multiple threads; falls back to the shared source otherwise.
        src_path = getattr(self.source, "path", None)
        tmp: list[str] = []

        def _one_preview(c):
            f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            f.close()
            tmp.append(f.name)  # record before encode so cleanup covers partial failures
            src = FileVideoSource(src_path) if src_path else self.source
            _encode_preview(src, c.origin_start, c.origin_end, f.name)
            return c, f.name

        try:
            with ThreadPoolExecutor(max_workers=max(1, min(_preview_workers(), len(todo)))) as ex:
                items = list(ex.map(_one_preview, todo))
            # 2) forwards concurrently across GPUs (each backend self-locks per GPU).
            batches = [items[i:i + _EMBED_CHUNK] for i in range(0, len(items), _EMBED_CHUNK)]
            with ThreadPoolExecutor(max_workers=max(1, min(_EMBED_WORKERS, len(batches)))) as ex:
                for pairs in ex.map(self._embed_batch, batches):
                    for cid, v in pairs:
                        self._cache[cid] = _l2(v)
        finally:
            for p in tmp:
                Path(p).unlink(missing_ok=True)

    def _embed_batch(self, batch: list) -> list:
        """Embed one ``(clip, preview_path)`` batch → ``[(clip_id, vec)]``; OOM-safe:
        halve the sub-batch on CUDA OOM, skip a single clip that still can't fit."""
        out: list = []
        i, chunk = 0, len(batch)
        while i < len(batch):
            sub = batch[i:i + chunk]
            try:
                vecs = self.backend.embed_video([p for _, p in sub])
                for (c, _), v in zip(sub, vecs):
                    out.append((c.id, v))
                i += chunk
            except Exception as e:
                if "out of memory" in str(e).lower() or "alloc" in str(e).lower():
                    _empty_cache()
                    if chunk > 1:
                        chunk = max(1, chunk // 2)
                        continue
                    i += 1
                    continue
                raise
        return out

    def embedded_clip_ids(self) -> set[str]:
        return set(self._cache)

    # ------------------------------------------------------------- rank
    def _query_vec(self, query, query_type: str) -> np.ndarray:
        if query_type == "image":
            from PIL import Image
            if isinstance(query, Image.Image):
                try:
                    return self.backend.embed_image([query])[0]
                except NotImplementedError:
                    pass
        return self.backend.embed_text([str(query)])[0]

    def rank(self, query, query_type, target, candidates, top_k) -> list[SearchHit]:
        qv = self._query_vec(query, query_type)
        if target == "clip":
            hits = []
            for c in candidates:
                v = self._cache.get(c.id)
                if v is None:
                    continue  # not embedded → not searchable (session gates this too)
                hits.append(SearchHit(c.id, c.origin_start, c.origin_end,
                                      float(np.dot(v.reshape(-1), qv.reshape(-1))), "clip-embed"))
            hits.sort(key=lambda h: h.score, reverse=True)
            return hits[:top_k]

        texts, ref = [], []
        for c in candidates:
            txt = c.caption if target == "caption" else c.subtitle
            if txt:
                texts.append(txt)
                ref.append(c)
        if not texts:
            return []
        scores = self.backend.embed_text(texts) @ qv.reshape(-1)
        hits = [SearchHit(c.id, c.origin_start, c.origin_end, float(sc), f"{target}-match")
                for c, sc in zip(ref, scores)]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
