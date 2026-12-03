"""VideoAgentSession: stateful backend the video tools wrap (one per video).

Each tool-facing method returns an Observation: a JSON-safe `data` dict plus any
`images`/`videos` to show the model. The tool layer converts these into
OpenAI content blocks (text + image_url data URIs).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..config import Config
from ..experts.base import GroundingResult, SearchHit
from ..experts.registry import ExpertBundle
from ..media.clip_export import export_native_video
from ..media.frames import clamp_time, even_boundaries
from ..media.overview import build_overview
from ..media.source import VideoSource
from .errors import ContentNotAvailable, EmptySearchResult, InvalidArgument, MediaDecodeFailed
from .registry import ClipRegistry


@dataclass
class Observation:
    data: Any
    images: list[Image.Image] = field(default_factory=list)
    videos: list[bytes] = field(default_factory=list)
    # Encoded fps for each native video in ``videos``. Tool adapters combine this
    # with the provider sampling-fps configuration when constructing video_url blocks.
    video_fps: list[float] = field(default_factory=list)


class VideoAgentSession:
    # Caption/ASR invoke one expensive expert job per clip. Keep a hard batch cap so
    # one model-authored call cannot accidentally launch hundreds of serial requests
    # after a fine-grained split. The model can call again with another shortlist.
    EXPENSIVE_BATCH_MAX = 1

    SUBTITLE_MAX_SPAN_S = float(
        os.environ.get("VA_SUBTITLE_MAX_SPAN_S") or "inf"
    )


    def __init__(self, source: VideoSource, experts: ExpertBundle, config: Config):
        self.source = source
        self.experts = experts
        self.config = config
        self.meta = source.meta()
        self.registry = ClipRegistry(self.meta.duration)


    # ---------------------------------------------------------------- tools
    def get_clips(self) -> Observation:
        return Observation(data=[c.to_agent_dict() for c in self.registry.get_active()])

    def search(self, query, query_type, target, top_k, clip_ids=None) -> Observation:
        if query_type not in ("text", "image"):
            raise InvalidArgument(f"query_type must be 'text'|'image', got {query_type!r}.")
        if target not in ("clip", "caption", "subtitle"):
            raise InvalidArgument(f"target must be 'clip'|'caption'|'subtitle', got {target!r}.")
        if top_k <= 0:
            raise InvalidArgument("top_k must be > 0.")
        candidates = [self.registry.require_active(c) for c in clip_ids] if clip_ids else self.registry.get_active()
        if target == "caption":
            candidates = [c for c in candidates if c.caption]
        elif target == "subtitle":
            candidates = [c for c in candidates if c.subtitle]
        elif target == "clip":
            gated = self.experts.retrieval.embedded_clip_ids()
            if gated is not None:
                candidates = [c for c in candidates if c.id in gated]
        if not candidates:
            hint = ("call build_visual_embedding first." if target == "clip"
                    else f"generate it first (generate_caption / extract_subtitle).")
            raise ContentNotAvailable(f"no active clips have {target} content.", hint)
        hits: list[SearchHit] = self.experts.retrieval.rank(query, query_type, target, candidates, top_k)
        if not hits:
            raise EmptySearchResult("search returned no relevant results.", "try a different query/target.")
        return Observation(data=[h.to_dict() for h in hits])

    # Hard safe upper bound on frames sampled into an overview collage, so the model
    # cannot request unbounded frames (each is decoded + drawn). 64 is ample overview.
    OVERVIEW_MAX_K = 64

    def build_overview(self, clip_id, k) -> Observation:
        clip = self.registry.require_active(clip_id)
        if k <= 0:
            raise InvalidArgument("k must be > 0.")
        k = min(int(k), self.OVERVIEW_MAX_K)  # cap: never sample unbounded frames
        try:
            collage, times = build_overview(self.source, clip.origin_start, clip.origin_end, k, clip_id=clip_id)
        except Exception as e:
            raise MediaDecodeFailed(f"failed to build overview for {clip_id}: {e}")
        clip.overview_ref = f"overview:{clip_id}"
        clip.overview_frame_times = times
        return Observation(data={"clip_id": clip_id, "k": k, "frame_times": [round(t, 2) for t in times]},
                           images=[collage])

    def split_clip(self, clip_id, start, end) -> Observation:
        child = self.registry.create(clip_id, float(start), float(end), created_by="split_clip")
        self.registry.normalize_parent(clip_id)
        return Observation(data=child.to_agent_dict())

    def uniform_split(self, clip_ids, k) -> Observation:
        if k <= 0:
            raise InvalidArgument("k must be > 0.")
        out = {}
        for cid in clip_ids:
            parent = self.registry.require_active(cid)
            children = [self.registry.create(cid, s, e, created_by="uniform_split")
                        for s, e in even_boundaries(parent.origin_start, parent.origin_end, k)]
            self.registry.normalize_parent(cid)
            out[cid] = [c.to_agent_dict() for c in children]
        return Observation(data=out)

    def semantic_split(self, clip_ids) -> Observation:
        """Split at visual shot boundaries (TransNetV2)."""
        out = {}
        for cid in clip_ids:
            parent = self.registry.require_active(cid)
            segments = self.experts.segmentation.predict(self.source, parent.origin_start, parent.origin_end)
            children = [self.registry.create(cid, s.start, s.end, created_by="semantic_split") for s in segments]
            self.registry.normalize_parent(cid)
            out[cid] = [c.to_agent_dict() for c in children]
        return Observation(data=out)

    def generate_caption(self, clip_ids) -> Observation:
        if (not isinstance(clip_ids, (list, tuple))
                or isinstance(clip_ids, (str, bytes))):
            raise InvalidArgument("clip_ids must be a list of clip ID strings.")
        if len(clip_ids) > self.EXPENSIVE_BATCH_MAX:
            raise InvalidArgument(
                f"generate_caption accepts at most {self.EXPENSIVE_BATCH_MAX} clip per call; "
                "narrow with visual search first, then caption a shortlist."
            )
        out = {}
        for cid in clip_ids:
            clip = self.registry.require_active(cid)
            times, frames = self.source.sample_uniform(clip.origin_start, clip.origin_end,
                                                       self.config.media.watch_max_frames)
            # Caption-expert input (not shown to the model): downsampled native video.
            media = export_native_video(
                self.source, clip.origin_start, clip.origin_end,
                self.config.media, downsample=True,
            )
            caption = self.experts.caption.describe(
                frames, times, video_mp4=media.video_mp4,
                video_fps=media.fps,
            )
            clip.caption = caption
            out[cid] = caption
        return Observation(data=out)

    def extract_subtitle(self, clip_ids) -> Observation:
        if (not isinstance(clip_ids, (list, tuple))
                or isinstance(clip_ids, (str, bytes))):
            raise InvalidArgument("clip_ids must be a list of clip ID strings.")
        if len(clip_ids) > self.EXPENSIVE_BATCH_MAX:
            raise InvalidArgument(
                f"extract_subtitle accepts at most {self.EXPENSIVE_BATCH_MAX} clip per call; "
                "narrow first, then transcribe a shortlist."
            )
        out = {}
        for cid in clip_ids:
            clip = self.registry.require_active(cid)
            audio = self.source.audio_wav(clip.origin_start, clip.origin_end)
            segs = self.experts.subtitle.transcribe(audio)
            for s in segs:
                s.start += clip.origin_start
                s.end += clip.origin_start
            clip.subtitle_segments = [{"start": s.start, "end": s.end, "text": s.text} for s in segs]
            clip.subtitle = "\n".join(f"[{s.start:.2f},{s.end:.2f}) {s.text}" for s in segs)
            out[cid] = clip.subtitle
        return Observation(data=out)

    def ground_frame(self, clip_id, time, query) -> Observation:
        clip = self.registry.require_active(clip_id)
        t = self._require_global_clip_time(clip, time, tool_name="ground_frame")
        try:
            frame = self.source.frame_at(t)
        except Exception as e:
            raise MediaDecodeFailed(f"failed to decode frame at {t}: {e}")
        answer, regions = self.experts.grounding.analyze(frame, query)
        res = GroundingResult(clip_id=clip_id, frame_time=t, answer=answer, regions=regions)
        return Observation(data=res.to_dict(), images=[frame])


    @staticmethod
    def _require_global_clip_time(clip, time, *, tool_name: str) -> float:
        """Validate GLOBAL time instead of silently clamping to a clip boundary."""
        try:
            t = float(time)
        except (TypeError, ValueError):
            raise InvalidArgument(
                f"{tool_name}.time must be a finite GLOBAL second value; got {time!r}."
            )
        if not math.isfinite(t):
            raise InvalidArgument(
                f"{tool_name}.time must be a finite GLOBAL second value; got {time!r}."
            )
        if not (clip.origin_start <= t < clip.origin_end):
            raise InvalidArgument(
                f"{tool_name}.time is GLOBAL and must be within clip {clip.id} "
                f"[{clip.origin_start:.3f}, {clip.origin_end:.3f}); got {t:.3f}. "
                "If you have a clip-local offset, add it to the clip's origin_start "
                "from list_clips/get_clips and retry."
            )
        return t

    def watch_clip(self, clip_id, start=None, end=None, num_frames=None, downsample=False, fps=None) -> Observation:
        clip = self.registry.require_active(clip_id)
        s = clip.origin_start if start is None else clamp_time(float(start), clip.origin_start, clip.origin_end)
        e = clip.origin_end if end is None else float(end)
        if not (clip.origin_start - 1e-3 <= s < e <= clip.origin_end + 1e-3):
            raise InvalidArgument(f"[{s}, {e}) is not within clip {clip_id} "
                                  f"[{clip.origin_start}, {clip.origin_end}).")
        try:
            media = export_native_video(self.source, s, e, self.config.media,
                                        downsample=bool(downsample), fps=fps)
            return Observation(data={"clip_id": clip_id, "start": round(s, 3), "end": round(e, 3),
                                     "observation": "video", "note": media.note,
                                     "encoded_fps": media.fps,
                                     "approx_frame_equiv": media.approx_frame_equiv},
                               videos=[media.video_mp4], video_fps=[media.fps])
        except Exception as e:
            raise MediaDecodeFailed(f"failed to materialize clip media: {e}")



    def build_visual_embedding(self, clip_ids) -> Observation:
        """Explicitly build (one representative 8-frame) LanguageBind embeddings for the
        given clips so they become searchable via search(target='clip')."""
        clips = [self.registry.require_active(c) for c in clip_ids]
        self.experts.retrieval.embed_clips(clips)
        return Observation(data={"embedded": [c.id for c in clips]})




    def zoom_in(self, time, bbox, upscale_to=768) -> Observation:
        t = clamp_time(float(time), 0.0, self.meta.duration)
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise InvalidArgument("bbox must be [x1,y1,x2,y2] normalized to [0,1].")
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            raise InvalidArgument("bbox is empty/degenerate; give a wider [x1,y1,x2,y2] in [0,1].")
        try:
            frame = self.source.frame_at(t)
        except Exception as ex:
            raise MediaDecodeFailed(f"failed to decode frame at {t}: {ex}")
        W, H = frame.size
        crop = frame.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
        cw, ch = crop.size
        if max(cw, ch) < upscale_to and cw > 0 and ch > 0:  # magnify small crops for detail
            scale = upscale_to / max(cw, ch)
            crop = crop.resize((max(1, int(cw * scale)), max(1, int(ch * scale))))
        return Observation(data={"frame_time": round(t, 3),
                                 "bbox": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]},
                           images=[crop])
