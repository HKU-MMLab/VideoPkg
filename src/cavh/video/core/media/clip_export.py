"""Materialize a clip's [start, end) as a native MP4 (watch_clip, caption input)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from PIL import Image

from ..config import MediaConfig
from .source import VideoSource

# Hard ceiling for a model-supplied encode fps on watch_clip / watch_span. The tool exposes
# `fps` so the model can trade temporal density for payload size, but it is clamped to this so
# a single call can't request an unboundedly dense (huge) mp4. Override via VA_WATCH_FPS_CAP.
WATCH_FPS_CAP = float(os.environ.get("VA_WATCH_FPS_CAP", "10"))
WATCH_MAX_VIDEO_BYTES = int(os.environ.get("VA_WATCH_MAX_VIDEO_BYTES",
                                            str(192 * 1024 * 1024)))

WATCH_FPS_FLOOR = float(os.environ.get("VA_WATCH_FPS_FLOOR", "0.2"))


@dataclass
class ClipMedia:
    kind: str  # "video" | "frames"
    video_mp4: bytes | None = None
    frames: list[Image.Image] | None = None
    frame_times: list[float] | None = None
    note: str = ""
    # Encode fps, span covered and approximate decoded-frame count (fps * span).
    fps: float | None = None
    span_seconds: float | None = None
    approx_frame_equiv: int | None = None


def export_native_video(source: VideoSource, start: float, end: float, cfg: MediaConfig,
                        *, downsample: bool = False, fps: float | None = None) -> ClipMedia:
    span = end - start
    note, enc_end = "", end
    # Encode fps: model-supplied `fps` (clamped to (0, WATCH_FPS_CAP]) or the cfg default.
    enc_fps = cfg.watch_max_fps if not fps or fps <= 0 else min(float(fps), WATCH_FPS_CAP)
    # A span longer than watch_max_seconds used to be TRUNCATED to its first
    # watch_max_seconds, silently dropping the tail (the note said so, but a model reading
    # a 60s video of a 300s request has no way to notice what it never saw). Instead keep
    # the FULL span and buy it by lowering fps, the same trade export_full_timeline makes:
    # covering the requested window sparsely beats covering a fifth of it densely, and the
    # frame budget (fps * span) is what actually bounds cost. Truncation only remains for
    # the degenerate case where even the fps floor cannot fit the span in the budget.
    #
    # The budget is what watch_max_seconds at the DEFAULT fps costs, so a caller asking for
    # a denser fps on a short clip is never penalised: only spans that would exceed the
    # frame equivalent of a full-length default-fps watch get thinned.
    budget_frames = max(1.0, cfg.watch_max_seconds * cfg.watch_max_fps)
    if span > cfg.watch_max_seconds and span * enc_fps > budget_frames:
        fitted = max(WATCH_FPS_FLOOR, budget_frames / span)
        if fitted < enc_fps:
            note = (f"span {span:.1f}s over the {budget_frames:.0f}-frame budget; "
                    f"covering the whole span at {fitted:g}fps instead of {enc_fps:g}fps")
            enc_fps = fitted
    if span * enc_fps > budget_frames * 4:
        # Even at the fps floor this span is far past budget: fall back to truncation so a
        # pathological request cannot produce an unbounded payload.
        enc_end = start + max(cfg.watch_max_seconds, budget_frames / max(enc_fps, 1e-6))
        note = (f"span {span:.1f}s is too long even at {enc_fps:g}fps; "
                f"encoded only [{start:.1f}, {enc_end:.1f})s -- call again for later parts")
    # NATIVE resolution by default (max_width=None ⇒ no scale filter); only downsample to
    # cfg.watch_max_width when explicitly asked (cheaper overview/caption exports, or a
    # watch_clip called with downsample=True to save tokens).
    max_width = cfg.watch_max_width if downsample else None
    res_note = f"downsampled to {cfg.watch_max_width}w" if downsample else "native resolution"
    attempts: list[tuple[float, int | None, str]] = [(enc_fps, max_width, res_note)]
    # Safety fallback: preserve the requested native-resolution representation when it
    # fits; otherwise downsample, then progressively reduce fps until the payload fits.
    if max_width is None:
        attempts.append((enc_fps, cfg.watch_max_width,
                         f"auto-downsampled to {cfg.watch_max_width}w"))
    cur = enc_fps
    while cur > WATCH_FPS_FLOOR + 1e-9:
        cur = max(WATCH_FPS_FLOOR, cur / 2.0)
        attempts.append((cur, cfg.watch_max_width,
                         f"auto-downsampled to {cfg.watch_max_width}w"))

    seen = set()
    last_size = 0
    for try_fps, try_width, try_note in attempts:
        key = (round(try_fps, 6), try_width)
        if key in seen:
            continue
        seen.add(key)
        mp4 = source.segment_mp4(start, enc_end, fps=try_fps, max_width=try_width)
        last_size = len(mp4)
        if last_size <= WATCH_MAX_VIDEO_BYTES:
            desc = f"{try_note} @ {try_fps:g}fps"
            if (try_fps, try_width) != (enc_fps, max_width):
                desc += f"; payload-capped at {WATCH_MAX_VIDEO_BYTES} bytes"
            # 仍然告诉模型这段有多稀疏(那是它判断"看不看得清"的依据),
            # 但不再提 retime / 水印 —— 现在时间戳自己就是对的。
            if try_fps > 0 and (1.0 / try_fps) > 1.0:
                desc += (
                    f"; sparse ({1.0/try_fps:.1f}s of video per frame), played back at "
                    f"source speed -- each frame's timestamp is time WITHIN this clip "
                    f"(0-based); add the clip's start to get absolute video seconds"
                )
            final_note = f"{note}; {desc}" if note else desc
            return ClipMedia(
                kind="video", video_mp4=mp4, note=final_note,
                fps=try_fps, span_seconds=enc_end - start,
                approx_frame_equiv=int(round(try_fps * (enc_end - start))),
            )
    raise ValueError(
        f"native video payload remains {last_size} bytes after downsample/fps fallback; "
        f"cap={WATCH_MAX_VIDEO_BYTES}"
    )


