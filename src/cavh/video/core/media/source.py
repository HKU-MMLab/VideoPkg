"""VideoSource: unified read access to a video's frames, segments, and audio."""

from __future__ import annotations

import contextlib
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

from . import ffmpeg
from .ffmpeg import VideoMeta
from .frames import uniform_times

log = logging.getLogger(__name__)


def _decord_threads() -> int:
    """Per-reader ffmpeg decode threads for decord.

    decord's default (``num_threads=0``) means "one thread per core".  On a
    many-core host that is ~25 threads per reader, and readers multiply: each
    sample's ``embed_clips`` opens ``_PREVIEW_WORKERS`` (8) private readers, so
    N concurrent samples reach N*8*25 decode threads.  Each thread reserves a
    12 MB stack, and glibc adds up to ``8*ncores`` malloc arenas on top, so the
    *virtual address space* explodes long before physical memory is touched.

    One 1.1 GB / 95 min video, 8 readers decoding at once:

        num_threads=0  ->  207 threads, VmPeak 14.0 GB, 1.3 s
        num_threads=2  ->   96 threads, VmPeak  5.6 GB, 1.3 s

    At high sample concurrency the default can exhaust the address space and
    die with ``std::bad_alloc`` inside decord's ffmpeg filter graph even while
    plenty of RAM is free.

    Decoded pixels are bit-identical across thread counts (verified by sha256 of
    the decoded frames over three videos, including non-keyframe positions), so
    this is purely an execution-footprint knob and cannot change results.

    Override with ``VA_DECORD_THREADS``; 0 restores decord's auto behaviour.
    """
    try:
        n = int(os.environ.get("VA_DECORD_THREADS", "2"))
    except ValueError:
        n = 2
    return max(0, n)


class VideoSource(ABC):
    @abstractmethod
    def meta(self) -> VideoMeta: ...

    @abstractmethod
    def frame_at(self, time: float) -> Image.Image: ...

    def frames_at(self, times: list[float]) -> list[Image.Image]:
        return [self.frame_at(t) for t in times]

    def sample_uniform(self, start: float, end: float, k: int) -> tuple[list[float], list[Image.Image]]:
        times = uniform_times(start, end, k)
        return times, self.frames_at(times)

    @abstractmethod
    def segment_mp4(self, start: float, end: float, *, fps: float | None = None,
                    max_width: int | None = None, max_height: int | None = None,
                    crf: int | None = None) -> bytes: ...

    @abstractmethod
    def audio_wav(self, start: float, end: float, *, sr: int = 16000) -> bytes: ...


class FileVideoSource(VideoSource):
    """Frames come from a PER-SESSION persistent decord reader (open once, then
    in-process frame-accurate seeks + batched multi-frame reads — ~2–7× faster than
    spawning one ffmpeg per frame, and more accurate than ffmpeg's keyframe `-ss`).
    Falls back to ffmpeg per-frame if decord is unavailable/errors. Segment mp4 and
    audio stay on ffmpeg. One reader per source ⇒ naturally per-sample, and safe under
    concurrent trajectories (each sample has its own source; asyncio is single-threaded)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._meta: VideoMeta | None = None
        self._vr = None            # decord.VideoReader (lazy)
        self._vr_fps: float = 0.0
        self._vr_failed = False

    def meta(self) -> VideoMeta:
        if self._meta is None:
            self._meta = ffmpeg.probe(self.path)
        return self._meta

    def _reader(self):
        if self._vr is None and not self._vr_failed:
            try:
                from decord import VideoReader, cpu
                self._vr = VideoReader(
                    str(self.path), ctx=cpu(0), num_threads=_decord_threads()
                )
                self._vr_fps = float(self._vr.get_avg_fps()) or self.meta().fps
                if not self._vr_fps:
                    raise RuntimeError("no fps")
            except Exception:
                self._vr, self._vr_failed = None, True   # fall back to ffmpeg for this source
        return self._vr

    def _idx(self, t: float, n: int) -> int:
        return max(0, min(int(round(max(0.0, t) * self._vr_fps)), n - 1))

    @contextlib.contextmanager
    def _frame_reader(self):
        if os.environ.get("VA_DECORD_PERSIST", "0") == "1":
            yield self._reader()
            return
        if self._vr_failed:
            yield None
            return
        vr = None
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(str(self.path), ctx=cpu(0), num_threads=_decord_threads())
            if not self._vr_fps:
                self._vr_fps = float(vr.get_avg_fps()) or self.meta().fps
                if not self._vr_fps:
                    raise RuntimeError("no fps")
        except Exception:
            vr, self._vr_failed = None, True   # fall back to ffmpeg for this source
        try:
            yield vr
        finally:
            del vr

    def frame_at(self, time: float) -> Image.Image:
        with self._frame_reader() as vr:
            if vr is not None:
                try:
                    arr = vr[self._idx(time, len(vr))].asnumpy()
                    return Image.fromarray(arr).convert("RGB")
                except Exception:
                    pass
        return ffmpeg.extract_frame(self.path, time)

    def frames_at(self, times: list[float]) -> list[Image.Image]:
        with self._frame_reader() as vr:
            if vr is not None and times:
                try:
                    n = len(vr)
                    arrs = vr.get_batch([self._idx(t, n) for t in times]).asnumpy()
                    return [Image.fromarray(a).convert("RGB") for a in arrs]
                except Exception:
                    pass
        return [ffmpeg.extract_frame(self.path, t) for t in times]

    def segment_mp4(self, start: float, end: float, *, fps: float | None = None,
                    max_width: int | None = None, max_height: int | None = None,
                    crf: int | None = None) -> bytes:
        return ffmpeg.segment_mp4(self.path, start, end, fps=fps, max_width=max_width,
                                  max_height=max_height, crf=crf)

    def audio_wav(self, start: float, end: float, *, sr: int = 16000) -> bytes:
        if not ffmpeg.has_audio(self.path):
            return b""
        return ffmpeg.extract_audio_wav(self.path, start, end, sr=sr)

    def close(self) -> None:
        vr, self._vr = self._vr, None
        if vr is None:
            return
        del vr
        import gc
        gc.collect()

    def __del__(self):
        # 兜底: 调用方忘了 close 时至少在对象被回收时释放。
        try:
            self._vr = None
        except Exception:  # noqa: BLE001 — 解释器退出期间属性可能已消失
            pass


def resolve(path: str | Path) -> VideoSource:
    p = Path(path)
    if p.is_dir():
        raise NotImplementedError("frame-directory sources not implemented; pass a native video file")
    return FileVideoSource(p)
