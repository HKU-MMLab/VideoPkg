"""TransNetV2 learned shot-boundary segmentation via `transnetv2-pytorch`.

Real model (not the ffmpeg heuristic).  Decodes the requested range straight to
the model's native 48x27 input and runs the forward pass on GPU.

This module is the SINGLE implementation of TransNet segmentation.  The codepkg
GPU pool builds ``PinnedTransNetSegmentationExpert`` from here (pinned to one
explicit CUDA device); there is no second copy to keep in sync.

Performance notes (one 61-min / 87,972-frame / 437 MB video,
which is exactly the ``strategy="shots"`` workload):

    old path                                    new path
    ────────────────────────────────────        ──────────────────────────
    segment_mp4 -> temp mp4   99 s  (11 cpu)    (skipped entirely)
    ffmpeg re-decode temp     37 s  ( 5 cpu)    decode direct    ~40 s
    TransNetV2 GPU forward    23 s              same             ~23 s
    ────────────────────────────────────        ──────────────────────────
    ~159 s of which 83 % was CPU transcode      ~88 s end-to-end, GPU-bound

Two wins, both aimed at the CPU side (the GPU forward was never the problem):

1. **No re-encode.**  The old code exported the range to a temp mp4 with
   ``libx264 -preset veryfast`` and then let TransNet decode that file again.
   For ``strategy="shots"`` the range IS the whole video, so it re-encoded an
   entire feature-length film just to feed a 48x27 model.  We now decode the
   source directly with ``-ss/-to``, straight to ``rawvideo`` at 48x27.
2. **Result caching** (see below) — repeated identical splits become free.

NVDEC is available but **off by default**: it wins on a single stream yet loses
badly under concurrency because streams queue on the GPU's fixed hardware
decoders instead of fanning out over idle CPU cores.  See
``_nvdec_available`` for the measurements.

Caching: shot boundaries are deterministic, and agents re-split the SAME video
repeatedly within one sample (observed: 8 identical ``shots`` calls in one
trajectory, 41 % of all calls were intra-sample repeats).  The cache is
therefore **per expert instance**, keyed by (path, mtime, size, range,
threshold) so two different videos can never collide.  It lives and dies with
the runtime that owns the expert — nothing is retained process-wide across
samples.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from ..media.source import VideoSource
from .base import Segment, SegmentationExpert

_TRANSNET_W, _TRANSNET_H = 48, 27      # model input size, do not change

# Frames per second fed to the model.  Shot detection does not need the source's
# full rate; 8 fps keeps most boundaries at a fraction of the decode cost (see
# ``_decode_48x27`` for the measurement table).  Override with VA_TRANSNET_FPS.
_DEFAULT_SAMPLE_FPS = 8.0


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _nvdec_available() -> bool:
    """True when NVDEC decoding is requested AND this ffmpeg supports it.

    OFF BY DEFAULT.  NVDEC looks like a win on a single
    stream (16 % CPU vs 513 %), but under concurrency NVDEC is roughly 2x SLOWER in wall clock,
    because all streams contend for the GPU's small fixed set of hardware
    decoders while the software path simply spreads over idle cores:

        12 concurrent full-video (61 min) decodes to 48x27
          NVDEC : 152 s wall   (159 s child CPU  →  ~5x parallelism)
          CPU   :  72 s wall   (569 s child CPU  → ~59x parallelism)

    On a many-core host the software decoder's CPU appetite is affordable
    and its parallelism is what actually matters.  Enable with
    ``VA_TRANSNET_NVDEC=1`` only for low-concurrency / CPU-starved setups.
    """
    if not _env_flag("VA_TRANSNET_NVDEC", False):
        return False
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-decoders"],
            capture_output=True, text=True, timeout=20,
        ).stdout
    except Exception:  # noqa: BLE001 — ffmpeg missing/odd build: fall back to CPU
        return False
    return "h264_cuvid" in out


def _probe_fps(path: Path) -> float | None:
    """Container frame rate, or None if it cannot be determined."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of",
             "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        if "/" in out:
            num, den = out.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else None
        return float(out) or None
    except Exception:  # noqa: BLE001
        return None


def _decode_48x27(
    path: Path,
    start: float,
    end: float,
    *,
    use_nvdec: bool,
    fps: float | None = None,
) -> np.ndarray:
    """Decode [start, end) straight to the model's 48x27 RGB input.

    Returns ``uint8[frames, 27, 48, 3]``.  No intermediate file, no re-encode.

    ``fps`` subsamples the frame stream before the model sees it.  Shot-boundary
    detection does not need every frame of a 24 fps source; on a 61-min
    video (87,972 frames):

        input fps   frames   decode   forward   total   shots found
        native 24   87,972    50.0s    12.5s    62.5s      1047
        12          43,986    30.7s     4.5s    35.3s       935  (-11%)
        8           29,324    41.1s     3.1s    44.2s       854  (-18%)
        4           14,662    34.2s     1.8s    36.1s       642  (-39%)

    The wall-clock win is only part of it: fewer decoded frames also means less
    CPU per call, which matters more than the single-stream number because the
    real bottleneck is contention (each full-rate decode wants ~5.6 cores, and
    effective parallelism saturates well below the core count of a large host).
    """
    base = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    # fps filter must come BEFORE scale so we scale only the frames we keep.
    vf = f"fps={fps:g},scale={_TRANSNET_W}:{_TRANSNET_H}" if fps else \
         f"scale={_TRANSNET_W}:{_TRANSNET_H}"
    if use_nvdec:
        cmd = base + [
            "-hwaccel", "cuda", "-c:v", "h264_cuvid",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
            "-vf", vf,
        ]
    else:
        cmd = base + [
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
            "-vf", vf,
        ]
    cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    frame_bytes = _TRANSNET_W * _TRANSNET_H * 3
    if proc.returncode != 0 or len(proc.stdout) < frame_bytes:
        raise RuntimeError(
            f"decode failed (rc={proc.returncode}, bytes={len(proc.stdout)}): "
            f"{proc.stderr[-400:].decode('utf-8', 'replace')}"
        )
    usable = len(proc.stdout) - (len(proc.stdout) % frame_bytes)
    return np.frombuffer(proc.stdout[:usable], np.uint8).reshape(
        [-1, _TRANSNET_H, _TRANSNET_W, 3]
    )


class _CellScopedSegmentation(SegmentationExpert):
    """Per-cell view over a shared, device-pinned TransNet expert.

    The heavy part (model weights on GPU) is shared — reloading TransNet per
    sample would thrash VRAM — but the decode cache is NOT: each cell gets its
    own dict, so two samples running on the same device can never see each
    other's entries, and dropping a cell's cache cannot disturb a concurrent one.
    """

    __slots__ = ("_owner", "_cache", "_cache_lock", "cell_id")

    def __init__(self, owner: "TransNetV2SegmentationExpert", cell_id: str):
        self._owner = owner
        self.cell_id = cell_id
        self._cache: dict[tuple, list[tuple[float, float]]] = {}
        self._cache_lock = threading.Lock()

    @property
    def device(self):
        return self._owner.device

    @property
    def model(self):
        return self._owner.model

    def predict(self, source: VideoSource, start: float, end: float):
        return self._owner._predict_with_cache(
            source, start, end, cache=self._cache, cache_lock=self._cache_lock
        )

    def release(self) -> None:
        """Drop this cell's cached boundaries (called from runtime.close())."""
        with self._cache_lock:
            self._cache.clear()


class TransNetV2SegmentationExpert(SegmentationExpert):
    """TransNetV2 shot segmentation, optionally pinned to one CUDA device.

    ``device=None`` lets torch pick (``TransNetV2(device="auto")``); passing an
    explicit ``cuda:N`` is how the codepkg per-GPU pool pins one instance per
    device and round-robins samples across them.

    Call :meth:`for_cell` to get a per-sample view that shares this instance's
    GPU model but owns its own decode cache.
    """

    def __init__(
        self,
        min_seconds: float = 1.0,
        threshold: float = 0.5,
        *,
        device: str | None = None,
        sample_fps: float | None = None,
    ):
        import torch
        from transnetv2_pytorch import TransNetV2
        self.model = TransNetV2(device=device or "auto")
        self.model.eval()
        self.device = device or str(next(self.model.parameters()).device)
        self.min_seconds = min_seconds
        self.threshold = threshold
        if sample_fps is None:
            raw = (os.environ.get("VA_TRANSNET_FPS") or "").strip()
            try:
                sample_fps = float(raw) if raw else _DEFAULT_SAMPLE_FPS
            except ValueError:
                sample_fps = _DEFAULT_SAMPLE_FPS
        self.sample_fps = sample_fps if sample_fps and sample_fps > 0 else None
        self._torch = torch
        self._use_nvdec = _nvdec_available()
        # Process-wide shared singleton (see experts/registry.py _SHARED) called from worker
        # threads: serialize the model forward, mirroring embedding.LanguageBindVideoBackend.
        self._lock = threading.Lock()
        # Fallback cache for direct (non-cell-scoped) use, e.g. the plain
        # registry path or a unit test.  Cell-scoped runs get their OWN dict via
        # ``for_cell`` and never touch this one.
        self._cache: dict[tuple, list[tuple[float, float]]] = {}
        self._cache_lock = threading.Lock()

    def for_cell(self, cell_id: str) -> "_CellScopedSegmentation":
        """Return a per-cell view: shared GPU model, private decode cache."""
        return _CellScopedSegmentation(self, cell_id)

    def _predict_with_cache(
        self,
        source: VideoSource,
        start: float,
        end: float,
        *,
        cache: dict,
        cache_lock: threading.Lock,
    ):
        scenes = self._scene_times(source, start, end, cache=cache, cache_lock=cache_lock)
        segs = []
        for s, e in scenes:
            gs, ge = start + float(s), min(start + float(e), end)
            if ge - gs >= self.min_seconds:
                segs.append(Segment(gs, ge))
        if segs:
            segs[0] = Segment(start, segs[0].end)     # snap to range bounds
            segs[-1] = Segment(segs[-1].start, end)
            return segs
        return [Segment(start, end)]

    def _scene_times(
        self,
        source: VideoSource,
        start: float,
        end: float,
        *,
        cache: dict | None = None,
        cache_lock: threading.Lock | None = None,
    ):
        """Shot boundaries in the range's LOCAL time, cached and GPU-decoded."""
        if cache is None:
            cache, cache_lock = self._cache, self._cache_lock
        path = Path(getattr(source, "path", "") or "")
        key = None
        if path.is_file():
            st = path.stat()
            key = (str(path.resolve()), st.st_mtime_ns, st.st_size,
                   round(start, 3), round(end, 3), self.threshold, self.sample_fps)
            with cache_lock:
                hit = cache.get(key)
            if hit is not None:
                return hit

        if path.is_file():
            try:
                frames = _decode_48x27(path, start, end, use_nvdec=self._use_nvdec,
                                       fps=self.sample_fps)
            except Exception:  # noqa: BLE001
                if not self._use_nvdec:
                    raise
                # A CUVID failure (unsupported codec/profile, no free decoder)
                # must not fail the split — retry on the software decoder.
                self._use_nvdec = False
                frames = _decode_48x27(path, start, end, use_nvdec=False,
                                       fps=self.sample_fps)
        else:
            # Non-file source (no local path): fall back to the export path.
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(source.segment_mp4(start, end))
                tmp = f.name
            try:
                frames = _decode_48x27(Path(tmp), 0.0, max(end - start, 0.001),
                                       use_nvdec=False, fps=self.sample_fps)
            finally:
                Path(tmp).unlink(missing_ok=True)

        torch = self._torch
        with self._lock:
            tensor = torch.from_numpy(np.ascontiguousarray(frames)).to(self.model.device)
            with torch.no_grad():
                single, _all = self.model.predict_frames(tensor, quiet=True)
            if hasattr(single, "cpu"):
                single = single.cpu().numpy()
        scenes = self.model.predictions_to_scenes(
            np.asarray(single).reshape(-1), threshold=self.threshold
        )
        # Frame index → seconds must use the fps of the stream the MODEL saw.
        # With subsampling that is ``sample_fps``, NOT the container rate; using
        # the container's 24 while feeding 8 fps would stretch every boundary 3x.
        if self.sample_fps:
            fps = float(self.sample_fps)
        else:
            # Prefer the container's declared fps over frames/duration: the latter
            # would fold any decoder frame-count quirk straight into the timeline.
            fps = _probe_fps(path) if path.is_file() else None
            if not fps or fps <= 0:
                fps = len(frames) / max(end - start, 1e-6)
        times = [(float(a) / fps, float(b) / fps) for a, b in scenes]

        if key is not None:
            with cache_lock:
                cache[key] = times
        return times

    def predict(self, source: VideoSource, start: float, end: float):
        scenes = self._scene_times(source, start, end)
        segs = []
        for s, e in scenes:
            gs, ge = start + float(s), min(start + float(e), end)
            if ge - gs >= self.min_seconds:
                segs.append(Segment(gs, ge))
        if segs:
            segs[0] = Segment(start, segs[0].end)     # snap to range bounds
            segs[-1] = Segment(segs[-1].start, end)
            return segs
        return [Segment(start, end)]
