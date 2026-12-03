"""Thin subprocess wrappers around ffmpeg / ffprobe (stateless)."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image


class FFmpegError(RuntimeError):
    pass


@dataclass
class VideoMeta:
    duration: float
    fps: float
    nframes: int
    width: int
    height: int


_FFMPEG_TIMEOUT = int(os.environ.get("VA_FFMPEG_TIMEOUT", "600"))


def _run(cmd: list[str]) -> bytes:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=_FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        raise FFmpegError(f"command timed out after {_FFMPEG_TIMEOUT}s: {' '.join(cmd[:8])}") from e
    if proc.returncode != 0:
        raise FFmpegError(
            f"command failed ({proc.returncode}): {' '.join(cmd[:8])} ...\n"
            f"{proc.stderr.decode('utf-8', 'replace')[-800:]}"
        )
    return proc.stdout


def probe(path: str | Path) -> VideoMeta:
    out = _run(["ffprobe", "-v", "error", "-print_format", "json",
                "-show_streams", "-show_format", str(path)])
    data = json.loads(out.decode("utf-8", "replace"))
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise FFmpegError(f"no video stream in {path}")
    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            num, den = v.get(key, "0/0").split("/")
            if float(den) and float(num):
                fps = float(num) / float(den)
                break
        except (ValueError, ZeroDivisionError):
            continue
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0.0)
    nb = v.get("nb_frames")
    nframes = int(nb) if nb and str(nb).isdigit() else (int(round(duration * fps)) if fps else 0)
    return VideoMeta(duration=duration, fps=fps, nframes=nframes,
                     width=int(v.get("width", 0)), height=int(v.get("height", 0)))


def has_audio(path: str | Path) -> bool:
    out = _run(["ffprobe", "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index", "-print_format", "json", str(path)])
    try:
        return bool(json.loads(out.decode("utf-8", "replace")).get("streams"))
    except Exception:
        return False


def extract_frame(path: str | Path, time: float) -> Image.Image:
    out = _run(["ffmpeg", "-nostdin", "-ss", f"{max(0.0, time):.3f}", "-i", str(path),
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
    if not out:
        raise FFmpegError(f"no frame decoded at t={time} from {path}")
    return Image.open(BytesIO(out)).convert("RGB")


def segment_mp4(path: str | Path, start: float, end: float, *, fps: float | None = None,
                max_width: int | None = None, max_height: int | None = None,
                crf: int | None = None) -> bytes:
    """Encode ``[start, end)`` to an mp4 (optional fps sampling and size cap)."""
    if end <= start:
        raise FFmpegError(f"invalid segment range [{start}, {end})")
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if max_width and max_height:
        vf.append(
            f"scale='min({max_width},iw)':'min({max_height},ih)':"
            "force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
    elif max_width:
        vf.append(f"scale='min({max_width},iw)':-2")
    cmd = ["ffmpeg", "-nostdin", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-an", "-movflags", "frag_keyframe+empty_moov+faststart", "-f", "mp4",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast"]
    if crf is not None:
        cmd += ["-crf", str(int(crf))]
    cmd += ["-"]
    return _run(cmd)


def extract_audio_wav(path: str | Path, start: float, end: float, *, sr: int = 16000) -> bytes:
    return _run(["ffmpeg", "-nostdin", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
                 "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", "-"])


