"""Input video preparation and media transport.

``build_proxy`` re-encodes the user's video into the input format VideoPkg-2B
expects (2 fps, <= 2048 frames, width <= 896, no audio): the first user turn
shows the model this proxy, while every sandbox helper reads the ORIGINAL file (with its
audio track and native resolution).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path


class MediaError(RuntimeError):
    """The input video cannot be read or converted."""


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise MediaError(f"{binary} not found on PATH (install ffmpeg)")
    return path


def probe_video(path: str | Path) -> dict:
    """Duration / size / stream facts used in traces and for the proxy recipe."""
    _require("ffprobe")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,width,height,r_frame_rate,duration_ts,time_base,nb_frames"
         ":format=duration,size",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=300,
    )
    if out.returncode != 0:
        raise MediaError(f"ffprobe cannot read {path}: {out.stderr.strip()[:300]}")
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"{path} has no video stream")
    audio = any(s.get("codec_type") == "audio" for s in streams)
    return {
        "duration": _duration(video, data),
        "width": video.get("width"),
        "height": video.get("height"),
        "codec": video.get("codec_name"),
        "r_frame_rate": video.get("r_frame_rate"),
        "has_audio": audio,
        "bytes": int((data.get("format") or {}).get("size") or 0),
    }


def _duration(video: dict, data: dict) -> float:
    # Stream duration first, then container duration.
    if video.get("duration_ts") and video.get("time_base"):
        value = float(Fraction(video["time_base"]) * int(video["duration_ts"]))
        if math.isfinite(value) and value > 0:
            return value
    return float((data.get("format") or {}).get("duration") or 0)


def proxy_settings_key(settings: dict) -> str:
    keys = ("fps", "max_frames", "max_width", "crf")
    return "_".join(f"{k}{settings[k]}" for k in keys)


def build_proxy(source: str | Path, cache_dir: str | Path, settings: dict) -> Path:
    """Return the cached proxy for *source*, building it if needed.

    Cache key = sha1(realpath, size, mtime_ns) + recipe, so a replaced source or
    a different recipe never reuses a stale proxy.
    """
    _require("ffmpeg")
    src = Path(source).resolve(strict=True)
    st = src.stat()
    ident = hashlib.sha1(f"{src}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / f"{src.stem[:40]}.{ident}.{proxy_settings_key(settings)}.mp4"
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst

    fps_target = int(settings["fps"])
    max_frames = int(settings["max_frames"])
    max_width = int(settings["max_width"])
    crf = int(settings["crf"])
    threads = str(int(settings.get("threads", 2)))
    dur = probe_video(src)["duration"]
    if dur <= 0:
        raise MediaError(f"cannot determine the duration of {src}")
    fps = (Fraction(max_frames) / Fraction(str(dur))).limit_denominator(1000000) \
        if dur > max_frames / fps_target else Fraction(fps_target)
    vf = (f"fps={fps.numerator}/{fps.denominator}:start_time=0:round=near"
          f",scale='trunc(min({max_width},iw)/2)*2':-2")
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
           "-threads", threads, "-i", str(src),
           "-map", "0:v:0", "-an", "-map_metadata", "-1",
           "-filter_threads", threads, "-vf", vf,
           "-frames:v", str(max_frames), "-vsync", "0",
           "-c:v", "libx264", "-threads", threads, "-bf", "0",
           "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-video_track_timescale", "1000000", "-movflags", "+faststart",
           str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    if proc.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg failed to build the proxy: {proc.stderr.strip()[-400:]}")
    os.replace(tmp, dst)
    return dst


def media_url(path: str | Path, transport: str, mime: str | None = None) -> str:
    """``file://`` URL or ``data:`` URI for a local media file."""
    p = Path(path).resolve()
    if transport == "file":
        return f"file://{p}"
    if transport == "base64":
        mime = mime or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
    raise ValueError(f"unknown media transport {transport!r} (use 'file' or 'base64')")


def video_block(path: str | Path, transport: str) -> dict:
    """The first-turn video content block."""
    return {"type": "video_url", "video_url": {"url": media_url(path, transport, "video/mp4")}}


def decode_data_uri(uri: str) -> tuple[str, bytes]:
    head, _, payload = uri.partition(",")
    mime = head[5:].split(";", 1)[0] if head.startswith("data:") else "application/octet-stream"
    return mime, base64.b64decode(payload)


def extension_for(mime: str) -> str:
    return {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
            "image/gif": ".gif", "video/mp4": ".mp4"}.get(mime, mimetypes.guess_extension(mime) or ".bin")
