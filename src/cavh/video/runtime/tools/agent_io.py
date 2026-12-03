"""Injected ``agent_io`` module and parent-side publish validation."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .omni_types import guess_mime

logger = logging.getLogger(__name__)

# Matches absolute filesystem paths that carry a filename extension, e.g.
# /data/videos/.../example.mp4 (optionally wrapped in quotes or
# followed by punctuation such as ": No such file").
_ABS_PATH_RE = re.compile(r"/(?:[\w./-]+/)+[\w.-]+\.[\w]+")

# Any absolute dir prefix under a common root, even without a file extension
# (tracebacks, cwd, "No such file or directory: '/.../a/b'").
_ABS_DIR_RE = re.compile(r"/(?:opt|tmp|home|root|data|mnt)(?:/[\w.\-+]+)+")


def _redact_paths(text: str) -> str:
    """Strip local absolute paths from a string before it reaches the model.

    Keeps exit codes, ffmpeg option names and other diagnostics intact; only
    the path token (e.g. ``-i /abs/path/x.mp4``) is replaced with ``<path>``.
    """
    if not text:
        return text
    return _ABS_PATH_RE.sub("<path>", text)


def _scrub_for_model(text: str) -> str:
    """Redact absolute paths (with or without a file extension) to ``<path>``."""
    if not text:
        return text
    text = _ABS_PATH_RE.sub("<path>", text)
    return _ABS_DIR_RE.sub("<path>", text)

MANIFEST_REL = ".agentool/agent_outputs.jsonl"

AGENT_IO_PROMPT_REFERENCE = """
agent_io functions:

publish_image(path: str) -> str
    # Publish one image file already saved at a relative sandbox path.

publish_video(path: str) -> str
    # Publish one video file already saved at a relative sandbox path.

publish_file(path: str) -> str
    # Publish file metadata only; this never shows image/video pixels.

All three functions accept exactly one argument: the relative path you saved, or
the artifact dict a helper returned (its "path" field is used). Save PIL images,
NumPy arrays, OpenCV frames or generated videos to a relative file path first. Do
not pass an in-memory object, title, list, caption or layout argument. Import
them with either `import agent_io` or `from agent_io import publish_image,
publish_video, publish_file`.
""".strip()

AGENT_IO_SOURCE = r'''\
"""Explicitly select evidence to return from the current Python tool call.

Publishing performs no network or host access.  It appends a small manifest
record which the parent harness validates after this process exits.
"""
from __future__ import annotations
import fcntl
import json
import os
import uuid

_MANIFEST = os.path.join(".agentool", "agent_outputs.jsonl")
__all__ = ["publish_image", "publish_video", "publish_file"]

def _coerce_path(path):
    """Accept a ToolResult artifact dict as well as a plain path.

    Every video helper returns artifacts as [{"path": ..., "bytes": ..., ...}], so
    `publish_image(result["artifacts"][0])` is the obvious thing to write and was
    failing with "expected str, bytes or os.PathLike object, not dict". Reading the
    "path" field is unambiguous, so accept it instead of wasting a turn on the error.
    """
    if isinstance(path, dict):
        inner = path.get("path")
        if inner is None:
            raise TypeError(
                "artifact dict has no 'path' field; pass the relative path you saved"
            )
        return inner
    return path

def _publish(path, kind):
    path = _coerce_path(path)
    os.makedirs(os.path.dirname(_MANIFEST), exist_ok=True)
    record = {
        "event_id": uuid.uuid4().hex,
        "action": "publish_" + kind,
        "path": os.fspath(path),
        "kind": kind,
    }
    with open(_MANIFEST, "a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return os.fspath(path)

def publish_image(path):
    """Publish one saved image. Accepts a relative path or a ToolResult artifact dict."""
    return _publish(path, "image")

def publish_video(path):
    """Publish one saved video. Accepts a relative path or a ToolResult artifact dict."""
    return _publish(path, "video")

def publish_file(path):
    """Publish metadata for one saved file. Media pixels are not shown."""
    return _publish(path, "file")
'''


def _safe_published_path(workdir: Path, raw_path: Any) -> tuple[Path | None, str | None]:
    try:
        raw = Path(os.fspath(raw_path))
    except Exception:
        return None, "path is not path-like"
    if raw.is_absolute():
        return None, "absolute paths are forbidden"
    try:
        root = workdir.resolve(strict=True)
        current = root
        for part in raw.parts:
            if part in ("", ".", ".."):
                return None, "path traversal is forbidden"
            current = current / part
            if current.is_symlink():
                return None, "symlink paths are forbidden"
        resolved = current.resolve(strict=True)
        if resolved != root and root not in resolved.parents:
            return None, "path escapes the cell workdir"
        if not resolved.is_file() or resolved.is_symlink():
            return None, "published path is not a regular file"
        return resolved, None
    except Exception as exc:
        return None, f"invalid path: {type(exc).__name__}: {exc}"


def _probe_video(path: Path) -> tuple[float | None, bool]:
    """Return ``(avg_fps, has_decodable_video)`` for ``path``.

    ``has_decodable_video`` is False when ffprobe reports no video stream at all,
    or a stream with zero frames.  The MP4 magic-byte check in
    :func:`_read_video_as_mp4` cannot catch that case: a container written by
    ``cv2.VideoWriter`` that received zero frames is a 258-byte shell that DOES
    carry a valid ``ftyp`` box, so it passed validation, went out as a base64
    video_url, and vLLM answered ``400 Could not open video stream`` -- which
    fails the whole sample with ``status=error`` and ``num_turns=0``, losing the
    trajectory even though the model itself was fine (its code had simply seeked
    past the end of a 512-frame overview and written 0 frames).

    ``nb_frames`` is absent in some containers even when frames exist, so it only
    counts as empty when explicitly "0"; the stream list being empty is decisive.
    """
    try:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,nb_frames",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        streams = json.loads(probe.stdout).get("streams") or []
    except Exception:
        # Probe itself failed (ffprobe missing, timeout, unparseable output). Do
        # not claim the video is broken on that basis -- fall back to the old
        # behaviour of letting it through with unknown fps.
        return None, True
    if not streams:
        return None, False
    stream = streams[0]
    if str(stream.get("nb_frames", "")).strip() == "0":
        return None, False
    fps = None
    try:
        numerator, denominator = str(stream.get("avg_frame_rate", "0/0")).split("/", 1)
        if float(denominator):
            value = float(numerator) / float(denominator)
            fps = round(value, 6) if value > 0 else None
    except Exception:
        fps = None
    return fps, True


def _read_video_as_mp4(
    path: Path,
    *,
    max_file_bytes: int,
) -> tuple[bytes, float | None, bool]:
    """Return server-safe MP4 bytes, encoded fps and normalization flag."""
    source_size = path.stat().st_size
    if source_size > max_file_bytes:
        raise ValueError(
            f"published video is {source_size} bytes; limit is {max_file_bytes}"
        )
    raw = path.read_bytes()
    is_mp4 = len(raw) >= 12 and raw[4:8] == b"ftyp"
    if is_mp4:
        fps, has_video = _probe_video(path)
        if not has_video:
            raise ValueError(
                "published video contains no decodable video stream "
                f"({source_size} bytes); re-export it with actual frames"
            )
        return raw, fps, False
    try:
        process = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-movflags",
                "frag_keyframe+empty_moov+faststart",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-c:a",
                "aac",
                "-f",
                "mp4",
                "-",
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is unavailable for video normalization") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("video normalization exceeded 120 seconds") from exc
    if process.returncode != 0 or not process.stdout:
        error = process.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"failed to normalize video to MP4: {_redact_paths(error)}")
    if len(process.stdout) > max_file_bytes:
        raise ValueError(
            f"normalized video is {len(process.stdout)} bytes; "
            f"limit is {max_file_bytes}"
        )
    # Probed on the ORIGINAL path, as before: the fps of interest is the source's.
    # ffmpeg above would normally already have failed on a frameless input, but check
    # anyway so both branches reject the same thing.
    fps, has_video = _probe_video(path)
    if not has_video:
        raise ValueError(
            "published video contains no decodable video stream "
            f"({source_size} bytes); re-export it with actual frames"
        )
    return process.stdout, fps, True


_FFMPEG_DECODE_THREADS = os.environ.get("VA_FF_DECODE_THREADS", "2")
_FFMPEG_ENCODE_THREADS = os.environ.get("VA_FF_ENCODE_THREADS", "2")
_FFMPEG_FILTER_THREADS = os.environ.get("VA_FF_FILTER_THREADS", "2")


_PUBLISH_LOCAL_PATH_ENV = "CAVH_PUBLISH_LOCAL_PATH"


def _publish_local_path() -> bool:
    """True only when the model server is declared to share this disk."""
    return (os.environ.get(_PUBLISH_LOCAL_PATH_ENV) or "").strip() in (
        "1", "true", "True", "yes",
    )


def _video_block(
    data: bytes,
    *,
    video_fps: float | None,
    local_path: Path | None = None,
) -> tuple[dict[str, Any], float | None, str]:
    """``video_url`` block: a ``file://`` path when the model server shares this
    disk (CAVH_PUBLISH_LOCAL_PATH=1, with the publish fps), else base64."""
    if local_path is not None and _publish_local_path():
        vu: dict[str, Any] = {"url": f"file://{local_path}"}
        if video_fps is not None:
            vu["fps"] = float(video_fps)
        return {"type": "video_url", "video_url": vu}, video_fps, "video_url(file://)"
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}}, None, "video_url"


def collect_published(
    workdir: Path,
    *,
    video_fps: float | None = None,
    max_images: int = 128,
    max_videos: int = 128,
    max_file_bytes: int = 192 * 1024 * 1024,
    # Kept at 2x max_file_bytes, as before, so one call can still publish a couple of
    # large blocks but cannot inline an unbounded pile of them.
    max_total_bytes: int = 384 * 1024 * 1024,
) -> tuple[list[dict], list[dict]]:
    """Return ``(trace, multimodal_blocks)`` and clear this call's manifest."""
    manifest = workdir / MANIFEST_REL
    if not manifest.exists():
        return [], []
    trace: list[dict] = []
    blocks: list[dict] = []
    try:
        if manifest.stat().st_size > 256 * 1024:
            return [
                {
                    "status": "rejected",
                    "reason": "publish manifest exceeds 256 KiB",
                }
            ], []
        records = manifest.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    finally:
        try:
            manifest.unlink()
        except OSError:
            pass

    images = videos = total = 0
    for line in records[:128]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            trace.append({"status": "rejected", "reason": f"invalid JSON: {exc}"})
            continue
        kind = record.get("kind")
        event = {
            "event_id": record.get("event_id"),
            "action": record.get("action"),
            "kind": kind,
            "path": str(record.get("path") or ""),
        }
        if kind not in {"image", "video", "file"}:
            event.update(status="rejected", reason="kind must be image/video/file")
            trace.append(event)
            continue
        path, reason = _safe_published_path(workdir, record.get("path"))
        if path is None:
            event.update(status="rejected", reason=reason)
            trace.append(event)
            continue
        encoded_fps = None
        normalized_to_mp4 = False
        if kind == "video":
            try:
                data, encoded_fps, normalized_to_mp4 = _read_video_as_mp4(
                    path,
                    max_file_bytes=max_file_bytes,
                )
            except Exception as exc:
                event.update(
                    status="rejected",
                    reason=f"{type(exc).__name__}: {exc}",
                )
                trace.append(event)
                continue
        else:
            data = path.read_bytes()
        if len(data) > max_file_bytes or total + len(data) > max_total_bytes:
            event.update(status="rejected", reason="publish byte limit exceeded")
            trace.append(event)
            continue
        if kind == "image" and images >= max_images:
            event.update(status="rejected", reason="image publish count exceeded")
            trace.append(event)
            continue
        if kind == "video" and videos >= max_videos:
            event.update(status="rejected", reason="video publish count exceeded")
            trace.append(event)
            continue
        mime = "video/mp4" if kind == "video" else guess_mime(path.name, data)
        if kind == "image" and not mime.startswith("image/"):
            event.update(status="rejected", reason=f"not an image: {mime}")
            trace.append(event)
            continue
        if kind == "video" and not mime.startswith("video/"):
            event.update(status="rejected", reason=f"not a video: {mime}")
            trace.append(event)
            continue
        total += len(data)
        images += int(kind == "image")
        videos += int(kind == "video")
        event.update(
            status="selected",
            path=path.relative_to(workdir).as_posix(),
            bytes=len(data),
            sha1=hashlib.sha1(data).hexdigest(),
            mime=mime,
        )
        if kind == "image":
            encoded = base64.b64encode(data).decode("ascii")
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                }
            )
        elif kind == "video":
            block, requested_fps, block_type = _video_block(
                data,
                video_fps=video_fps,
                local_path=path,
            )
            blocks.append(block)
            event.update(
                wire_block_type=block_type,
                encoded_fps=encoded_fps,
                requested_fps=requested_fps,
                normalized_to_mp4=normalized_to_mp4,
            )
        else:
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"[published file: {event['path']}, bytes={event['bytes']}, "
                        f"sha1={event['sha1']}]"
                    ),
                }
            )
        trace.append(event)
    return trace, blocks


PACKAGE_TRACE_REL = ".agentool/package_trace.jsonl"


def read_helper_errors(workdir: Path) -> list[str]:
    """Return ``ok:false`` helper failures from this call's package trace.

    Why this is needed: a failing helper returns ``{"ok": False, "error": {...}}``
    INSIDE the sandbox, so the model only learns about it if its own code happens
    to print ``result["error"]``.  It usually prints ``result["data"]`` instead and
    sees ``None`` — the error code, message and ``suggested_action`` are all lost.

    Example: the model keeps calling ``inspect_frame(clip_id="root")`` after
    ``split_clips`` deactivated ``root``; unless CLIP_NOT_ACTIVE and its
    "use list_clips()" hint are surfaced, it repeats the mistake.

    The trace is appended by the package wrapper (``package.py::_TRACE_SOURCE``),
    one JSON record per helper call, with ``package_function`` and
    ``result_summary``.  Reading it is cheap and additive — nothing else changes.
    """
    path = workdir / PACKAGE_TRACE_REL
    if not path.exists():
        return []
    out: list[str] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            summary = rec.get("result_summary")
            summary = summary if isinstance(summary, dict) else {}
            # Two independent failure signals, and the outer one is NOT enough:
            # the trace wrapper sets ``ok`` from "did the call raise?", so a helper
            # that returns ``{"ok": False, "error": {...}}`` normally — which is how
            # CLIP_NOT_ACTIVE and every other recoverable error arrives — is logged
            # with ``ok: true``.  The real verdict is inside ``result_summary``.
            raised = rec.get("ok") is False
            returned_error = summary.get("ok") is False
            if not (raised or returned_error):
                continue
            err = summary.get("error")
            err = err if isinstance(err, dict) else {}
            fn = rec.get("package_function") or rec.get("canonical_tool") or "helper"
            code = err.get("code") or ("INFRA_ERROR" if rec.get("infra_error") else "ERROR")
            msg = str(err.get("message") or "").strip()
            hint = str(err.get("suggested_action") or "").strip()
            line_out = f"{fn} -> {code}"
            if msg:
                line_out += f": {msg}"
            if hint:
                line_out += f"  (suggested: {hint})"
            out.append(line_out)
    except OSError:
        return []
    return out


def format_exec_text(
    data: dict,
    *,
    hidden_paths: set[str] | None = None,
    helper_errors: list[str] | None = None,
) -> str:
    hidden = hidden_paths or set()
    status = [f"exit {data.get('exit_code', '?')}"]
    if data.get("timed_out"):
        status.append(f"timed out after {data.get('duration_s', 0)}s")
    if data.get("truncated"):
        status.append("output truncated")
    parts = [f"({', '.join(status)})"]
    if data.get("stdout"):
        parts.append(str(data["stdout"]).rstrip())
    if data.get("stderr"):
        parts.extend(["[stderr]", str(data["stderr"]).rstrip()])
    # Helper-level failures the model would otherwise never see (see
    # read_helper_errors).  Before the file list, so a wrong clip_id is read
    # before the model reasons about artifacts that were never produced.
    if helper_errors:
        parts.append("[tool errors: " + " | ".join(helper_errors) + "]")
    files = [
        path
        for path in sorted((data.get("files") or {}).keys())
        if path not in hidden and not path.startswith(".agentool/")
    ]
    if files:
        parts.append(f"[files produced: {', '.join(files)}]")
    publish_trace = data.get("publish_trace") or []
    rejected = [item for item in publish_trace if item.get("status") == "rejected"]
    if rejected:
        parts.append(
            "[agent_io rejected: "
            + "; ".join(str(item.get("reason")) for item in rejected)
            + "]"
        )
    # Final safety net: scrub absolute host paths from EVERYTHING the model sees
    # (stdout/stderr/errors).
    return _scrub_for_model("\n".join(parts))
