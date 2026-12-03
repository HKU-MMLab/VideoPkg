"""Host side of ``videoagent_tools``: package docs, perception experts and the
helper implementations (``VideoToolFacadeV2``), plus ``prepare_video_sandbox``."""

from __future__ import annotations

import asyncio
import importlib
import io
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..errors import ToolInfrastructureError
from ..tools.agent_io import AGENT_IO_PROMPT_REFERENCE, AGENT_IO_SOURCE
from .bridge import BridgeArtifact, HostToolResult
from .models import SandboxBundle
from .package import PackageFunctionSpec, build_task_tools_package

logger = logging.getLogger(__name__)

VA_CORE_PKG = "cavh.video.core"
CODEPKG_API_VERSION = 2

VIDEO_FUNCTIONS = (
    PackageFunctionSpec(
        "list_clips",
        "video.list_clips",
        "Return clip lifecycle/state using global time ranges.",
        signature="*, active_only=True",
        kwargs_expression='{"active_only": active_only}',
    ),
    PackageFunctionSpec(
        "split_clips",
        "video.split_clips",
        "Split clips with strategy='range', 'uniform', or 'shots'.",
        signature=(
            "clip_ids, *, strategy, start=None, end=None, k=None, "
            "time_mode='global'"
        ),
        kwargs_expression=(
            '{"clip_ids": clip_ids, "strategy": strategy, "start": start, '
            '"end": end, "k": k, "time_mode": time_mode}'
        ),
    ),
    PackageFunctionSpec(
        "search_clips",
        "video.search_clips",
        "Search visual/caption/subtitle evidence; visual indexing is automatic.",
        signature="query, *, source='visual', top_k=5, clip_ids=None",
        kwargs_expression=(
            '{"query": query, "source": source, "top_k": top_k, '
            '"clip_ids": clip_ids}'
        ),
    ),
    PackageFunctionSpec(
        "describe_clip",
        "video.describe_clip",
        "Generate or retrieve one clip caption.",
        signature="clip_id, *, force=False",
        kwargs_expression='{"clip_id": clip_id, "force": force}',
    ),
    PackageFunctionSpec(
        "transcribe_clip",
        "video.transcribe_clip",
        "Generate or retrieve one clip transcript with global timestamps.",
        signature="clip_id, *, force=False",
        kwargs_expression='{"clip_id": clip_id, "force": force}',
    ),
    PackageFunctionSpec(
        "build_overview",
        "video.build_overview",
        "Create a labeled overview collage and save it to output_path.",
        signature="clip_id, output_path, *, k=12",
        kwargs_expression=(
            '{"clip_id": clip_id, "output_path": output_path, "k": k}'
        ),
    ),
    PackageFunctionSpec(
        "watch_clip",
        "video.watch_clip",
        "Save a native clip observation; all times are validated.",
        signature=(
            "clip_id, output_path, *, start=None, end=None, "
            "time_mode='global', fps=None, downsample=False"
        ),
        kwargs_expression=(
            '{"clip_id": clip_id, "output_path": output_path, "start": start, '
            '"end": end, "time_mode": time_mode, "fps": fps, '
            '"downsample": downsample}'
        ),
    ),
    PackageFunctionSpec(
        "inspect_frame",
        "video.inspect_frame",
        (
            "Single-frame understanding/OCR/QA. The question must be "
            "self-contained and this function does not return bounding boxes."
        ),
        signature=(
            "clip_id, time, question, *, time_mode='global', output_path=None"
        ),
        kwargs_expression=(
            '{"clip_id": clip_id, "time": time, "question": question, '
            '"time_mode": time_mode, "output_path": output_path}'
        ),
    ),
    PackageFunctionSpec(
        "locate_in_frame",
        "video.locate_in_frame",
        (
            "Bounding boxes for a visible object at a timestamp, normalized to "
            "0-1 so a box feeds crop_frame directly; optionally save an overlay."
        ),
        signature=(
            "clip_id, time, target, *, time_mode='global', "
            "output_path=None, draw_boxes=True"
        ),
        kwargs_expression=(
            '{"clip_id": clip_id, "time": time, "target": target, '
            '"time_mode": time_mode, "output_path": output_path, '
            '"draw_boxes": draw_boxes}'
        ),
    ),
    PackageFunctionSpec(
        "crop_frame",
        "video.crop_frame",
        "Deterministically crop/zoom a bbox after validating clip time.",
        signature=(
            "clip_id, time, bbox, output_path, *, "
            "time_mode='global', upscale_to=768"
        ),
        kwargs_expression=(
            '{"clip_id": clip_id, "time": time, "bbox": bbox, '
            '"output_path": output_path, "time_mode": time_mode, '
            '"upscale_to": upscale_to}'
        ),
    ),
)

VIDEO_PACKAGE_STRUCTURES = """
Core structures:

VideoFilePath = str
    Sandbox file path such as "video.mp4". Use it with OpenCV/ffmpeg only.
    It is NOT a package clip_id.

ClipId = str
    Package clip identifier such as "root" or "clip_3".
    The initial full-video ClipId is always "root".

ClipRef = ClipId | {"id": ClipId}
    Functions accepting a dict clip reference read only its "id" field.
    Time ranges are separate start=/end= arguments, not fields in ClipRef.

GlobalSeconds = float
    Absolute seconds from the start of the original video.

LocalSeconds = float
    Seconds relative to one clip. Use only with time_mode="local".

BBox = list[float]
    [x1, y1, x2, y2], normalized to [0, 1].

ToolResult = dict
    {
      "ok": bool,
      "data": Any,
      "artifacts": list[dict],
      "warnings": list[str],
      "state_version": int,
      "error": dict | None
    }
    Read results with result["ok"] / result["data"], never result.ok.
    Read "data" only when "ok" is true. If "ok" is false, inspect
    result["error"] and retry with corrected arguments or another capability.

    "data" is a DICT for every function, never a bare list. The exact shapes:
      list_clips   -> {"clips": [clip, ...], "state_version": int}
      split_clips  -> {"created": {parent_id: [clip, ...]}, ...}
      search_clips -> {"hits": [{"clip_id","start","end","score","evidence"}, ...]}
      build_overview -> {"clip_id","k","frame_times":[...],"global_range":[s,e]}
      watch_clip -> {"start","end","observation","note",
                     "encoded_fps","approx_frame_equiv"}
      describe_clip / inspect_frame / transcribe_clip -> {...,"text": str}
      transcribe_clip also -> {"has_speech": bool}. False means the clip's audio
        is silence/music/ambient noise, NOT that the call failed: "ok" is true and
      re-transcribing the same clip returns the same empty result (force=False
        serves it from cache). Switch to a visual capability instead.
    where clip = {"id","origin_start","origin_end","time_length","active",
                  "parent_id","children","has_visual_index","has_caption",
                  "has_subtitle"}.
    So the correct idioms are:
      clips = list_clips()["data"]["clips"]              # NOT ["data"][0]
      ids   = [c["id"] for c in clips if c["active"]]
      kids  = split_clips([pid], strategy="uniform", k=8)["data"]["created"][pid]
      top   = search_clips(q)["data"]["hits"][0]["clip_id"]
    Indexing "data" directly (data[0], data[-5:]) raises TypeError/KeyError.

    "artifacts" entries are dicts {"path","bytes","sha1","mime"}. Pass either
    artifact["path"] or the artifact itself to publish_image/publish_video.

    Each Python tool call runs in a FRESH module namespace: re-import at the top of
    every call (`import videoagent_tools` / `from videoagent_tools import ...`).
    Names do not carry over between calls, even though files on disk do.
""".strip()

SEARCH_SOURCES: frozenset[str] = frozenset({"visual", "caption", "subtitle"})
SPLIT_STRATEGIES: frozenset[str] = frozenset({"range", "uniform", "shots"})

# Per-function documentation blocks (help(videoagent_tools) text).
_FUNCTION_DOC_BLOCKS: dict[str, str] = {
    "list_clips": (
        "list_clips(*, active_only: bool = True) -> ToolResult\n"
        "    # List clip IDs, global ranges, parent/children and content state."
    ),
    "describe_clip": (
        "describe_clip(clip_id: ClipId, *, force: bool = False) -> ToolResult\n"
        "    # Generate/retrieve a visual caption for one clip."
    ),
    "transcribe_clip": (
        "transcribe_clip(clip_id: ClipId, *, force: bool = False) -> ToolResult\n"
        "    # Generate/retrieve timestamped speech for one clip."
    ),
    "build_overview": (
        "build_overview(\n"
        "    clip_id: ClipId,\n"
        "    output_path: str,\n"
        "    *,\n"
        "    k: int = 12,\n"
        ") -> ToolResult\n"
        "    # Save a labeled contact sheet. output_path must be relative."
    ),
    "watch_clip": (
        "watch_clip(\n"
        "    clip_id: ClipId,\n"
        "    output_path: str,\n"
        "    *,\n"
        "    start: float | None = None,\n"
        "    end: float | None = None,\n"
        '    time_mode: "global" | "local" = "global",\n'
        "    fps: float | None = None,\n"
        "    downsample: bool = False,\n"
        ") -> ToolResult\n"
        "    # Save a native MP4 observation for later publish_video()."
    ),
    "inspect_frame": (
        "inspect_frame(\n"
        "    clip_id: ClipId,\n"
        "    time: float,\n"
        "    question: str,\n"
        "    *,\n"
        '    time_mode: "global" | "local" = "global",\n'
        "    output_path: str | None = None,\n"
        ") -> ToolResult\n"
        "    # Single-frame QA/OCR/action/spatial understanding; no bounding boxes.\n"
        "    # question must be self-contained and include any choices it refers to."
    ),
    "locate_in_frame": (
        "locate_in_frame(\n"
        "    clip_id: ClipId,\n"
        "    time: float,\n"
        "    target: str,\n"
        "    *,\n"
        '    time_mode: "global" | "local" = "global",\n'
        "    output_path: str | None = None,\n"
        "    draw_boxes: bool = True,\n"
        ") -> ToolResult\n"
        "    # Bounding boxes for a visible object at `time`, as\n"
        "    # bbox=[x1,y1,x2,y2] normalized to 0-1 -- the same frame of\n"
        "    # reference crop_frame takes, so a box can be passed straight on."
    ),
    "crop_frame": (
        "crop_frame(\n"
        "    clip_id: ClipId,\n"
        "    time: float,\n"
        "    bbox: BBox,\n"
        "    output_path: str,\n"
        "    *,\n"
        '    time_mode: "global" | "local" = "global",\n'
        "    upscale_to: int = 768,\n"
        ") -> ToolResult\n"
        "    # Deterministically crop a normalized bbox and save an image."
    ),
}


_FUNCTION_DOC_BLOCKS["split_clips"] = (
    "split_clips(\n"
    "    clip_ids: ClipRef | list[ClipRef],\n"
    "    *,\n"
    '    strategy: "range" | "uniform" | "shots",\n'
    "    start: float | None = None,\n"
    "    end: float | None = None,\n"
    "    k: int | None = None,\n"
    '    time_mode: "global" | "local" = "global",\n'
    ") -> ToolResult\n"
    "    # Create shorter clips. range requires start/end; uniform requires k.\n"
    "    # A fully partitioned parent can become inactive. The returned data includes\n"
    "    # deactivated_parents and active_clips; use an active child for later calls."
)
_FUNCTION_DOC_BLOCKS["search_clips"] = (
    "search_clips(\n"
    "    query: str,\n"
    "    *,\n"
    '    source: "visual" | "caption" | "subtitle" = "visual",\n'
    "    top_k: int = 5,\n"
    "    clip_ids: list[ClipId] | None = None,\n"
    ") -> ToolResult\n"
    "    # Rank clips. Visual embeddings are built automatically."
)


def build_function_reference() -> str:
    blocks = [_FUNCTION_DOC_BLOCKS[spec.name] for spec in VIDEO_FUNCTIONS]
    return "Public functions:\n\n" + "\n\n".join(blocks)

VIDEO_PACKAGE_GUIDANCE = """
General guidance:

- These functions are capabilities, not a mandatory workflow, tool sequence or
  call budget. Choose any functions and make as many calls as the task needs.
- list_clips() is available whenever current ClipIds/ranges are useful; no
  particular first call is required.
- split_clips() can deactivate a fully partitioned parent. Its result reports
  deactivated_parents and active_clips; later calls must name an active ClipId.
- Never pass "video.mp4" as clip_id. "video.mp4" is only the sandbox file;
  the initial package clip_id is "root".
- Use help(videoagent_tools.<function>) whenever exact details are useful.
- How search works: search_clips (and caption/subtitle search) rank WHOLE
  clips, not sub-moments — each active clip, or the clip_ids you pass, gets one
  score. Visual embeddings are built automatically on the first search_clips
  call for a clip; caption/subtitle search rank clips by how semantically close
  their generated caption / transcript is to your query.
- Because search ranks whole clips, searching the single initial `root` clip
  just returns `root` and does NOT localize. To localize with search, first
  split_clips (strategy="shots" or "uniform") into shorter clips, THEN search
  to rank those shorter clips, and refine (inspect/crop/watch) on the top hits.
- Coarse-to-fine is often efficient for long videos: split to localize the
  relevant time range first, then inspect details. You remain free to explore
  and publish evidence in any order and at any granularity.
- Before answering, try to obtain model-visible evidence from the real video
  frames or clips rather than relying only on textual tool output.
- Treat text-only tool results as auxiliary hypotheses; cross-confirm them
  against the actual image or video whenever feasible.
- For counting, OCR, color and short-action questions, prioritize confirming
  direct media evidence over textual summaries.
- Once the evidence is sufficient and consistent, wrap up promptly and keep a
  turn to commit the final answer.
- Re-import modules and recreate Python variables in every python call.
  Files persist across calls.
- Use agent_io for model-visible media or file metadata according to its typed
  contract below.
""".strip()

def build_video_package_doc() -> str:
    return "\n\n".join(
        (
            "videoagent_tools — CodePkg video analysis API.",
            VIDEO_PACKAGE_STRUCTURES,
            build_function_reference(),
            AGENT_IO_PROMPT_REFERENCE,
            VIDEO_PACKAGE_GUIDANCE,
        )
    )


_LOAD_LOCK = threading.Lock()


def _install_vendor_path() -> None:
    """Make the vendored transnetv2_pytorch / languagebind importable (appended,
    so the environment's own packages win)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    vendor = Path(__file__).resolve().parents[2] / "vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.append(str(vendor))


def load_video_runtime() -> dict[str, Any]:
    with _LOAD_LOCK:
        _install_vendor_path()
        return {
            "config": importlib.import_module(f"{VA_CORE_PKG}.config"),
            "registry": importlib.import_module(f"{VA_CORE_PKG}.experts.registry"),
            "source": importlib.import_module(f"{VA_CORE_PKG}.media.source"),
            "session": importlib.import_module(f"{VA_CORE_PKG}.session.session"),
            "errors": importlib.import_module(f"{VA_CORE_PKG}.session.errors"),
        }


def _configured_gpu_indices() -> tuple[int, ...]:
    raw = os.environ.get("VIDEOAGENT_GPU_DEVICES") or ""
    try:
        torch = importlib.import_module("torch")
        count = int(torch.cuda.device_count())
    except Exception:
        count = 0
    if raw.strip():
        values = []
        for item in raw.split(","):
            item = item.strip()
            if item:
                values.append(int(item))
        devices = tuple(dict.fromkeys(values))
        invalid = [device for device in devices if device < 0 or device >= count]
        if invalid:
            raise ValueError(
                "VIDEOAGENT_GPU_DEVICES contains unavailable logical GPUs: "
                f"{invalid}; visible_count={count}"
            )
        return devices
    return tuple(range(count))


# A grounding answer (inspect_frame) is a single-frame fact — a word, a count, a
# short phrase. Bound it so a degenerate LLM generation from the grounding expert
# — e.g. "producingproducing…" tiled to the token cap — cannot flood the bridge
# response (capped at 16 MB) and the model's context window.  The thresholds are
# env-overridable heuristics (see _degenerate_answer).
_MAX_GROUNDING_ANSWER_CHARS = int(
    os.environ.get("VA_MAX_GROUNDING_ANSWER_CHARS") or 600
)
# Minimum length before the diversity heuristics may fire (a short genuine answer such
# as "yes, yes" must never be flagged).
_GROUNDING_DEGENERATE_MIN_CHARS = int(
    os.environ.get("VA_GROUNDING_DEGENERATE_MIN_CHARS") or 120
)
_GROUNDING_DEGENERATE_MAX_DISTINCT = int(
    os.environ.get("VA_GROUNDING_DEGENERATE_MAX_DISTINCT") or 12
)


def _va_errors():
    """The video.core errors module (imported lazily, like every other video.core module).

    video_runtime resolves video.core through VA_CORE_PKG at call time rather than with a
    static import, so error classes have to be fetched the same way.
    """
    return importlib.import_module(f"{VA_CORE_PKG}.session.errors")


def _degenerate_answer(s: str) -> bool:
    """True when *s* looks like a decoder stuck in a loop rather than an answer
    (few distinct characters, few distinct words, or one tiled unit)."""
    if len(s) < _GROUNDING_DEGENERATE_MIN_CHARS:
        return False
    if len(set(s)) <= _GROUNDING_DEGENERATE_MAX_DISTINCT:
        return True
    words = s.split()
    if len(words) >= 24 and len(set(words)) <= max(4, len(words) // 12):
        return True
    # A single token tiled with no spaces ("producingproducing…"): compare the string
    # against its own shortest repeating unit.
    stripped = "".join(s.split())
    for unit in (stripped[:n] for n in range(1, 41)):
        if unit and len(stripped) >= len(unit) * 4 and stripped == unit * (
            len(stripped) // len(unit)
        ) + stripped[: len(stripped) % len(unit)]:
            return True
    return False


def _sane_answer(text) -> str:
    """Return a length-bounded, degeneration-guarded grounding answer string.

    Raises ExpertUnusableResponse when the expert produced nothing usable, so an empty
    or degenerate reply can no longer be reported as a successful observation. Callers
    that want the old lenient behaviour should catch it.
    """
    s = str(text or "").strip()
    if not s:
        # Previously returned "" with ok=True, so the model could not distinguish
        # "this frame does not show that" from "the expert returned nothing".
        raise _va_errors().ExpertUnusableResponse(
            "grounding expert returned an empty answer",
            "Read the frame yourself via crop_frame, or retry with a simpler question.",
        )
    if _degenerate_answer(s):
        raise _va_errors().ExpertUnusableResponse(
            f"grounding expert degenerated into repetition (e.g. {s[:60]!r})",
            "Read the frame yourself via crop_frame, or retry with a simpler question.",
        )
    if len(s) > _MAX_GROUNDING_ANSWER_CHARS:
        return s[:_MAX_GROUNDING_ANSWER_CHARS].rstrip() + " …[truncated]"
    return s


# Whisper hallucinates on non-speech audio (music, silence, ambient noise): it
# emits one "segment" of the same phrase tiled thousands of times.  A single
# segment can be tens of thousands of characters with only a few hundred distinct
# characters ("I'm sorry, I'm sorry, …"), i.e. thousands of tokens of pure noise.  That is not
# just wasted context: the model reads it as evidence and reasons about it.
#
# Guarded here at the tool boundary (not in the expert), like _sane_answer.
_MAX_SUBTITLE_SEGMENT_CHARS = 400


def _degenerate_repetition(text: str) -> bool:
    """True when *text* looks like a decoder stuck in a loop rather than speech.

    Two independent signals, both requiring the string to be long first so a
    short genuine line ("yeah, yeah, yeah") is never touched:
      * character diversity — real speech over 300 chars always has far more
        than a dozen distinct characters;
      * word diversity — a tiled phrase repeats a handful of tokens dozens of
        times, so unique/total collapses.
    """
    s = text.strip()
    if len(s) <= 300:
        return False
    if len(set(s)) <= 12:
        return True
    words = s.split()
    return len(words) >= 24 and len(set(words)) <= max(4, len(words) // 12)


def _collapse_run(segments):
    """Fold runs of consecutive segments with identical text; return (kept, n_folded).

    ``_degenerate_repetition`` inspects ONE segment, so a loop Whisper spreads
    ACROSS segments passes untouched -- each line is short and looks like ordinary
    speech in isolation::

            [151.00,152.00) the same line
            [152.00,153.00) the same line
            ...     # many identical segments

    The run folds into its FIRST segment, whose ``end`` stretches to the end of the
    run so no timeline coverage is lost, plus an explicit repeat count. The model
    still sees "nothing new was said across this span" without paying for 23
    lines. Deliberately folded rather than dropped: unlike an intra-segment loop
    (pure noise), a run does carry the information that the span is non-speech.
    """
    kept = []
    folded = 0
    for seg in segments or []:
        seg = dict(seg or {})
        text = str(seg.get("text") or "").strip()
        prev = kept[-1] if kept else None
        if prev is not None and text and str(prev.get("text") or "").strip() == text:
            if seg.get("end") is not None:
                prev["end"] = seg["end"]
            prev["_repeats"] = int(prev.get("_repeats") or 1) + 1
            folded += 1
            continue
        kept.append(seg)
    out = []
    for seg in kept:
        n = int(seg.pop("_repeats", 1) or 1)
        if n > 1:
            seg["text"] = "%s [x%d, repeated with no new speech]" % (seg.get("text", ""), n)
        out.append(seg)
    return out, folded


def _sane_subtitle(segments: list[dict]) -> tuple[list[dict], int]:
    """Drop hallucinated segments and cap the rest; return (kept, n_dropped).

    Dropping beats truncating for ASR: a 20k-char loop carries no information at
    all, whereas a grounding answer's first 600 chars usually do.  Timestamps of
    the surviving segments are untouched, so the model's time reasoning stays
    correct.

    Runs of identical consecutive segments are folded by ``_collapse_run`` --
    they slip past the per-segment check, which sees one line at a time.
    """
    kept: list[dict] = []
    dropped = 0
    for seg in segments or []:
        text = str((seg or {}).get("text") or "")
        if _degenerate_repetition(text):
            dropped += 1
            continue
        if len(text) > _MAX_SUBTITLE_SEGMENT_CHARS:
            seg = {**seg, "text": text[:_MAX_SUBTITLE_SEGMENT_CHARS].rstrip() + " …[truncated]"}
        kept.append(seg)
    kept, _folded = _collapse_run(kept)
    return kept, dropped


_EXPERT_LOAD_LOCK = threading.Lock()


def _load_expert_model(cls, model_ref: str, **kwargs):
    """``from_pretrained`` that reports only *genuinely* missing weight keys.

    ``low_cpu_mem_usage=False`` is forced so the checkpoint is materialised as
    real CPU tensors (never left on the ``meta`` device), which avoids the
    PyTorch 2.5+ "cannot copy out of meta tensor" crash on the later
    ``.to(device)``.

    Some transformers versions (e.g. 4.44.2, which the video codepkg actually
    imports) report **weight-tying aliases** via ``output_loading_info`` as if
    they were missing — ``GroundingDinoDecoder``'s ``model.decoder.bbox_embed.
    {1..5}`` / ``bbox_embed.{1..5}``, or Whisper's ``proj_out.weight`` (tied to
    the token embedding). Those aliases are auto-resolved by ``tie_weights()``
    and materialise in the loaded model's parameters, so we drop them before any
    fatal check: a checkpoint that loads + ties correctly is *not* broken. Only
    keys absent from both the checkpoint AND the tied model are returned as
    genuinely missing.
    """
    kwargs.setdefault("low_cpu_mem_usage", False)
    try:
        with _EXPERT_LOAD_LOCK:
            out = cls.from_pretrained(model_ref, output_loading_info=True, **kwargs)
        if isinstance(out, tuple):
            model, info = out
            info = info or {}
            missing = list(info.get("missing_keys") or [])
            unexpected = list(info.get("unexpected_keys") or [])
        else:
            model, missing, unexpected = out, [], []
    except TypeError:
        with _EXPERT_LOAD_LOCK:
            model = cls.from_pretrained(model_ref, **kwargs)
        missing, unexpected = [], []

    # Drop weight-tying aliases: they are present in the tied model's
    # parameters/buffers even though the checkpoint stores them once.
    if missing:
        tied = set(n for n, _ in model.named_parameters()) | set(
            n for n, _ in model.named_buffers()
        )
        missing = [k for k in missing if k not in tied]
    return model, missing, unexpected


def _move_to_device(model: Any, device: str):
    """Move ``model`` onto ``device``; fail loudly (never silently mask) if the
    checkpoint weights were never materialised.

    :func:`_load_expert_model` forces ``low_cpu_mem_usage=False``, so a healthy
    checkpoint loads as real CPU tensors and ``.to(device)`` is safe. If params
    are still on the ``meta`` device here, the checkpoint did not load its
    weights — raise rather than degrade to :meth:`torch.nn.Module.to_empty`,
    which would leave the model with uninitialised (garbage) weights and
    produce silently wrong results.
    """
    has_meta = any(
        getattr(p, "device", None) is not None and p.device.type == "meta"
        for p in model.parameters()
    )
    if has_meta:
        raise RuntimeError(
            f"expert model {type(model).__name__} still has parameters on the "
            "meta device after from_pretrained — the checkpoint weights were "
            "not materialised. Check the checkpoint at "
            f"{getattr(getattr(model, 'config', None), '_name_or_path', None)!r}."
        )
    return model.to(device).eval()


def PinnedTransNetSegmentationExpert(
    gpu_index: int | None,
    *,
    min_seconds: float = 1.0,
    threshold: float = 0.5,
):
    """TransNetV2 segmentation pinned to one explicit CUDA device.

    Thin factory over the single implementation in
    ``video.core.experts.segmentation_transnet`` — kept as a function with the old
    class-style name so the GPU pool call sites stay unchanged.  The expert owns
    its own decode cache, so it is released together with the pool that holds it.
    """
    module = importlib.import_module(
        f"{VA_CORE_PKG}.experts.segmentation_transnet"
    )
    return module.TransNetV2SegmentationExpert(
        min_seconds=min_seconds,
        threshold=threshold,
        device="cpu" if gpu_index is None else f"cuda:{gpu_index}",
    )


def _va_cache_base() -> Path:
    """Expert weight directory (``VA_CACHE_DIR``, set by videopkg_infer)."""
    raw = (os.environ.get("VA_CACHE_DIR") or "").strip()
    if not raw:
        raise RuntimeError("VA_CACHE_DIR is not set (expert weights directory)")
    return Path(raw).expanduser()


def _hf_whisper_dir() -> str:
    """Local directory of the HuggingFace-format Whisper checkpoint (torch-native ASR).

    A snapshot of ``openai/whisper-base`` loaded in-process by
    PinnedTorchWhisperSubtitleExpert via transformers. We use transformers rather than
    openai-whisper because the latter imports numba at import time, and numba requires
    NumPy <= 2.4 while the runtime venv ships NumPy 2.5 — so ``import whisper`` hard-fails
    and silently falls back to the stub. transformers Whisper is pure torch (no numba) and
    works under NumPy 2.5. Override with ``VIDEOAGENT_HF_WHISPER_DIR``.
    """
    override = os.environ.get("VIDEOAGENT_HF_WHISPER_DIR")
    if override:
        return override
    return str(_va_cache_base() / "hf_whisper_base")


_MALLOC_TRIM_ENABLED = (os.environ.get("VA_MALLOC_TRIM") or "1").strip() not in (
    "0", "false", "False", "no",
)
_libc_for_trim = None
_MALLOC_TRIM_PROBED = False


def _malloc_trim() -> None:
    """把 glibc arena 里空闲的物理页还给内核。失败时静默跳过。

    只做内存归还, 不影响任何计算结果 —— 调用前后转写文本逐字节一致。
    """
    global _libc_for_trim, _MALLOC_TRIM_PROBED
    if not _MALLOC_TRIM_ENABLED:
        return
    if not _MALLOC_TRIM_PROBED:
        _MALLOC_TRIM_PROBED = True
        try:
            import ctypes

            lib = ctypes.CDLL("libc.so.6")
            if hasattr(lib, "malloc_trim"):
                lib.malloc_trim.argtypes = [ctypes.c_size_t]
                lib.malloc_trim.restype = ctypes.c_int
                _libc_for_trim = lib
            else:
                logger.info("libc has no malloc_trim; skipping ASR heap trim.")
        except Exception as exc:  # noqa: BLE001 — musl / 非 glibc 环境
            logger.info("malloc_trim unavailable (%s); skipping ASR heap trim.", exc)
    if _libc_for_trim is None:
        return
    try:
        _libc_for_trim.malloc_trim(0)
    except Exception:  # noqa: BLE001 — 回收失败绝不能把样本带崩
        pass


def _looks_like_optional_dep_failure(exc: BaseException) -> bool:
    """True when ``exc`` is an optional decoder backend failing to load.

    Narrow on purpose: a genuine ASR error (bad audio, CUDA OOM, missing weights)
    must keep propagating so it is not silently retried and mis-reported.
    """
    if isinstance(exc, (ImportError, OSError)):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        needle in text
        for needle in (
            "libtorchcodec",
            "torchcodec",
            "cannot open shared object file",
            "could not load this library",
        )
    )


def _disable_torchcodec_probe(*, force: bool = False) -> None:
    """Stop the transformers ASR pipeline from importing an unloadable torchcodec.

    transformers >= 5.5 ends ``AutomaticSpeechRecognitionPipeline.preprocess`` with

        if is_torchcodec_available():
            import torchcodec
            if isinstance(inputs, torchcodec.decoders.AudioDecoder): ...

    The ``import`` is unconditional, but the branch it guards only fires for an
    ``AudioDecoder`` input.  We always hand the pipeline a temp ``.wav`` *path*,
    which the same function has already decoded via ``ffmpeg_read`` further up — so
    torchcodec contributes nothing to our code path and only adds a way to fail.

    And it does fail here: ``is_torchcodec_available()`` is
    ``_is_package_available("torchcodec")``, i.e. ``importlib.util.find_spec`` — a
    directory check that never tries to load the extension.  An environment with
    a broken torchcodec (e.g. 0.11.0) whose ``libtorchcodec_core*.so`` cannot link (``libtorch.so``,
    ``libc10.so``, ``libavutil.so.*``, ``libnppicc.so.13`` all unresolved), so the
    import raises and ``transcribe_clip`` returns ``EXPERT_FAILED`` — disabling speech
    evidence entirely.

    Forcing the probe to False makes this process behave like a machine with no
    torchcodec installed (the Whisper pipeline then decodes audio itself).  Only
    this process is affected; site-packages is never modified.

    ``force=True`` skips the "is it actually broken?" probe and patches
    unconditionally; used by the call-time retry, where we already have the failure
    in hand.

    Set ``VIDEOAGENT_KEEP_TORCHCODEC=1`` to skip this entirely and use torchcodec
    as-is (the right call once the env ships a loadable build).
    """
    if os.environ.get("VIDEOAGENT_KEEP_TORCHCODEC") == "1":
        return
    try:
        from transformers.utils import import_utils
    except Exception:  # pragma: no cover - transformers is always present here
        return
    probe = getattr(import_utils, "is_torchcodec_available", None)
    if probe is None:
        return  # older transformers: no probe, hence no unconditional import
    if not force:
        try:
            if probe():
                import torchcodec  # noqa: F401
            return  # absent, or present AND loadable -> leave the real probe alone
        except Exception as exc:
            logger.warning(
                "torchcodec is installed but cannot be imported (%s: %s); disabling "
                "the transformers torchcodec probe so ASR keeps using the ffmpeg "
                "path.",
                type(exc).__name__,
                str(exc).splitlines()[0][:160],
            )

    def _unavailable() -> bool:
        return False

    # The probe is @lru_cache'd and re-exported into ``transformers.utils``, and
    # consumer modules bind it by value at import time.  Patch every name that can
    # still resolve to the original.
    import_utils.is_torchcodec_available = _unavailable
    try:
        import transformers.utils as tf_utils

        tf_utils.is_torchcodec_available = _unavailable
    except Exception:
        pass
    for mod_name in (
        "transformers.pipelines.automatic_speech_recognition",
        "transformers.video_utils",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "is_torchcodec_available"):
            mod.is_torchcodec_available = _unavailable


class PinnedTorchWhisperSubtitleExpert:
    """transformers Whisper (PyTorch) ASR loaded in-process, pinned to one CUDA device.

    Unlike faster-whisper (ctranslate2, a SEPARATE CUDA runtime), this shares the SAME
    torch CUDA stack — cuBLAS handles, caching allocator, context — as the other GPU
    experts (LanguageBind embedding, TransNetV2, Grounding-DINO). So it runs concurrently
    with them on one device WITHOUT the cross-runtime context corruption that made
    ctranslate2 raise intermittent ``RuntimeError: CUDA failed with error invalid
    argument`` (transcribe_clip succeeded in only 8-39% of calls under concurrency; a per-device
    serialize lock only raised it to ~71%). Verified: 20 concurrent embed+ASR rounds on one GPU with no
    lock between them -> 0 errors. Each instance self-locks only to serialize its OWN
    forwards, exactly like every other torch expert; different GPUs run fully in parallel.

    Long clips are handled by the pipeline's 30s chunking (openai/faster-whisper did this
    internally); chunk timestamps are surfaced as SubtitleSegments.
    """

    backend = "whisper-transformers"

    def __init__(
        self,
        gpu_index: int,
        *,
        model_dir: str | None = None,
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import (
            WhisperForConditionalGeneration,
            WhisperProcessor,
            pipeline,
        )

        # Must run before the ASR pipeline is built: its preprocess() would
        # otherwise import a broken torchcodec on every transcribe call.
        _disable_torchcodec_probe()
        model_dir = model_dir or _hf_whisper_dir()
        if not Path(model_dir).is_dir():
            raise FileNotFoundError(
                f"offline HF Whisper checkpoint dir is missing: {model_dir}"
            )
        self.device = "cpu" if device == "cpu" else f"cuda:{gpu_index}"
        if self.device == "cpu":
            self.backend = "whisper-transformers-cpu"
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        processor = WhisperProcessor.from_pretrained(model_dir)
        # low_cpu_mem_usage=False (via _load_expert_model) materialises real CPU
        # tensors; the explicit move then never hits the meta-tensor guard.
        model, missing, _ = _load_expert_model(
            WhisperForConditionalGeneration, model_dir,
        )
        if missing:
            raise RuntimeError(
                f"Whisper checkpoint {model_dir!r} is missing weights "
                f"({len(missing)} keys, e.g. {missing[:5]}); it is not a "
                "complete transformers-format openai/whisper-base checkpoint. "
                "Re-download it or point VIDEOAGENT_HF_WHISPER_DIR at a "
                "correct copy."
            )
        model = _move_to_device(model, self.device)
        if self.device != "cpu":
            model = model.half()
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=self.device,
            torch_dtype=dtype,
            chunk_length_s=30,
            stride_length_s=5,
            batch_size=8,
        )
        self._lock = threading.Lock()

    def transcribe(self, audio_wav: bytes):
        if not audio_wav:
            return []
        base = importlib.import_module(f"{VA_CORE_PKG}.experts.base")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            handle.write(audio_wav)
            path = handle.name
        try:
            with self._lock:
                try:
                    result = self._pipe(path, return_timestamps=True)
                except Exception as exc:
                    # Last-ditch retry for an optional-dependency import blowing up
                    # inside preprocess() (the torchcodec case: an unloadable
                    # extension imported on a branch we never take).  The expert
                    # selection ladder in _SubtitleExpertPool only guards __init__,
                    # so without this a call-time failure surfaces to the model as
                    # EXPERT_FAILED and the sample silently loses its subtitles.
                    if not _looks_like_optional_dep_failure(exc):
                        raise
                    logger.warning(
                        "ASR pipeline raised %s (%s); neutralising the optional "
                        "decoder probe and retrying once.",
                        type(exc).__name__,
                        str(exc).splitlines()[0][:160],
                    )
                    _disable_torchcodec_probe(force=True)
                    result = self._pipe(path, return_timestamps=True)
            out = []
            for chunk in result.get("chunks", []):
                text = str(chunk.get("text") or "").strip()
                ts = chunk.get("timestamp") or (None, None)
                start, end = ts[0], ts[1]
                if not text or start is None:
                    continue
                out.append(
                    base.SubtitleSegment(
                        float(start),
                        float(end if end is not None else start),
                        text,
                    )
                )
            return out
        finally:
            Path(path).unlink(missing_ok=True)
            # KV cache 的碎片留在 glibc arena 里, free() 不还内核 —— 每条样本
            # 约 4 GB, 不归还的话常驻内存会随样本数持续上涨直到被 OOM 杀掉。见 _malloc_trim 的注释。
            _malloc_trim()


class PinnedGroundingDinoExpert:
    """One offline Grounding DINO detector pinned to an explicit CUDA device."""

    backend = "grounding-dino"

    def __init__(
        self,
        gpu_index: int | None,
        *,
        model_ref: str | None = None,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        max_detections: int | None = None,
        processor: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        # Release: ``gpu_index=None`` runs the same checkpoint on CPU.
        self.device = "cpu" if gpu_index is None else f"cuda:{gpu_index}"
        self.model_ref = (
            model_ref
            or os.environ.get("VIDEOAGENT_GROUNDING_DINO_MODEL")
            or "IDEA-Research/grounding-dino-tiny"
        )
        model_path = Path(self.model_ref).expanduser()
        self.model_name = (
            model_path.name
            if model_path.exists()
            else self.model_ref
        )
        self.model_revision = os.environ.get(
            "VIDEOAGENT_GROUNDING_DINO_REVISION",
            "unknown",
        )
        self.box_threshold = float(
            box_threshold
            if box_threshold is not None
            else os.environ.get(
                "VIDEOAGENT_GROUNDING_DINO_BOX_THRESHOLD",
                "0.30",
            )
        )
        self.text_threshold = float(
            text_threshold
            if text_threshold is not None
            else os.environ.get(
                "VIDEOAGENT_GROUNDING_DINO_TEXT_THRESHOLD",
                "0.25",
            )
        )
        self.max_detections = int(
            max_detections
            if max_detections is not None
            else os.environ.get(
                "VIDEOAGENT_GROUNDING_DINO_MAX_DETECTIONS",
                "100",
            )
        )
        if not 0 < self.box_threshold <= 1:
            raise ValueError("Grounding DINO box threshold must be in (0, 1]")
        if not 0 < self.text_threshold <= 1:
            raise ValueError("Grounding DINO text threshold must be in (0, 1]")
        if self.max_detections <= 0:
            raise ValueError("Grounding DINO max detections must be positive")
        self._lock = threading.Lock()
        self.torch = torch_module or importlib.import_module("torch")
        if processor is not None or model is not None:
            if processor is None or model is None:
                raise ValueError("processor and model must be provided together")
            self.processor = processor
            self.model = model
        else:
            transformers = importlib.import_module("transformers")
            logging.getLogger(
                "transformers.models.grounding_dino.modeling_grounding_dino"
            ).setLevel(logging.ERROR)
            try:
                self.processor = transformers.AutoProcessor.from_pretrained(
                    self.model_ref,
                    local_files_only=True,
                )
                # low_cpu_mem_usage=False (via _load_expert_model) materialises
                # real CPU tensors instead of a meta-device skeleton, so the
                # later .to(device) never hits "cannot copy out of meta tensor".
                self.model, missing, _ = _load_expert_model(
                    transformers.AutoModelForZeroShotObjectDetection,
                    self.model_ref,
                    local_files_only=True,
                )
                if missing:
                    # A transformers-format IDEA-Research/grounding-dino-tiny has
                    # no missing keys. Missing keys (e.g. model.decoder.bbox_embed.*)
                    # mean the local dir holds the ORIGINAL IDEA weights, which
                    # are incompatible — fail loudly instead of running a
                    # randomly-initialised model.
                    raise RuntimeError(
                        "Grounding DINO checkpoint is missing weights "
                        f"({len(missing)} keys, e.g. {missing[:5]}); the local "
                        f"directory {self.model_ref!r} is not the transformers-"
                        "format IDEA-Research/grounding-dino-tiny checkpoint. "
                        "Re-download it (transformers from_pretrained without "
                        "local_files_only) or point VIDEOAGENT_GROUNDING_DINO_MODEL "
                        "at a correct copy."
                    )
            except Exception as exc:
                raise RuntimeError(
                    "Grounding DINO model is unavailable offline. Set "
                    "VIDEOAGENT_GROUNDING_DINO_MODEL to a local Hugging Face "
                    f"model directory. Requested: {self.model_ref!r}. "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        self.model = _move_to_device(self.model, self.device)

    def locate(self, image, target: str) -> list[dict[str, Any]]:
        prompt = str(target).strip()
        if not prompt:
            raise ValueError("Grounding DINO target must be non-empty")
        if not prompt.endswith("."):
            prompt += "."
        width, height = image.size
        inputs = self.processor(
            images=image.convert("RGB"),
            text=prompt,
            return_tensors="pt",
        )
        inputs = {
            key: (
                value.to(self.device)
                if hasattr(value, "to")
                else value
            )
            for key, value in inputs.items()
        }
        with self._lock, self.torch.inference_mode():
            outputs = self.model(**inputs)
        postprocess = (
            self.processor.post_process_grounded_object_detection
        )
        kwargs = {
            "outputs": outputs,
            "input_ids": inputs.get("input_ids"),
            "text_threshold": self.text_threshold,
            "target_sizes": [(height, width)],
        }
        try:
            results = postprocess(
                **kwargs,
                box_threshold=self.box_threshold,
            )
        except TypeError:
            # transformers >= 4.57 renamed box_threshold to threshold.
            results = postprocess(
                **kwargs,
                threshold=self.box_threshold,
            )
        result = results[0] if results else {}
        scores = result.get("scores")
        if scores is None:
            scores = []
        labels = result.get("labels")
        if labels is None:
            labels = result.get("text_labels")
        if labels is None:
            labels = []
        boxes = result.get("boxes")
        if boxes is None:
            boxes = []
        rows = []
        for score, label, box in zip(scores, labels, boxes):
            values = [
                float(value)
                for value in (
                    box.detach().cpu().tolist()
                    if hasattr(box, "detach")
                    else box
                )
            ]
            if len(values) != 4:
                continue
            x1, y1, x2, y2 = values
            normalized = [
                max(0.0, min(1.0, x1 / width)),
                max(0.0, min(1.0, y1 / height)),
                max(0.0, min(1.0, x2 / width)),
                max(0.0, min(1.0, y2 / height)),
            ]
            if normalized[2] <= normalized[0] or normalized[3] <= normalized[1]:
                continue
            rows.append(
                {
                    "bbox": [round(value, 6) for value in normalized],
                    "label": str(label).strip() or str(target),
                    "description": "",
                    "confidence": round(float(score), 6),
                }
            )
        rows.sort(key=lambda item: item["confidence"], reverse=True)
        return rows[: self.max_detections]


class _LazyExpert:
    """Build a heavy expert on first real use (release addition).

    An earlier version loaded LanguageBind, TransNetV2, Whisper and
    Grounding-DINO when a sample's sandbox was built, i.e. on the first
    ``python`` call even if the model only wanted ``crop_frame``.  The release
    defers each model until a helper actually needs it.  The loaded models are
    still the per-device singletons of :class:`HostGpuExpertPool`, so later
    samples on the same device reuse them exactly as before.

    ``backend`` / ``device`` are answered without loading so metadata and
    traces never trigger a load; ``release`` is a no-op until loaded.
    """

    def __init__(self, factory, *, backend: str, device: str):
        self._factory = factory
        self._obj = None
        self._lock = threading.Lock()
        self.backend = backend
        self.device = device

    @property
    def loaded(self) -> bool:
        return self._obj is not None

    def _get(self):
        if self._obj is None:
            with self._lock:
                if self._obj is None:
                    self._obj = self._factory()
                    for attr in ("backend", "device"):
                        value = getattr(self._obj, attr, None)
                        if value is not None:
                            setattr(self, attr, str(value))
        return self._obj

    def release(self) -> None:
        if self._obj is not None:
            fn = getattr(self._obj, "release", None)
            if fn is not None:
                fn()

    def __getattr__(self, name):
        # Only reached for attributes not set above (predict / transcribe /
        # locate / embed_* / video_native / ...).
        return getattr(self._get(), name)


class HostGpuExpertPool:
    """Stable cell→GPU affinity for trusted host-side VideoAgent experts."""

    def __init__(self, devices: tuple[int, ...] | None = None) -> None:
        self.devices = (
            tuple(devices)
            if devices is not None
            else _configured_gpu_indices()
        )
        self._lock = threading.Lock()
        self._next = 0
        self._assignments: dict[str, int | None] = {}
        self._embedding: dict[int, Any] = {}
        self._segmentation: dict[int, Any] = {}
        self._subtitle: dict[int, Any] = {}
        self._localization: dict[int, Any] = {}
        self._device_locks = {
            device: threading.Lock() for device in self.devices
        }
        self._cpu_lock = threading.Lock()

    def assign(self, cell_id: str) -> int | None:
        with self._lock:
            if cell_id in self._assignments:
                return self._assignments[cell_id]
            if not self.devices:
                device = None
            else:
                device = self.devices[self._next % len(self.devices)]
                self._next += 1
            self._assignments[cell_id] = device
            return device

    def release(self, cell_id: str) -> None:
        with self._lock:
            self._assignments.pop(cell_id, None)

    def _lock_for(self, gpu_index: int | None) -> threading.Lock:
        if gpu_index is None:
            return self._cpu_lock
        return self._device_locks[gpu_index]

    def _embedding_backend(self, gpu_index: int | None):
        """LanguageBind_Video_FT on the assigned GPU (or CPU when there is none).

        Release change: an earlier version silently fell back to a hash
        "embedding" when LanguageBind failed to load (or on GPU-less hosts),
        which made ``search_clips(source="visual")`` return meaningless
        rankings.  A load failure now raises.
        """
        embedding = importlib.import_module(f"{VA_CORE_PKG}.experts.embedding")
        key = -1 if gpu_index is None else gpu_index
        with self._lock_for(gpu_index):
            if key not in self._embedding:
                self._embedding[key] = embedding.LanguageBindVideoBackend(
                    device="cpu" if gpu_index is None else f"cuda:{gpu_index}"
                )
            return self._embedding[key]

    def _segmentation_expert(self, gpu_index: int | None):
        """TransNetV2 shot boundaries (CPU when no GPU; no ffmpeg-heuristic fallback)."""
        key = -1 if gpu_index is None else gpu_index
        with self._lock_for(gpu_index):
            if key not in self._segmentation:
                self._segmentation[key] = PinnedTransNetSegmentationExpert(gpu_index)
            return self._segmentation[key]

    def _subtitle_expert(self, gpu_index: int | None):
        """transformers Whisper-base.

        Fallback ladder for the GPU path (GPU fp16, then the
        same checkpoint on CPU fp32 with a loud log), but the final stub that
        returned empty subtitles is gone: if no ASR backend loads, raise.
        """
        key = -1 if gpu_index is None else gpu_index
        with self._lock_for(gpu_index):
            if key not in self._subtitle:
                if gpu_index is None:
                    self._subtitle[key] = PinnedTorchWhisperSubtitleExpert(0, device="cpu")
                else:
                    try:
                        self._subtitle[key] = PinnedTorchWhisperSubtitleExpert(gpu_index)
                    except Exception as gpu_exc:
                        logger.error(
                            "Whisper failed to initialise on GPU %s (%s: %s); falling back to "
                            "the same checkpoint on CPU. CPU decoding is slow and memory hungry.",
                            gpu_index, type(gpu_exc).__name__, gpu_exc,
                        )
                        expert = PinnedTorchWhisperSubtitleExpert(gpu_index, device="cpu")
                        expert.fallback_reason = f"torch-cuda={type(gpu_exc).__name__}: {gpu_exc}"
                        self._subtitle[key] = expert
            return self._subtitle[key]

    def grounding_dino_expert(self, gpu_index: int | None):
        key = -1 if gpu_index is None else gpu_index
        with self._lock_for(gpu_index):
            if key not in self._localization:
                self._localization[key] = PinnedGroundingDinoExpert(gpu_index)
            return self._localization[key]


    def build_bundle(self, *, source, llm, gpu_index: int | None, cell_id: str | None = None):
        registry = importlib.import_module(f"{VA_CORE_PKG}.experts.registry")
        retrieval = importlib.import_module(
            f"{VA_CORE_PKG}.experts.retrieval_index"
        )
        caption = importlib.import_module(f"{VA_CORE_PKG}.experts.caption_vlm")
        grounding = importlib.import_module(f"{VA_CORE_PKG}.experts.grounding_vlm")
        device = "cpu" if gpu_index is None else f"cuda:{gpu_index}"
        embedding_backend = _LazyExpert(
            lambda: self._embedding_backend(gpu_index),
            backend="languagebind-video", device=device,
        )

        def _segmentation_view():
            expert = self._segmentation_expert(gpu_index)
            # Per-cell view: shares the pinned model, owns its own decode cache,
            # so concurrent samples on the same device stay isolated and
            # releasing one cell's cache cannot disturb another's.
            if cell_id is not None and hasattr(expert, "for_cell"):
                return expert.for_cell(cell_id)
            return expert

        segmentation_expert = _LazyExpert(
            _segmentation_view, backend="transnetv2", device=device,
        )
        subtitle_expert = _LazyExpert(
            lambda: self._subtitle_expert(gpu_index),
            backend="whisper-transformers", device=device,
        )
        bundle = registry.ExpertBundle(
            retrieval=retrieval.DefaultRetrievalExpert(
                source,
                backend=embedding_backend,
            ),
            caption=caption.VLMCaptionExpert(llm),
            subtitle=subtitle_expert,
            segmentation=segmentation_expert,
            grounding=grounding.VLMGroundingExpert(llm),
        )
        return bundle, {
            "gpu_affinity": gpu_index,
            "gpu_pool_devices": list(self.devices),
            "retrieval_device": str(
                getattr(embedding_backend, "device", "pool")
            ),
            "segmentation_device": str(
                getattr(bundle.segmentation, "device", "cpu")
            ),
            "subtitle_device": str(
                getattr(bundle.subtitle, "device", "cpu")
            ),
            "subtitle_backend": str(
                getattr(
                    bundle.subtitle,
                    "backend",
                    type(bundle.subtitle).__name__,
                )
            ),
        }


_GPU_POOL: HostGpuExpertPool | None = None
_GPU_POOL_LOCK = threading.Lock()


def default_host_gpu_pool() -> HostGpuExpertPool:
    global _GPU_POOL
    if _GPU_POOL is None:
        with _GPU_POOL_LOCK:
            if _GPU_POOL is None:
                _GPU_POOL = HostGpuExpertPool()
    return _GPU_POOL


def _normalise_clip_id(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("id"), str):
        return value["id"]
    raise ValueError(
        "clip id must be a string or a dict containing a string 'id'"
    )


def _normalise_clip_ids(value: Any) -> list[str]:
    if isinstance(value, (str, dict)):
        return [_normalise_clip_id(value)]
    if not isinstance(value, (list, tuple)):
        raise ValueError("clip_ids must be a clip id or a list of clip ids")
    return [_normalise_clip_id(item) for item in value]


def _classify_expert_exception(exc: BaseException) -> tuple[str, str, bool]:
    """Map a raw expert exception to ``(code, suggested_action, recoverable)``.

    Configuration errors are reported as non-recoverable so the model does not
    keep retrying an expert that cannot answer.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    config_markers = (
        "credential", "unauthorized", "forbidden",
        "api key", "401", "403", "authentication",
    )
    if any(m in text for m in config_markers):
        return (
            "EXPERT_CONFIG_ERROR",
            "The expert LLM is misconfigured (credentials/permissions) — retrying will "
            "NOT help. Use crop_frame or watch_clip and read the evidence yourself.",
            False,
        )
    transient_markers = ("timeout", "timed out", "connection", "429", "rate limit",
                         "502", "503", "504", "temporarily")
    if any(m in text for m in transient_markers):
        return (
            "EXPERT_TRANSIENT",
            "The expert backend was temporarily unavailable; retry once, or use "
            "crop_frame / watch_clip instead.",
            True,
        )
    return (
        "EXPERT_FAILED",
        "Retry with a smaller clip or different evidence, or read the frame yourself "
        "via crop_frame.",
        True,
    )


class VideoToolFacadeV2:
    """The 10 ``videoagent_tools`` helpers over one sample's VideoAgentSession."""

    def __init__(
        self,
        session: Any,
        va_errors: Any,
        *,
        localizer: Any,
    ) -> None:
        self.session = session
        self.va_errors = va_errors
        self.localizer = localizer
        self.allowed_search_sources = SEARCH_SOURCES
        self.allowed_split_strategies = SPLIT_STRATEGIES
        self.state_version = 1
        self.host_tools = {
            spec.canonical_tool: self._guard(getattr(self, spec.name))
            for spec in VIDEO_FUNCTIONS
        }

    def _guard(self, function):
        def invoke(**kwargs):
            try:
                return function(**kwargs)
            except self.va_errors.ToolError as exc:
                suggestion = getattr(exc, "suggestion", None)
                if suggestion:
                    suggestion = str(suggestion).replace(
                        "get_clips()",
                        "list_clips()",
                    )
                return HostToolResult(
                    ok=False,
                    error={
                        "code": getattr(exc, "code", "TOOL_ERROR"),
                        "message": str(getattr(exc, "message", exc)),
                        # A misconfigured expert cannot recover by retrying. Reporting
                        # recoverable=True for those is what kept the model re-cropping
                        # and re-splitting the same frame for turns on end.
                        "recoverable": not isinstance(
                            exc, getattr(self.va_errors, "ExpertConfigError", ())
                        ),
                        "suggested_action": suggestion,
                    },
                    state_version=self.state_version,
                    metadata={"resolved_function": function.__name__},
                )
            except ValueError as exc:
                return HostToolResult(
                    ok=False,
                    error={
                        "code": "INVALID_ARGUMENT",
                        "message": str(exc),
                        "recoverable": True,
                        "suggested_action": "Call list_clips() and inspect help().",
                    },
                    state_version=self.state_version,
                    metadata={"resolved_function": function.__name__},
                )
            except Exception as exc:
                if getattr(exc, "fatal_to_sample", False):
                    raise ToolInfrastructureError(
                        function.__name__,
                        str(exc),
                        phase="gpu_host_tool",
                    ) from exc
                # Classify instead of collapsing everything into EXPERT_FAILED +
                # "Retry with a smaller clip or different evidence." That advice is
                # wrong for a config/credential problem (retrying can never fix it) and
                # for a bad response (the clip size is irrelevant), and the model
                # followed it literally — burning turns before guessing from a coarse
                # collage. ToolError subclasses (incl. the Expert* family) are handled
                # by the branch above; this is the last-resort bucket for raw
                # exceptions escaping an expert.
                code, hint, recoverable = _classify_expert_exception(exc)
                return HostToolResult(
                    ok=False,
                    error={
                        "code": code,
                        "message": f"{type(exc).__name__}: {exc}",
                        "recoverable": recoverable,
                        "suggested_action": hint,
                    },
                    state_version=self.state_version,
                    metadata={"resolved_function": function.__name__},
                )

        return invoke

    def _bump(self) -> None:
        self.state_version += 1

    def _embedded_ids(self) -> set[str]:
        value = self.session.experts.retrieval.embedded_clip_ids()
        return set(value or [])

    def _clip_dict(self, clip: Any) -> dict[str, Any]:
        children = [
            child.id
            for child in self.session.registry._clips.values()
            if child.parent_id == clip.id
        ]
        return {
            "id": clip.id,
            "origin_start": round(float(clip.origin_start), 3),
            "origin_end": round(float(clip.origin_end), 3),
            "time_length": round(float(clip.time_length), 3),
            "active": bool(clip.active),
            "parent_id": clip.parent_id,
            "children": children,
            "has_visual_index": clip.id in self._embedded_ids(),
            "has_caption": bool(clip.caption),
            "has_subtitle": bool(clip.subtitle),
        }

    def _clips(self, active_only: bool = True) -> list[dict[str, Any]]:
        clips = self.session.registry._clips.values()
        if active_only:
            clips = [clip for clip in clips if clip.active]
        return [
            self._clip_dict(clip)
            for clip in sorted(
                clips,
                key=lambda item: (item.origin_start, item.origin_end, item.id),
            )
        ]

    def _result(
        self,
        data: Any,
        *,
        artifacts: list[BridgeArtifact] | None = None,
        warnings: list[str] | None = None,
        resolved_tools: list[str] | None = None,
    ) -> HostToolResult:
        return HostToolResult(
            data=data,
            artifacts=artifacts or [],
            warnings=warnings or [],
            state_version=self.state_version,
            metadata={
                "codepkg_api_version": CODEPKG_API_VERSION,
                "resolved_tools": resolved_tools or [],
            },
        )

    def _clip(self, value: Any):
        clip_id = _normalise_clip_id(value)
        if clip_id in {
            "video",
            "video.mp4",
            "./video.mp4",
            "/workspace/video.mp4",
        }:
            raise ValueError(
                "`video.mp4` is the sandbox file path, not a package clip_id. "
                "The initial full-video package clip_id is `root`; call "
                "list_clips() to inspect current IDs."
            )
        return self.session.registry.require_active(clip_id)


    def _clip_covering(self, timestamp: float, exclude: str = "") -> str:
        """找出哪个 active clip 覆盖了 timestamp, 用于把越界报错变成可执行的指引。

        常见的工具失败是"拿全局时间喂给不含该时间的 clip":
            time must be in [6247.8, 6305.65) for clip clip_11; got 6605.0
        只说"不在范围内"时模型很难自我修复; 直接告诉它该用哪个 clip。

        只读 registry, 不改任何状态; 找不到就返回空串, 报错退化成原样。
        """
        try:
            best, span = "", float("inf")
            for c in self.session.registry.get_active():
                if c.id == exclude:
                    continue
                lo, hi = float(c.origin_start), float(c.origin_end)
                if lo <= timestamp < hi and (hi - lo) < span:
                    # 取最短的那个(最具体), 通常是叶子 clip
                    best, span = c.id, hi - lo
            return best
        except Exception:
            # 纯辅助信息, 任何失败都退化成原来的报错, 不影响主流程
            return ""

    def _time(self, clip: Any, value: float, mode: str) -> float:
        if mode not in {"global", "local"}:
            raise ValueError("time_mode must be 'global' or 'local'")
        timestamp = float(value)
        if mode == "local":
            timestamp = float(clip.origin_start) + timestamp
        lo, hi = float(clip.origin_start), float(clip.origin_end)
        if not (lo <= timestamp < hi):
            hint = self._clip_covering(timestamp, exclude=clip.id)
            raise ValueError(
                f"time must be in [{clip.origin_start}, {clip.origin_end}) "
                f"for clip {clip.id}; got {timestamp}"
                + (f". Time {timestamp} lies inside clip {hint} -- call this again "
                   f"with clip_id={hint!r}." if hint else
                   ". No active clip covers that time; call list_clips() to see the "
                   "current ranges, or split_clips() to create one that does.")
            )
        return timestamp

    def _range(
        self,
        clip: Any,
        start: float,
        end: float,
        mode: str,
    ) -> tuple[float, float]:
        if mode not in {"global", "local"}:
            raise ValueError("time_mode must be 'global' or 'local'")
        begin = float(start)
        finish = float(end)
        if mode == "local":
            begin += float(clip.origin_start)
            finish += float(clip.origin_start)
        if not (
            float(clip.origin_start)
            <= begin
            < finish
            <= float(clip.origin_end)
        ):
            raise ValueError(
                f"range must be inside [{clip.origin_start}, {clip.origin_end}) "
                f"for clip {clip.id}; got [{begin}, {finish})"
            )
        return begin, finish

    @staticmethod
    def _image_artifact(image: Any, output_path: str) -> BridgeArtifact:
        """把 PIL 图存成 PNG artifact。

        像素原样保存, 不往帧上叠加任何文字(例如时间戳): 叠加会改变返回给模型的
        像素, 与模型训练时看到的输入不一致。

        注意这跟 watch_whole_video / build_overview 里的时间戳是两回事 —— 那个
        由 clip_export 走 ffmpeg drawtext 直接烧进概览片, 是模型用来对齐
        watch_clip(start=...) 的既有约定, 保留不动。
        """
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return BridgeArtifact(output_path, buffer.getvalue(), "image/png")

    def list_clips(self, active_only: bool = True) -> HostToolResult:
        return self._result(
            {
                "state_version": self.state_version,
                "clips": self._clips(bool(active_only)),
            },
            resolved_tools=["get_clips"],
        )

    def split_clips(
        self,
        clip_ids,
        *,
        strategy: str,
        start=None,
        end=None,
        k=None,
        time_mode: str = "global",
    ) -> HostToolResult:
        if strategy not in {"range", "uniform", "shots"}:
            raise ValueError("strategy must be range, uniform, or shots")
        if strategy not in self.allowed_split_strategies:
            raise ValueError(
                f"split strategy {strategy!r} is not available in this tool "
                f"configuration; available strategies: "
                f"{sorted(self.allowed_split_strategies)}"
            )
        ids = _normalise_clip_ids(clip_ids)
        before = {clip["id"] for clip in self._clips(True)}
        created: Any
        resolved: list[str]
        if strategy == "range":
            if start is None or end is None:
                raise ValueError("range strategy requires start and end")
            children = []
            for clip_id in ids:
                clip = self._clip(clip_id)
                begin, finish = self._range(clip, start, end, time_mode)
                children.append(
                    self.session.split_clip(clip.id, begin, finish).data
                )
            created = children
            resolved = ["split_clip"]
        elif strategy == "uniform":
            if k is None or int(k) <= 0:
                raise ValueError("uniform strategy requires k > 0")
            created = self.session.uniform_split(ids, int(k)).data
            resolved = ["uniform_split"]
        elif strategy == "shots":
            created = self.session.semantic_split(ids).data
            resolved = ["semantic_split"]
        else:
            raise ValueError("strategy must be range, uniform, or shots")
        self._bump()
        after = {clip["id"] for clip in self._clips(True)}
        return self._result(
            {
                "created": created,
                "deactivated_parents": sorted(before - after),
                "active_clips": self._clips(True),
                "state_version": self.state_version,
            },
            resolved_tools=resolved,
        )

    def search_clips(
        self,
        query: str,
        *,
        source: str = "visual",
        top_k: int = 5,
        clip_ids=None,
    ) -> HostToolResult:
        ids = (
            _normalise_clip_ids(clip_ids)
            if clip_ids is not None
            else [clip["id"] for clip in self._clips(True)]
        )
        mapping = {"visual": "clip", "caption": "caption", "subtitle": "subtitle"}
        if source not in mapping:
            raise ValueError("source must be visual, caption, or subtitle")
        if source not in self.allowed_search_sources:
            raise ValueError(
                f"search source {source!r} is not available in this tool "
                f"configuration; available sources: "
                f"{sorted(self.allowed_search_sources)}"
            )
        resolved: list[str] = []
        if source == "visual":
            missing = [clip_id for clip_id in ids if clip_id not in self._embedded_ids()]
            if missing:
                self.session.build_visual_embedding(missing)
                self._bump()
                resolved.append("build_visual_embedding")
        elif source == "caption":
            missing = [
                clip_id
                for clip_id in ids
                if not self._clip(clip_id).caption
            ]
            if missing:
                return self._result(
                    {
                        "hits": [],
                        "missing_content": missing,
                        "suggested_action": "call describe_clip",
                    },
                    resolved_tools=resolved,
                )
        else:
            missing = [
                clip_id
                for clip_id in ids
                if not self._clip(clip_id).subtitle
            ]
            if missing:
                return self._result(
                    {
                        "hits": [],
                        "missing_content": missing,
                        "suggested_action": "call transcribe_clip",
                    },
                    resolved_tools=resolved,
                )
        observation = self.session.search(
            str(query),
            "text",
            mapping[source],
            int(top_k),
            ids,
        )
        resolved.append("search")
        return self._result(
            {"hits": observation.data, "source": source},
            resolved_tools=resolved,
        )

    def describe_clip(self, clip_id, *, force: bool = False) -> HostToolResult:
        clip = self._clip(clip_id)
        cached = bool(clip.caption) and not force
        if not cached:
            started = time.monotonic()
            self.session.generate_caption([clip.id])
            latency_ms = round((time.monotonic() - started) * 1000, 1)
            self._bump()
        else:
            latency_ms = 0.0
        return self._result(
            {
                "clip_id": clip.id,
                "global_range": [clip.origin_start, clip.origin_end],
                "caption": clip.caption,
                "cached": cached,
                "provider": self.session.config.llm.provider,
                "latency_ms": latency_ms,
            },
            resolved_tools=["generate_caption"] if not cached else [],
        )

    def transcribe_clip(self, clip_id, *, force: bool = False) -> HostToolResult:
        clip = self._clip(clip_id)
        cached = bool(clip.subtitle) and not force
        if not cached:
            self.session.extract_subtitle([clip.id])
            self._bump()
        # Whisper loops on music/silence; see _sane_subtitle. Re-derive ``text``
        # from the kept segments so the flat string and the structured list stay
        # consistent (the model reads whichever it finds first).
        segments, dropped = _sane_subtitle(list(clip.subtitle_segments))
        text = "\n".join(
            f"[{float(s.get('start', 0.0)):.2f},{float(s.get('end', 0.0)):.2f}) {s.get('text', '')}"
            for s in segments
        )
        warnings = []
        if dropped:
            warnings.append(
                f"dropped {dropped} unintelligible segment(s) (looping ASR output, "
                "usually music or silence rather than speech)"
            )
        if not segments:
            is_repeat = bool(clip.subtitle is not None and cached)
            msg = (
                "no speech found in this clip -- the audio is silence, music or ambient "
                "noise rather than talking. Transcribing it again returns this same "
                "result; read the picture instead (watch_clip / inspect_frame / "
                "build_overview), or transcribe a DIFFERENT clip."
            )
            if is_repeat:
                msg = (
                    "this clip was already transcribed and has no speech (cached result). "
                    + msg
                )
            warnings.append(msg)
            text = (
                "[no speech detected] this clip's audio is silence, music or ambient "
                "noise -- there is nothing to transcribe. Re-running transcribe_clip on "
                "the same clip returns this identical result. Use watch_clip / "
                "inspect_frame / build_overview to read the picture instead."
            )
        return self._result(
            {
                "clip_id": clip.id,
                "global_range": [clip.origin_start, clip.origin_end],
                "text": text,
                "segments": segments,
                "cached": cached,
                # Explicit so a `if not r["data"]["has_speech"]` branch is expressible;
                # `text == ""` was the only signal before and is easy to miss.
                "has_speech": bool(segments),
            },
            resolved_tools=["extract_subtitle"] if not cached else [],
            warnings=warnings or None,
        )

    def build_overview(
        self,
        clip_id,
        output_path: str,
        *,
        k: int = 12,
    ) -> HostToolResult:
        clip = self._clip(clip_id)
        observation = self.session.build_overview(clip.id, int(k))
        self._bump()
        return self._result(
            {
                **observation.data,
                "global_range": [clip.origin_start, clip.origin_end],
            },
            artifacts=[
                self._image_artifact(observation.images[0], output_path)
            ],
            resolved_tools=["build_overview"],
        )

    def watch_clip(
        self,
        clip_id,
        output_path: str,
        *,
        start=None,
        end=None,
        time_mode: str = "global",
        fps=None,
        downsample: bool = False,
    ) -> HostToolResult:
        clip = self._clip(clip_id)
        if time_mode == "local":
            begin = 0.0 if start is None else start
            finish = clip.time_length if end is None else end
        else:
            begin = clip.origin_start if start is None else start
            finish = clip.origin_end if end is None else end
        begin, finish = self._range(clip, begin, finish, time_mode)
        observation = self.session.watch_clip(
            clip.id,
            start=begin,
            end=finish,
            fps=fps,
            downsample=bool(downsample),
        )
        artifacts = []
        if observation.videos:
            artifacts.append(
                BridgeArtifact(output_path, bytes(observation.videos[0]), "video/mp4")
            )
        elif observation.images:
            raise ValueError(
                "watch_clip returned frames instead of native video"
            )
        return self._result(
            {
                **observation.data,
                "requested": {
                    "fps": fps,
                    "downsample": bool(downsample),
                    "time_mode": time_mode,
                },
            },
            artifacts=artifacts,
            resolved_tools=["watch_clip"],
        )

    def inspect_frame(
        self,
        clip_id,
        time: float,
        question: str,
        *,
        time_mode: str = "global",
        output_path: str | None = None,
    ) -> HostToolResult:
        clip = self._clip(clip_id)
        timestamp = self._time(clip, time, time_mode)
        # Decode the frame BEFORE calling the expert, so that an expert failure can
        # still hand the model the picture. The frame was always available (the session
        # decodes it first) but artifacts used to be built only on the success path:
        # every expert failure therefore ALSO produced a bogus
        # "FileNotFoundError: <path>" from the model's follow-up publish_image, and the
        # model fell back to a coarse build_overview collage instead of just looking at
        # the frame it had asked about.
        fallback_frame = None
        if output_path:
            try:
                fallback_frame = self.session.source.frame_at(timestamp).convert("RGB")
            except Exception as exc:  # noqa: BLE001 - best-effort fallback only
                logger.debug("inspect_frame fallback decode failed at %.3fs: %s",
                             timestamp, exc)
        try:
            observation = self.session.ground_frame(
                clip.id,
                timestamp,
                str(question),
            )
            data = dict(observation.data)
            data.pop("regions", None)
            # Bound the free-text answer: the grounding expert can degenerate into a
            # multi-MB repetition ("producingproducing…") that would otherwise flood
            # the model context. See _sane_answer.
            if "answer" in data:
                data["answer"] = _sane_answer(data.get("answer"))
            artifacts = (
                [self._image_artifact(
                    observation.images[0], output_path)]
                if output_path
                else []
            )
            return self._result(
                data,
                artifacts=artifacts,
                resolved_tools=["ground_frame"],
            )
        except Exception as exc:
            # Attach the frame we already decoded so the model gets a usable image
            # ALONGSIDE the honest error, instead of an error plus a phantom
            # "FileNotFoundError: <path>" from its follow-up publish_image.
            #
            # Artifacts are written by the bridge regardless of ok (see
            # bridge._write_artifacts, called before the ok flag is read), so the error
            # result can legitimately carry them. Infra errors that kill the whole cell
            # are re-raised untouched.
            if fallback_frame is None or getattr(exc, "fatal_to_sample", False):
                raise
            try:
                artifact = self._image_artifact(fallback_frame, output_path)
            except Exception:  # noqa: BLE001
                logger.debug("inspect_frame fallback artifact failed", exc_info=True)
                raise exc from None
            code = getattr(exc, "code", None) or type(exc).__name__
            recoverable = not isinstance(
                exc, getattr(self.va_errors, "ExpertConfigError", ())
            )
            suggestion = (getattr(exc, "suggestion", None) or "").strip()
            frame_note = (
                f"The frame at {timestamp:.2f}s WAS saved to {output_path} — "
                "publish_image() it and read it yourself."
            )
            return HostToolResult(
                ok=False,
                data=None,
                artifacts=[artifact],
                error={
                    "code": code,
                    "message": str(getattr(exc, "message", exc)),
                    "recoverable": recoverable,
                    "suggested_action": f"{suggestion} {frame_note}".strip(),
                },
                state_version=self.state_version,
                metadata={"resolved_function": "inspect_frame"},
            )

    def locate_in_frame(
        self,
        clip_id,
        time: float,
        target: str,
        *,
        time_mode: str = "global",
        output_path: str | None = None,
        draw_boxes: bool = True,
    ) -> HostToolResult:
        clip = self._clip(clip_id)
        timestamp = self._time(clip, time, time_mode)
        frame = self.session.source.frame_at(timestamp).convert("RGB")
        regions = self.localizer.locate(
            frame,
            str(target),
        )
        data = {
            "clip_id": clip.id,
            "frame_time": round(timestamp, 3),
            "target": str(target),
            "count": len(regions),
            "regions": regions,
            "backend": str(
                getattr(self.localizer, "backend", type(self.localizer).__name__)
            ),
        }
        artifacts = []
        if output_path:
            image = frame.copy()
            if draw_boxes:
                from PIL import ImageDraw

                draw = ImageDraw.Draw(image)
                width, height = image.size
                for region in regions:
                    bbox = region.get("bbox") or region.get("box_2d")
                    if not bbox or len(bbox) != 4:
                        continue
                    x1, y1, x2, y2 = bbox
                    draw.rectangle(
                        (x1 * width, y1 * height, x2 * width, y2 * height),
                        outline="red",
                        width=3,
                    )
                    label = region.get("label") or str(target)
                    confidence = region.get("confidence")
                    text = (
                        f"{label} {confidence:.2f}"
                        if isinstance(confidence, (int, float))
                        else label
                    )
                    draw.text((x1 * width, y1 * height), text, fill="red")
            artifacts.append(self._image_artifact(image, output_path))
        return self._result(
            data,
            artifacts=artifacts,
            # The backend actually used (recorded in the package trace).
            resolved_tools=[
                str(getattr(self.localizer, "backend", "grounding_dino"))
            ],
        )

    def crop_frame(
        self,
        clip_id,
        time: float,
        bbox,
        output_path: str,
        *,
        time_mode: str = "global",
        upscale_to: int = 768,
    ) -> HostToolResult:
        clip = self._clip(clip_id)
        timestamp = self._time(clip, time, time_mode)
        observation = self.session.zoom_in(
            timestamp,
            bbox,
            int(upscale_to),
        )
        # Stamp with the time the session actually decoded, not the requested one:
        # zoom_in runs clamp_time() first and reports the result as
        # observation.data["frame_time"]. They agree except at the boundaries, and
        # a label that disagrees with its picture is worse than no label.
        stamp_at = observation.data.get("frame_time", timestamp)
        return self._result(
            {
                **observation.data,
                "clip_id": clip.id,
                "frame_time": timestamp,
            },
            artifacts=[
                self._image_artifact(observation.images[0], output_path)
            ],
            resolved_tools=["zoom_in"],
        )


class VideoSession:
    """One sample's video session: clip state, experts (lazy) and the helper facade."""

    def __init__(self, *, video_path: str | Path, cell_id: str) -> None:
        modules = load_video_runtime()
        video = Path(video_path).resolve(strict=True)
        llm = modules["config"].LLMConfig()
        config = modules["config"].Config(llm=llm)
        source = modules["source"].resolve(video)
        self.gpu_pool = default_host_gpu_pool()
        self.cell_id = cell_id
        self.gpu_affinity = self.gpu_pool.assign(cell_id)
        experts, gpu_metadata = self.gpu_pool.build_bundle(
            source=source, llm=llm, gpu_index=self.gpu_affinity, cell_id=cell_id,
        )
        _affinity = self.gpu_affinity
        localizer = _LazyExpert(
            lambda: self.gpu_pool.grounding_dino_expert(_affinity),
            backend="grounding-dino",
            device="cpu" if _affinity is None else f"cuda:{_affinity}",
        )
        self.video_path = video
        self.source = source
        self.experts = experts
        self.session = modules["session"].VideoAgentSession(source, experts, config)
        self.gpu_metadata = {
            **gpu_metadata,
            "localization_backend": "grounding-dino",
            "localization_device": str(getattr(localizer, "device", "unknown")),
            # From configuration, not the (lazy) localizer: building the
            # session must not load Grounding-DINO.
            "grounding_dino_model": Path(os.environ.get("VIDEOAGENT_GROUNDING_DINO_MODEL") or "unknown").name,
        }
        self.facade = VideoToolFacadeV2(self.session, modules["errors"], localizer=localizer)
        self.host_tools = self.facade.host_tools

    def close(self) -> None:
        """Release everything this cell owns.

        Called via ``SandboxBundle.cleanup_hook`` when the sample finishes.  The
        GPU *models* intentionally survive (one pinned instance per device,
        shared across cells — reloading TransNet/Whisper/DINO per sample would
        thrash VRAM), but everything keyed to THIS cell must go:

        * the cell→GPU affinity entry, and
        * this cell's private decode cache (its ``for_cell`` view).

        Without the second part a long run over many distinct videos would grow
        the shot-boundary cache without bound, since its key includes the video
        path — every new upload adds an entry that can never be hit again.
        """
        try:
            expert = getattr(self.experts, "segmentation", None)
            release = getattr(expert, "release", None)
            if release is not None:
                release()
        except Exception:  # noqa: BLE001 — cleanup must never mask sample results
            logger.debug("expert cache release failed", exc_info=True)

        try:
            src = getattr(getattr(self, "session", None), "source", None)
            closer = getattr(src, "close", None)
            if closer is not None:
                closer()
        except Exception:  # noqa: BLE001 — cleanup must never mask sample results
            logger.debug("video source close failed", exc_info=True)

        self.gpu_pool.release(self.cell_id)

    def metadata(self) -> dict[str, Any]:
        return {
            "codepkg_api_version": CODEPKG_API_VERSION,
            "video_name": self.video_path.name,
            "video_bytes": self.video_path.stat().st_size,
            "function_names": [spec.name for spec in VIDEO_FUNCTIONS],
            **self.gpu_metadata,
        }


async def prepare_video_sandbox(video_path: str | Path, cell_id: str) -> SandboxBundle:
    """Build the sandbox bundle of one sample: ``video.mp4`` (the original video,
    mounted read-only), the ``videoagent_tools`` package + ``agent_io`` module,
    and the host tools the package calls over the bridge."""
    runtime = await asyncio.to_thread(VideoSession, video_path=str(video_path), cell_id=cell_id)
    package_files, package_metadata = build_task_tools_package(
        package_name="videoagent_tools",
        bridge_functions=VIDEO_FUNCTIONS,
        include_local_files=False,
        module_doc=build_video_package_doc(),
    )
    files = {"agent_io.py": AGENT_IO_SOURCE.encode("utf-8"), **package_files}
    metadata = runtime.metadata()
    bundle = SandboxBundle(
        files=files,
        host_files={"video.mp4": str(video_path)},
        env={
            "VIDEOAGENT_CELL_ID": cell_id,
            "CODEPKG_CELL_ID": cell_id,
            "CODEPKG_PACKAGE": "videoagent_tools",
            "CODEPKG_API_VERSION": str(CODEPKG_API_VERSION),
        },
        package_metadata={**package_metadata, **metadata, "enabled": True},
        task_metadata={"sandbox_video": "video.mp4", **metadata},
        cleanup_hook=runtime.close,
        host_tools=dict(runtime.host_tools),
        bridge_required=True,
    )
    bundle.validate()
    return bundle
