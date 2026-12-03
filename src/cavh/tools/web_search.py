from __future__ import annotations

import base64
import io
import logging
import os
import re
import subprocess
from typing import Any

from cavh.core import ToolResult
from cavh.web.search import WebSearchClient

from .base import BaseTool
from .registry import ToolErrorText

logger = logging.getLogger(__name__)

_VALID_SEARCH_TYPES = (
    "search", "images", "lens", "news", "videos",
    "places", "maps", "reviews", "shopping", "scholar", "patents",
)

# Extensions that make a lens query unambiguously a sandbox filename rather
# than a search phrase.  A filename always carries one, so this never has to
# guess.
_IMG_EXT_RE = re.compile(r"\.(?:jpe?g|png|webp|gif|bmp)$", re.IGNORECASE)

# A moment of the video, named in ABSOLUTE SECONDS: "337", "337.5", "337s",
# "t=337".  Frame numbers are not accepted: the proxy carries no burnt-in
# labels, while every helper already works in global seconds.
_SECONDS_RE = re.compile(
    r"^\s*(?:t\s*=\s*)?(\d{1,6}(?:\.\d{1,3})?)\s*s?\s*$",
    re.IGNORECASE,
)

# Durations are probed once per file: a sample lensing several moments of the
# same video would otherwise pay an ffprobe per call.
_DURATION_CACHE: dict[str, float] = {}

# Prefix that lets ``_resolve_lens_query`` return a data URI together with the
# note to show above the results, as ``<tag><note>\n<data uri>``.  The note
# travels in the return value rather than on ``self`` because ONE tool instance
# serves every concurrent sample: an attribute written before ``await
# self._search(...)`` would be overwritten by whichever sample resumed in
# between, and the note reporting the decoded time is precisely what the model
# audits its own arithmetic against, so a note from the wrong sample is worse
# than none.  Not a valid URI scheme, so a real query can never collide.
_FRAME_URI_TAG = "\x00lens-frame\x00"


def _probe_duration(path: str) -> float:
    """Length of *path* in seconds, or ``0.0`` when it cannot be determined.

    ``0.0`` is treated as "unknown" by the caller, which then skips the range
    check instead of guessing — ffmpeg returns nothing for a seek past the end,
    and rejecting a valid time would be indistinguishable to the model from
    naming a bad one.
    """
    cached = _DURATION_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
        value = float(out)
    except Exception:
        value = 0.0
    _DURATION_CACHE[path] = value
    return value


class WebSearchTool(BaseTool):
    """LLM-facing wrapper for ``cavh.WebSearchClient``."""

    def __init__(
        self,
        max_images: int | None = None,
        max_image_pixels: int | None = None,
        unavailable_reason: str | None = None,
    ) -> None:
        # Release addition: when the deployment has no search credentials the
        # tool stays in the schema (unchanged) but every call returns
        # an explicit "unavailable" error instead of silently failing upstream.
        self._unavailable_reason = unavailable_reason
        # Passing ``None`` lets cavh fall back to its own env /
        # default resolution; only override when the caller explicitly sets
        # a value in cavh-side yaml.
        kwargs: dict[str, Any] = {}
        if max_images is not None:
            kwargs["max_images"] = max_images
        if max_image_pixels is not None:
            kwargs["max_image_pixels"] = max_image_pixels
        self._client = WebSearchClient(**kwargs)

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web via Google. Supports: web search, image search, "
            "reverse image search (lens), news, videos, places, shopping, "
            "scholar, patents. For lens, put the target in `query`: an image "
            "URL, the name of an image file your `python` code saved "
            "(e.g. 'crop.png'), or a moment of the video in absolute seconds "
            "(e.g. '337') to search that whole frame."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Search query. For lens (reverse image search), one of: "
                        "an image URL; the bare filename of an image your "
                        "`python` code saved in the sandbox, such as 'crop.png' "
                        "(use this to search a REGION you cropped); or a moment "
                        "of the video as absolute seconds, such as '337' (use "
                        "this to search the WHOLE frame, e.g. to identify a "
                        "place or building where the surroundings are the clue). "
                        "Times inside a watch_clip result are 0-based within "
                        "that clip — add that call's `start` to get absolute "
                        "seconds."
                    ),
                },
                "search_type": {
                    "type": "string",
                    "enum": list(_VALID_SEARCH_TYPES),
                    "description": "Type of search. Default 'search'.",
                },
                "num": {
                    "type": "integer",
                    "description": "Number of results (default 10, max 100).",
                },
            },
            "required": ["query"],
        }

    async def execute(
        self,
        query: str = "",
        search_type: str = "search",
        num: int = 10,
        **_kwargs: Any,
    ) -> str | list[dict]:
        """Search the web; for ``lens``, resolve whatever ``query`` names."""
        if self._unavailable_reason:
            return ToolErrorText(f"[web_search error] {self._unavailable_reason}", "unavailable")
        if search_type != "lens":
            return await self._search(query, search_type, num)

        target, err = self._resolve_lens_query(query)
        if err:
            return ToolErrorText(f"[web_search error] {err}", getattr(err, "kind", "model_error"))
        note = ""
        if target.startswith(_FRAME_URI_TAG):
            note, target = target[len(_FRAME_URI_TAG):].split("\n", 1)
        result = await self._search(target, "lens", num)
        return self._prepend_note(result, note)

    @staticmethod
    def _prepend_note(result: str | list[dict], note: str) -> str | list[dict]:
        """Put *note* in front of a lens result so the model can audit it.

        Only ``lens`` on a video moment sets a note, and it reports the time
        that was actually decoded.  This mirrors ``crop_frame``, which stamps
        the time the session decoded rather than the time requested
        (video_runtime.py:2654): the failure it guards against is silent —
        a model that forgot to add a watch_clip's ``start`` names a real,
        decodable, entirely unrelated moment, and the search results still
        read like an answer.  Seeing the absolute second echoed back is what
        makes that visible.
        """
        if not note:
            return result
        if isinstance(result, ToolErrorText):
            return ToolErrorText(f"{note}\n\n{result}", result.kind)
        if isinstance(result, list):
            return [{"type": "text", "text": note}, *result]
        return f"{note}\n\n{result}"

    def _resolve_lens_query(self, query: str) -> tuple[str, str | None]:
        """Work out what a ``lens`` query refers to, most specific first.

        The ladder exists because both handles below are things the model
        already has: it chose the filename when it saved the file, and it
        already computes absolute seconds for every helper call.  Requiring
        separate arguments for them would only add ways for it to disagree
        with itself.

        1. a URL or data URI   -> pass through untouched
        2. a sandbox filename  -> the image the sandbox wrote
        3. absolute seconds    -> that frame of the ORIGINAL video
        4. anything else       -> pass through (previous behaviour: a text query)

        Filenames are matched BEFORE seconds so ``12.png`` cannot be read as
        twelve seconds.

        A resolved video moment comes back as ``_FRAME_URI_TAG + note + "\\n" +
        data_uri`` so ``execute`` can show the note above the results; see that
        constant for why the note is not stashed on ``self``.
        """
        q = (query or "").strip()
        if not q:
            return q, (
                "lens needs something to search: the name of an image file you "
                "saved (e.g. 'crop.png'), a moment of the video in absolute "
                "seconds (e.g. '337'), or an image URL"
            )
        if q.startswith(("http://", "https://", "data:")):
            return q, None

        if _IMG_EXT_RE.search(q):
            from .image_registry import get_registry

            # ``is not None``, NOT a truth test: ImageRegistry defines __len__
            # over its INDEXED images, so a registry holding only named sandbox
            # files is falsy and ``if reg`` would silently skip every lookup.
            reg = get_registry()
            uri = reg.get_named(q) if reg is not None else None
            if uri:
                logger.info("lens on sandbox file %s", q)
                return uri, None
            have = reg.named_files() if reg is not None else []
            return q, (
                f"no image named {q!r} was produced in this sandbox"
                + (f"; available: {', '.join(have[:12])}" if have else "")
            )

        m = _SECONDS_RE.match(q)
        if m:
            return self._resolve_video_moment(float(m.group(1)))

        return q, None

    def _resolve_video_moment(self, seconds: float) -> tuple[str, str | None]:
        """Decode *seconds* of the current sample's video as a lens target.

        Returns ``(data_uri, None)`` or ``("", error)``.  The data URI is handed
        straight to ``cavh``, which hashes the bytes and uploads them
        them itself (``_execute_lens`` -> ``cavh.web.image_host``, configured with
        CAVH_LENS_UPLOAD) because Google Lens needs a fetchable URL.
        """
        from .video_context import get_video_context

        ctx = get_video_context()
        if ctx is None or not ctx.videos:
            return "", (
                "this sample has no video, so there is no frame at "
                f"{seconds:g}s to search; lens an image file you saved "
                "(e.g. 'crop.png') or an image URL instead"
            )

        # The ORIGINAL, not the proxy the model was shown: lens wants every
        # pixel available, and the proxy is capped at 896 wide.  Same source the
        # sandbox helpers decode from (video_sandbox_tool.py:563), so a second
        # named here and a second passed to crop_frame mean the same instant.
        src = None
        if isinstance(ctx.extra_info, dict):
            src = ctx.extra_info.get("source_video_path")
        src = str(src) if src else ctx.primary_path
        if not src or not os.path.exists(src):
            return "", ToolErrorText(
                f"the video file for this sample is not readable "
                f"({os.path.basename(src) if src else None!r}), so "
                f"the frame at {seconds:g}s cannot be decoded", "unavailable"
            )

        # Reject out of range rather than clamping to the last frame.  Clamping
        # would decode a real but unrelated frame and report success, which is
        # the one failure mode neither we nor the model could notice.
        duration = _probe_duration(src)
        if seconds < 0 or (duration > 0 and seconds > duration):
            return "", (
                f"{seconds:g}s is outside this video, which is "
                f"{duration:.1f}s long; name a time inside it"
            )

        try:
            from cavh.video.core.media.ffmpeg import extract_frame

            image = extract_frame(src, seconds)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=92)
            data_uri = ("data:image/jpeg;base64,"
                        + base64.b64encode(buffer.getvalue()).decode("ascii"))
        except Exception as exc:
            logger.warning("lens frame decode failed at %ss of %s: %s",
                           seconds, src, exc)
            return "", ToolErrorText(
                f"could not decode the frame at {seconds:g}s "
                f"({type(exc).__name__})", "upstream_error"
            )

        note = (
            f"[lens on the frame at t={seconds:g}s of the original video"
            + (f", which is {duration:.1f}s long" if duration > 0 else "")
            + f"; {image.width}x{image.height}]"
        )
        logger.info("lens on video frame t=%ss (%dx%d)",
                    seconds, image.width, image.height)
        return _FRAME_URI_TAG + note + "\n" + data_uri, None

    async def _search(self, query: str, search_type: str,
                      num: int) -> str | list[dict]:
        result: ToolResult = await self._client.search(
            query=query, search_type=search_type, num=num,
        )
        if result.success:
            return result.data
        return ToolErrorText(f"[web_search error] {result.error}", classify_client_error(result.error))

    async def aclose(self) -> None:
        await self._client.aclose()


# Release addition: map cavh's (already user-facing) error message to a
# failure kind.  This only ever inspects the client's own short error string,
# never fetched page content.
_UNAVAILABLE_MARKERS = ("authentication failed", "credentials", "not configured")
_MODEL_ERROR_MARKERS = ("is required", "must be", "invalid search_type", "too long", "requires a valid",
                        "query must be", "num must")


def classify_client_error(message: str | None) -> str:
    text = (message or "").lower()
    if any(m in text for m in _UNAVAILABLE_MARKERS):
        return "unavailable"
    if any(m in text for m in _MODEL_ERROR_MARKERS):
        return "model_error"
    return "upstream_error"
