"""Image downloading, smart resize, and multimodal content assembly."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from io import BytesIO
from typing import Any

from cavh.config import get_settings
from cavh.utils.http import HttpClient

logger = logging.getLogger(__name__)

# Type alias for a downloaded image: (base64_data, mime_type, note_string)
DownloadedImage = tuple[str, str, str]

# ---------------------------------------------------------------------------
# Lens query parsing (URL / data URI / raw base64)
# ---------------------------------------------------------------------------


_DATA_URI_PREFIX_RE = re.compile(
    r"^data:(?P<mime>[^;,]*)(?P<params>(?:;[^;,]+)*),",
    re.IGNORECASE,
)


def sniff_image_suffix(data: bytes) -> str:
    """Detect image format from magic bytes.  Returns e.g. ``".png"`` or
    ``".bin"`` if unrecognized.
    """
    if len(data) < 12:
        return ".bin"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return ".bin"


def parse_lens_query(query: str) -> tuple[str | None, bytes | None, str]:
    """Parse a ``lens`` search query into a URL *or* raw image bytes.

    Returns ``(url, image_bytes, suffix)``:

    - ``("http(s)://...", None, "")``
        when *query* is a direct image URL.
    - ``(None, bytes, ".png"|".jpg"|...)``
        when *query* is a ``data:<mime>;base64,<...>`` URI or raw base64 image
        bytes.  ``suffix`` is determined by magic-byte sniffing on the decoded
        bytes (not by the declared MIME), so a JPG mistakenly labelled
        ``data:image/png;base64,`` still gets ``.jpg``.

    Raises ``ValueError`` if *query* is none of the above, not valid base64,
    empty, or doesn't look like a supported image format.
    """
    if query.startswith(("http://", "https://")):
        return query, None, ""

    m = _DATA_URI_PREFIX_RE.match(query)
    if m:
        params = m.group("params") or ""
        if ";base64" not in params.lower():
            raise ValueError(
                "lens data URI must be base64-encoded "
                "(e.g. 'data:image/png;base64,...')"
            )
        body = query[m.end():]
    else:
        body = query

    # Tolerate whitespace / newlines that LLMs sometimes insert in long base64
    # strings, but still reject non-base64 garbage via validate=True.
    body_clean = re.sub(r"\s+", "", body)
    try:
        img_bytes = base64.b64decode(body_clean, validate=True)
    except Exception as exc:
        raise ValueError(
            "lens query must be a URL (http/https), a "
            "'data:image/...;base64,...' URI, or raw base64 image bytes"
        ) from exc

    if not img_bytes:
        raise ValueError("lens image bytes are empty")

    suffix = sniff_image_suffix(img_bytes)
    if suffix == ".bin":
        raise ValueError(
            "lens image bytes are not a recognized image format "
            "(expected PNG, JPEG, GIF, WebP, or BMP)"
        )

    return None, img_bytes, suffix


def smart_resize(img_bytes: bytes, max_pixels: int) -> tuple[bytes, str, str]:
    """Resize *img_bytes* if it exceeds *max_pixels*.

    Strips PNG metadata chunks (``iCCP`` / ``eXIf`` / ``iTXt`` / ``iptc``)
    before re-encoding so the output payload doesn't trip the receiving
    model server's ``PngImagePlugin.MAX_TEXT_CHUNK`` limit (1 MiB by
    default in upstream Pillow) — Wikipedia / DSLR photos commonly
    embed multi-MB ICC color profiles that would otherwise pass through.

    Returns ``(png_bytes, mime_type, note_string)``.
    """
    from PIL import Image, PngImagePlugin

    settings = get_settings()
    PngImagePlugin.MAX_TEXT_CHUNK = settings.image_max_text_chunk

    img = Image.open(BytesIO(img_bytes))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    w, h = img.size
    note = f"{w}x{h}"

    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        note = f"{w}x{h} resized to {new_w}x{new_h}"

    for k in ("icc_profile", "exif", "xmp", "iptc"):
        img.info.pop(k, None)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png", note


async def _download_image(
    http: HttpClient,
    url: str,
    thumbnail_url: str,
    max_pixels: int,
    timeout: int,
) -> DownloadedImage | None:
    """Download a single image, smart-resize, and return ``(base64, mime, note)``.

    Falls back to *thumbnail_url* if the original fails.  Returns ``None`` if
    both attempts fail.
    """
    for attempt_url, is_thumbnail in [(url, False), (thumbnail_url, True)]:
        if not attempt_url:
            continue
        try:
            resp = await http.get(attempt_url, timeout=timeout)
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "image" not in ct and len(resp.content) < 256:
                continue
            png_bytes, mime, note = smart_resize(resp.content, max_pixels)
            if is_thumbnail:
                note = f"thumbnail ({note}, original download failed)"
            b64 = base64.b64encode(png_bytes).decode()
            return b64, mime, note
        except Exception as exc:
            logger.debug("Image download failed for %s: %s", attempt_url, exc)
            continue
    return None


async def download_images(
    items: list[dict[str, Any]],
    max_images: int,
    max_pixels: int,
) -> list[DownloadedImage | None]:
    """Download images for a batch of search result items concurrently.

    The returned list is **aligned with *items***: index ``i`` corresponds
    to ``items[i]``, with ``None`` for items that either failed to download
    or were truncated by *max_images*.
    """
    settings = get_settings()
    timeout = settings.image_download_timeout

    n = len(items)
    results: list[DownloadedImage | None] = [None] * n

    to_fetch_idx = list(range(min(n, max_images)))
    if not to_fetch_idx:
        return results

    http = HttpClient(timeout=timeout)
    try:
        tasks = [
            _download_image(
                http,
                items[i].get("imageUrl", ""),
                items[i].get("thumbnailUrl", ""),
                max_pixels,
                timeout,
            )
            for i in to_fetch_idx
        ]
        downloaded = await asyncio.gather(*tasks)
    finally:
        await http.close()

    for idx, dl in zip(to_fetch_idx, downloaded):
        results[idx] = dl

    return results


def build_multimodal_content(
    header: str,
    chunks: list[str],
    images: list[DownloadedImage | None],
    footer: str = "",
) -> list[dict]:
    """Assemble an OpenAI-compatible multimodal content list that interleaves
    text chunks with their corresponding images.

    Layout:
      - ``header`` (text block, optional)
      - for each ``i``: ``chunks[i]`` (text) followed by ``images[i]`` (image)
        if present.  When an image is present its ``note`` (``"1920x1080"`` or
        ``"1920x1080 resized to 1024x576"``) is appended to the chunk as
        ``"   Size: ..."`` — this lets the LLM know the image's real
        dimensions and whether we downscaled it for display.
      - ``footer`` (text block, optional)

    ``chunks`` and ``images`` must be aligned by index (same length, or images
    may be shorter/padded).
    """
    parts: list[dict] = []
    if header:
        parts.append({"type": "text", "text": header})

    padded_images: list[DownloadedImage | None] = list(images) + [None] * max(
        0, len(chunks) - len(images)
    )

    for chunk, image in zip(chunks, padded_images):
        if image is not None:
            b64, mime, note = image
            text = f"{chunk}\n   Size: {note}" if note else chunk
            parts.append({"type": "text", "text": text})
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })
        else:
            parts.append({"type": "text", "text": chunk})

    if footer:
        parts.append({"type": "text", "text": footer})

    return parts
