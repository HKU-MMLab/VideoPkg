"""Google Lens on LOCAL image bytes through SerpApi, with no public image host.

SerpApi's Image API takes the file itself (``POST /image``, multipart, JPG /
PNG / WebP <= 500 KB) and returns an ``image_id`` that expires after 10
minutes; ``engine=google_lens&image_id=...`` then runs the search.  The image
is only sent to SerpApi, never published at a URL.

The response is converted to the Serper lens shape (``organic`` items with
``title / link / source / imageUrl / thumbnailUrl``) so the model sees exactly
the same result format as with Serper.
"""

from __future__ import annotations

import io
import logging
from typing import Any

from PIL import Image

from cavh.config import get_settings
from cavh.utils.http import HttpClient
from cavh.web.image_host import ImageUploadFailed

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 500 * 1024


def fit_jpeg(data: bytes, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    """Re-encode *data* as JPEG no larger than *limit* (quality, then size)."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    for edge in (None, 1600, 1280, 1024, 768, 512):
        if edge and max(img.size) > edge:
            scale = edge / float(max(img.size))
            candidate = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                                   Image.LANCZOS)
        else:
            candidate = img
        for quality in (92, 85, 75, 65):
            buf = io.BytesIO()
            candidate.save(buf, format="JPEG", quality=quality, optimize=True)
            if buf.tell() <= limit:
                return buf.getvalue()
    raise ImageUploadFailed("lens image upload failed (image cannot be compressed under 500 KB)")


def to_serper_shape(data: dict[str, Any]) -> dict[str, Any]:
    """SerpApi google_lens JSON -> Serper lens JSON (``organic`` + optional knowledgeGraph)."""
    organic = []
    for item in data.get("visual_matches") or []:
        organic.append({
            "title": item.get("title", ""),
            "link": item.get("link", ""),
            "source": item.get("source", ""),
            "imageUrl": item.get("image", "") or item.get("thumbnail", ""),
            "thumbnailUrl": item.get("thumbnail", ""),
        })
    out: dict[str, Any] = {"organic": organic}
    kg = data.get("knowledge_graph")
    if isinstance(kg, list) and kg:
        kg = kg[0]
    if isinstance(kg, dict) and kg.get("title"):
        out["knowledgeGraph"] = {"title": kg.get("title", ""), "type": kg.get("subtitle", ""),
                                 "description": kg.get("description", "")}
    return out


class SerpApiLens:
    def __init__(self) -> None:
        s = get_settings()
        self._key = s.serpapi_api_key
        self._base = s.serpapi_base_url.rstrip("/")
        self._http = HttpClient(timeout=max(60, s.http_timeout))

    @property
    def configured(self) -> bool:
        return bool(self._key)

    async def lens_bytes(self, data: bytes) -> dict[str, Any]:
        if not self._key:
            raise ValueError("lens image upload not configured: CAVH_LENS_UPLOAD=serpapi needs "
                             "CAVH_SERPAPI_API_KEY.")
        jpeg = fit_jpeg(data)
        try:
            up = await self._http.post(f"{self._base}/image", data={"api_key": self._key},
                                       files={"image": ("image.jpg", jpeg, "image/jpeg")})
        except Exception as exc:  # noqa: BLE001
            raise ImageUploadFailed(f"lens image upload failed (SerpApi unreachable: {type(exc).__name__})") from exc
        if up.status_code in (401, 403):
            raise ValueError("lens image upload not configured: SerpApi authentication failed (check credentials).")
        image_id = (up.json() if up.status_code == 200 else {}).get("image_id")
        if not image_id:
            raise ImageUploadFailed(f"lens image upload failed (SerpApi HTTP {up.status_code}: {up.text[:120]!r})")
        resp = await self._http.get(f"{self._base}/search.json",
                                    params={"engine": "google_lens", "image_id": image_id, "api_key": self._key})
        if resp.status_code != 200:
            raise ImageUploadFailed(f"lens search failed (SerpApi HTTP {resp.status_code}: {resp.text[:120]!r})")
        body = resp.json()
        if body.get("error") and not body.get("visual_matches"):
            # "Google Lens hasn't returned any results" is an empty result, not a failure.
            if "hasn't returned any results" in str(body["error"]):
                return {"organic": []}
            raise ImageUploadFailed(f"lens search failed (SerpApi: {str(body['error'])[:120]})")
        return to_serper_shape(body)

    async def close(self) -> None:
        await self._http.close()
