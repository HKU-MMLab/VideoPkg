"""Conversation-level image registry.

Tracks all images that appear during one sample (input images,
code executor outputs, search results, etc.) and assigns sequential
indices.  Tools can look up any image by index to use it as input
(e.g. reverse image search via lens).

Concurrency-safe via ``contextvars`` — each asyncio Task gets its own
registry instance, matching the per-sample isolation used by CodeExecutor.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field

_registry_var: contextvars.ContextVar[ImageRegistry | None] = contextvars.ContextVar(
    "image_registry", default=None
)


@dataclass
class ImageEntry:
    index: int
    data_uri: str
    source: str


class ImageRegistry:
    """Sequential index → image mapping for one sample.

    Also holds a SEPARATE filename → data-URI map for images the sandbox
    WROTE (``crop_label.png``, ``panel_15.png``).  The model chose those names,
    so a name is a handle it can use without first counting images in the
    conversation — which is what ``web_search(search_type='lens')`` needs to
    reverse-image-search a crop it just made.

    Kept deliberately separate from ``_images``: that list defines the public
    ``image_index`` numbering, and folding named files into it would renumber
    every image mid-conversation and invalidate indices the model already used.
    """

    def __init__(self) -> None:
        self._images: list[ImageEntry] = []
        # basename(lowercased) -> data URI.  Lowercased because the model
        # retypes the name from memory and case is the easiest thing to get
        # wrong; the value keeps whatever casing was registered.
        self._named: dict[str, str] = {}

    def register(self, data_uri: str, source: str = "") -> int:
        idx = len(self._images)
        self._images.append(ImageEntry(index=idx, data_uri=data_uri, source=source))
        return idx

    # ------------------------------------------------------------------
    # Named (sandbox-written) images — separate from the index list above.
    # ------------------------------------------------------------------

    def register_named(self, filename: str, data_uri: str) -> None:
        """Record an image the sandbox wrote, addressable by its bare name.

        Only the basename is keyed: the model writes ``crop.png`` while the
        artifact path may be ``images/<sample>/crop.png``, and asking it to
        reproduce a directory it never typed would be a needless failure mode.
        """
        if not filename or not data_uri:
            return
        base = str(filename).rsplit("/", 1)[-1].strip()
        if base:
            self._named[base.lower()] = data_uri

    def get_named(self, filename: str) -> str | None:
        """Data URI for a sandbox-written image, by bare filename (case-insensitive)."""
        if not filename:
            return None
        base = str(filename).rsplit("/", 1)[-1].strip().lower()
        return self._named.get(base)

    def named_files(self) -> list[str]:
        """Names available for ``get_named`` — used to make errors actionable."""
        return sorted(self._named)

    def get(self, index: int) -> ImageEntry | None:
        if 0 <= index < len(self._images):
            return self._images[index]
        return None

    def get_base64(self, index: int) -> bytes | None:
        """Extract raw image bytes from a data-URI entry."""
        entry = self.get(index)
        if entry is None:
            return None
        import base64
        uri = entry.data_uri
        if "," in uri:
            uri = uri.split(",", 1)[1]
        return base64.b64decode(uri)

    def __len__(self) -> int:
        return len(self._images)


def get_registry() -> ImageRegistry | None:
    return _registry_var.get()


def init_registry() -> ImageRegistry:
    reg = ImageRegistry()
    _registry_var.set(reg)
    return reg


def clear_registry() -> None:
    _registry_var.set(None)
