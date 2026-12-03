"""URL validation and (future) normalization for LinkReader.

The Jina reader handles all arxiv forms (``/abs/X``, ``/pdf/X``,
``/pdf/XvN``, ``/html/X``) correctly without any URL rewriting.

We still keep this module as a single place to introduce per-domain
URL patching if a future reader regression (or a new target site)
requires it.  That way the rule lives in *one* file and every layer
below just gets the already-normalized URL.
"""

from __future__ import annotations

from urllib.parse import urlsplit


class InvalidURLError(ValueError):
    """Raised when a URL is missing / malformed / uses an unsupported scheme.

    Kept separate from ``LinkReaderError`` because this is a client-side
    validation failure (the caller passed us something we won't even
    attempt to fetch), not a provider-side transport failure.
    """


def validate_url(url: str) -> str:
    """Reject non-``http(s)`` inputs before we spend a round-trip.

    Returns *url* unchanged on success so this composes cleanly with
    ``normalize_url`` (``normalize_url(validate_url(url))``).
    """
    if not url or not isinstance(url, str):
        raise InvalidURLError("url is required and cannot be empty.")

    stripped = url.strip()
    if not stripped:
        raise InvalidURLError("url is required and cannot be empty.")

    try:
        parts = urlsplit(stripped)
    except Exception as exc:
        raise InvalidURLError("url could not be parsed.") from exc

    if parts.scheme.lower() not in ("http", "https"):
        raise InvalidURLError(
            "url must start with http:// or https://."
        )
    if not parts.netloc:
        raise InvalidURLError("url is missing a host.")

    return stripped


def normalize_url(url: str) -> str:
    """Per-host URL normalization.

    Currently a no-op: every arxiv URL form returns non-empty content, so
    there is no rewrite to do.  Kept as
    a pure function so the call site in ``LinkReaderClient.read`` stays
    stable if we ever need to add rules (e.g. drop tracking params,
    collapse duplicate slashes, or re-add an arxiv fallback).
    """
    return url
