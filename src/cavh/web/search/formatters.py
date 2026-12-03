"""Convert raw Serper API response dicts into LLM-friendly text.

All formatters return plain text designed to be consumed directly by an LLM.
For image-bearing search types (``images`` / ``lens``) we additionally expose
per-chunk variants — returning ``(header, [chunk_1, chunk_2, ...], footer)``
— so the caller can interleave each chunk with its corresponding downloaded
image in a multimodal content list.
"""

from __future__ import annotations

import json
from typing import Any, Callable

SITELINKS_LIMIT = 4
RELATED_SEARCHES_LIMIT = 3

SECTION_SEP = "\n\n---\n\n"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _title_line(item: dict) -> str:
    """Render ``"{position}. {title}"`` when *position* is present, else just
    ``"{title}"``.  Avoids the ``". Title"`` (empty-position) prefix that
    appears for API responses without a ranked ``position`` field (notably
    ``lens``, and occasional holes in other types).

    Using ``or ""`` instead of ``get(..., "")`` so that an explicit ``null``
    value in the response (vs. a missing key) also produces a clean string
    — returning ``None`` here would crash the ``entry += ...`` path in the
    caller.
    """
    title = item.get("title") or ""
    pos = item.get("position")
    return f"{pos}. {title}" if pos else title


def _pluralize_count(n: int, noun: str) -> str:
    """Render ``"1 match"`` / ``"2 matches"`` / ``"1 page"`` / ``"2 pages"``.

    Handles the ``ch/sh/x/s`` sibilant rule well enough for the nouns we
    actually use (``match`` / ``page``) without pulling in a full i18n
    library.
    """
    if n == 1:
        return f"{n} {noun}"
    suffix = "es" if noun.endswith(("ch", "sh", "x", "s")) else "s"
    return f"{n} {noun}{suffix}"


def _clamp_rating(value: Any) -> int:
    """Coerce a Google review rating to an integer in ``[0, 5]``.

    The API sometimes returns floats (``4.5``), ``None``, strings, or values
    outside the valid range; a naive ``"★" * rating`` would crash or produce
    garbage in those cases.  ``OverflowError`` covers ``float("inf")`` which
    ``int(round(...))`` otherwise raises on.
    """
    try:
        r = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, min(5, r))


def _fmt_answer_box(ab: dict) -> str:
    if not ab:
        return ""
    header = "[Answer Box]"
    if title := ab.get("title"):
        header += f" {title}"
    for key in ("answer", "snippet", "snippetHighlighted"):
        if val := ab.get(key):
            if isinstance(val, list):
                val = " | ".join(str(v) for v in val)
            header += f"\n{val}"
            break
    if link := ab.get("link"):
        header += f"\n   {link}"
    return header


def _fmt_kg(kg: dict) -> str:
    if not kg:
        return ""
    header = f"[Knowledge Graph] {kg.get('title', '')}"
    if kg_type := kg.get("type"):
        header += f"  ({kg_type})"
    if desc := kg.get("description"):
        header += f"\n{desc}"
    if attrs := kg.get("attributes"):
        header += "\n" + " | ".join(f"{k}: {v}" for k, v in attrs.items())
    if link := kg.get("website") or kg.get("descriptionLink"):
        header += f"\n   {link}"
    return header


def _fmt_organic_entry(item: dict) -> str:
    """Format a single organic-style search result entry with optional sitelinks."""
    entry = _title_line(item)
    if date := item.get("date"):
        entry += f"  ({date})"
    if link := item.get("link"):
        entry += f"\n   {link}"
    if snippet := item.get("snippet"):
        entry += f"\n   {snippet}"

    sitelinks = item.get("sitelinks") or []
    if sitelinks:
        entry += "\n   Sub-links:"
        for sl in sitelinks[:SITELINKS_LIMIT]:
            title = sl.get("title", "")
            sl_link = sl.get("link", "")
            entry += f"\n     - {title}: {sl_link}" if sl_link else f"\n     - {title}"

    return entry


def _fmt_paa(paa: list) -> str:
    """People Also Ask — question + answer snippet when available."""
    if not paa:
        return ""
    lines: list[str] = ["[People Also Ask]"]
    for q in paa:
        question = q.get("question", "")
        if not question:
            continue
        lines.append(f"  Q: {question}")
        if answer := (q.get("snippet") or q.get("answer")):
            lines.append(f"     {answer}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _fmt_related(related: list) -> str:
    """Related searches, limited to RELATED_SEARCHES_LIMIT entries."""
    queries = [r.get("query", "") for r in related[:RELATED_SEARCHES_LIMIT] if r.get("query")]
    if not queries:
        return ""
    return f"[Related Searches] {', '.join(queries)}"


def _fmt_image_entry(item: dict) -> str:
    """A single image search result (without inline image, for multimodal interleave)."""
    entry = _title_line(item)
    if source := item.get("source"):
        entry += f"\n   Source: {source}"
    if link := item.get("link"):
        entry += f"\n   Page: {link}"
    return entry


def _join_nonempty(parts: list[str], sep: str = "\n\n") -> str:
    return sep.join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Text-only formatters (for non-multimodal search types)
# ---------------------------------------------------------------------------


def fmt_search(data: dict) -> str:
    organic = data.get("organic", [])

    # Main block: answer box -> knowledge graph -> organic results
    main_parts: list[str] = []
    main_parts.append(_fmt_answer_box(data.get("answerBox", {})))
    main_parts.append(_fmt_kg(data.get("knowledgeGraph", {})))
    main_parts.extend(_fmt_organic_entry(item) for item in organic)
    main = _join_nonempty(main_parts)

    # Footer block: PAA + related searches
    footer_parts = [
        _fmt_paa(data.get("peopleAlsoAsk", [])),
        _fmt_related(data.get("relatedSearches", [])),
    ]
    footer = _join_nonempty(footer_parts)

    # Header summary
    header = _build_search_header(data, num_results=len(organic))

    sections = [header, main]
    if footer:
        sections.append(footer)
    body = SECTION_SEP.join(p for p in sections if p) if footer else "\n\n".join(p for p in sections if p)
    return body if body else fmt_fallback(data)


def _build_search_header(data: dict, num_results: int) -> str:
    """Short one-line summary of what's in this search response."""
    parts = [f"{num_results} result{'s' if num_results != 1 else ''}"]
    if data.get("answerBox"):
        parts.append("answer box")
    if data.get("knowledgeGraph"):
        parts.append("knowledge graph")
    paa = data.get("peopleAlsoAsk") or []
    if paa:
        parts.append(f"{len(paa)} related questions")
    return f"Web search — {', '.join(parts)}"


def fmt_news(data: dict) -> str:
    news = data.get("news", [])
    header = f"News search — {len(news)} result{'s' if len(news) != 1 else ''}"
    entries = []
    for item in news:
        entry = f"[{item.get('date', '')}] {item.get('title', '')}"
        entry += f"\n   Source: {item.get('source', '')}"
        entry += f"\n   {item.get('link', '')}"
        if snippet := item.get("snippet"):
            entry += f"\n   {snippet}"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def fmt_videos(data: dict) -> str:
    videos = data.get("videos", [])
    header = f"Video search — {len(videos)} result{'s' if len(videos) != 1 else ''}"
    entries = []
    for item in videos:
        entry = _title_line(item)
        if item.get("channel"):
            entry += f"  — {item['channel']}"
        if item.get("date"):
            entry += f"  ({item['date']})"
        entry += f"\n   {item.get('link', '')}"
        if snippet := item.get("snippet"):
            entry += f"\n   {snippet}"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def _fmt_coords(item: dict) -> str:
    """Render coordinates in canonical ``"{lat}°N, {lng}°E"`` form (or ``°S``
    / ``°W`` for negative hemispheres) at 4-decimal precision (~11 m).

    Returns ``""`` when either coordinate is missing or non-numeric.

    Using the hemisphere-letter form instead of bare ``"39.8956,116.3914"``
    removes two failure modes for the LLM: (1) ambiguity about whether the
    two numbers are coordinates at all vs some other ID, and (2) ambiguity
    about the lat/lng order, which a bare ``"a,b"`` tuple can't disambiguate
    for unfamiliar regions.
    """
    lat = item.get("latitude")
    lng = item.get("longitude")
    try:
        lat_f, lng_f = float(lat), float(lng)
    except (TypeError, ValueError):
        return ""
    lat_h = "N" if lat_f >= 0 else "S"
    lng_h = "E" if lng_f >= 0 else "W"
    return f"{abs(lat_f):.4f}°{lat_h}, {abs(lng_f):.4f}°{lng_h}"


def fmt_places(data: dict) -> str:
    places = data.get("places", [])
    header = f"Places search — {len(places)} result{'s' if len(places) != 1 else ''}"
    entries = []
    for item in places:
        stars = f" ★{item['rating']}" if item.get("rating") else ""
        reviews_n = f" ({item['ratingCount']} reviews)" if item.get("ratingCount") else ""
        entry = f"{_title_line(item)}{stars}{reviews_n}"
        meta_keys = ("category", "address", "phoneNumber")
        meta = [v for k in meta_keys if (v := item.get(k))]
        if coords := _fmt_coords(item):
            meta.append(coords)
        if meta:
            entry += f"\n   {' | '.join(meta)}"
        if website := item.get("website"):
            entry += f"\n   {website}"
        if item.get("cid"):
            entry += f"\n   cid: {item['cid']}"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def fmt_scholar(data: dict) -> str:
    papers = data.get("organic", [])
    header = f"Scholar search — {len(papers)} result{'s' if len(papers) != 1 else ''}"
    entries = []
    for item in papers:
        entry = (
            f"[{item.get('year', '?')}, {item.get('citedBy', 0)} citations] "
            f"{item.get('title', '')}"
        )
        if pub := item.get("publicationInfo"):
            entry += f"\n   {pub}"
        entry += f"\n   {item.get('link', '')}"
        if pdf := item.get("pdfUrl"):
            entry += f"\n   PDF: {pdf}"
        if snippet := item.get("snippet"):
            entry += f"\n   {snippet}"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def fmt_shopping(data: dict) -> str:
    shopping = data.get("shopping", [])
    header = f"Shopping search — {len(shopping)} result{'s' if len(shopping) != 1 else ''}"
    entries = []
    for item in shopping:
        entry = _title_line(item)
        if price := item.get("price"):
            entry += f"  — {price}"
        if source := item.get("source"):
            entry += f"\n   Source: {source}"
        if link := item.get("link"):
            entry += f"\n   {link}"
        if item.get("rating"):
            entry += f"\n   ★{item['rating']}"
            if item.get("ratingCount"):
                entry += f" ({item['ratingCount']} reviews)"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def fmt_reviews(data: dict) -> str:
    reviews = data.get("reviews", [])
    header = f"Reviews — {len(reviews)} review{'s' if len(reviews) != 1 else ''}"
    entries = []
    for item in reviews:
        rating = _clamp_rating(item.get("rating"))
        stars = "★" * rating + "☆" * (5 - rating)
        user = item.get("user", {}).get("name", "Anonymous")
        date = item.get("date", "")
        entry = f"{stars}  {user}  ({date})"
        if snippet := item.get("snippet"):
            entry += f"\n   {snippet}"
        likes = item.get("likes", 0)
        if likes:
            entry += f"\n   [{likes} likes]"
        entries.append(entry)

    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


def fmt_images(data: dict, image_notes: list[str] | None = None) -> str:
    """Text-only fallback for image search (used when Pillow is unavailable)."""
    images = data.get("images", [])
    notes = image_notes or []
    header = f"Image search — {len(images)} result{'s' if len(images) != 1 else ''}"
    entries = []
    for i, item in enumerate(images):
        entry = _fmt_image_entry(item)
        if i < len(notes):
            entry += f"\n   Image: [{notes[i]}]"
        entries.append(entry)
    body = "\n\n".join([header, *entries]) if entries else ""
    return body if body else fmt_fallback(data)


# ---------------------------------------------------------------------------
# Per-chunk formatters for multimodal assembly (images / lens)
# ---------------------------------------------------------------------------


def fmt_images_per_chunk(
    data: dict,
) -> tuple[str, list[str], list[dict], str]:
    """For ``images`` search in multimodal mode.

    Returns ``(header, chunks, items, footer)``:

    - ``chunks[i]`` is the text for one image result (to be interleaved with
      its downloaded image).
    - ``items[i]`` is the raw API item aligned with ``chunks[i]`` — callers
      pass it to ``download_images`` to fetch the actual image bytes.
    """
    images = data.get("images", [])
    header = f"Image search — {len(images)} result{'s' if len(images) != 1 else ''}"
    chunks = [_fmt_image_entry(item) for item in images]
    return header, chunks, list(images), ""


# Serper lens responses usually only carry an
# ``organic`` list (each item: ``title / link / source / imageUrl /
# thumbnailUrl``) — no ``exactMatches`` / ``visualMatches``, no snippet, no
# position.  Other Serper endpoints / future versions may expose those
# additional sections, so we handle them defensively: when they're present
# we tag chunks per section and adjust the header; when only ``organic`` is
# returned (the common case today) we fall back to the classic unlabeled
# form to avoid noisy ``[Page context]`` prefixes on every chunk.
_LENS_SECTIONS: tuple[tuple[str, str, str], ...] = (
    # (key, chunk tag, header count-label noun)
    ("exactMatches", "[Exact match]", "exact match"),
    ("visualMatches", "[Visual match]", "visual match"),
    ("organic", "[Page context]", "page"),
)


def fmt_lens_per_chunk(
    data: dict,
) -> tuple[str, list[str], list[dict], str]:
    """Format a Serper lens response for multimodal assembly.

    Returns ``(header, chunks, items, footer)`` where ``items[i]`` is the raw
    API dict corresponding to ``chunks[i]`` (used by the downloader to fetch
    ``imageUrl``).

    Behaviour depends on what the response contains:

    - **Organic-only** (the common case on Serper):
      chunks are plain ``title / source / link`` entries with no section
      tag; the header uses the classic ``"Reverse image search — N
      results"`` form.  ``_fmt_image_entry`` is used because lens organic
      items carry ``source`` (not ``snippet`` or ``position``) and look
      structurally like image-search results.

    - **Multi-section** (response also contains ``exactMatches`` and/or
      ``visualMatches``): each chunk is prefixed with ``[Exact match]``,
      ``[Visual match]``, or ``[Page context]`` so the LLM can reason about
      confidence, and the header breaks down counts per section
      (e.g. ``"Reverse image search — 2 exact matches, 3 pages"``).  Order
      follows ``_LENS_SECTIONS`` — highest confidence first.

    ``knowledgeGraph`` (e.g. ``"Golden Retriever"``) lands in the header;
    ``peopleAlsoAsk`` / ``relatedSearches`` in the footer.
    """
    present: list[tuple[str, str, str, list[dict]]] = [
        (key, tag, noun, data.get(key) or [])
        for key, tag, noun in _LENS_SECTIONS
    ]
    present = [(k, t, n, s) for k, t, n, s in present if s]

    only_organic = len(present) == 1 and present[0][0] == "organic"

    chunks: list[str] = []
    items: list[dict] = []
    counts: list[str] = []

    for _key, tag, noun, section in present:
        counts.append(_pluralize_count(len(section), noun))
        for item in section:
            entry = _fmt_image_entry(item)
            chunks.append(entry if only_organic else f"{tag} {entry}")
            items.append(item)

    total = len(chunks)
    if only_organic or not present:
        header_top = f"Reverse image search — {total} result{'s' if total != 1 else ''}"
    else:
        header_top = f"Reverse image search — {', '.join(counts)}"

    header_parts = [header_top]
    if kg := _fmt_kg(data.get("knowledgeGraph", {})):
        header_parts.append(kg)
    header = "\n\n".join(header_parts)

    footer_parts = [
        _fmt_paa(data.get("peopleAlsoAsk", [])),
        _fmt_related(data.get("relatedSearches", [])),
    ]
    footer = _join_nonempty(footer_parts)

    return header, chunks, items, footer


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


_RESULT_KEYS = ("organic", "images", "news", "videos", "places", "reviews", "shopping")


def fmt_fallback(data: dict) -> str:
    """Fallback formatter for empty responses and unknown search types."""
    has_any_results = any(data.get(k) for k in _RESULT_KEYS)
    if not has_any_results:
        return "No results found for this query."
    stripped = {
        k: v for k, v in data.items()
        if k not in ("credits", "searchParameters") and v
    }
    return json.dumps(stripped, ensure_ascii=False, indent=2)[:4000]


FORMATTERS: dict[str, Callable[[dict], str]] = {
    "search": fmt_search,
    "news": fmt_news,
    "videos": fmt_videos,
    "places": fmt_places,
    "maps": fmt_places,
    "reviews": fmt_reviews,
    "shopping": fmt_shopping,
    "scholar": fmt_scholar,
    "patents": fmt_scholar,
}
