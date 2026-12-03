"""Rule-based preprocessing of Jina-produced markdown.

The pipeline goes like this:

  Jina reader → markdown (raw, with all the nav / cookie / footer noise)
       │
       │  preprocess(...)
       ▼
  clean markdown ready for the LLM extractor / summarizer

Design notes
------------
- We are working on *markdown* output from jina, not raw HTML, so rules
  are line-oriented (regex on stripped lines) instead of DOM-based.
- The rules are split into three tiers so every concern lives in one
  place:
    1. ``_process_images``        — drop image markdown, keep meaningful alts
    2. generic boilerplate rules  — applied on every page
    3. per-host specialisations   — wikipedia / arxiv / news / github
- Truncation is a last step, at a paragraph boundary, with an explicit
  ``[content truncated …]`` marker so the LLM downstream knows something
  was lost.

Everything is a pure function: no I/O, no state, safe to call
concurrently.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

# ---------------------------------------------------------------------------
# Image handling — drop image markdown, keep meaningful alts
# ---------------------------------------------------------------------------

_IMAGE_LINK_RE = re.compile(
    r"\[!\[(?P<alt>[^\]]*)\]\([^\)]*\)\]\([^\)]*\)"
)

_IMAGE_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\([^\)]*\)"
)

_IMG_EXT_RE = re.compile(r"\.(svg|png|jpe?g|gif|webp|ico|bmp)$", re.IGNORECASE)
_AUTO_ALT_RE = re.compile(r"^Image\s*\d*", re.IGNORECASE)


def _is_meaningful_alt(alt: str) -> bool:
    """Return True if image alt text carries real information worth
    surfacing to the LLM as ``[Image: ...]``.

    Rejects: empty / very short alts, jina's ``Image 3`` auto-captions,
    and filename-shaped alts like ``cover.png``.
    """
    alt = alt.strip()
    if not alt or len(alt) < 20:
        return False
    if _AUTO_ALT_RE.match(alt):
        return False
    if _IMG_EXT_RE.search(alt):
        return False
    return True


def _process_images(text: str) -> str:
    """Remove image markdown; keep meaningful alt text as ``[Image: ...]``."""

    def _repl_image_link(_: re.Match[str]) -> str:
        return ""

    def _repl_image(m: re.Match[str]) -> str:
        alt = m.group("alt").strip()
        if _is_meaningful_alt(alt):
            return f"[Image: {alt}]"
        return ""

    text = _IMAGE_LINK_RE.sub(_repl_image_link, text)
    text = _IMAGE_RE.sub(_repl_image, text)
    return text


# ---------------------------------------------------------------------------
# Generic boilerplate rules
# ---------------------------------------------------------------------------

# 3+ consecutive markdown bullet-link lines → navbar / sidebar.
_NAV_LINK_BLOCK_RE = re.compile(
    r"((?:^[ \t]*\*[ \t]+\[.*?\]\(.*?\)[ \t]*$\n?){3,})",
    re.MULTILINE,
)

# Noise single-line patterns (checked against ``stripped`` line).
# These are site-agnostic — they show up on almost every CMS / forum /
# blog / news site.  Kept broad but strictly anchored with ``^...$`` so
# we don't accidentally swallow a line that happens to *mention* one of
# these phrases in running prose.
_NOISE_LINE_PATTERNS: list[re.Pattern[str]] = [
    # Accessibility / navigation skip-links.
    re.compile(r"^(skip to .*|jump to .*)$", re.IGNORECASE),
    re.compile(r"^(main menu|move to sidebar.*)$", re.IGNORECASE),
    re.compile(r"^(navigation|appearance|search)$", re.IGNORECASE),
    re.compile(r"^(toggle .* subsection)$", re.IGNORECASE),
    # Account / auth CTAs.
    re.compile(
        r"^(create account|log ?in|sign ?in|sign ?up|register|subscribe|newsletter)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(sign in to (?:continue|comment|read|reply))$", re.IGNORECASE),
    re.compile(r"^(subscribe to (?:read|continue|our newsletter))$", re.IGNORECASE),
    re.compile(r"^(create (?:a )?free account)$", re.IGNORECASE),
    # Donate / contribute / personal tools.
    re.compile(r"^(donate|personal tools|contribute)$", re.IGNORECASE),
    # Legal / footer.
    re.compile(r"^(cookie[s]? policy|privacy(?: policy)?|terms of use|"
               r"terms(?: of service)?|disclaimer|imprint|impressum)$",
               re.IGNORECASE),
    re.compile(r"^©\s*\d{4}.*?(all rights reserved|inc\.?|ltd\.?|llc\.?)?\.?$",
               re.IGNORECASE),
    re.compile(r"^all rights reserved\.?$", re.IGNORECASE),
    # Cookie banner wording.
    re.compile(
        r"^(we use cookies.*|this (?:site|website) uses cookies.*|"
        r"accept (?:all )?cookies|decline(?: all)?|manage (?:your )?preferences)$",
        re.IGNORECASE,
    ),
    # Advertising markers.
    re.compile(r"^(advertisement|sponsored(?: content)?|ads? by google|"
               r"ads? by .+|paid content)$",
               re.IGNORECASE),
    # Social share / follow buttons.
    re.compile(r"^(share(?: this)?(?: article| post| story)?|tweet|"
               r"pin(?: it)?|copy link|email(?: this)?|print(?: this)?)$",
               re.IGNORECASE),
    re.compile(r"^(follow (?:us|on) .+|follow .+ on (?:twitter|x|facebook|linkedin))$",
               re.IGNORECASE),
    # Article-level UI.
    re.compile(r"^(edit this page|back to top|read more|continue reading|"
               r"read full article|show more|show less|load more)$",
               re.IGNORECASE),
    re.compile(r"^(table of contents|contents)$", re.IGNORECASE),
    re.compile(r"^(show|hide|expand|collapse)$", re.IGNORECASE),
    # Miscellaneous placeholder noise.
    re.compile(r"^loading\.{0,3}$", re.IGNORECASE),
    re.compile(r"^\[object object\]$", re.IGNORECASE),
]

# A standalone markdown link ``[text](url)`` on its own line counts as
# navigation if the text matches one of these well-known CTA phrases.
_NOISE_LINK_RE = re.compile(
    r"^\[(?P<text>[^\]]*)\]\([^\)]*\)\s*$"
)

_NOISE_LINK_TEXTS: frozenset[str] = frozenset({
    # Skip / back.
    "jump to content", "skip to content", "skip to main content",
    "skip to navigation", "skip navigation", "back to top",
    "jump to navigation",
    # Account / auth.
    "search", "donate", "create account", "log in", "sign in", "sign out",
    "register", "subscribe", "edit links",
    # Share / follow.
    "share", "tweet", "copy link", "email this", "print this",
    "follow us", "follow",
})

# Standalone noise phrases that aren't formatted as markdown links.
_NOISE_STANDALONE_RE = re.compile(
    r"^("
    r"Actions|General|Print/export|In other projects|"
    r"From Wikipedia, the free encyclopedia|"
    r"\d+ languages?"
    r")\s*$",
    re.IGNORECASE,
)

# Checkbox-navigation list items.  Only drop them when the inner text
# *looks like* a navigation label (short + contains known nav keywords)
# — a long "- [x] Implement feature X" TODO item in a GitHub issue
# should be preserved.
_CHECKBOX_NAV_RE = re.compile(
    r"^-\s*\[[ x]\]\s*(.+)$", re.IGNORECASE,
)

_NAV_CHECKBOX_KEYWORDS: tuple[str, ...] = (
    "main menu", "appearance", "search", "sidebar",
    "toggle", "personal tools", "language",
    "table of contents", "tools", "english",
)


# ---------------------------------------------------------------------------
# Wikipedia-specific rules
# ---------------------------------------------------------------------------

_WIKI_TAIL_SECTIONS_RE = re.compile(
    r"^#{1,3}\s+(?:Navigation menu|Categories)\s*$",
    re.IGNORECASE,
)

_WIKI_TOC_SECTION_RE = re.compile(
    r"^#{1,3}\s+(?:Contents|Table of contents)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# arxiv-specific rules
# ---------------------------------------------------------------------------

# arxiv abs pages come with a sidebar of "Access Paper", "View PDF",
# "HTML (experimental)", "TeX Source" links and a "Bibliographic Tools"
# expandable that pollutes the start of the markdown.  The abs page also
# ends with "About", "Help", "Privacy Policy" etc. — those are caught by
# the generic rules, but we also drop arxiv's distinctive footnotes.
_ARXIV_NOISE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^(Access Paper|View (?:PDF|HTML|TeX Source)|HTML \(experimental\)|"
        r"TeX Source|Other Formats|Export BibTeX Citation|"
        r"Bibliographic Tools|Code, Data, Media|Demos|Related Papers|"
        r"About arXivLabs|arXivLabs:? experimental projects with community "
        r"collaborators|Operated by.+|About|Help|Contact|Subscribe)$",
        re.IGNORECASE,
    ),
    # "[Submitted on ... (v1), last revised ...]" metadata line:
    # useful — keep.  (No pattern needed, here for reference.)
    # Cornell / arxiv institutional banners.
    re.compile(r"^(Which authors of this paper are endorsers\?)$", re.IGNORECASE),
    re.compile(r"^(Disable MathJax.*)$", re.IGNORECASE),
    re.compile(r"^(Copyright|Privacy Policy|Web Accessibility Assistance)$",
               re.IGNORECASE),
]

_ARXIV_TAIL_SECTIONS_RE = re.compile(
    r"^#{1,3}\s+"
    r"(?:Bookmark|Bibliographic and Citation Tools|Code, Data and Media Associated "
    r"with this Article|Demos|Related Papers|About arXivLabs)"
    r"\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# GitHub-specific rules
# ---------------------------------------------------------------------------

_GITHUB_NOISE_PATTERNS: list[re.Pattern[str]] = [
    # Repo header UI.
    re.compile(r"^(Star|Unstar|Watch|Unwatch|Fork|Sponsor|Notifications)$",
               re.IGNORECASE),
    # Issue/PR UI.
    re.compile(r"^(New issue|Open issue|Have a question about this project\??|"
               r"Sign up for a free GitHub account.*|"
               r"Sign up for free to join this conversation on GitHub\.?|"
               r"Already have an account\??|Sign in to comment|"
               r"Please sign in to comment.*)$",
               re.IGNORECASE),
    # Issue/PR labels / actions.
    re.compile(r"^(Labels|Assignees|Projects|Milestone|Development|"
               r"Notifications|Participants|Reviewers|Linked pull requests|"
               r"Linked issues)$",
               re.IGNORECASE),
    # Footer nav.
    re.compile(
        r"^(Terms|Privacy|Security|Status|Docs|Contact|Manage cookies|"
        r"Do not share my personal information|Pricing|API|Training|Blog|"
        r"About|Company|GitHub, Inc\..*|© \d{4} GitHub, Inc\..*)$",
        re.IGNORECASE,
    ),
    # Action buttons around comments.
    re.compile(r"^(Reply|Quote reply|Edit|Delete|Report|Hide|Block user|"
               r"Unsubscribe|You can't perform that action at this time\.?)$",
               re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# News-site rules (best-effort; news sites are very heterogeneous)
# ---------------------------------------------------------------------------

_NEWS_NOISE_PATTERNS: list[re.Pattern[str]] = [
    # Paywalls / subscription prompts.
    re.compile(r"^(subscribe (?:to|for|now).*|"
               r"get (?:full|unlimited) access.*|"
               r"only \$\d.*(?:week|month|year).*|"
               r"continue reading for (?:free|just).*)$",
               re.IGNORECASE),
    # Related / recommended blocks (often appear as short standalone lines).
    re.compile(r"^(related(?: articles| stories| reading)?|"
               r"more (?:from|like) this|"
               r"recommended for you|you may (?:also )?like|"
               r"read next|more stories|top stories|most read|trending)$",
               re.IGNORECASE),
    # Author / byline UI.
    re.compile(r"^(by the (?:editors|staff))$", re.IGNORECASE),
    # Newsletter embed prompts.
    re.compile(r"^(sign up for (?:our )?newsletter.*|"
               r"get the (?:latest|best) (?:news|stories).*in your inbox.*)$",
               re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------


def _drop_noise_lines(
    text: str,
    *,
    extra_patterns: list[re.Pattern[str]] | None = None,
    tail_heading_re: re.Pattern[str] | None = None,
    toc_heading_re: re.Pattern[str] | None = None,
) -> str:
    """Single-pass line filter with optional tail/TOC-section elision.

    *extra_patterns* is merged with the site-agnostic ``_NOISE_LINE_PATTERNS``.

    If *tail_heading_re* is provided, every line at or after a matching
    heading (until the *next* heading that does not match ``tail_heading_re``)
    is dropped — this is how we strip Wikipedia's "Navigation menu" /
    "Categories" sections and arxiv's "Bibliographic Tools" block.

    Similarly for *toc_heading_re* (drops "Contents" blocks whose lines are
    all bullet-links to section anchors).
    """
    patterns = list(_NOISE_LINE_PATTERNS)
    if extra_patterns:
        patterns.extend(extra_patterns)

    lines = text.split("\n")
    cleaned: list[str] = []
    blank_run = 0
    in_tail_section = False
    in_toc = False

    for line in lines:
        stripped = line.strip()

        if in_tail_section and tail_heading_re is not None:
            if re.match(r"^#{1,3}\s+", stripped) and not tail_heading_re.match(stripped):
                in_tail_section = False
            else:
                continue
        if tail_heading_re is not None and tail_heading_re.match(stripped):
            in_tail_section = True
            continue

        if in_toc and toc_heading_re is not None:
            if re.match(r"^#{1,3}\s+", stripped) and not toc_heading_re.match(stripped):
                in_toc = False
            else:
                continue
        if toc_heading_re is not None and toc_heading_re.match(stripped):
            in_toc = True
            continue

        if not stripped:
            blank_run += 1
            if blank_run <= 2:
                cleaned.append("")
            continue
        blank_run = 0

        if any(p.match(stripped) for p in patterns):
            continue

        if _NOISE_STANDALONE_RE.match(stripped):
            continue

        link_m = _NOISE_LINK_RE.match(stripped)
        if link_m and link_m.group("text").strip().lower() in _NOISE_LINK_TEXTS:
            continue

        bullet_link = re.match(r"^\*\s+\[([^\]]*)\]\(", stripped)
        if bullet_link and bullet_link.group(1).strip().lower() in _NOISE_LINK_TEXTS:
            continue

        if stripped.startswith("[]("):
            continue

        cb = _CHECKBOX_NAV_RE.match(stripped)
        if cb:
            inner = cb.group(1).strip()
            if len(inner) < 60 and any(
                kw in inner.lower() for kw in _NAV_CHECKBOX_KEYWORDS
            ):
                continue
            if re.match(r"^\d+\s+languages?\s*$", inner, re.IGNORECASE):
                continue

        cleaned.append(line)

    result = "\n".join(cleaned).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


# ---------------------------------------------------------------------------
# Host classification
# ---------------------------------------------------------------------------


def _host_of(url: str | None) -> str:
    if not url:
        return ""
    try:
        host = urlsplit(url).netloc.lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def _classify_host(host: str) -> str:
    """Return a coarse category for per-host rules: ``wikipedia`` /
    ``arxiv`` / ``github`` / ``news`` / ``""``.

    We keep this conservative: domains we don't explicitly recognise fall
    through to ``""`` (generic rules only).  Better to under-clean than
    to over-clean and drop real content.
    """
    if not host:
        return ""
    if host.endswith("wikipedia.org") or host.endswith("wikimedia.org"):
        return "wikipedia"
    if host.endswith("arxiv.org"):
        return "arxiv"
    if host == "github.com" or host.endswith(".github.com") or host.endswith(".github.io"):
        return "github"
    # News sites vary wildly; we only opt a small allow-list in for now.
    # Others can be added on demand.
    news_suffixes = (
        "bbc.com", "bbc.co.uk", "nytimes.com", "reuters.com", "cnn.com",
        "techcrunch.com", "theverge.com", "wired.com", "arstechnica.com",
        "bloomberg.com", "economist.com", "ft.com", "wsj.com",
    )
    if any(host == suf or host.endswith("." + suf) for suf in news_suffixes):
        return "news"
    return ""


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------


def _truncate_at_paragraph(text: str, max_chars: int) -> str:
    """Truncate *text* to *max_chars* at the nearest paragraph (or line)
    boundary and append an explicit truncation marker.

    The marker tells the downstream LLM the full length in characters so
    it can decide whether to ask for a follow-up read (sub-URL) rather
    than answering from partial context.
    """
    original_len = len(text)
    if original_len <= max_chars:
        return text

    cut = text.rfind("\n\n", 0, max_chars)
    if cut <= 0:
        cut = text.rfind("\n", 0, max_chars)
    if cut <= 0:
        cut = max_chars
    truncated = text[:cut].rstrip()
    marker = (
        f"\n\n[content truncated — showing first {cut:,} of "
        f"{original_len:,} characters]"
    )
    return truncated + marker




_FALLBACK_CHARS_PER_TOKEN = 1.7


# Small module-level cache of the tiktoken encoder.  A ``None`` sentinel
# marks "we tried to import, it failed" so we only pay the ImportError
# path once per process.  Set lazily inside ``_get_encoder``.
_ENCODER: Any = False   # False = not tried yet; None = failed; else encoder


def _get_encoder() -> Any:
    """Return a tiktoken encoder instance, or ``None`` if tiktoken isn't
    installed.  Cached after the first call so the import / BPE-table
    load only happens once per process."""
    global _ENCODER
    if _ENCODER is False:
        try:
            import tiktoken
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER = None
    return _ENCODER


def _count_tokens(text: str) -> int | None:
    """Return an estimated token count for *text*, or ``None`` if the
    estimator isn't available.

    ``None`` is deliberate: callers should treat absence of an
    estimate as "fall back to char-ratio heuristic", not "assume zero
    tokens and ship the text unchecked".
    """
    enc = _get_encoder()
    if enc is None:
        return None
    return len(enc.encode(text))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Token-accurate counterpart to ``_truncate_at_paragraph``.

    Strategy:
      1. Count tokens with tiktoken; if already under budget, return.
      2. Decode the first ``max_tokens`` tokens back to text — this gets
         us to the right ballpark but lands mid-sentence.
      3. Re-align to the nearest paragraph (``\\n\\n``) or line boundary
         to keep the markdown readable.
      4. Append a ``[content truncated — X of Y tokens]`` marker so the
         LLM (and any log readers) can tell the content is incomplete.

    Fallback path when tiktoken is unavailable: estimate the allowed
    char count as ``max_tokens * _FALLBACK_CHARS_PER_TOKEN`` and re-use
    ``_truncate_at_paragraph``.  The marker in this case is char-framed
    (still clearer than silent truncation).
    """
    if max_tokens <= 0:
        return text

    enc = _get_encoder()
    if enc is None:
        # Fallback: CJK-worst char ratio keeps us under-budget.
        max_chars = int(max_tokens * _FALLBACK_CHARS_PER_TOKEN)
        return _truncate_at_paragraph(text, max_chars)

    token_ids = enc.encode(text)
    total_tokens = len(token_ids)
    if total_tokens <= max_tokens:
        return text

    head_token_count = max_tokens
    head_text = enc.decode(token_ids[:head_token_count])

    # Prefer paragraph boundary; fall back to line, then hard cut.
    cut = head_text.rfind("\n\n")
    if cut <= len(head_text) // 2:   # rfind too close to start = bad cut
        cut = head_text.rfind("\n")
    if cut <= 0:
        cut = len(head_text)
    truncated = head_text[:cut].rstrip()

    marker = (
        f"\n\n[content truncated — showing first ~{max_tokens:,} of "
        f"~{total_tokens:,} tokens]"
    )
    return truncated + marker


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def preprocess(
    markdown: str,
    *,
    url: str | None = None,
    max_chars: int = 0,
    max_tokens: int = 0,
) -> str:
    """Clean a jina-markdown page for LLM consumption.

    Pipeline
    --------
    1. Image markdown is dropped; meaningful alts survive as ``[Image: …]``.
    2. Consecutive navigation bullet-link blocks (3+ lines) are collapsed
       to a blank line.
    3. Line-level noise rules are applied — generic rules everywhere, plus
       per-host rules (``wikipedia`` / ``arxiv`` / ``github`` / ``news``)
       when the URL is recognised.
    4. Tail sections (Wikipedia's "Navigation menu" / "Categories",
       arxiv's "Bibliographic Tools" block) are elided wholesale.
    5. Optional char truncation (cheap, run first to prevent tokenising
       absurdly long inputs).
    6. Optional token truncation via tiktoken — the authoritative cap
       that keeps CJK / code pages inside the LLM's context window.

    Parameters
    ----------
    markdown
        The raw ``content`` field from the Jina reader response.
    url
        The source URL (used only for host classification).  ``None``
        disables per-host rules — generic rules still run.
    max_chars
        If positive, cap the cleaned output to this char length.  ``0``
        means "no char cap".  Coarse but cheap (O(n)).
    max_tokens
        If positive, additionally cap the cleaned output to this token
        count.  ``0`` means "no token cap".  Uses tiktoken
        (``cl100k_base``) when available; falls back to a conservative
        ``1.7 chars/token`` heuristic otherwise.  Runs AFTER
        ``max_chars`` so we don't waste tokenizer cycles on multi-MB
        inputs.

    Returns
    -------
    str
        Cleaned markdown, safe to pass to the LLM summarizer / extractor.
    """
    if not markdown:
        return ""

    text = _process_images(markdown)
    text = _NAV_LINK_BLOCK_RE.sub("\n", text)

    host = _host_of(url)
    category = _classify_host(host)

    extra_patterns: list[re.Pattern[str]] = []
    tail_re: re.Pattern[str] | None = None
    toc_re: re.Pattern[str] | None = _WIKI_TOC_SECTION_RE

    if category == "wikipedia":
        tail_re = _WIKI_TAIL_SECTIONS_RE
    elif category == "arxiv":
        extra_patterns.extend(_ARXIV_NOISE_PATTERNS)
        tail_re = _ARXIV_TAIL_SECTIONS_RE
    elif category == "github":
        extra_patterns.extend(_GITHUB_NOISE_PATTERNS)
    elif category == "news":
        extra_patterns.extend(_NEWS_NOISE_PATTERNS)

    text = _drop_noise_lines(
        text,
        extra_patterns=extra_patterns,
        tail_heading_re=tail_re,
        toc_heading_re=toc_re,
    )

    if max_chars > 0:
        text = _truncate_at_paragraph(text, max_chars)
    if max_tokens > 0:
        text = _truncate_to_tokens(text, max_tokens)

    return text
