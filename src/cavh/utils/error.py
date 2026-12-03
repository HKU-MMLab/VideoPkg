"""Sanitize upstream error messages before surfacing them to callers.

Why this exists
---------------
Upstream APIs (Serper, Jina, LLM backends) often surface error wording
that an agent can act on directly — e.g. ``"Query too long. Max 2048
characters."``, ``"API quota exhausted, contact admin"``, ``"No results
for this location"``.  Passing these through verbatim gives the agent's
LLM a natural-language signal it can reason over.

The alternative — a per-error ``if`` branch for every wording we see —
scales badly: upstream vendors add / change error strings without
warning, and we can never enumerate the full set.  A generic fuzzy
fallback (``"Search request failed, please try again"``) is worse: the
agent has no hint *why* it failed, so it blindly retries the same bad
query forever.

The right answer is a middle path:

  1. Keep specialised handlers for the handful of high-frequency errors
     whose exact agent-action matters (auth, rate limits, too-long-query,
     SSL cert, …).  Those get a hand-crafted message.
  2. For every *other* upstream error, pass the upstream wording through
     :func:`sanitize_upstream_message`, which strips implementation
     details (HTTP numbers, vendor names, raw JSON, URLs) but keeps the
     human-readable body.  The caller then surfaces it as
     ``f"Request failed: {sanitized}"``.

What counts as "implementation detail"
--------------------------------------
The public contract is:

- No HTTP status numbers (``HTTP 400``, ``HTTP/1.1 500``, etc.)
- No raw URLs (often include the backend host, which leaks which
  service we're proxying through)
- No JSON delimiters (``{`` / ``}`` / ``[`` / ``]``) — prevents an
  accidental ``f"...: {body}"`` from shipping a whole response body
- No backend vendor names (``serper``, ``jina``, ``openai``, …)

Anything else in the upstream message is kept as-is.  If sanitization
empties the string, callers should fall back to their generic message.
"""

from __future__ import annotations

import re

# Cap the sanitized string length — error messages are fed to an LLM
# as tool output, and a 2 KB error body would waste context for no
# real benefit.  200 is plenty for any hint worth keeping.
_MAX_LEN = 200

# Backend / vendor names we never want to surface.  Matched as whole
# words, case-insensitively.  If you add a new provider, add it here
# so its name doesn't leak via the sanitized fallback path.
_BACKEND_NAMES: tuple[str, ...] = (
    "serper",
    "jina",
    "jina_ai",
    "openai",
    "anthropic",
    "sglang",
    "vllm",
)

# Pre-compiled once at import — avoids re-building the same regex on
# every ``sanitize_upstream_message`` call.
_BACKEND_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
    for name in _BACKEND_NAMES
)

# Patterns to strip.  Order matters: URLs first (they may contain
# digits that would otherwise match the HTTP-number pattern), then
# HTTP-number tokens, then JSON delimiters.
_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bare URLs — the scheme + host leaks the backend identity; error
    # messages that genuinely need to cite a URL can rephrase without it.
    re.compile(r"https?://\S+", re.IGNORECASE),
    # "HTTP 400", "HTTP/1.1 500", "HTTPS 503" — HTTP status number tokens.
    # Requires a digit after the scheme to avoid stripping "HTTPS domain"
    # or "HTTPS-only site" which are legitimate natural-language phrases.
    re.compile(r"\bhttps?(?:/\d(?:\.\d)?)?\s+\d{3}\b", re.IGNORECASE),
    # Standalone "status 400", "code 1001" — similar idea but backend-agnostic.
    re.compile(r"\b(?:status|statuscode|code)\s*[:=]?\s*\d{3,4}\b", re.IGNORECASE),
    # JSON / array delimiters.  Keep quotes alone; they're valid prose.
    re.compile(r"[{}\[\]]"),
)


def sanitize_upstream_message(raw: str) -> str:
    """Clean an upstream API error message for display to an agent.

    Parameters
    ----------
    raw
        The raw error string as returned by the backend.  Usually the
        ``message`` field of the response body; callers pass whatever
        they've already unwrapped.

    Returns
    -------
    str
        The sanitized message.  **Empty string** when sanitization
        removed everything meaningful (pure punctuation, or only
        internal-detail tokens) — callers should treat ``""`` as "no
        useful hint" and fall back to their generic message.

    Notes
    -----
    - Case-insensitive for pattern + backend-name stripping.
    - Whole-word match for backend names — ``"jinja"`` won't be
      accidentally redacted even though ``"jina"`` is in the list.
    - Length cap: ~200 chars; anything longer is truncated with an
      ellipsis.  Error messages feeding an agent LLM don't need a book.
    """
    if not raw:
        return ""

    s = raw
    for pat in _STRIP_PATTERNS:
        s = pat.sub("", s)

    for pat in _BACKEND_PATTERNS:
        s = pat.sub("", s)

    # Collapse whitespace + trim leading/trailing punctuation left behind
    # by the strip patterns (``"failed: "`` → ``"failed"``).
    s = re.sub(r"\s+", " ", s).strip(" .,:;—-–")

    if len(s) > _MAX_LEN:
        s = s[:_MAX_LEN].rstrip() + "…"

    # If nothing word-like survived (string of punctuation), bail so the
    # caller falls back to its generic message.
    if not re.search(r"\w", s):
        return ""

    return s
