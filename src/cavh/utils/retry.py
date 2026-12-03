"""Transient-error retry primitive for provider HTTP calls.

Scope
-----
Some provider failures are temporary — server 5xx, upstream timeout,
TCP reset mid-response — and retrying once or twice rescues a large
fraction of them without any caller intervention.  Others are
permanent (SSL cert invalid, 404, 400 bad query) and retrying just
burns time and quota.  This module draws the line.

What counts as transient
------------------------
- HTTP status >= 500 (server side failure)
- HTTP 408 (request timeout), 429 (rate limit), 504 (gateway timeout)
- Client-side ``httpx.TimeoutException``, ``httpx.ConnectError``,
  ``httpx.RemoteProtocolError``, ``httpx.ReadError``
- ``asyncio.TimeoutError`` (wrapping of the above in some stacks)

Everything else — 4xx client errors that aren't 408/429, ``ValueError``
from our own validation, ``InvalidURLError``, auth failures — is
treated as permanent and bubbles up on the first attempt.

Backoff
-------
Jittered exponential backoff keeps retry storms from colliding when
many clients fail at once:

    delay_n = base * 2^(n-1) + uniform(0, jitter)

With ``base=1s`` and ``jitter=0.3s``:

    retry 1: sleep 1.0 - 1.3 s
    retry 2: sleep 2.0 - 2.3 s

Two attempts cap the worst-case added latency to ~3.3 s while catching
the overwhelming majority of transient failures (the second retry
succeeds <1% of the time in empirical data — third+ isn't worth the
complexity).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)


T = TypeVar("T")


class TransientError(Exception):
    """Marker exception: the caller should treat this as retry-eligible.

    Providers raise this (typically by wrapping an HTTP 5xx) when they
    recognise an error as worth retrying.  The retry helper catches it
    and tries again; if retries exhaust, it's re-raised unchanged so
    the caller still sees the original context.
    """


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


# HTTP status codes worth a retry — same rule for any provider:
#   408 — request-timeout.
#   429 — rate-limit; jittered backoff is exactly how the caller is
#         supposed to recover.
#   504 — upstream gateway timeout.
#   5xx — server-side failure, usually transient.
# Other 4xx are client-side and permanent (400 bad query, 401 auth,
# 404 missing, etc.) — retrying just wastes time.
RETRIABLE_STATUSES: frozenset[int] = frozenset({408, 429, 504})


def is_retriable_status(status_code: int) -> bool:
    """Return True for HTTP statuses worth retrying with backoff."""
    return status_code in RETRIABLE_STATUSES or status_code >= 500


def is_transient_exception(exc: BaseException) -> bool:
    """Return True when *exc* is a client-side transient error worth retrying.

    HTTP-status-level decisions (5xx / 408 / 429) are NOT handled here —
    those belong in the provider, which sees the actual response.  This
    helper exists for network-level faults: timeouts, resets, DNS
    blips.  Callers wrap the provider call in ``retry_async`` so both
    classes of failures funnel through the same backoff.
    """
    if isinstance(exc, TransientError):
        return True
    if isinstance(exc, asyncio.TimeoutError):
        return True
    # httpx's exception hierarchy is broad; we specifically catch
    # transport + timeout failures.  Business errors (HTTPStatusError)
    # are NOT caught — the provider already classified them and made
    # the "raise TransientError for 5xx" decision.
    if isinstance(exc, (
        httpx.TimeoutException,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
    )):
        return True
    return False


# ---------------------------------------------------------------------------
# Retry loop
# ---------------------------------------------------------------------------


async def retry_async(
    fn: Callable[[int], Awaitable[T]],
    *,
    max_retries: int,
    base_delay_s: float,
    jitter_s: float,
) -> T:
    """Invoke ``fn(attempt)`` with exponential backoff on transient errors.

    Parameters
    ----------
    fn
        Async callable that takes ``attempt: int`` (0 = first call,
        1 = first retry, …) and returns the success value.  Raises
        when the attempt fails — the raised exception's transient-ness
        determines whether we retry.  The ``attempt`` argument is
        passed in so the caller can label its own logs
        (e.g. encode it into the ``operation`` field).
    max_retries
        Upper bound on retries — NOT total calls.  ``max_retries=2``
        means up to 3 calls total.
    base_delay_s
        Base for the exponential schedule.  First retry waits
        ``base_delay_s`` (plus jitter), second waits ``base * 2``,
        third ``base * 4``, etc.
    jitter_s
        Uniform random extra delay added to each sleep.  Breaks up
        synchronised retry storms when many clients fail at once.

    Behaviour
    ~~~~~~~~~
    - Non-transient exceptions re-raise immediately (no retry).
    - Transient exceptions either sleep + retry (if attempts remain)
      or re-raise the *original* exception verbatim (so the caller
      sees the real error, not a wrapped "gave up" message).
    - On success, ``fn``'s return value is returned unchanged.
    """
    attempt = 0
    while True:
        try:
            return await fn(attempt)
        except BaseException as exc:
            if not is_transient_exception(exc):
                raise
            if attempt >= max_retries:
                # Unwrap TransientError back to the underlying provider
                # exception.  ``TransientError`` is an internal signal
                # ("retry me") — the CALLER expects its domain type
                # (e.g. ``LinkReaderError``) so their ``except
                # LinkReaderError:`` branches still fire.  Chain via
                # ``__cause__`` (set by ``raise X from Y`` in the
                # provider) keeps the stack trace intact.
                if isinstance(exc, TransientError) and exc.__cause__ is not None:
                    raise exc.__cause__ from None
                raise
            delay = base_delay_s * (2 ** attempt) + random.uniform(0, jitter_s)
            logger.info(
                "Transient error (%s); retry %d/%d in %.2fs",
                type(exc).__name__, attempt + 1, max_retries, delay,
            )
            await asyncio.sleep(delay)
            attempt += 1
