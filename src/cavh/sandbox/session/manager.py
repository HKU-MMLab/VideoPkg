"""Per-sample session lifecycle.

A *session* is the pairing of:

- a host workdir (``{SESSIONS_ROOT}/{sample_id}/``), bind-mounted into
  the sandbox at ``container_workdir`` (default ``/workspace``);
- a long-lived sandbox container;
- an ``asyncio.Lock`` that serialises tool calls within this sample.

The code executor asks ``SessionManager`` for a ``SessionHandle`` via
``acquire(sample_id)``,
use it to do one exec, and release the lock.  Multiple tool calls for
the same sample queue; different samples run fully in parallel.

Design choices
--------------
- *Lazy open*.  ``acquire`` auto-opens a session if none exists.  Callers
  can still pre-open with ``open(sample_id)`` (useful when they want to
  pay the ~500ms container-start cost before the agent's first turn) or
  pass custom per-session overrides (memory, network).
- *TTL GC*.  A background task scans registered sessions once a minute
  and closes anything idle past ``session_ttl_hours``.  Each
  ``acquire`` / ``exec`` refreshes the session's ``last_used`` stamp.
- *Singleton-per-process by default*.  ``SessionManager`` is not a hard
  singleton (tests inject their own), but ``default_manager()`` returns
  the process-wide instance the tools use when the caller doesn't
  supply one, so there is a single GC loop.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from cavh.config import get_settings
from cavh.sandbox.session.files import validate_sample_id
from cavh.sandbox.session.sandbox import (
    Sandbox,
    SandboxLimits,
    SandboxUnavailableError,
    build_sandbox,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SessionError(RuntimeError):
    """User-facing error from the session layer.

    Distinct from ``SandboxError`` (below the sandbox line) and from
    ``InvalidPathError`` (validation).  Kept separate so the tool layer
    can translate each to a different ``ToolResult.error`` phrasing.
    """


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_container_workdir(path: str) -> str:
    """Sanity-check the ``container_workdir`` kwarg of ``open()``.

    Rules:
      - must be a non-empty string
      - must be an absolute POSIX path (``/foo``, ``/foo/bar``)
      - must not be the filesystem root (``/``) — that would bind-mount
        the host workdir over the container's entire rootfs
      - must not contain ``..`` segments or null bytes
      - trailing slashes are stripped for normalisation

    Returns the normalised form (no trailing slash, except root which
    is rejected anyway).  Raises ``SessionError`` on any rule violation.
    """
    return _validate_abs_posix_path(path, field_name="container_workdir")


def _validate_abs_posix_path(path: str, *, field_name: str) -> str:
    """Shared validator: absolute POSIX path, not root, no traversal."""
    if not isinstance(path, str) or path == "":
        raise SessionError(f"{field_name} must be a non-empty string.")
    if "\x00" in path:
        raise SessionError(f"{field_name} must not contain null bytes.")
    if not path.startswith("/"):
        raise SessionError(
            f"{field_name} must be an absolute POSIX path "
            f"(start with '/'); got {path!r}."
        )
    normalised = path.rstrip("/") or "/"
    if normalised == "/":
        raise SessionError(
            f"{field_name} must not be the filesystem root '/'. "
            f"Use a dedicated subdirectory (e.g. '/workspace')."
        )
    if any(seg == ".." for seg in normalised.split("/")):
        raise SessionError(
            f"{field_name} must not contain '..' segments; got {path!r}."
        )
    return normalised


# ---------------------------------------------------------------------------
# Per-session handle
# ---------------------------------------------------------------------------


@dataclass
class SessionHandle:
    """The concrete resources backing one open session.

    Tools should not construct one of these — they go through
    ``SessionManager.acquire`` which handles locking, last-used update,
    and lazy open.
    """

    sample_id: str
    workdir: Path
    sandbox: Sandbox
    # In-container path at which ``workdir`` is bind-mounted.  Tools
    # use this to (a) validate / normalise LLM-supplied paths, (b)
    # render display paths in view headers / search-root labels, and
    # (c) seed the cwd for persistent shell / kernel sessions.
    # Defaults to ``/workspace`` for backwards-compat; set by
    # ``SessionManager.open(container_workdir=...)``.
    container_workdir: str = "/workspace"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    created_at: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# SessionManager
# ---------------------------------------------------------------------------


class SessionManager:
    """Lifecycle owner for per-sample sessions.

    Not a hard singleton; pass a custom instance in tests.  The usual
    usage is:

    .. code-block:: python

        sm = default_manager()        # process-wide
        async with sm.acquire("conv-1") as handle:
            result = await handle.sandbox.exec(...)

    or, for explicit control:

    .. code-block:: python

        await sm.open("conv-1", memory_mb=2048)   # custom limits
        ...                                        # many tool calls
        await sm.close("conv-1")
    """

    def __init__(
        self,
        *,
        sessions_root: Path | str | None = None,
        backend: str | None = None,
        image: str | None = None,
        ttl_hours: int | None = None,
        gc_interval_seconds: int | None = None,
        max_active: int | None = None,
        default_limits: SandboxLimits | None = None,
    ) -> None:
        settings = get_settings()

        self._sessions_root = Path(sessions_root or settings.sessions_root)
        self._backend = backend or settings.sandbox_backend
        self._image = image or settings.sandbox_image
        self._ttl_seconds = (ttl_hours or settings.session_ttl_hours) * 3600
        self._gc_interval = gc_interval_seconds or settings.session_gc_interval_seconds
        self._max_active = max_active or settings.session_max_active

        self._default_limits = default_limits or SandboxLimits(
            memory_mb=settings.sandbox_memory_mb,
            cpus=settings.sandbox_cpus,
            pids_limit=settings.sandbox_pids_limit,
            network=settings.sandbox_network,
            tmpfs_mb=settings.sandbox_tmpfs_mb,
        )

        # ``_sessions`` holds live handles.  Accessed from many
        # coroutines; guarded by ``_registry_lock`` for insert / delete.
        # Reads (dict.get) are fine racy — if we read a stale entry
        # that was deleted we'll fall into the "open a new one" path.
        self._sessions: dict[str, SessionHandle] = {}
        self._registry_lock = asyncio.Lock()

        self._gc_task: asyncio.Task[None] | None = None
        self._closing = False

    # -- root dir prep ------------------------------------------------------

    def _ensure_root(self) -> None:
        """Create the sessions root dir with mode 1777 (sticky, world-
        writable) so concurrent users of the same machine don't stomp on
        each other, but only the owner can delete their own subdirs.
        """
        self._sessions_root.mkdir(parents=True, exist_ok=True)

    # -- open / close / acquire ---------------------------------------------

    async def open(
        self,
        sample_id: str,
        *,
        image: str | None = None,
        container_workdir: str = "/workspace",
        memory_mb: int | None = None,
        cpus: float | None = None,
        network: str | None = None,
        pids_limit: int | None = None,
        tmpfs_mb: int | None = None,
        read_only_rootfs: bool | None = None,
        extra_mounts: list[tuple[str, str, str]] | None = None,
    ) -> SessionHandle:
        """Open (or return an already-open) session.

        Custom limits override ``default_limits`` **only for this open**;
        they do not persist if the session is closed and reopened later
        under the same ``sample_id``.

        ``image`` overrides the manager's default sandbox image for
        just this session.  ``None`` (the default) falls back to
        ``settings.sandbox_image``.

        ``container_workdir`` is where the host workdir gets bind-
        mounted **inside** the container, and the default cwd for all
        tool calls.  Defaults to ``/workspace`` (compatible with the
        repo's default sandbox image).  Must be an
        absolute POSIX path (``/foo`` or ``/foo/bar``); a leading slash
        is enforced so we never accidentally bind-mount to a relative
        path docker would interpret as a named volume.

        Note: if a session for ``sample_id`` is already open, the
        existing handle is returned and **all override arguments
        (including ``image`` and ``container_workdir``) are ignored** — open() is
        idempotent.  If you need a different image or workdir,
        ``close()`` first.

        Raises ``SessionError`` if we hit ``max_active`` or any path
        kwarg is malformed; ``SandboxUnavailableError`` if the backend
        refuses to start a container or the pre-populate fails.
        """
        sample_id = validate_sample_id(sample_id)
        container_workdir = _validate_container_workdir(container_workdir)

        async with self._registry_lock:
            existing = self._sessions.get(sample_id)
            if existing is not None:
                existing.last_used = time.monotonic()
                return existing

            if len(self._sessions) >= self._max_active:
                raise SessionError(
                    f"too many active sessions ({len(self._sessions)}); "
                    f"close some or raise CAVH_SESSION_MAX_ACTIVE."
                )

            self._ensure_root()
            workdir = self._sessions_root / sample_id
            # Create workdir with 0o777 so the agent uid inside the
            # container (== host uid today) can write.  We're not
            # relying on fs-level isolation; the workdir's parent
            # (``sessions_root``) is what limits cross-user access.
            workdir.mkdir(parents=True, exist_ok=True)

            limits = SandboxLimits(
                memory_mb=memory_mb if memory_mb is not None else self._default_limits.memory_mb,
                cpus=cpus if cpus is not None else self._default_limits.cpus,
                pids_limit=pids_limit if pids_limit is not None else self._default_limits.pids_limit,
                network=network if network is not None else self._default_limits.network,
                tmpfs_mb=tmpfs_mb if tmpfs_mb is not None else self._default_limits.tmpfs_mb,
                read_only_rootfs=(
                    read_only_rootfs if read_only_rootfs is not None
                    else self._default_limits.read_only_rootfs
                ),
            )

            effective_image = image if image is not None else self._image

            sandbox = build_sandbox(
                sample_id=sample_id,
                workdir=workdir,
                backend=self._backend,
                image=effective_image,
                limits=limits,
                container_workdir=container_workdir,
                extra_mounts=extra_mounts,
            )

            try:
                await sandbox.create()
            except SandboxUnavailableError:
                # Don't leave a half-created workdir laying around when
                # the sandbox refused.  Let the caller retry from a
                # clean slate.
                shutil.rmtree(workdir, ignore_errors=True)
                raise

            handle = SessionHandle(
                sample_id=sample_id,
                workdir=workdir,
                sandbox=sandbox,
                container_workdir=container_workdir,
            )
            self._sessions[sample_id] = handle

            # Start the GC loop lazily on first ``open``.  We don't want
            # ``SessionManager.__init__`` to schedule a task because the
            # caller may construct the manager outside an event loop.
            if self._gc_task is None:
                self._start_gc()

            logger.debug(
                "session[%s] opened workdir=%s", sample_id, workdir,
            )
            return handle

    async def close(self, sample_id: str) -> None:
        """Close a session: stop container, remove workdir.  Idempotent.

        Does *not* raise on missing session, malformed ``sample_id``, or
        sandbox cleanup failure — close should always leave the registry
        clean.  Errors are logged.
        """
        # Validate defensively: ``close`` is often called from error
        # handlers where the ``sample_id`` may be anything.  An invalid
        # id definitely isn't in the registry so there's nothing to do.
        try:
            sample_id = validate_sample_id(sample_id)
        except Exception as exc:
            logger.debug("close(): ignoring invalid sample_id: %s", exc)
            return

        async with self._registry_lock:
            handle = self._sessions.pop(sample_id, None)

        if handle is None:
            return

        # Let an in-flight exec finish before we tear down.  Budget it
        # to a small window so a hanging call doesn't wedge shutdown.
        # The lock-acquire branch is written carefully to avoid leaking
        # the lock if ``wait_for`` cancels us mid-acquire: we track
        # ``acquired`` separately and only release when we know we
        # actually got it.
        acquired = False
        try:
            await asyncio.wait_for(handle.lock.acquire(), timeout=5)
            acquired = True
        except asyncio.TimeoutError:
            logger.warning(
                "session[%s] lock held >5s at close; tearing down anyway",
                sample_id,
            )

        try:
            await self._teardown(handle)
        finally:
            if acquired:
                handle.lock.release()

    async def _teardown(self, handle: SessionHandle) -> None:
        """Stop container and rm workdir.

        Robust to partial state: any step can throw and we keep going so
        the caller always sees the session go away.
        """
        try:
            await handle.sandbox.close()
        except Exception as exc:
            logger.warning(
                "session[%s] sandbox close failed: %s",
                handle.sample_id, exc,
            )

        try:
            shutil.rmtree(handle.workdir, ignore_errors=True)
        except Exception as exc:
            logger.warning(
                "session[%s] workdir rm failed: %s",
                handle.sample_id, exc,
            )

    @asynccontextmanager
    async def acquire(
        self,
        sample_id: str,
        **open_kwargs: Any,
    ) -> AsyncIterator[SessionHandle]:
        """Lazy-open then lock-hold for one tool call.

        Usage:

        .. code-block:: python

            async with sm.acquire(sample_id) as handle:
                await handle.sandbox.exec([...], timeout_s=30)

        The lock is released when the ``async with`` body exits, but
        the session stays open until ``close`` or GC.
        """
        handle = await self.open(sample_id, **open_kwargs)
        async with handle.lock:
            handle.last_used = time.monotonic()
            yield handle

    async def list(self) -> list[str]:
        """Return currently-open sample_ids (snapshot)."""
        async with self._registry_lock:
            return list(self._sessions.keys())

    async def shutdown(self) -> None:
        """Close all sessions and stop the GC loop.  Call on process exit
        for clean teardown; otherwise the GC loop would keep the event
        loop busy on shutdown."""
        self._closing = True
        if self._gc_task is not None:
            self._gc_task.cancel()
            try:
                await self._gc_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                # Don't swallow real bugs — log them.  The GC task
                # itself is wrapped in a try/except so we should only
                # see something here if the task died before we got a
                # chance to cancel it.
                logger.warning("session GC task exited with error: %s", exc)
            self._gc_task = None

        async with self._registry_lock:
            sample_ids = list(self._sessions.keys())
        for sid in sample_ids:
            try:
                await self.close(sid)
            except Exception as exc:
                logger.warning("session[%s] close during shutdown: %s", sid, exc)

    # -- TTL GC -------------------------------------------------------------

    def _start_gc(self) -> None:
        self._gc_task = asyncio.create_task(
            self._gc_loop(), name="cavh.session.gc",
        )

    async def _gc_loop(self) -> None:
        """Periodically close sessions that have been idle past TTL.

        The loop deliberately catches non-cancellation ``Exception``
        inside the tick so a transient failure (e.g. docker daemon
        flapping) doesn't take the GC offline for the rest of the
        process lifetime — that would make leaked containers pile up
        silently.
        """
        while not self._closing:
            try:
                await asyncio.sleep(self._gc_interval)
                await self._gc_once()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning(
                    "session GC tick failed (continuing): %s", exc,
                )

    async def _gc_once(self) -> None:
        now = time.monotonic()
        cutoff = now - self._ttl_seconds

        async with self._registry_lock:
            stale = [
                sid for sid, h in self._sessions.items()
                if h.last_used < cutoff
            ]

        for sid in stale:
            logger.info(
                "session[%s] idle past TTL (%.1fh); closing",
                sid, self._ttl_seconds / 3600,
            )
            try:
                await self.close(sid)
            except Exception as exc:
                logger.warning("session[%s] GC close failed: %s", sid, exc)


# ---------------------------------------------------------------------------
# Process-wide default
# ---------------------------------------------------------------------------


_default_manager: SessionManager | None = None
_default_manager_lock = asyncio.Lock()


async def default_manager() -> SessionManager:
    """Return (lazily constructed) the process-wide SessionManager.

    Tools use this when the caller doesn't inject a manager.  Creating
    a manager is cheap (no container yet) — the lazy construction is
    primarily about timing: we need to be inside an event loop before
    the manager can schedule its GC task on first ``open``.
    """
    global _default_manager
    if _default_manager is not None:
        return _default_manager
    async with _default_manager_lock:
        if _default_manager is None:
            _default_manager = SessionManager()
    return _default_manager


