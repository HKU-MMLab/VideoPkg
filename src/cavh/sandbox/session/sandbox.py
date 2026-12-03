"""Docker sandbox used by the code executor.

The point of this file is to keep a *stable* interface
(``Sandbox.exec(...)``) in front of a swappable backend.  Today the only
implementation is ``DockerSandbox``; later we may add ``SubprocessSandbox``
(for environments without docker) or ``RemoteSandbox`` (e2b / modal /
etc.) without changing any of the tool callers.

Design choices
--------------
- ``Sandbox`` owns the container *lifecycle* (create / exec / stop / rm).
  ``SessionManager`` owns when a session opens / closes and holds the
  ``asyncio.Lock`` that serializes tool calls within a sample.
- Every method is ``async`` on the public API even when the underlying
  implementation is sync.  We wrap the blocking ``docker-py`` calls with
  ``asyncio.to_thread`` so the event loop isn't starved when a container
  is being spun up.  (``docker-py`` is the officially-supported SDK and
  is synchronous; ``aiodocker`` is a viable async alternative but has a
  smaller surface area and lags on features, so we stick with ``docker-py``
  plus ``to_thread``.)
- ``ExecResult`` is intentionally lean — just the raw bytes of stdout /
  stderr, exit code, duration, and a timeout flag.  Higher layers
  (``code_executor``) decides how to truncate and bundle
  into ``ToolResult``.
"""

from __future__ import annotations

import abc
import asyncio
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import docker  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# How much grace the ``timeout`` wrapper gives a process between SIGTERM
# and SIGKILL.  Keep small: the agent is waiting for us, and most
# programs that need to flush things react to SIGTERM within a few 100 ms.
_KILL_AFTER_SECONDS = 2


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SandboxError(RuntimeError):
    """User-facing sandbox-layer error.  Message is safe to surface to a
    calling agent / LLM (no docker internals, no stack traces)."""


class SandboxUnavailableError(SandboxError):
    """The sandbox backend is not usable right now (docker daemon down,
    image missing, insufficient perms, ...).  Distinct from a *call*
    failure so the tool layer can decide whether to retry or bail."""


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class SandboxLimits:
    """Resource caps for a single session's container.

    Intentionally flat (no nested dicts) so ``SessionManager`` can build
    one from ``Settings`` and optionally per-call overrides without
    fragile merging.  ``None`` fields mean "use backend default" — but
    in practice ``SessionManager`` fills them all in from ``Settings``.
    """

    memory_mb: int
    cpus: float
    pids_limit: int
    network: str              # "none" | "bridge"
    tmpfs_mb: int
    read_only_rootfs: bool = True


@dataclass
class ExecResult:
    """Raw outcome of a single ``exec`` call.

    Units:
      - ``stdout`` / ``stderr`` are **bytes** (we don't decode here so
        the upper layer can choose the codec and spot binary stdout).
      - ``duration_s`` is monotonic wall time, not CPU time.
      - ``timed_out`` is set when *we* killed the exec; an exec that
        naturally exited with 124/137 on its own still has ``False``.
    """

    stdout: bytes
    stderr: bytes
    exit_code: int
    duration_s: float
    timed_out: bool = False


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class Sandbox(abc.ABC):
    """A long-lived per-sample execution environment.

    Lifecycle: ``create`` → (many ``exec``) → ``close``.  Idempotent in
    both directions: calling ``create`` twice is a no-op, same for
    ``close``.

    Two paths matter:

    - ``workdir`` (``Path``) — the **host-side** directory that backs the
      session.  Must already exist; gets bind-mounted into the container.
    - ``container_workdir`` (``str``) — where ``workdir`` is mounted
      **inside** the container.  Defaults to ``/workspace``; the
      ``SessionManager`` lets callers override it per session.

    The same ``container_workdir`` becomes the default cwd for
    ``exec(...)`` so tool callers don't have to think about it.
    """

    workdir: Path
    container_workdir: str = "/workspace"

    @abc.abstractmethod
    async def create(self) -> None: ...

    @abc.abstractmethod
    async def exec(
        self,
        cmd: list[str],
        *,
        timeout_s: float,
        stdin: bytes | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
    ) -> ExecResult: ...

    @abc.abstractmethod
    async def close(self) -> None: ...

    @abc.abstractmethod
    async def is_alive(self) -> bool: ...


# ---------------------------------------------------------------------------
# DockerSandbox
# ---------------------------------------------------------------------------


class DockerSandbox(Sandbox):
    """Docker-backed sandbox.

    Per-sample a single long-lived container is created from
    ``SandboxImage`` with ``CMD ["sleep", "infinity"]``.  Every tool call
    becomes a ``docker exec`` into that container.  The host workdir is
    bind-mounted at ``container_workdir`` (default ``/workspace``);
    everything the LLM's code writes to the cwd shows up on the host
    immediately, so the tool layer can snapshot / diff it.

    Failure isolation: docker exec itself can fail transport-wise
    (daemon disappeared, container OOM-killed since last exec).  We
    surface such cases as ``SandboxUnavailableError`` to the caller so
    the tool layer can return ``success=False`` instead of pretending
    the command ran.
    """

    _DEFAULT_STOP_TIMEOUT = 3   # seconds given to SIGTERM before SIGKILL

    def __init__(
        self,
        *,
        sample_id: str,
        workdir: Path,
        image: str,
        limits: SandboxLimits,
        container_workdir: str = "/workspace",
        container_name_prefix: str = "cavh_",
        client: Any = None,
        extra_mounts: list[tuple[str, str, str]] | None = None,
    ) -> None:
        self._sample_id = sample_id
        self.workdir = workdir
        self.container_workdir = container_workdir
        self._image = image
        self._limits = limits
        self._name = f"{container_name_prefix}{sample_id}"
        self._client = client
        # Local change: extra host->container bind mounts, each a
        # (host_path, container_path, mode) tuple where mode is "ro"/"rw".  Used
        # to expose the sample video read-only WITHOUT copying its bytes
        # into the workdir.  Empty/None keeps upstream behaviour (workdir only).
        #
        self._extra_mounts = list(extra_mounts or [])
        self._container: Any = None

    # -- public lifecycle ---------------------------------------------------

    async def create(self) -> None:
        """Start the container if it isn't already running."""
        if self._container is not None:
            return
        await asyncio.to_thread(self._create_sync)

    async def exec(
        self,
        cmd: list[str],
        *,
        timeout_s: float,
        stdin: bytes | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
    ) -> ExecResult:
        if self._container is None:
            raise SandboxError(
                "sandbox container has not been created; call create() first."
            )
        # ``stdin`` is declared in the abstract ``Sandbox`` interface for
        # future implementations, but DockerSandbox doesn't pipe stdin
        # yet — doing it properly requires opening an exec socket and
        # demuxing the framed stream protocol, which we don't need for
        # any current caller (the code executor passes code as
        # argv, e.g. ``python3 -c``, ``bash -c``, or base64-piped).
        # Silently accepting bytes would be dangerous (LLM code might
        # expect them), so fail loudly instead.
        if stdin is not None:
            raise NotImplementedError(
                "DockerSandbox.exec does not yet support stdin. "
                "Pass code via argv (e.g. python3 -c) or base64-pipe."
            )
        # ``workdir=None`` means "use the session's mount point" — the
        # natural default for almost every tool call.  Callers that
        # really need to run something elsewhere in the container (rare
        # — mostly diagnostic probes) can pass an explicit absolute
        # path.
        effective_workdir = workdir if workdir is not None else self.container_workdir
        return await asyncio.to_thread(
            self._exec_sync,
            cmd=cmd,
            timeout_s=timeout_s,
            stdin=stdin,
            workdir=effective_workdir,
            env=env,
            user=user,
        )

    async def close(self) -> None:
        """Stop + remove the container.  Safe to call multiple times."""
        if self._container is None:
            return
        try:
            await asyncio.to_thread(self._close_sync)
        finally:
            self._container = None

    async def is_alive(self) -> bool:
        if self._container is None:
            return False
        return await asyncio.to_thread(self._is_alive_sync)

    # -- sync helpers (run via ``asyncio.to_thread``) -----------------------

    def _get_client(self) -> Any:
        """Return a connected ``docker.DockerClient``.

        We import ``docker`` lazily so cavh can be imported in
        environments without the SDK installed (anyone not using the
        the code executor doesn't need it).
        """
        if self._client is not None:
            return self._client
        try:
            import docker
            from docker.errors import DockerException
        except ImportError as exc:
            raise SandboxUnavailableError(
                "docker SDK is not installed. "
                "Install with `pip install docker`."
            ) from exc

        try:
            client = docker.from_env()
            # Cheap liveness check so we fail with a clear message if
            # the daemon is unreachable.
            client.ping()
        except DockerException as exc:
            raise SandboxUnavailableError(
                "Docker daemon is not reachable. "
                "Check that the docker service is running and the current "
                "user has permission to access it."
            ) from exc

        self._client = client
        return client

    def _create_sync(self) -> None:
        import docker
        from docker.errors import APIError, ImageNotFound, NotFound

        client = self._get_client()

        # Best-effort: remove a stale container with the same name (e.g.
        # from a crashed previous run).  Stale cleanup failures (including ``APIError`` from
        # a transient daemon hiccup) must NOT block the new container's
        # creation — ``containers.run`` below will surface a clearer
        # "name already in use" error if we really couldn't clean up.
        try:
            stale = client.containers.get(self._name)
        except NotFound:
            stale = None
        except APIError as exc:
            logger.debug("Stale-container lookup failed for %s: %s", self._name, exc)
            stale = None

        if stale is not None:
            logger.info(
                "Removing stale container %s before recreating", self._name,
            )
            try:
                stale.kill()
            except (APIError, NotFound):
                pass
            try:
                stale.remove(force=True)
            except (APIError, NotFound) as exc:
                logger.warning(
                    "Stale container %s could not be removed (will retry via run()): %s",
                    self._name, _clean_api_error(exc),
                )

        try:
            # Convert our abstract limits into docker kwargs.  We encode
            # every safety choice explicitly rather than leaving docker
            # defaults — defaults-in-depth shifts in docker versions and
            # hidden behaviour is bad for a sandbox.
            #
            # ``user`` is set to the **host** uid:gid so that files
            # written to the bind-mounted workdir land with ownership the
            # host process can read back.  The in-image ``USER agent``
            # (uid=10001) would otherwise own any new files and the host
            # user couldn't clean them up.  We still get the
            # "non-root" benefit because the host user is itself non-root.
            uid = os.getuid()
            gid = os.getgid()

            kwargs: dict[str, Any] = {
                "image": self._image,
                "name": self._name,
                "command": ["sleep", "infinity"],
                "detach": True,
                "auto_remove": False,           # we rm explicitly in close()
                "read_only": self._limits.read_only_rootfs,
                "user": f"{uid}:{gid}",
                "mem_limit": f"{self._limits.memory_mb}m",
                "memswap_limit": f"{self._limits.memory_mb}m",  # disable swap
                "nano_cpus": int(self._limits.cpus * 1_000_000_000),
                "pids_limit": self._limits.pids_limit,
                "network_mode": self._limits.network,
                "tmpfs": {
                    "/tmp": f"size={self._limits.tmpfs_mb}m,mode=1777",
                },
                "volumes": {
                    str(self.workdir): {
                        "bind": self.container_workdir, "mode": "rw",
                    },
                },
                "working_dir": self.container_workdir,
                "security_opt": ["no-new-privileges:true"],
                "cap_drop": ["ALL"],
                # Conservative ulimits for fd / file size.  This is belt-
                # and-braces on top of pids_limit / memory; catches a LLM
                # that opens 10000 sockets.
                "ulimits": [
                    docker.types.Ulimit(name="nofile", soft=1024, hard=2048),
                ],
                # Labels make orphan cleanup easy: we can filter by them
                # on process startup to remove containers from a prior
                # crashed run.
                "labels": {
                    "cavh.managed": "true",
                    "cavh.sample_id": self._sample_id,
                },
            }
            # Local change: add read-only/extra bind mounts on top
            # of the workdir mount (e.g. the sample video, exposed by
            # path instead of copied into the workdir).  Skips any mount whose
            # container path collides with container_workdir so the workdir
            # bind is never shadowed.
            for _host, _cont, _mode in self._extra_mounts:
                if not _host or not _cont or _cont == self.container_workdir:
                    continue
                kwargs["volumes"][str(_host)] = {
                    "bind": str(_cont),
                    "mode": _mode if _mode in ("ro", "rw") else "ro",
                }
            container = client.containers.run(**kwargs)
        except ImageNotFound as exc:
            raise SandboxUnavailableError(
                f"Sandbox image {self._image!r} not found. "
                "Load it with `docker load -i docker/CAVH-Sandbox.tar` or build it with `docker/sandbox/build.sh`."
            ) from exc
        except APIError as exc:
            raise SandboxUnavailableError(
                f"Failed to start sandbox container: {_clean_api_error(exc)}"
            ) from exc

        self._container = container
        logger.debug("Started sandbox %s (image=%s)", self._name, self._image)


    def _exec_sync(
        self,
        *,
        cmd: list[str],
        timeout_s: float,
        stdin: bytes | None,
        workdir: str,
        env: dict[str, str] | None,
        user: str | None,
    ) -> ExecResult:
        from docker.errors import APIError, NotFound

        client = self._get_client()
        container = self._container

        # Wrap the command with GNU ``timeout`` so the *container itself*
        # enforces the wall-clock budget.  Why in-container and not via
        # a Python-side deadline:
        #
        #   ``exec_start(stream=False)`` blocks until the exec completes.
        #   We have no way to cancel it from Python without either:
        #     (a) spawning a watchdog thread + forcibly killing the
        #         process group inside the container, or
        #     (b) letting the container-side ``timeout(1)`` do it for us.
        #
        #   (b) is dramatically simpler and works for any runtime
        #   (python via exec).  ``timeout`` is
        #   shipped in GNU coreutils which ``python:3.11-slim`` includes;
        #   the ``Dockerfile`` in ``docker/sandbox/`` is our
        #   required base.  Exit-code semantics are documented:
        #     - 124 → process took longer than the deadline
        #     - 137 → process was sent SIGKILL (128 + 9)
        #     - 126 → ``timeout`` itself failed to exec the child
        #     - 127 → ``timeout`` itself not found
        #
        # We budget a couple of seconds of slack inside the ``timeout``
        # wrapper before the hard SIGKILL so well-behaved programs get a
        # chance to flush stdout.  ``--kill-after`` is the backstop.
        #
        # We deliberately do *not* use ``--preserve-status`` — we want
        # ``timeout``'s own exit code (124 on deadline / 137 after
        # ``--kill-after`` SIGKILL) so the caller can reliably detect
        # "this was a timeout, not a weird exit 143".
        wrapped_cmd = [
            "timeout",
            "--signal=TERM",
            f"--kill-after={_KILL_AFTER_SECONDS}s",
            f"{timeout_s}s",
            *cmd,
        ]

        # We deliberately pass ``stdin=False`` — the public ``exec`` in
        # the async layer already rejects non-``None`` stdin (see
        # comment there).  If that gate ever changes, this line needs
        # to flip plus ``exec_start`` needs ``socket=True``.
        try:
            exec_obj = client.api.exec_create(
                container.id,
                cmd=wrapped_cmd,
                stdout=True,
                stderr=True,
                stdin=False,
                tty=False,
                workdir=workdir,
                environment=env or None,
                user=user or "",
            )
        except (APIError, NotFound) as exc:
            raise SandboxUnavailableError(
                f"Failed to create exec in sandbox container: {_clean_api_error(exc)}"
            ) from exc

        exec_id = exec_obj["Id"]
        started = time.monotonic()

        # ``demux=True`` → separate stdout / stderr byte streams.
        # ``stream=False`` → block until exec done (bounded above by
        # in-container ``timeout``).
        try:
            output = client.api.exec_start(
                exec_id,
                detach=False,
                stream=False,
                socket=False,
                demux=True,
            )
        except (APIError, NotFound) as exc:
            raise SandboxUnavailableError(
                f"Sandbox exec failed mid-run: {_clean_api_error(exc)}"
            ) from exc

        duration = time.monotonic() - started

        # With ``stream=False`` + ``demux=True`` docker-py returns
        # ``(stdout, stderr)``; either slot may be ``None`` when one
        # stream was empty.
        if isinstance(output, tuple):
            stdout_bytes = output[0] or b""
            stderr_bytes = output[1] or b""
        else:
            stdout_bytes = output or b""
            stderr_bytes = b""

        try:
            info = client.api.exec_inspect(exec_id)
        except (APIError, NotFound):
            info = {"ExitCode": -1, "Running": False}

        exit_code_raw = info.get("ExitCode")
        exit_code = int(exit_code_raw) if isinstance(exit_code_raw, int) else -1

        # GNU ``timeout`` reports 124 when it reaped its child by the
        # deadline, and 137 (128+SIGKILL) when ``--kill-after`` fired.
        # Either way our wall-clock budget was blown.  We normalise
        # ``exit_code`` to 124 so tool-layer callers have one constant
        # to branch on.
        timed_out = exit_code in (124, 137) or duration > (timeout_s + _KILL_AFTER_SECONDS + 1)
        if timed_out and exit_code == 137:
            exit_code = 124

        return ExecResult(
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
            duration_s=duration,
            timed_out=timed_out,
        )

    def _close_sync(self) -> None:
        from docker.errors import APIError, NotFound

        if self._container is None:
            return

        try:
            self._container.reload()
        except NotFound:
            return
        except APIError:
            pass

        try:
            self._container.stop(timeout=self._DEFAULT_STOP_TIMEOUT)
        except (APIError, NotFound):
            pass
        try:
            self._container.remove(force=True)
        except (APIError, NotFound):
            pass

    def _is_alive_sync(self) -> bool:
        from docker.errors import APIError, NotFound

        if self._container is None:
            return False
        try:
            self._container.reload()
        except (APIError, NotFound):
            return False
        return getattr(self._container, "status", "") == "running"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_api_error(exc: Exception) -> str:
    """Collapse a docker-py ``APIError`` / ``NotFound`` into a one-line
    user-facing blurb, stripping raw HTTP bodies and stack traces."""
    msg = str(exc) or exc.__class__.__name__
    first_line = msg.splitlines()[0][:200]
    return first_line


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


def build_sandbox(
    *,
    sample_id: str,
    workdir: Path,
    backend: str,
    image: str,
    limits: SandboxLimits,
    container_workdir: str = "/workspace",
    extra_mounts: list[tuple[str, str, str]] | None = None,
) -> Sandbox:
    """Construct a concrete ``Sandbox`` for the requested backend.

    Kept free-standing (not a classmethod) so ``SessionManager`` can
    lazily pick the backend without importing every implementation
    module up-front.
    """
    if backend == "docker":
        return DockerSandbox(
            sample_id=sample_id,
            workdir=workdir,
            image=image,
            limits=limits,
            container_workdir=container_workdir,
            extra_mounts=extra_mounts,
        )
    raise SandboxError(
        f"unknown sandbox backend {backend!r} "
        f"(supported: 'docker')"
    )
