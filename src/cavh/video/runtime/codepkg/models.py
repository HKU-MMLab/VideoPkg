"""The sandbox bundle: files, host files, env and host tools of one sample."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SENSITIVE_ENV_FRAGMENTS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
)










@dataclass
class SandboxBundle:
    """Everything needed to prepare one isolated CAVH cell."""

    files: dict[str, bytes] = field(default_factory=dict)
    # Trusted host files copied into the private workdir before model-authored
    # code starts.  This is used for large media such as ``video.mp4`` so it
    # does not have to be materialised as an in-memory ``bytes`` object.
    # Values are host paths, but only the copied relative destination is ever
    # exposed inside the sandbox or persisted in trajectories.
    host_files: dict[str, str | Path] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    package_metadata: dict[str, Any] = field(default_factory=dict)
    task_metadata: dict[str, Any] = field(default_factory=dict)
    cleanup_hook: Callable[[], Awaitable[None] | None] | None = None
    # Optional trusted host functions exposed only through the authenticated
    # per-cell Unix-socket bridge.  Keys are canonical allowlisted names.
    host_tools: dict[str, Callable[..., Any]] = field(default_factory=dict)
    bridge_required: bool = False

    def validate(self) -> None:
        for path, data in self.files.items():
            if not path or path.startswith("/") or ".." in path.split("/"):
                raise ValueError(f"unsafe sandbox bundle path: {path!r}")
            if not isinstance(data, bytes):
                raise TypeError(f"sandbox file {path!r} must be bytes")
        for relpath, source in self.host_files.items():
            if (
                not relpath
                or relpath.startswith("/")
                or ".." in relpath.replace("\\", "/").split("/")
            ):
                raise ValueError(f"unsafe sandbox host-file path: {relpath!r}")
            try:
                source_path = Path(source).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    f"sandbox host-file source for {relpath!r} is unavailable"
                ) from exc
            if not source_path.is_file():
                raise ValueError(
                    f"sandbox host-file source for {relpath!r} is not a regular file"
                )
        forbidden = [
            key
            for key in self.env
            if any(fragment in key.upper() for fragment in _SENSITIVE_ENV_FRAGMENTS)
        ]
        if forbidden:
            raise ValueError(
                "sandbox env contains forbidden credential-like keys: "
                + ", ".join(sorted(forbidden))
            )

    async def cleanup(self) -> None:
        if self.cleanup_hook is None:
            return
        result = self.cleanup_hook()
        if inspect.isawaitable(result):
            await result






