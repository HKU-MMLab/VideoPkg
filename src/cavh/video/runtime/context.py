"""Per-async-task CodePkg cell state shared by extension tools."""

from __future__ import annotations

import contextvars
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cavh.sandbox.session import default_manager

from .errors import ToolInfrastructureError


@dataclass
class CellContext:
    cell_id: str
    bundle: Any
    recorder: Any
    runtime: Any | None = None
    sample_id: str | None = None
    pending_files: dict[str, bytes] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    bridge_started: bool = False


_cell_var: contextvars.ContextVar[CellContext | None] = contextvars.ContextVar(
    "cavh_cell",
    default=None,
)


def set_cell_context(context: CellContext) -> None:
    context.pending_files = dict(context.bundle.files)
    context.env = dict(context.bundle.env)
    _cell_var.set(context)


def get_cell_context() -> CellContext:
    context = _cell_var.get()
    if context is None:
        raise ToolInfrastructureError(
            "python",
            "no VideoAgent cell context is active",
            phase="setup",
        )
    return context


def clear_cell_context() -> None:
    _cell_var.set(None)


async def ensure_sandbox_open(sample_id: str) -> Path:
    """Open an isolated network-less CAVH session and return host workdir."""
    try:
        manager = await default_manager()
        handle = await manager.open(sample_id, network="none")
        return Path(handle.workdir)
    except Exception as exc:
        raise ToolInfrastructureError(
            "sandbox",
            str(exc),
            phase="acquire",
            details={"sample_id": sample_id, "network": "none"},
        ) from exc


async def get_sandbox_workdir(sample_id: str) -> Path:
    return await ensure_sandbox_open(sample_id)


async def emit_tool_event(event: Any) -> None:
    context = get_cell_context()
    callback = getattr(context.recorder, "record_tool_event", None)
    if callback is None:
        return
    result = callback(event)
    if inspect.isawaitable(result):
        await result


async def ensure_runtime_started(sample_id: str) -> None:
    context = get_cell_context()
    if context.runtime is None or context.bridge_started:
        return
    result = context.runtime.pre_execute(sample_id)
    if inspect.isawaitable(result):
        await result
    context.bridge_started = True


async def finalize_runtime(sample_id: str) -> None:
    context = get_cell_context()
    if context.runtime is not None:
        result = context.runtime.before_cleanup(sample_id)
        if inspect.isawaitable(result):
            await result
