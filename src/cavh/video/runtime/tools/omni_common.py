"""Common async-first plumbing for CAVH execution wrappers."""

from __future__ import annotations

import time
from typing import Any


from ..context import emit_tool_event
from ..errors import ToolInfrastructureError
from .omni_types import OmniToolEvent, utc_now_iso


async def fail_omni_call(
    *,
    tool_name: str,
    sample_id: str,
    arguments: dict[str, Any],
    started_monotonic: float,
    started_at: str,
    exc: Exception,
) -> None:
    """Record a client/transport exception and escalate it as infrastructure."""
    latency_ms = round((time.monotonic() - started_monotonic) * 1000.0, 1)
    message = f"{type(exc).__name__}: {exc}"
    await emit_tool_event(
        OmniToolEvent(
            tool_name=tool_name,
            sample_id=sample_id,
            arguments=arguments,
            started_at=started_at,
            latency_ms=latency_ms,
            success=False,
            error=message,
            infra_error=True,
        )
    )
    raise ToolInfrastructureError(tool_name, message) from exc


def begin_omni_call() -> tuple[float, str]:
    return time.monotonic(), utc_now_iso()
