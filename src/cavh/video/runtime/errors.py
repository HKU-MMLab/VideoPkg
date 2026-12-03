"""Sandbox / bridge infrastructure error."""

from __future__ import annotations


class ToolInfrastructureError(RuntimeError):
    """Sandbox/bridge failures where the model did not reliably run."""

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        phase: str = "execute",
        details: dict | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.phase = phase
        self.details = details or {}
        super().__init__(f"{tool_name} infrastructure failure during {phase}: {message}")
