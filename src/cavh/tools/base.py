from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTool(ABC):
    """Interface every tool implements.

    The required surface is the OpenAI function-calling spec (``name``,
    ``description``, ``parameters``) plus an ``async execute`` entry
    point.  Per-sample and per-process lifecycle hooks are optional with
    no-op defaults — override them when a tool holds state that needs
    pinning to a particular conversation (docker session, tempdir) or
    long-lived async resources (``httpx`` clients, session managers).
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def parameters(self) -> dict:
        """JSON-Schema describing the tool's parameters."""
        ...

    @abstractmethod
    async def execute(self, **kwargs) -> str | list[dict]: ...

    # ------------------------------------------------------------------
    # Optional lifecycle hooks
    # ------------------------------------------------------------------

    def setup_sample(
        self,
        images: list[dict] | None = None,
        sample_id: str | None = None,
    ) -> None:
        """Called once per sample before any ``execute()``.

        *images* is the sample's input image list (if any); *sample_id*
        is a stable identifier that tools should use to key per-conversation
        resources — e.g. sandboxed docker containers / workdirs.
        Default: no-op.
        """

    async def cleanup_sample(self) -> None:
        """Called once per sample after ``execute()`` completes.

        Async so tools backed by coroutine-only APIs (docker session
        manager, asyncio subprocess) can release resources.  Default:
        no-op.
        """

    async def aclose(self) -> None:
        """Called once at dataset / process shutdown.

        Tools that hold long-lived async resources (``httpx.AsyncClient``,
        ``SessionManager``) should close them here.  Default: no-op.
        """

    # ------------------------------------------------------------------

    def to_openai_tool(self) -> dict:
        """Serialise as an OpenAI function-calling tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
