from __future__ import annotations

import json
import logging

from .base import BaseTool

logger = logging.getLogger(__name__)


class ToolErrorText(str):
    """A tool error message that is still a plain ``str`` for the model.

    Release addition: the web wrappers return their ``[web_search error] ...`` /
    ``[link_reader error] ...`` strings as this subclass so the agent loop can
    record the failure kind without pattern-matching page text (a fetched page
    may legitimately contain the words "error" or "infrastructure failure").
    Kinds: ``model_error`` (bad request from the model), ``unavailable``
    (service not configured / no credentials), ``upstream_error`` (the remote
    service failed or timed out).
    """

    kind: str

    def __new__(cls, text: str, kind: str = "error"):
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj

    def __getnewargs__(self):          # copy / pickle keep the kind
        return (str(self), self.kind)


class ToolRegistry:
    """Name → Tool mapping with execution support.

    Each tool has an *implementation* (:class:`BaseTool` subclass) and an
    optional external *schema* (loaded from a YAML config file).  When a
    schema is provided it takes precedence over the class-level attributes
    for the OpenAI function-calling definition.
    """

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}
        self._schemas: dict[str, dict] = {}

    def register(self, tool: BaseTool, schema: dict | None = None):
        name = schema["name"] if schema else tool.name
        self._tools[name] = tool
        if schema:
            self._schemas[name] = schema
        logger.debug("Registered tool: %s", name)

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(
                f"Tool not found: {name}. Available: {list(self._tools)}"
            )
        return self._tools[name]

    def get_openai_tools(self) -> list[dict]:
        result: list[dict] = []
        for name, tool in self._tools.items():
            if name in self._schemas:
                s = self._schemas[name]
                result.append({
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "description": s["description"],
                        "parameters": s["parameters"],
                    },
                })
            else:
                result.append(tool.to_openai_tool())
        return result

    async def execute(self, name: str, arguments: str) -> str | list[dict]:
        result, _status, _detail = await self.execute_with_status(name, arguments)
        return result

    async def execute_with_status(self, name: str, arguments: str):
        """``execute`` plus a machine-readable outcome (release addition).

        Returns ``(result, status, detail)``.  ``result`` is exactly what
        ``execute`` returns (the model sees the same text); ``status`` records where a failure came from so callers never
        have to guess it from the text:

        ``ok``                  tool returned normally (see also ToolErrorText)
        ``unknown_tool``        model named a tool that is not registered
        ``invalid_arguments``   arguments were not valid JSON
        ``tool_exception``      the tool raised (``detail`` = exception type)
        ``infrastructure_error``the tool raised a sandbox/bridge infrastructure error
        ``<kind>``              the tool returned a ToolErrorText of that kind
        """
        # Unknown tool: return an error string to the LLM instead of
        # raising.  LLMs sometimes call tools that are not in the
        # schema.  Returning a user-facing
        # error lets the agent loop surface it as a ``role: tool``
        # message so the model can self-correct on its next turn —
        # matching OpenAI / Anthropic function-calling semantics.  If
        # we raised, the whole sample would be marked as an error and
        # the agent never gets a chance to retry.
        if name not in self._tools:
            available = ", ".join(sorted(self._tools)) or "(none)"
            logger.warning("LLM called unknown tool %r; available: %s", name, available)
            return (
                f"Error: tool {name!r} does not exist. "
                f"Available tools: {available}."
            ), "unknown_tool", None
        tool = self._tools[name]

        try:
            kwargs = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            return f"Error: invalid JSON arguments: {arguments}", "invalid_arguments", None
        try:
            result = await tool.execute(**kwargs)
        except Exception as exc:
            logger.error("Tool %s execution failed: %s", name, exc)
            infra = type(exc).__name__ == "ToolInfrastructureError"
            return (f"Error: tool execution failed: {exc}",
                    "infrastructure_error" if infra else "tool_exception",
                    type(exc).__name__)
        if isinstance(result, ToolErrorText):
            return result, result.kind, None
        return result, "ok", None

    # ------------------------------------------------------------------
    # Lifecycle (delegated to tools' optional hooks)
    # ------------------------------------------------------------------

    def setup_sample(
        self,
        images: list[dict] | None = None,
        sample_id: str | None = None,
    ) -> None:
        """Forward the per-sample setup call to every registered tool."""
        for tool in self._tools.values():
            tool.setup_sample(images, sample_id)

    async def cleanup_sample(self) -> None:
        """Forward the per-sample cleanup call to every registered tool.

        Runs each tool's cleanup independently so one misbehaving tool
        does not strand the others' state.
        """
        for name, tool in self._tools.items():
            try:
                await tool.cleanup_sample()
            except Exception as exc:
                logger.warning("cleanup_sample() for %s raised: %s", name, exc)

    async def aclose_all(self) -> None:
        """Close every tool's long-lived async resources.

        Call this at dataset / process shutdown, not per-sample.  Safe to
        call multiple times: each tool's ``aclose`` is expected to be
        idempotent (default BaseTool impl is a no-op).
        """
        for name, tool in self._tools.items():
            try:
                await tool.aclose()
            except Exception as exc:
                logger.warning("aclose() for %s raised: %s", name, exc)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)
