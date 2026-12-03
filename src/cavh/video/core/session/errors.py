"""Typed, actionable errors surfaced to the Agent (doc §11)."""

from __future__ import annotations


class ToolError(Exception):
    code: str = "TOOL_ERROR"

    def __init__(self, message: str, suggestion: str | None = None):
        self.message = message
        self.suggestion = suggestion
        super().__init__(message)

    def as_agent_string(self) -> str:
        base = f"{self.code}: {self.message}"
        return f"{base} {self.suggestion}" if self.suggestion else base


class TransientInfraError(RuntimeError):
    """Retryable infrastructure failure exhausted; the whole cell must be retried."""

    fatal_to_sample = True


class SandboxInfraError(RuntimeError):
    """Sandbox/resource-cage infrastructure failed; do not treat it as model output."""

    fatal_to_sample = True


class ClipNotFound(ToolError):
    code = "CLIP_NOT_FOUND"


class ClipNotActive(ToolError):
    code = "CLIP_NOT_ACTIVE"


class InvalidTimeRange(ToolError):
    code = "INVALID_TIME_RANGE"


class InvalidArgument(ToolError):
    code = "INVALID_ARGUMENT"


class ContentNotAvailable(ToolError):
    code = "CONTENT_NOT_AVAILABLE"


class EmptySearchResult(ToolError):
    code = "EMPTY_SEARCH_RESULT"


class ExpertFailed(ToolError):
    code = "EXPERT_FAILED"


class ExpertConfigError(ExpertFailed):
    """Expert endpoint is misconfigured — retrying cannot help.  Surfaced with
    ``recoverable: False`` so the model switches to crop_frame / watch_clip."""

    code = "EXPERT_CONFIG_ERROR"


class ExpertTransientError(ExpertFailed):
    """Expert call failed in a way that MAY succeed on retry (timeout, 429, 5xx).

    Recoverable and scoped to this ONE call, unlike TransientInfraError which is
    ``fatal_to_sample`` and tears down the whole cell.
    """

    code = "EXPERT_TRANSIENT"


class ExpertUnusableResponse(ExpertFailed):
    """Expert returned 200 but the body carries no usable answer.

    Empty content, a truncated/unparseable JSON body, or degenerate repetition. Has its
    own code so these stop masquerading as successful observations — previously
    ``_extract_json`` failure returned the raw text as the "answer" and ``_sane_answer``
    passed empty strings through with ok=True.
    """

    code = "EXPERT_UNUSABLE_RESPONSE"


class MediaDecodeFailed(ToolError):
    code = "MEDIA_DECODE_FAILED"
