"""Result builder for the code executor.

All three tools return ``ToolResult.data`` in the same dict shape so
callers can branch on ``exit_code`` / ``files`` identically regardless
of which tool produced it.  Keeping the shape in one place here:

1. prevents accidental drift between tools;
2. gives us a single seam to evolve the schema later (add a field, bump
   a version, etc.);

Failure semantics:

- ``ToolResult(success=True,  data={...})`` — the sandbox *ran* the
  command.  ``data["exit_code"]`` still tells the caller whether the
  code itself succeeded.  This is the "LLM wrote buggy code and needs
  to see the traceback" path.
- ``ToolResult(success=False, error="...")`` — **infrastructure**
  failure: docker daemon gone, image missing, container OOM-killed
  before the command ran, sample_id invalid, caller passed a
  dangerous path, ....  The caller shouldn't retry blindly.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from cavh.sandbox.session.files import CollectedFile, DiffResult
from cavh.sandbox.session.sandbox import ExecResult


def _file_to_dict(f: CollectedFile) -> dict[str, Any]:
    """Flatten a ``CollectedFile`` for transport.

    ``bytes`` is emitted as-is when small enough to inline; downstream
    can base64-encode on its way to the LLM.  We don't do that here
    because different agent frameworks want different encodings.
    """
    return {
        "size": f.size,
        "mtime_ns": f.mtime_ns,
        "modified": f.modified,
        "bytes": f.bytes,
        "truncated": f.truncated,
    }


def build_exec_data(
    *,
    stdout: str,
    stderr: str,
    exit_code: int,
    duration_s: float,
    timed_out: bool,
    stdout_truncated: bool,
    stderr_truncated: bool,
    files: DiffResult,
    rich_outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the dict that goes into ``ToolResult.data``.

    All fields are always present so callers don't have to guard with
    ``.get(...)``.  Empty collections (``""``, ``[]``, ``{}``) are used
    instead of ``None`` for the same reason.
    """
    data: dict[str, Any] = {
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": exit_code,
        "duration_s": round(duration_s, 3),
        "timed_out": timed_out,
        "truncated": stdout_truncated or stderr_truncated,
        "files": {f.path: _file_to_dict(f) for f in files.files},
    }
    if files.skipped:
        data["files_skipped"] = files.skipped
    if rich_outputs is not None:
        # Optional rich outputs; absent for plain code runs.
        data["rich_outputs"] = rich_outputs
    return data


def exec_result_to_data(
    exec_result: ExecResult,
    *,
    stdout_truncated: bool,
    stderr_truncated: bool,
    stdout_text: str,
    stderr_text: str,
    files: DiffResult,
    rich_outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convenience adapter from ``(ExecResult, files)`` to ``data``.

    Handy when the tool has already decoded / truncated the stdout /
    stderr bytes and just wants the final assembly.
    """
    return build_exec_data(
        stdout=stdout_text,
        stderr=stderr_text,
        exit_code=exec_result.exit_code,
        duration_s=exec_result.duration_s,
        timed_out=exec_result.timed_out,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
        files=files,
        rich_outputs=rich_outputs,
    )


__all__ = ["build_exec_data", "exec_result_to_data"]
