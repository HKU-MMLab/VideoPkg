"""CodeExecutorClient — run a Python snippet inside a per-sample sandbox.

Pure executor, no LLM-facing metadata (name / description / JSON schema).
Downstream projects plug this into their agent framework.

Pipeline
--------
::

    code + sample_id
     │
     ├─ validate inputs  (relpath, sample_id, caps)
     ├─ acquire session  (opens if needed; per-sample asyncio.Lock)
     ├─ snapshot workdir before
     ├─ write input files (if any)
     ├─ sandbox.exec(["python3", "-c", code])
     ├─ diff workdir → collected files
     └─ assemble ToolResult

Failure policy:

- ``ToolResult.success=False`` only on infra failures (docker down,
  image missing, path traversal attempt, sample quota hit, ...).
- The code's own ``exit_code != 0`` keeps ``success=True``.  The LLM
  is expected to read ``stderr`` and self-correct.

The client does *not* own the session lifecycle — that's
``SessionManager``'s job.  Upstream agent framework should
``open(sample_id)`` before the first turn and ``close(sample_id)`` at
the end of the conversation; each ``execute()`` call will lazy-open if
needed.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

from cavh.config import get_settings
from cavh.core import ToolResult
from cavh.sandbox.session import (
    InvalidPathError,
    SandboxError,
    SandboxUnavailableError,
    SessionError,
    SessionManager,
    default_manager,
    diff_workdir,
    exec_result_to_data,
    snapshot_workdir,
    strip_ansi,
    truncate_stream,
    write_input_files,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Display-capture prologue
# ---------------------------------------------------------------------------
#
# Problem: LLMs are trained heavily on Jupyter notebooks where
# ``plt.show()`` / ``PIL.Image.show()`` display figures inline.  In a
# plain ``python3 -c`` subprocess those calls silently fail — plt uses
# a GUI backend that can't open a display, PIL tries to spawn an image
# viewer that doesn't exist in the sandbox.  The LLM's "show the
# image" attempt becomes a no-op and it never realises.
#
# Fix: before running the user's code, install monkey-patches that
# redirect the classic "show me" calls to ``savefig`` / ``save`` into
# the workdir.  Files then get picked up by the standard workdir-diff
# and returned to the agent as ``r.data["files"]``, which the agent
# wrapper turns into multimodal content blocks.
#
# The prologue is deliberately tiny (<1.5 KB) so it fits comfortably in
# the ``python3 -c`` argv.  The user's code is passed separately in an
# env var and compiled with ``<user-code>`` as its filename so
# tracebacks still show the user's own line numbers.
_CODE_DISPLAY_PROLOGUE = r"""
import matplotlib as _mpl
_mpl.use("Agg")
import matplotlib.pyplot as _plt

_agentool_fig_count = 0


def _agentool_capture_plt_show(*args, **kwargs):
    # Replacement for ``plt.show()``: save every live figure into the
    # workdir as ``_agentool_fig_NNN.png`` and close it (matches the
    # "after show, figure is consumed" semantics of interactive use).
    global _agentool_fig_count
    for num in _plt.get_fignums():
        _agentool_fig_count += 1
        fig = _plt.figure(num)
        name = "_agentool_fig_%03d.png" % _agentool_fig_count
        fig.savefig(name, dpi=100, bbox_inches="tight")
        _plt.close(num)


_plt.show = _agentool_capture_plt_show

try:
    from PIL import Image as _PIL_Image

    def _agentool_capture_pil_show(self, title=None):
        # Replacement for ``Image.show()``: save the image next to
        # ``plt``'s captures so the agent gets a single merged list.
        global _agentool_fig_count
        _agentool_fig_count += 1
        name = "_agentool_img_%03d.png" % _agentool_fig_count
        # If self has no format (common for in-memory ops), default to PNG.
        fmt = (self.format or "PNG").lower()
        if fmt not in ("png", "jpeg", "jpg", "gif", "webp", "bmp"):
            fmt = "png"
        if fmt == "jpg":
            fmt = "jpeg"
        name = name.rsplit(".", 1)[0] + "." + ("jpg" if fmt == "jpeg" else fmt)
        self.save(name)

    _PIL_Image.Image.show = _agentool_capture_pil_show
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Local change: surface a failed subprocess's swallowed stderr
# (env-gated by CAVH_SUBPROCESS_ECHO_STDERR, default OFF). See
# ---------------------------------------------------------------------------
#
# Problem: LLMs routinely shell out with
# ``subprocess.run([...], capture_output=True)`` and then neither check
# ``returncode`` nor read ``stderr`` — they just ``print("...done")``.
# When the child (e.g. ffmpeg) fails, its error is captured into the
# result object and then dropped: the Python process still exits 0 with
# an empty stderr, so the tool layer has nothing to report and the model
# believes the step succeeded (classic ffmpeg ``tile`` frame-count vs
# grid-capacity failure that produces no image yet is never noticed).
#
# Fix (only when ``CAVH_SUBPROCESS_ECHO_STDERR=1``): wrap the ONE
# choke point every capturing call funnels through —
# ``subprocess.Popen.communicate`` (``subprocess.run`` calls it too) — so
# that whenever a child exits non-zero AND its stderr was captured (i.e.
# would otherwise be silently discarded), we re-emit that stderr to the
# real stderr. Patching ``communicate`` alone covers both ``run`` and
# bare ``Popen`` with no double-echo. Uncaptured stderr is left untouched
# (it already reaches the terminal, so ``err`` is None → skipped).
#
# Default OFF → runs that don't set the env var install nothing and
# their tool output is byte-for-byte unchanged. This never touches the
# tool's structured return, only the stderr stream the model already
# reads for self-correction.
import os as _os

if _os.environ.get("CAVH_SUBPROCESS_ECHO_STDERR") == "1":
    import sys as _sys
    import subprocess as _subprocess

    def _agentool_echo_failed_stderr(rc, err):
        if not rc or not err:
            return
        if isinstance(err, (bytes, bytearray)):
            err = bytes(err).decode("utf-8", "replace")
        err = err.strip()
        if not err:
            return
        _sys.stderr.write("[subprocess failed rc=%s] %s\n" % (rc, err[:800]))
        _sys.stderr.flush()

    _agentool_orig_communicate = _subprocess.Popen.communicate

    def _agentool_communicate(self, *args, **kwargs):
        out, err = _agentool_orig_communicate(self, *args, **kwargs)
        try:
            _agentool_echo_failed_stderr(getattr(self, "returncode", 0), err)
        except Exception:
            pass
        return out, err

    _subprocess.Popen.communicate = _agentool_communicate
"""


# Thin stub passed to ``python3 -c`` that runs the prologue in the same
# globals namespace as the user code, then exec's the user code with a
# dedicated filename so exception tracebacks reference ``<user-code>``
# with line numbers matching the caller's input.
_CODE_BOOTSTRAP = r"""
import base64 as _b64, os as _os

_prologue = _b64.b64decode(_os.environ["_CAVH_PROLOGUE_B64"]).decode("utf-8")
exec(compile(_prologue, "<agentool-prologue>", "exec"), globals())

_user = _b64.b64decode(_os.environ["_CAVH_CODE_B64"]).decode("utf-8")
exec(compile(_user, "<user-code>", "exec"), globals())
"""

# Pre-compute the base64 of the prologue once — it doesn't change per
# call, and base64-encoding it every time would be wasted work on the
# hot path.
_CODE_DISPLAY_PROLOGUE_B64 = base64.b64encode(
    _CODE_DISPLAY_PROLOGUE.encode("utf-8")
).decode("ascii")


def _clean_error(phase: str, exc: Exception) -> str:
    """Translate a raw exception from the sandbox / session layer into a
    user-facing message.  We bucket by phase so timeouts during fetch
    vs setup vs teardown read naturally in the error.

    Kept very similar to ``web_search._clean_error`` / ``link_reader._clean_error``
    for consistency: pass-through for already-clean errors, soft
    classify for ``"timeout"`` / ``"connect"``, generic fallback last.
    """
    if isinstance(exc, (SandboxUnavailableError, SandboxError, SessionError, InvalidPathError)):
        # These error types already have user-safe messages.  The
        # sandbox layer is the one that prefixes "Docker daemon is not
        # reachable", "Sandbox image X not found", etc.
        return str(exc)

    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return "Code execution timed out while preparing the sandbox. Please try again."

    # Hide everything else behind a generic infra message.  Detail goes
    # to logger for debugging.
    if phase == "acquire":
        return (
            "Could not prepare the code sandbox. "
            "Check that the docker daemon is reachable and the cavh-sandbox image is built."
        )
    return "Code execution failed due to an internal error. Please try again."


class CodeExecutorClient:
    """Run a Python snippet in a per-sample sandboxed container.

    Usage::

        from cavh.sandbox.code_executor import CodeExecutorClient

        async with CodeExecutorClient() as client:
            r = await client.execute(
                code="import numpy as np; print(np.mean([1,2,3]))",
                sample_id="conv-abc-123",
                timeout_s=30,
                files={"data.csv": csv_bytes},
            )
            if r.success:
                print(r.data["stdout"])
                print("exit:", r.data["exit_code"])
                for path, meta in r.data["files"].items():
                    print("produced:", path, meta["size"])
            else:
                print("infra error:", r.error)

    Config precedence (highest first):
      1. constructor kwargs
      2. ``CAVH_*`` env (via ``get_settings()``)
      3. ``cavh.config._defaults``
    """

    def __init__(
        self,
        *,
        session_manager: SessionManager | None = None,
        default_timeout_s: int | None = None,
        stdout_max_bytes: int | None = None,
        stderr_max_bytes: int | None = None,
        file_max_bytes: int | None = None,
        workdir_max_bytes: int | None = None,
        max_files: int | None = None,
    ) -> None:
        settings = get_settings()
        self._session_manager = session_manager   # Resolved lazily via default_manager()
        self._default_timeout_s = (
            default_timeout_s if default_timeout_s is not None
            else settings.code_timeout_seconds
        )
        self._stdout_max_bytes = (
            stdout_max_bytes if stdout_max_bytes is not None
            else settings.stdout_max_bytes
        )
        self._stderr_max_bytes = (
            stderr_max_bytes if stderr_max_bytes is not None
            else settings.stderr_max_bytes
        )
        self._file_max_bytes = (
            file_max_bytes if file_max_bytes is not None
            else settings.sandbox_file_max_mb * 1024 * 1024
        )
        self._workdir_max_bytes = (
            workdir_max_bytes if workdir_max_bytes is not None
            else settings.sandbox_workdir_max_mb * 1024 * 1024
        )
        self._max_files = (
            max_files if max_files is not None
            else settings.sandbox_max_files
        )

    async def aclose(self) -> None:
        """Tools that own their own manager should close it; the default
        process-wide manager is cleaned up on process shutdown by the
        caller (or, less gracefully, on GC)."""
        if self._session_manager is not None:
            # Only close *injected* managers — not the default
            # singleton, which may be shared with other tools.
            await self._session_manager.shutdown()
            self._session_manager = None

    async def __aenter__(self) -> CodeExecutorClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ----- main entry point ------------------------------------------------

    async def execute(
        self,
        code: str,
        *,
        sample_id: str,
        timeout_s: float | None = None,
        files: dict[str, bytes] | None = None,
        env: dict[str, str] | None = None,
    ) -> ToolResult:
        """Run *code* as a single Python command.

        Args:
            code: The Python source to execute.  Passed as ``python3 -c``
                — multi-line is fine, but imports at the top level take
                effect per-call (state does not persist).
            sample_id: The conversation identifier.  The workdir and
                container are scoped to this value.
            timeout_s: Wall-clock budget (inside the container; enforced
                by GNU ``timeout``).  Defaults to
                ``CAVH_CODE_TIMEOUT_SECONDS`` (30s).
            files: Optional ``{relpath: bytes}`` of input artefacts to
                land in the session's workdir (mounted at
                ``container_workdir``, default ``/workspace``) before
                the code runs.  Relative paths only (see
                ``validate_relpath``).
            env: Additional environment variables.  Merged on top of
                the base container env; caller can't delete built-ins.

        Returns:
            ``ToolResult(success=True, data={...})`` when the sandbox
            executed the command (even if the code itself raised).
            ``ToolResult(success=False, error=...)`` on infra / setup
            failures.  See ``build_exec_data`` for the ``data`` shape.
        """
        if not isinstance(code, str):
            return ToolResult(
                success=False, error="code must be a string.",
            )

        effective_timeout = (
            timeout_s if timeout_s is not None else self._default_timeout_s
        )

        sm = self._session_manager or await default_manager()

        try:
            async with sm.acquire(sample_id) as handle:
                # Snapshot before we write / run, so any diff we emit
                # only surfaces files *this* tool call touched.
                before = snapshot_workdir(handle.workdir)

                # Validate + write caller-provided input files.  We do
                # this *inside* the acquire block so concurrent calls
                # for the same sample can't race on the workdir.
                try:
                    write_input_files(
                        handle.workdir,
                        files,
                        file_max_bytes=self._file_max_bytes,
                        workdir_max_bytes=self._workdir_max_bytes,
                        max_files=self._max_files,
                    )
                except (InvalidPathError, ValueError) as exc:
                    return ToolResult(success=False, error=str(exc))

                # Run the snippet via a thin bootstrap that:
                #   1. installs the display-capture prologue so that
                #      ``plt.show()`` / ``PIL.Image.show()`` save into
                #      the workdir instead of silently failing;
                #   2. exec's the user's code with a dedicated filename
                #      so tracebacks keep the caller's line numbers.
                #
                # The user code is passed via env var (base64) rather
                # than inlined into argv to avoid shell-escape issues
                # on snippets that contain quotes, newlines, or
                # backslashes.  Linux ARG_MAX / env size gives us
                # plenty of headroom (<~2 MB) for typical LLM cells.
                code_env: dict[str, str] = {
                    "_CAVH_PROLOGUE_B64": _CODE_DISPLAY_PROLOGUE_B64,
                    "_CAVH_CODE_B64": base64.b64encode(
                        code.encode("utf-8")
                    ).decode("ascii"),
                }
                if env:
                    # Caller env takes precedence for non-internal keys.
                    # Internal keys are reserved — refuse silent override.
                    for k, v in env.items():
                        if k.startswith("_CAVH_"):
                            continue
                        code_env[k] = v

                exec_result = await handle.sandbox.exec(
                    ["python3", "-u", "-c", _CODE_BOOTSTRAP],
                    timeout_s=effective_timeout,
                    env=code_env,
                )

                # Collect any new / modified files.
                diff = diff_workdir(
                    handle.workdir, before,
                    file_max_bytes=self._file_max_bytes,
                    workdir_max_bytes=self._workdir_max_bytes,
                    max_files=self._max_files,
                )
        except (SandboxUnavailableError, SandboxError) as exc:
            logger.warning("code execute sandbox error: %s", exc)
            return ToolResult(success=False, error=_clean_error("sandbox", exc))
        except (SessionError, InvalidPathError) as exc:
            return ToolResult(success=False, error=_clean_error("acquire", exc))
        except Exception as exc:
            logger.exception("code execute unexpected error")
            return ToolResult(success=False, error=_clean_error("other", exc))

        # Decode stdout / stderr once the exec is done.  bytes → str here
        # because ``ToolResult.data`` is meant for LLM consumption, not
        # raw bytes.  ``errors='replace'`` so binary stdout doesn't blow
        # up agents that don't expect it.  ``strip_ansi`` drops terminal
        # colour codes that would otherwise burn LLM tokens without
        # carrying any information the LLM could use.
        stdout_text, stdout_truncated = truncate_stream(
            strip_ansi(exec_result.stdout.decode("utf-8", errors="replace")),
            self._stdout_max_bytes,
        )
        stderr_text, stderr_truncated = truncate_stream(
            strip_ansi(exec_result.stderr.decode("utf-8", errors="replace")),
            self._stderr_max_bytes,
        )

        # If the sandbox GNU-``timeout``ed the snippet, surface that to
        # the LLM via stderr even when the snippet had already printed
        # partial output.  The "timed_out" flag is also in data for
        # programmatic callers.
        if exec_result.timed_out:
            marker = (
                f"\n[execution timed out after {effective_timeout}s; "
                "process was killed]"
            )
            if marker not in stderr_text:
                stderr_text = stderr_text + marker

        data = exec_result_to_data(
            exec_result,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            files=diff,
        )
        return ToolResult(success=True, data=data)
