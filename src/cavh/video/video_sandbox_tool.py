"""The ``python`` tool (registry key ``video_sandbox``).

Every call runs the model's code in a fresh process inside the sample's docker
sandbox, where ``videoagent_tools`` (the 10 video helpers) and ``agent_io``
(publish_image / publish_video) are importable.  Helper calls are forwarded
over a per-sample Unix-socket bridge to the host, which runs the perception
experts (``runtime/codepkg/video_runtime.py``).

Lifecycle per sample: ``setup_sample`` -> first ``execute`` builds the sandbox
lazily (the video context is set by then) -> ``cleanup_sample`` stops the
bridge, releases the session and closes the container.  Per-sample state lives
in a ContextVar, so concurrent samples sharing one tool instance never mix.
"""
from __future__ import annotations

import contextvars
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path

from cavh.tools.video_context import get_video_context
from cavh.tools.base import BaseTool
from cavh.tools.output_sanitize import sanitize_tool_output

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent

_CELL_STATE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "videosandbox_cell_state", default=None,
)

# Where the sample's python cells, streams and produced files are recorded
# (set per sample by the caller); a temp dir otherwise.
CELL_RECORD_DIR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "videosandbox_cell_record_dir", default=None,
)


class VideoSandboxTool(BaseTool):
    def __init__(
        self,
        *,
        va_cache_dir: str,
        grounding_dino_model: str,
        default_timeout_s: int = 1800,
        publish_video_fps: float = 1.0,
    ) -> None:
        os.environ.setdefault("VA_CACHE_DIR", va_cache_dir)
        os.environ.setdefault("VIDEOAGENT_GROUNDING_DINO_MODEL", grounding_dino_model)
        vendor = _HERE / "vendor"
        if vendor.is_dir() and str(vendor) not in sys.path:
            sys.path.append(str(vendor))
        from cavh.video.runtime.tools.code_executor import CodeExecutor

        self._default_timeout_s = int(default_timeout_s)
        self._publish_video_fps = float(publish_video_fps)
        self._inner = CodeExecutor(default_timeout_s=default_timeout_s)

    @property
    def name(self) -> str:
        return "python"

    @property
    def description(self) -> str:
        return (
            "Execute Python code in a sandboxed container. A preinstalled package "
            "`videoagent_tools` exposes video functions; publish model-visible media via agent_io."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code to execute."},
                "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600},
            },
            "required": ["code"],
        }

    def setup_sample(self, images: list[dict] | None = None, sample_id: str | None = None) -> None:
        _CELL_STATE.set({"sample_id": sample_id, "cell_ctx": None, "cleanup_hook": None, "built": False})

    async def _ensure_built(self) -> None:
        state = _CELL_STATE.get()
        if state is None:
            state = {"sample_id": None, "cell_ctx": None, "cleanup_hook": None, "built": False}
            _CELL_STATE.set(state)
        if state["built"]:
            return
        # Tools work on the ORIGINAL video (with audio); the model was shown a proxy.
        ctx = get_video_context()
        video_path = ctx.extra_info.get("source_video_path") if ctx is not None else None
        if not video_path or not os.path.exists(str(video_path)):
            raise RuntimeError(f"VideoSandboxTool: original video not found: {video_path!r}")

        from cavh.video.runtime.codepkg.bridge import SandboxCellRuntime
        from cavh.video.runtime.codepkg.recorder import CellRecorder
        from cavh.video.runtime.codepkg.video_runtime import prepare_video_sandbox
        from cavh.video.runtime.context import CellContext

        sample_id = state["sample_id"] or f"vs_{uuid.uuid4().hex[:8]}"
        cell_id = f"{sample_id}_{uuid.uuid4().hex[:6]}"
        bundle = await prepare_video_sandbox(video_path, cell_id)
        bundle.task_metadata["publish_video_fps"] = self._publish_video_fps
        record_dir = CELL_RECORD_DIR.get()
        cell_dir = Path(record_dir) if record_dir else Path(tempfile.mkdtemp(prefix=f"vscell_{sample_id}_"))
        cell_dir.mkdir(parents=True, exist_ok=True)
        recorder = CellRecorder(cell_dir=cell_dir)
        runtime = SandboxCellRuntime(bundle=bundle, recorder=recorder)
        state["cell_ctx"] = CellContext(cell_id=cell_id, bundle=bundle, recorder=recorder,
                                        runtime=runtime, sample_id=sample_id)
        state["cleanup_hook"] = bundle.cleanup_hook
        state["built"] = True

    async def execute(self, code: str = "", timeout_s: int | None = None, **_kw) -> str | list[dict]:
        from cavh.video.runtime.context import clear_cell_context, set_cell_context

        await self._ensure_built()
        set_cell_context((_CELL_STATE.get() or {}).get("cell_ctx"))
        try:
            result = await self._inner.execute(code=code, timeout_s=timeout_s or self._default_timeout_s)
            return sanitize_tool_output(result)     # host paths never reach the model
        finally:
            clear_cell_context()

    async def cleanup_sample(self) -> None:
        """Stop the bridge, release the session (expert caches, video reader) and
        close the container.  The bridge goes first so no RPC can reach a
        released session; ``inner.cleanup_sample`` needs the cell context."""
        from cavh.video.runtime.context import clear_cell_context, set_cell_context

        state = _CELL_STATE.get() or {}
        sample_id = state.get("sample_id")
        inner_done = False
        if state.get("built") and state.get("cell_ctx") is not None:
            set_cell_context(state["cell_ctx"])
            try:
                await self._inner.cleanup_sample()      # finalize runtime + close container
                inner_done = True
            except Exception:  # noqa: BLE001
                logger.debug("inner.cleanup_sample failed", exc_info=True)
            finally:
                clear_cell_context()
        try:
            hook = state.get("cleanup_hook")
            if hook is not None and not inner_done:
                result = hook()
                if hasattr(result, "__await__"):
                    await result
        except Exception:  # noqa: BLE001
            logger.debug("cleanup hook failed", exc_info=True)
        finally:
            if sample_id and not inner_done:
                await self._close_sandbox(sample_id)
            clear_cell_context()
            _CELL_STATE.set(None)

    @staticmethod
    async def _close_sandbox(sample_id: str) -> None:
        """Close exactly this sample's sandbox session (idempotent, never raises)."""
        try:
            from cavh.sandbox.session import default_manager

            manager = await default_manager()
            result = manager.close(sample_id)
            if hasattr(result, "__await__"):
                await result
        except Exception:  # noqa: BLE001
            logger.debug("sandbox close failed for %s", sample_id, exc_info=True)

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        except Exception:  # noqa: BLE001
            pass
        try:
            from cavh.sandbox.session import default_manager

            manager = await default_manager()
            result = manager.shutdown()
            if hasattr(result, "__await__"):
                await result
        except Exception:  # noqa: BLE001
            logger.debug("sandbox manager shutdown failed", exc_info=True)
