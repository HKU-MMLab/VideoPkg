"""The only model-facing CodePkg tool: isolated CAVH Python."""

from __future__ import annotations

import asyncio
import contextvars
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from cavh.tools.base import BaseTool
from cavh.sandbox.code_executor import CodeExecutorClient
from cavh.core import ToolResult
from cavh.sandbox.session import default_manager

from ..context import (
    clear_cell_context,
    emit_tool_event,
    ensure_runtime_started,
    ensure_sandbox_open,
    finalize_runtime,
    get_cell_context,
)
from ..errors import ToolInfrastructureError
from .agent_io import (
    collect_published,
    format_exec_text,
    read_helper_errors,
)
from .omni_common import begin_omni_call, fail_omni_call
from .omni_types import OmniToolEvent

# How many package-trace records this sample has already reported to the model.
# Per-sample for the same reason as above: the trace file is append-only for the
# whole sample, and a shared counter would hide one sample's errors behind
# another's.
_HELPER_ERRORS_SEEN: contextvars.ContextVar[int] = contextvars.ContextVar(
    "helper_errors_seen", default=0
)

_PUBLISH_WORKERS = max(1, int(os.environ.get("VA_PUBLISH_WORKERS", "32")))
_PUBLISH_POOL: ThreadPoolExecutor | None = None
_PUBLISH_POOL_LOCK = threading.Lock()
# 独立于 Docker 执行线程池: 复用那个会让预缩放和沙箱 exec 互相饿死。

# 同一个 sample 的 collect_published 必须串行: 它会读并【删除】workdir 下的
# manifest, 同一样本两次并发调用会互相吃掉对方的记录。跨样本 workdir 不同,
# 天然隔离, 可以并行 —— 这正是我们要的。
_SAMPLE_PUBLISH_LOCKS: dict[str, asyncio.Lock] = {}
# 每个 sample 还在【线程里真正执行】的 future。
# 为什么不能靠上面那把锁来 drain: 任务被 cancel 时 `async with` 会立刻释放锁,
# 而被 shield 的线程还在跑 —— 那时 cleanup 一拿就拿到, 照样删 workdir, 竞态原样存在。
# 锁反映的是"有没有人在等", 这个集合反映的才是"线程有没有跑完"。
_SAMPLE_INFLIGHT: dict[str, set[asyncio.Future]] = {}
_SAMPLE_LOCKS_GUARD = threading.Lock()


def _publish_pool() -> ThreadPoolExecutor:
    global _PUBLISH_POOL
    if _PUBLISH_POOL is None:
        with _PUBLISH_POOL_LOCK:
            if _PUBLISH_POOL is None:
                _PUBLISH_POOL = ThreadPoolExecutor(
                    max_workers=_PUBLISH_WORKERS,
                    thread_name_prefix="va-publish",
                )
    return _PUBLISH_POOL


def _sample_publish_lock(sample_id: str) -> asyncio.Lock:
    with _SAMPLE_LOCKS_GUARD:
        lock = _SAMPLE_PUBLISH_LOCKS.get(sample_id)
        if lock is None:
            lock = asyncio.Lock()
            _SAMPLE_PUBLISH_LOCKS[sample_id] = lock
        return lock


async def _collect_published_offloaded(
    workdir: Any,
    *,
    sample_id: str,
    video_fps: float | None,
) -> tuple[list[dict], list[dict]]:
    """在有界线程池里跑 collect_published, 不阻塞事件循环。

    语义与直接调用完全一致: 同一 sample 串行(锁), 参数原样透传,
    ffprobe 数帧/resize/fps/帧数/像素预算/输出一个字节都没动。

    ⚠️ 取消/超时时线程仍会跑完 —— 它已经在删 manifest、可能在写临时文件, 从外面
    打断会留下半清理的 workdir。所以这里【不】用 wait_for 去掐 future:
    用 shield 让线程跑完, 取消只影响等待方。真正的清理由 cleanup_sample 里的
    drain 负责 —— 它等的是 _SAMPLE_INFLIGHT 里的 future, 不是这把锁。
    """
    loop = asyncio.get_running_loop()
    async with _sample_publish_lock(sample_id):
        fut = loop.run_in_executor(
            _publish_pool(),
            lambda: collect_published(workdir, video_fps=video_fps),
        )
        with _SAMPLE_LOCKS_GUARD:
            _SAMPLE_INFLIGHT.setdefault(sample_id, set()).add(fut)
        try:
            return await asyncio.shield(fut)
        finally:
            # 无论正常返回还是被 cancel, 都要等线程真正结束才把 future 摘掉 ——
            # cancel 时 shield 已经把控制权还给调用方, 但线程还在动 workdir。
            fut.add_done_callback(
                lambda f, s=sample_id: _discard_inflight(s, f)
            )


def _discard_inflight(sample_id: str, fut: asyncio.Future) -> None:
    with _SAMPLE_LOCKS_GUARD:
        pending = _SAMPLE_INFLIGHT.get(sample_id)
        if pending is not None:
            pending.discard(fut)
            if not pending:
                _SAMPLE_INFLIGHT.pop(sample_id, None)


class CodeExecutor(BaseTool):
    def __init__(
        self,
        *,
        default_timeout_s: int = 1800,
        client: CodeExecutorClient | None = None,
    ) -> None:
        self._client = client or CodeExecutorClient(default_timeout_s=default_timeout_s)

    @property
    def name(self) -> str:
        return "python"

    @property
    def description(self) -> str:
        return (
            "Execute Python in an isolated, network-less per-cell sandbox. "
            "Each call starts a fresh Python process: variables and imports do "
            "not persist, so re-import modules in every call. Files in the "
            "workdir do persist across calls. `agent_io` is importable. "
            "A task package may also be available only when the system prompt "
            "explicitly says so; explore it with dir/help rather than assuming it. Use "
            "agent_io.publish_image or publish_video to return visual evidence. "
            "publish_file returns file metadata only and does not show an image "
            "or video to the model."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code."},
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1800,
                },
            },
            "required": ["code"],
        }

    def setup_sample(
        self,
        images: list[dict] | None = None,
        sample_id: str | None = None,
    ) -> None:
        context = get_cell_context()
        context.sample_id = sample_id or context.cell_id
        _HELPER_ERRORS_SEEN.set(0)

    async def execute(
        self,
        code: str = "",
        timeout_s: int | None = None,
        **_: Any,
    ) -> str | list[dict]:
        context = get_cell_context()
        sample_id = context.sample_id or context.cell_id
        workdir = await ensure_sandbox_open(sample_id)
        await ensure_runtime_started(sample_id)
        files = context.pending_files or None
        context.pending_files = {}
        arguments = {"code": code, "timeout_s": timeout_s}
        started, started_at = begin_omni_call()
        try:
            result: ToolResult = await self._client.execute(
                code=code,
                sample_id=sample_id,
                timeout_s=timeout_s,
                files=files,
                env=context.env or None,
            )
        except Exception as exc:
            await fail_omni_call(
                tool_name=self.name,
                sample_id=sample_id,
                arguments=arguments,
                started_monotonic=started,
                started_at=started_at,
                exc=exc,
            )
            raise AssertionError("unreachable")
        if not result.success:
            await fail_omni_call(
                tool_name=self.name,
                sample_id=sample_id,
                arguments=arguments,
                started_monotonic=started,
                started_at=started_at,
                exc=ToolInfrastructureError(
                    self.name,
                    result.error or "unknown CAVH error",
                ),
            )
            raise AssertionError("unreachable")
        data = result.data if isinstance(result.data, dict) else {"result": result.data}
        publish_trace, media_blocks = await _collect_published_offloaded(
            workdir,
            sample_id=sample_id,
            video_fps=context.bundle.task_metadata.get("publish_video_fps"),
        )
        data["publish_trace"] = publish_trace
        # Helper failures are invisible to the model unless its own code prints
        # result["error"] — which it usually does not.  The trace is append-only
        # for the whole sample, so report only this call's new records.
        _all_errors = read_helper_errors(workdir)
        _seen = _HELPER_ERRORS_SEEN.get()
        _new_errors = _all_errors[_seen:]
        _HELPER_ERRORS_SEEN.set(len(_all_errors))
        text = format_exec_text(
            data,
            hidden_paths={
                *context.bundle.files,
                *context.bundle.host_files,
            },
            helper_errors=_new_errors,
        )
        model_output: str | list[dict]
        if media_blocks:
            model_output = [{"type": "text", "text": text}, *media_blocks]
        else:
            model_output = text
        event = OmniToolEvent(
            tool_name=self.name,
            sample_id=sample_id,
            arguments=arguments,
            started_at=started_at,
            latency_ms=round((time.monotonic() - started) * 1000, 1),
            success=True,
            data=data,
            model_output=model_output,
        )
        await emit_tool_event(event)
        return model_output

    async def cleanup_sample(self) -> None:
        context = get_cell_context()
        sample_id = context.sample_id or context.cell_id
        first_error: Exception | None = None
        # 先等这个 sample 还在飞的 collect_published 落地再拆沙箱。
        # 取消/超时时我们 shield 了那个 future, 线程会继续跑完 —— 如果这里直接
        # finalize_runtime + bundle.cleanup(), 线程就会在一个正被删除的 workdir 上
        # 读 manifest / 写预缩放临时文件, 拿到 ENOENT 或留下半清理的目录。
        # 等的必须是 future 而不是那把锁: cancel 时 `async with` 已经把锁放了。
        with _SAMPLE_LOCKS_GUARD:
            pending = list(_SAMPLE_INFLIGHT.get(sample_id, ()))
        if pending:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=float(os.environ.get("VA_PUBLISH_DRAIN_TIMEOUT", "600")),
                )
            except asyncio.TimeoutError:
                pass
        with _SAMPLE_LOCKS_GUARD:
            _SAMPLE_PUBLISH_LOCKS.pop(sample_id, None)   # 否则按 sample 无限增长
            _SAMPLE_INFLIGHT.pop(sample_id, None)
        try:
            await finalize_runtime(sample_id)
        except Exception as exc:
            first_error = exc
        try:
            manager = await default_manager()
            await manager.close(sample_id)
        except Exception as exc:
            if first_error is None:
                first_error = ToolInfrastructureError(
                    self.name,
                    str(exc),
                    phase="cleanup",
                )
        try:
            await context.bundle.cleanup()
        finally:
            clear_cell_context()
        if first_error is not None:
            raise first_error

    async def aclose(self) -> None:
        manager = await default_manager()
        await manager.shutdown()
