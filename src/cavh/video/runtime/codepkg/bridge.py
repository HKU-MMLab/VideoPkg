"""Authenticated, allowlisted per-cell Unix-socket bridge for host tools."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import contextvars
import hashlib
import hmac
import inspect
import json
import os
import secrets
import stat
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..context import get_sandbox_workdir
from ..errors import ToolInfrastructureError
from ..tools.agent_io import _scrub_for_model
from ..tools.omni_types import guess_mime, summarize_value

VA_TOOL_LATENCY_LOG = os.environ.get("VA_TOOL_LATENCY_LOG", "")


def _latency_log(entry: dict[str, Any]) -> None:
    """把一条工具调用的耗时 append 成一行 JSON。失败静默, 绝不影响调用方。"""
    if not VA_TOOL_LATENCY_LOG:
        return
    try:
        rec = {
            "t": entry.get("started_at"),
            "tool": entry.get("canonical_tool"),
            "fn": entry.get("package_function"),
            "ms": entry.get("latency_ms"),
            "ok": entry.get("ok"),
            "infra_error": entry.get("infra_error"),
            # 媒体字节数: 用来区分"慢是因为编码大视频"还是"慢是因为等专家"
            "media_bytes": sum(int(m.get("bytes") or 0) for m in (entry.get("media") or [])),
            "n_media": len(entry.get("media") or []),
            "pid": os.getpid(),
        }
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        # O_APPEND: 多进程/多线程并发 append 单行不会互相撕裂
        fd = os.open(VA_TOOL_LATENCY_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except BaseException:
        pass

_REQUEST_MAX = 1024 * 1024
# _RESPONSE_MAX 只管【JSON 响应体】(data/warnings/metadata 这些), 视频字节不走这里 ——
# 它们作为 artifact 落盘, 归 _ARTIFACT_MAX 管。所以这个 16MB 不用动。
_RESPONSE_MAX = 16 * 1024 * 1024
_ARTIFACT_MAX = 192 * 1024 * 1024
_ARTIFACT_TOTAL_MAX = 384 * 1024 * 1024


@dataclass(frozen=True)
class BridgeArtifact:
    path: str
    data: bytes
    mime: str | None = None


@dataclass
class HostToolResult:
    ok: bool = True
    data: Any = None
    artifacts: list[BridgeArtifact] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    state_version: int | None = None
    error: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_destination(workdir: Path, relpath: str) -> Path:
    if not relpath or os.path.isabs(relpath):
        raise ValueError("artifact path must be a non-empty relative path")
    normal = os.path.normpath(relpath)
    if normal == ".." or normal.startswith(".." + os.sep):
        raise ValueError("artifact path escapes the cell workdir")
    root = workdir.resolve()
    current = root
    for part in Path(normal).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("artifact path may not traverse a symlink")
    resolved = current.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError("artifact path escapes the cell workdir")
    return resolved


# ── hostRPC 专用线程池 ────────────────────────────────────────────────────────
# 与 Docker exec 用的默认 executor 分开。两者共用一个池会死锁:
#   Docker exec(占 worker) -> 沙箱内代码回调 host 工具 -> hostRPC 需要 worker
#   -> 池已被 exec 占满 -> exec 等 hostRPC, hostRPC 等 exec。
# 有界(默认 64)而不是无界: 无界会让 host 工具(解码/ffmpeg)随并发无限展开。
_HOST_RPC_WORKERS = max(4, int(os.environ.get("VA_HOST_RPC_WORKERS", "64")))
_HOST_RPC_POOL: "ThreadPoolExecutor | None" = None
_HOST_RPC_LOCK = threading.Lock()


def _host_rpc_pool() -> "ThreadPoolExecutor":
    global _HOST_RPC_POOL
    if _HOST_RPC_POOL is None:
        with _HOST_RPC_LOCK:
            if _HOST_RPC_POOL is None:
                _HOST_RPC_POOL = ThreadPoolExecutor(
                    max_workers=_HOST_RPC_WORKERS,
                    thread_name_prefix="va-hostrpc",
                )
    return _HOST_RPC_POOL


async def _run_host_tool(func, kwargs: dict):
    """在 hostRPC 专用池里跑 host 工具, 保留 contextvars。

    asyncio.to_thread 自带 copy_context, 换池后必须自己做 —— 否则 cell context 等
    ContextVar 会丢失。
    """
    ctx = contextvars.copy_context()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _host_rpc_pool(), lambda: ctx.run(func, **kwargs)
    )


class HostToolBridge:
    """One server per cell; no arbitrary method dispatch or host file access."""

    def __init__(
        self,
        *,
        workdir: Path,
        function_map: dict[str, str],
        host_tools: dict[str, Callable[..., Any]],
    ) -> None:
        self.workdir = workdir
        self.function_map = dict(function_map)
        self.host_tools = dict(host_tools)
        self.token = secrets.token_hex(32)
        self.internal_dir = self.workdir / ".agentool"
        self.socket_path = self.internal_dir / "c.sock"
        self.token_path = self.internal_dir / "codepkg_token"
        self.trace: list[dict[str, Any]] = []
        self._server: asyncio.AbstractServer | None = None
        self._dispatch_lock = asyncio.Lock()

    async def start(self) -> None:
        self.internal_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.internal_dir.chmod(0o700)
        except OSError:
            pass
        if self.socket_path.exists() or self.socket_path.is_socket():
            mode = self.socket_path.lstat().st_mode
            if not stat.S_ISSOCK(mode):
                raise ToolInfrastructureError(
                    "codepkg_bridge",
                    "refusing to replace non-socket .agentool/c.sock",
                    phase="bind",
                )
            self.socket_path.unlink()
        self.token_path.write_text(self.token, encoding="utf-8")
        try:
            self.token_path.chmod(0o600)
        except OSError:
            pass
        try:
            self._server = await asyncio.start_unix_server(
                self._handle_client,
                path=str(self.socket_path),
            )
            self.socket_path.chmod(0o600)
        except Exception as exc:
            raise ToolInfrastructureError(
                "codepkg_bridge",
                str(exc),
                phase="bind",
            ) from exc

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for path in (self.socket_path, self.token_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        response: dict[str, Any]
        try:
            raw = await asyncio.wait_for(
                reader.read(_REQUEST_MAX + 1),
                timeout=10,
            )
            if len(raw) > _REQUEST_MAX:
                raise ValueError(f"request exceeds {_REQUEST_MAX} bytes")
            request = json.loads(raw.decode("utf-8"))
            response = await self.dispatch(request)
        except Exception as exc:
            response = {
                "ok": False,
                "error": f"bad request: {type(exc).__name__}: {exc}",
                "infra_error": False,
            }
        payload = json.dumps(
            response,
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
        if len(payload) > _RESPONSE_MAX:
            payload = json.dumps(
                {
                    "ok": False,
                    "error": "bridge response exceeded size limit",
                    "infra_error": True,
                }
            ).encode()
        try:
            try:
                writer.write(payload)
                await writer.drain()
            except (ConnectionResetError, BrokenPipeError):
                # The sandbox process may be cancelled/timed out after sending
                # its request but before reading the response. The authoritative
                # package trace is already recorded; avoid an unhandled callback
                # traceback during cleanup.
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        package_function = str(request.get("package_function") or "")
        canonical_tool = str(request.get("canonical_tool") or "")
        kwargs = request.get("kwargs")
        entry: dict[str, Any] = {
            "call_id": uuid.uuid4().hex,
            "package_function": package_function,
            "canonical_tool": canonical_tool,
            "arguments": [],
            "kwargs": summarize_value(kwargs, limit=4000),
            "started_at": _utc_now(),
            "ok": False,
            "files": [],
            "media": [],
            "error": None,
            "infra_error": False,
            "source": "host_rpc",
        }
        response: dict[str, Any]
        try:
            token = str(request.get("token") or "")
            if not hmac.compare_digest(token, self.token):
                raise PermissionError("unauthorized: bad or missing cell token")
            expected_tool = self.function_map.get(package_function)
            if expected_tool is None or expected_tool != canonical_tool:
                raise PermissionError("unknown or forbidden package function")
            func = self.host_tools.get(canonical_tool)
            if func is None:
                raise ToolInfrastructureError(
                    "codepkg_bridge",
                    f"allowlisted host tool {canonical_tool!r} is not registered",
                    phase="dispatch",
                )
            if not isinstance(kwargs, dict):
                raise TypeError("kwargs must be a JSON object")

            async with self._dispatch_lock:
                if inspect.iscoroutinefunction(func):
                    value = await func(**kwargs)
                else:
                    # 不能用 asyncio.to_thread: 它走事件循环的默认 executor, 而
                    # cavh 的 Docker exec 也用同一个池。Docker exec 要等
                    # 沙箱里的代码回调 host 工具才返回, 池被 exec 占满时 hostRPC
                    # 永远排不上, 互相死等。所以用专用有界池 + copy_context。
                    value = await _run_host_tool(func, kwargs)
                    if inspect.isawaitable(value):
                        value = await value
            if isinstance(value, HostToolResult):
                host_result = value
            else:
                host_result = HostToolResult(data=value)
            artifact_meta = self._write_artifacts(host_result.artifacts)
            result = {
                "ok": host_result.ok,
                "data": host_result.data,
                "artifacts": artifact_meta,
                "warnings": host_result.warnings,
            }
            if host_result.state_version is not None:
                result["state_version"] = host_result.state_version
            if host_result.error is not None:
                result["error"] = host_result.error
            if len(
                json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")
            ) > _RESPONSE_MAX:
                raise ToolInfrastructureError(
                    "codepkg_bridge",
                    "host tool response exceeded size limit",
                    phase="serialize",
                )
            entry["ok"] = host_result.ok
            entry["result_summary"] = summarize_value(result, limit=2000)
            entry.update(host_result.metadata)
            entry["files"] = [
                item for item in artifact_meta
                if not str(item.get("mime", "")).startswith(("image/", "video/", "audio/"))
            ]
            entry["media"] = [
                item for item in artifact_meta
                if str(item.get("mime", "")).startswith(("image/", "video/", "audio/"))
            ]
            # Transport succeeded even when the domain function returned a
            # recoverable structured error. The sandbox package receives the
            # envelope and the Agent can repair its arguments.
            response = {"ok": True, "result": result}
        except ToolInfrastructureError as exc:
            entry["error"] = _scrub_for_model(str(exc))
            entry["infra_error"] = True
            response = {"ok": False, "error": _scrub_for_model(str(exc)), "infra_error": True}
        except Exception as exc:
            entry["error"] = _scrub_for_model(f"{type(exc).__name__}: {exc}")
            response = {"ok": False, "error": entry["error"], "infra_error": False}
        finally:
            entry["latency_ms"] = round((time.monotonic() - started) * 1000.0, 1)
            self.trace.append(entry)
            _latency_log(entry)
        return response

    def _write_artifacts(self, artifacts: list[BridgeArtifact]) -> list[dict[str, Any]]:
        total = sum(len(item.data) for item in artifacts)
        if total > _ARTIFACT_TOTAL_MAX:
            raise ValueError("host tool artifacts exceed total size limit")
        metadata: list[dict[str, Any]] = []
        for item in artifacts:
            if len(item.data) > _ARTIFACT_MAX:
                raise ValueError(f"artifact {item.path!r} exceeds per-file size limit")
            destination = _safe_destination(self.workdir, item.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_name(destination.name + f".tmp-{secrets.token_hex(4)}")
            tmp.write_bytes(item.data)
            os.replace(tmp, destination)
            metadata.append(
                {
                    "path": destination.relative_to(self.workdir.resolve()).as_posix(),
                    "bytes": len(item.data),
                    "sha1": hashlib.sha1(item.data).hexdigest(),
                    "mime": item.mime or guess_mime(item.path, item.data),
                }
            )
        return metadata


class SandboxCellRuntime:
    """Per-cell host-file staging plus optional CodePkg bridge lifecycle.

    Both ``simple`` and ``codepkg`` use this runtime.  ``simple`` only stages
    trusted inputs such as a private ``video.mp4`` copy; ``codepkg`` additionally
    starts the authenticated package bridge and exports its trace.
    """

    def __init__(
        self,
        *,
        bundle,
        recorder: Any | None = None,
    ) -> None:
        self.bundle = bundle
        self.recorder = recorder
        self.workdir: Path | None = None
        self.bridge: HostToolBridge | None = None
        self.package_trace: list[dict[str, Any]] = []
        self.staged_inputs: list[dict[str, Any]] = []
        self._started = False

    def _stage_host_files_sync(self) -> list[dict[str, Any]]:
        assert self.workdir is not None
        staged: list[dict[str, Any]] = []
        for relpath, raw_source in sorted(self.bundle.host_files.items()):
            try:
                source = Path(raw_source).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    f"host input {relpath!r} is unavailable"
                ) from exc
            if not source.is_file():
                raise ValueError(
                    f"host input {relpath!r} is not a regular file"
                )
            destination = _safe_destination(self.workdir, relpath)
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_name(
                destination.name + f".tmp-{secrets.token_hex(4)}"
            )
            digest = hashlib.sha1()
            size = 0
            try:
                with open(source, "rb") as src, open(tmp, "xb") as dst:
                    while True:
                        chunk = src.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        digest.update(chunk)
                        dst.write(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())
                os.replace(tmp, destination)
                # This is a private copy, not a host bind.  Read-only mode helps
                # catch accidental edits while still allowing the sandbox user
                # to create derived media next to it.
                try:
                    destination.chmod(0o444)
                except OSError:
                    pass
            finally:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass
            staged.append(
                {
                    "path": destination.relative_to(self.workdir.resolve()).as_posix(),
                    "bytes": size,
                    "sha1": digest.hexdigest(),
                    "mime": guess_mime(destination.name),
                    "source": "trusted_host_copy",
                }
            )
        return staged

    async def pre_execute(self, sample_id: str) -> None:
        if self._started:
            return
        self.workdir = await get_sandbox_workdir(sample_id)
        try:
            self.staged_inputs = await asyncio.to_thread(
                self._stage_host_files_sync
            )
        except Exception as exc:
            raise ToolInfrastructureError(
                "sandbox_input",
                str(exc),
                phase="inject",
                details={"sample_id": sample_id},
            ) from exc
        if self.staged_inputs:
            self.bundle.task_metadata["sandbox_inputs"] = list(self.staged_inputs)
        bridge_specs = self.bundle.package_metadata.get("bridge_functions") or []
        function_map = {
            str(spec["name"]): str(spec["canonical_tool"])
            for spec in bridge_specs
        }
        host_tools = self.bundle.host_tools
        # Handlers that take a path the sandbox itself produced need the host
        # view of the workdir, which only exists from here on.  Opt-in via an
        # attribute, so every existing host tool keeps its exact signature.
        if any(
            getattr(fn, "_codepkg_needs_workdir", False)
            for fn in host_tools.values()
        ):
            workdir = self.workdir

            def _with_workdir(fn: Callable) -> Callable:
                def bound(**kwargs: Any) -> Any:
                    return fn(_workdir=workdir, **kwargs)
                return bound

            host_tools = {
                name: (
                    _with_workdir(fn)
                    if getattr(fn, "_codepkg_needs_workdir", False)
                    else fn
                )
                for name, fn in host_tools.items()
            }
        if function_map:
            self.bridge = HostToolBridge(
                workdir=self.workdir,
                function_map=function_map,
                host_tools=host_tools,
            )
            await self.bridge.start()
        elif self.bundle.bridge_required:
            raise ToolInfrastructureError(
                "codepkg_bridge",
                "bridge was required but the package defines no bridge functions",
                phase="setup",
            )
        self._started = True

    async def before_cleanup(self, sample_id: str) -> None:
        if self.workdir is None:
            # A cell can fail before its first tool call.  No workdir/trace exists.
            return
        trace_path = self.workdir / str(
            self.bundle.package_metadata.get(
                "trace_path",
                ".agentool/package_trace.jsonl",
            )
        )
        read_error: Exception | None = None
        try:
            if trace_path.is_file() and not trace_path.is_symlink():
                for line in trace_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).splitlines():
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, dict):
                        value["source"] = value.get("source") or "sandbox_local"
                        self.package_trace.append(value)
        except Exception as exc:
            read_error = exc
        finally:
            if self.bridge is not None:
                await self.bridge.stop()
                self.package_trace.extend(self.bridge.trace)
        bridged_tools = {
            str(spec.get("canonical_tool"))
            for spec in (
                self.bundle.package_metadata.get("bridge_functions") or []
            )
        }
        if bridged_tools:
            # The sandbox façade and host RPC both observe the same bridged
            # call. Keep the authoritative host record and avoid a duplicated
            # package sequence in trajectories/WebUI.
            self.package_trace = [
                entry
                for entry in self.package_trace
                if not (
                    entry.get("source") == "sandbox_local"
                    and str(entry.get("canonical_tool")) in bridged_tools
                )
            ]
        if self.recorder is not None:
            callback = getattr(self.recorder, "record_package_trace", None)
            if callback is not None:
                value = callback(self.package_trace)
                if inspect.isawaitable(value):
                    await value
        if read_error is not None:
            raise ToolInfrastructureError(
                "codepkg_trace",
                str(read_error),
                phase="export",
            ) from read_error
        infra_failures = [
            entry for entry in self.package_trace if entry.get("infra_error")
        ]
        if infra_failures:
            first = infra_failures[0]
            raise ToolInfrastructureError(
                "codepkg_bridge",
                str(first.get("error") or "package/RPC infrastructure failure"),
                phase="dispatch",
                details={
                    "call_id": first.get("call_id"),
                    "package_function": first.get("package_function"),
                    "canonical_tool": first.get("canonical_tool"),
                },
            )


# Backward-compatible import name used by earlier extension tests/scripts.
CodePkgCellRuntime = SandboxCellRuntime
