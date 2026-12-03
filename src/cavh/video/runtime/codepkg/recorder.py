"""Per-sample recorder: python cells, streams, produced files and package_trace.json."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any

from ..tools.omni_types import OmniToolEvent, guess_mime
from ..context import get_sandbox_workdir

_SAFE_PART = re.compile(r"[^A-Za-z0-9._-]+")
_MEDIA_PREFIXES = ("image/", "video/", "audio/")


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def atomic_write_json(path: str | Path, data: Any) -> None:
    atomic_write_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n").encode("utf-8"))


def _safe_relpath(value: str) -> str:
    path = PurePosixPath(str(value).replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe sandbox result path: {value!r}")
    return path.as_posix()


def _safe_output_rel(value: str) -> str:
    parts = [
        _SAFE_PART.sub("-", part).strip("-") or "file"
        for part in PurePosixPath(value).parts
    ]
    return "/".join(parts)


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


class CellRecorder:
    def __init__(
        self,
        *,
        cell_dir: str | Path,
        injected_paths: set[str] | None = None,
        max_export_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.cell_dir = Path(cell_dir)
        self.cell_dir.mkdir(parents=True, exist_ok=True)
        self.injected_paths = {
            _safe_relpath(path) for path in (injected_paths or set())
        }
        self.max_export_bytes = max_export_bytes
        self.tool_events: list[OmniToolEvent] = []
        self.package_trace: list[dict[str, Any]] = []
        self.assets: list[dict[str, Any]] = []

    async def record_tool_event(self, event: OmniToolEvent) -> None:
        event.call_index = len(self.tool_events) + 1
        self._write_code_and_streams(event)
        if event.success and event.data:
            await self._export_result_files(event)
            self._export_rich_outputs(event)
        self.tool_events.append(event)

    def _register_written_asset(
        self,
        *,
        relpath: str,
        data: bytes,
        mime: str,
        source_tool: str,
        call_index: int,
        sandbox_path: str | None = None,
        kind: str = "file",
    ) -> dict[str, Any]:
        record = {
            "path": relpath,
            "bytes": len(data),
            "sha1": _sha1(data),
            "mime": mime,
            "source_tool": source_tool,
            "call_index": call_index,
            "kind": kind,
        }
        if sandbox_path is not None:
            record["sandbox_relative_path"] = sandbox_path
        self.assets.append(record)
        return record

    def _write_code_and_streams(self, event: OmniToolEvent) -> None:
        index = event.call_index or 0
        code_dir = self.cell_dir / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        if event.tool_name == "bash":
            source = str(event.arguments.get("command", ""))
            suffix = "sh"
        else:
            source = str(event.arguments.get("code", ""))
            suffix = "py"
        source_rel = f"code/call_{index:03d}.{suffix}"
        source_bytes = source.encode("utf-8")
        atomic_write_bytes(self.cell_dir / source_rel, source_bytes)
        self._register_written_asset(
            relpath=source_rel,
            data=source_bytes,
            mime="text/x-shellscript" if suffix == "sh" else "text/x-python",
            source_tool=event.tool_name,
            call_index=index,
            kind="code",
        )

        data = event.data or {}
        for stream in ("stdout", "stderr"):
            text = str(data.get(stream) or "")
            if not text:
                continue
            rel = f"code/call_{index:03d}.{stream}.txt"
            raw = text.encode("utf-8")
            atomic_write_bytes(self.cell_dir / rel, raw)
            self._register_written_asset(
                relpath=rel,
                data=raw,
                mime="text/plain",
                source_tool=event.tool_name,
                call_index=index,
                kind=stream,
            )

    async def _export_result_files(self, event: OmniToolEvent) -> None:
        files = (event.data or {}).get("files") or {}
        if not isinstance(files, dict):
            return
        workdir: Path | None = None
        for raw_path, metadata in files.items():
            try:
                sandbox_rel = _safe_relpath(str(raw_path))
            except ValueError:
                continue
            if (
                sandbox_rel in self.injected_paths
                or sandbox_rel == ".agentool/package_trace.jsonl"
                or sandbox_rel.startswith(".agentool/")
            ):
                continue
            metadata = metadata if isinstance(metadata, dict) else {}
            raw = metadata.get("bytes")
            if isinstance(raw, bytearray):
                raw = bytes(raw)
            if raw is None:
                size = int(metadata.get("size") or 0)
                if size > self.max_export_bytes:
                    event.exported_files.append(
                        {
                            "sandbox_relative_path": sandbox_rel,
                            "bytes": size,
                            "exported": False,
                            "reason": "output_file_size_limit",
                        }
                    )
                    continue
                if workdir is None:
                    workdir = await get_sandbox_workdir(event.sample_id)
                candidate = workdir / sandbox_rel
                try:
                    root = workdir.resolve()
                    current = root
                    for part in PurePosixPath(sandbox_rel).parts:
                        current = current / part
                        if current.is_symlink():
                            raise ValueError("symlink output is not exported")
                    resolved = candidate.resolve(strict=True)
                    if resolved != root and root not in resolved.parents:
                        raise ValueError("path escape")
                    if not resolved.is_file():
                        continue
                    raw = resolved.read_bytes()
                except (OSError, ValueError):
                    continue
            if not isinstance(raw, bytes):
                continue
            if len(raw) > self.max_export_bytes:
                event.exported_files.append(
                    {
                        "sandbox_relative_path": sandbox_rel,
                        "bytes": len(raw),
                        "exported": False,
                        "reason": "output_file_size_limit",
                    }
                )
                continue
            mime = guess_mime(sandbox_rel, raw)
            top = "media" if mime.startswith(_MEDIA_PREFIXES) else "assets"
            rel = (
                f"{top}/call_{event.call_index:03d}/"
                f"{_safe_output_rel(sandbox_rel)}"
            )
            atomic_write_bytes(self.cell_dir / rel, raw)
            rec = self._register_written_asset(
                relpath=rel,
                data=raw,
                mime=mime,
                source_tool=event.tool_name,
                call_index=event.call_index or 0,
                sandbox_path=sandbox_rel,
                kind="media" if top == "media" else "file",
            )
            event.exported_files.append(rec)

    def _export_rich_outputs(self, event: OmniToolEvent) -> None:
        rich_outputs = (event.data or {}).get("rich_outputs") or []
        rich_index = 0
        for output in rich_outputs:
            if not isinstance(output, dict):
                continue
            payloads = output.get("data")
            if not isinstance(payloads, dict):
                continue
            for mime, payload in payloads.items():
                if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
                    continue
                try:
                    raw = (
                        bytes(payload)
                        if isinstance(payload, (bytes, bytearray))
                        else base64.b64decode(str(payload))
                    )
                except Exception:
                    continue
                extension = {
                    "image/png": "png",
                    "image/jpeg": "jpg",
                    "image/webp": "webp",
                    "image/gif": "gif",
                }[mime]
                rel = (
                    f"media/call_{event.call_index:03d}/"
                    f"display_{rich_index:03d}.{extension}"
                )
                atomic_write_bytes(self.cell_dir / rel, raw)
                rec = self._register_written_asset(
                    relpath=rel,
                    data=raw,
                    mime=mime,
                    source_tool=event.tool_name,
                    call_index=event.call_index or 0,
                    kind="display",
                )
                event.exported_files.append(rec)
                rich_index += 1

    async def record_package_trace(self, trace: list[dict[str, Any]]) -> None:
        # Sort by timestamp but keep source order stable when equal/missing.
        self.package_trace = sorted(
            (dict(item) for item in trace if isinstance(item, dict)),
            key=lambda item: str(item.get("started_at") or ""),
        )
        atomic_write_json(self.cell_dir / "package_trace.json", self.package_trace)
        raw = (self.cell_dir / "package_trace.json").read_bytes()
        self._register_written_asset(
            relpath="package_trace.json",
            data=raw,
            mime="application/json",
            source_tool="codepkg",
            call_index=0,
            kind="trace",
        )





