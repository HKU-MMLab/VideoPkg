"""Generate an importable, self-describing task package for the sandbox."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class PackageFunctionSpec:
    name: str
    canonical_tool: str
    description: str
    signature: str = "**kwargs"
    kwargs_expression: str = "kwargs"

    def validate(self) -> None:
        if not self.name.isidentifier() or keyword.iskeyword(self.name):
            raise ValueError(f"invalid package function name: {self.name!r}")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", self.canonical_tool):
            raise ValueError(f"invalid canonical tool name: {self.canonical_tool!r}")
        if "\n" in self.signature or "\n" in self.kwargs_expression:
            raise ValueError("package function signature/expression must be one line")


_TRACE_SOURCE = r'''\
from __future__ import annotations

import functools
import fcntl
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone

TRACE_PATH = os.path.join(".agentool", "package_trace.jsonl")


def _safe(value, limit=4000):
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha1": hashlib.sha1(value).hexdigest()}
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "...[truncated]"
    if isinstance(value, dict):
        return {str(k): _safe(v, limit) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple)):
        return [_safe(v, limit) for v in value[:100]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _safe(str(value), limit)


def _artifact_summary(result):
    files, media = [], []
    if not isinstance(result, dict):
        return files, media
    for item in result.get("artifacts") or []:
        if not isinstance(item, dict):
            continue
        rec = {
            "path": item.get("path"),
            "bytes": item.get("bytes"),
            "sha1": item.get("sha1"),
            "mime": item.get("mime"),
        }
        if str(item.get("mime") or "").startswith(("image/", "video/", "audio/")):
            media.append(rec)
        else:
            files.append(rec)
    return files, media


def traced(package_function, canonical_tool):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            started_wall = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            entry = {
                "call_id": uuid.uuid4().hex,
                "package_function": package_function,
                "canonical_tool": canonical_tool,
                "arguments": _safe(args),
                "kwargs": _safe(kwargs),
                "started_at": started_wall,
                "ok": False,
                "files": [],
                "media": [],
                "infra_error": False,
            }
            try:
                result = fn(*args, **kwargs)
                entry["ok"] = True
                entry["result_summary"] = _safe(result, 2000)
                entry["files"], entry["media"] = _artifact_summary(result)
                return result
            except Exception as exc:
                entry["error"] = "%s: %s" % (type(exc).__name__, exc)
                entry["infra_error"] = "[INFRA_ERROR]" in str(exc)
                raise
            finally:
                entry["latency_ms"] = round((time.monotonic() - started) * 1000.0, 1)
                os.makedirs(os.path.dirname(TRACE_PATH), exist_ok=True)
                with open(TRACE_PATH, "a", encoding="utf-8") as fh:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
                    fh.flush()
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return wrapped
    return decorator
'''


_SAFE_SOURCE = r'''\
from __future__ import annotations

import os
from pathlib import Path


def safe_path(path, *, must_exist=False):
    raw = os.fspath(path)
    if not raw or os.path.isabs(raw):
        raise ValueError("path must be a non-empty relative path")
    norm = os.path.normpath(raw)
    if norm == ".." or norm.startswith(".." + os.sep):
        raise ValueError("path must stay inside the sandbox workdir")
    root = Path.cwd().resolve()
    current = root
    for part in Path(norm).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("path may not traverse a symlink")
    resolved = current.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError("path escapes the sandbox workdir")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(norm)
    return resolved
'''


_FILES_SOURCE = r'''\
from __future__ import annotations

import hashlib
import mimetypes
import os
import shutil
from pathlib import Path

from ._safe import safe_path
from ._trace import traced


@traced("list_files", "sandbox.list_files")
def list_files(pattern="**/*", max_results=200):
    """List regular files under the cell workdir using a glob pattern."""
    max_results = max(1, min(int(max_results), 1000))
    root = Path.cwd()
    rows = []
    for path in sorted(root.glob(pattern)):
        rel = path.relative_to(root).as_posix()
        if rel.startswith((".agentool/", ".codepkg/")):
            continue
        if path.is_file() and not path.is_symlink():
            rows.append({"path": rel, "bytes": path.stat().st_size})
            if len(rows) >= max_results:
                break
    return rows


@traced("read_text", "sandbox.read_text")
def read_text(path, max_chars=50000, encoding="utf-8"):
    """Read a UTF-8/text file inside the workdir with a bounded result."""
    p = safe_path(path, must_exist=True)
    max_chars = max(1, min(int(max_chars), 200000))
    text = p.read_text(encoding=encoding, errors="replace")
    return text[:max_chars]


@traced("file_info", "sandbox.file_info")
def file_info(path):
    """Return size, sha1 and MIME metadata for one workdir file."""
    p = safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError("path is not a regular file")
    data = p.read_bytes()
    rel = p.relative_to(Path.cwd().resolve()).as_posix()
    return {
        "path": rel,
        "bytes": len(data),
        "sha1": hashlib.sha1(data).hexdigest(),
        "mime": mimetypes.guess_type(rel)[0] or "application/octet-stream",
    }


@traced("search_text", "sandbox.search_text")
def search_text(query, paths=None, max_results=50):
    """Case-insensitive substring search over selected text files."""
    needle = str(query).lower()
    if not needle:
        raise ValueError("query must be non-empty")
    candidates = paths or [row["path"] for row in list_files("**/*", 500)]
    results = []
    for rel in candidates:
        try:
            text = read_text(rel, max_chars=200000)
        except Exception:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            if needle in line.lower():
                results.append({"path": rel, "line": line_no, "text": line[:1000]})
                if len(results) >= max(1, min(int(max_results), 200)):
                    return results
    return results


@traced("copy_file", "sandbox.copy_file")
def copy_file(source, output_path):
    """Copy one regular workdir file to another safe relative output path."""
    src = safe_path(source, must_exist=True)
    dst = safe_path(output_path)
    if not src.is_file():
        raise ValueError("source is not a regular file")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return file_info(dst.relative_to(Path.cwd().resolve()).as_posix())
'''


_BRIDGE_SOURCE = r'''\
from __future__ import annotations

import json
import os
import socket

_SOCKET_PATH = os.path.join(".agentool", "c.sock")
_TOKEN_PATH = os.path.join(".agentool", "codepkg_token")
_REQUEST_MAX = 1024 * 1024
_RESPONSE_MAX = 16 * 1024 * 1024


def bridge_call(package_function, canonical_tool, kwargs):
    token = open(_TOKEN_PATH, "r", encoding="utf-8").read().strip()
    request = json.dumps({
        "token": token,
        "package_function": package_function,
        "canonical_tool": canonical_tool,
        "kwargs": kwargs,
    }, ensure_ascii=False).encode("utf-8")
    if len(request) > _REQUEST_MAX:
        raise ValueError("bridge request is too large")
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(1800)
    try:
        client.connect(_SOCKET_PATH)
        client.sendall(request)
        client.shutdown(socket.SHUT_WR)
        chunks, total = [], 0
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > _RESPONSE_MAX:
                raise RuntimeError("bridge response exceeded size limit")
            chunks.append(chunk)
    finally:
        client.close()
    response = json.loads(b"".join(chunks).decode("utf-8"))
    if not response.get("ok"):
        kind = "INFRA" if response.get("infra_error") else "TOOL"
        raise RuntimeError(
            "[%s_ERROR] %s: %s"
            % (kind, package_function, response.get("error", "unknown bridge error"))
        )
    return response.get("result")
'''


def _bridge_wrapper_source(spec: PackageFunctionSpec) -> str:
    description = spec.description.replace('"""', r"\"\"\"")
    return f'''\
from ._bridge import bridge_call
from ._trace import traced


@traced({spec.name!r}, {spec.canonical_tool!r})
def {spec.name}({spec.signature}):
    """{description}

    Arguments are forwarded to the allowlisted host tool. Inspect this
    docstring and signature with help({spec.name}).
    """
    return bridge_call(
        {spec.name!r},
        {spec.canonical_tool!r},
        {spec.kwargs_expression},
    )
'''


def build_task_tools_package(
    *,
    package_name: str = "task_tools",
    bridge_functions: Iterable[PackageFunctionSpec] = (),
    extra_files: dict[str, bytes] | None = None,
    include_local_files: bool = True,
    module_doc: str | None = None,
) -> tuple[dict[str, bytes], dict]:
    """Return ``({relative_path: bytes}, metadata)`` for files injection."""
    if not package_name.isidentifier() or keyword.iskeyword(package_name):
        raise ValueError(f"invalid package name: {package_name!r}")

    specs = list(bridge_functions)
    for spec in specs:
        spec.validate()
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("duplicate package function name")

    imports: list[str] = []
    all_names: list[str] = []
    files: dict[str, bytes] = {
        f"{package_name}/_trace.py": _TRACE_SOURCE.encode(),
        f"{package_name}/_safe.py": _SAFE_SOURCE.encode(),
        f"{package_name}/_bridge.py": _BRIDGE_SOURCE.encode(),
    }
    if include_local_files:
        files[f"{package_name}/files.py"] = _FILES_SOURCE.encode()
        imports.append(
            "from .files import copy_file, file_info, list_files, read_text, search_text"
        )
        all_names.extend(
            ["copy_file", "file_info", "list_files", "read_text", "search_text"]
        )
    for spec in specs:
        module_name = f"_host_{spec.name}"
        files[f"{package_name}/{module_name}.py"] = _bridge_wrapper_source(spec).encode()
        imports.append(f"from .{module_name} import {spec.name}")
        all_names.append(spec.name)

    package_doc = (
        module_doc.strip()
        if module_doc
        else (
            f"Task-scoped tools. Explore with dir({package_name}) and "
            f"help({package_name}.<name>)."
        )
    )
    init_source = (
        repr(package_doc)
        + "\n\n"
        + "\n".join(imports)
        + "\n\n__all__ = "
        + repr(sorted(all_names))
        + "\n"
    )
    files[f"{package_name}/__init__.py"] = init_source.encode()

    if extra_files:
        for rel, data in extra_files.items():
            path = f"{package_name}/{rel.lstrip('/')}"
            if ".." in path.split("/"):
                raise ValueError(f"unsafe extra package path: {rel!r}")
            files[path] = data

    metadata = {
        "package_name": package_name,
        "functions": sorted(all_names),
        "bridge_functions": [
            {
                "name": spec.name,
                "canonical_tool": spec.canonical_tool,
                "description": spec.description,
                "signature": spec.signature,
            }
            for spec in specs
        ],
        "trace_path": ".agentool/package_trace.jsonl",
    }
    return files, metadata
