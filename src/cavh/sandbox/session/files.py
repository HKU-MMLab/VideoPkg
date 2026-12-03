"""File-I/O helpers for session workdirs.

Three concerns live here:

- ``validate_sample_id`` / ``validate_relpath`` — reject anything that could
  escape the workdir (path traversal, absolute paths, symlinks that point
  outside, null bytes).  Cheap, pure functions — no I/O.

- ``write_input_files`` / ``snapshot_workdir`` / ``diff_workdir`` — the
  machinery that lets tool callers pass input files ``{"data.csv": b"..."}``
  at call time, and that collects newly-created/modified files from the
  workdir after the tool finishes.

- size / count / per-file caps — enforced here (not via a filesystem
  quota) so the same caps apply regardless of sandbox backend.

Design notes
------------
- "Collect produced files" is driven by a *mtime diff* between before/after
  snapshots.  This is deterministic and works without the runtime having
  to announce its outputs.
- Files larger than ``file_max_bytes`` are listed in the result with
  ``bytes=None`` and a ``truncated=True`` flag — the caller still knows
  the LLM wrote a 30 MB parquet file, just doesn't get it inline.  Small
  ones (below the threshold) are embedded as ``bytes``.
- Binary vs text is not distinguished here — the caller decides whether
  to base64-encode on their way to the LLM.
"""

from __future__ import annotations

import os
import re
import stat as _stat
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Only allow conservative sample_id characters so they work as filename
# components (linux fs) and as docker container names (docker is strict
# about ``[a-zA-Z0-9][a-zA-Z0-9_.-]``).  Length cap is both for filename
# length (ext4 limit 255) and to discourage callers from shoving arbitrary
# strings through as sample_ids.
_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


class InvalidPathError(ValueError):
    """Raised when a caller-supplied path attempts to escape the workdir
    or uses an unsupported scheme.  This is a *validation* failure —
    happens before we touch the filesystem."""


def validate_sample_id(sample_id: str) -> str:
    """Canonicalise and validate a ``sample_id``.

    Returns the input unchanged if it passes; raises ``InvalidPathError``
    otherwise.  We deliberately don't strip / normalise — "abc " vs "abc"
    should not collapse into the same session.
    """
    if not isinstance(sample_id, str):
        raise InvalidPathError("sample_id must be a string.")
    if not _SAMPLE_ID_RE.match(sample_id):
        raise InvalidPathError(
            "sample_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}. "
            "(letters/digits/underscore/hyphen, 1-64 chars, "
            "must start with a letter or digit)."
        )
    return sample_id


def validate_relpath(path: str) -> str:
    """Check that *path* is a safe relative path inside a workdir.

    Rejects:
      - absolute paths (``/etc/passwd``)
      - path traversal (``../foo``, ``a/../../b``)
      - windows-style drive letters (``C:\\foo``) — not a concern on linux
        but easy to catch
      - null bytes / empty components
      - leading ``~`` (home-dir expansion)
    """
    if not isinstance(path, str) or not path:
        raise InvalidPathError("path must be a non-empty string.")
    if "\x00" in path:
        raise InvalidPathError("path contains a null byte.")
    if path.startswith(("/", "~")):
        raise InvalidPathError(
            f"path must be relative to the workdir, got {path!r}."
        )
    if len(path) >= 2 and path[1] == ":":
        raise InvalidPathError("drive-letter paths are not allowed.")
    # Normalise purely within Python (no fs access) and reject any
    # component ``..`` that survives normalisation.
    norm = os.path.normpath(path)
    if norm.startswith("..") or norm == "." or os.path.isabs(norm):
        raise InvalidPathError(
            f"path {path!r} escapes the workdir (normalised to {norm!r})."
        )
    parts = Path(norm).parts
    if any(p == ".." for p in parts):
        raise InvalidPathError(f"path {path!r} contains a '..' component.")
    return norm


# ---------------------------------------------------------------------------
# Workdir snapshots & diffs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileStat:
    """A single file's identity for diffing snapshots.  We compare
    ``(size, mtime_ns)`` — if either changed the file is considered
    modified.  Using ``mtime_ns`` avoids false negatives when a tool
    rewrites a file with the same size in the same second.
    """

    size: int
    mtime_ns: int


_INTERNAL_TOPLEVEL_DIRS = frozenset({".agentool"})


def snapshot_workdir(workdir: Path) -> dict[str, FileStat]:
    """Walk *workdir* and return ``{relpath: FileStat}``.

    Hidden files (``.foo``) are included — LLM-generated code sometimes
    writes ``.cache/...``; the caller decides whether to surface them.
    Symlinks are resolved only for the stat call, but the *relpath* we
    return is always relative to *workdir* (so the diff stays stable).
    If *workdir* doesn't exist we return an empty dict, not raise — this
    lets the "before" snapshot run even when the container init hasn't
    finished creating the mount yet.

    Top-level ``_INTERNAL_TOPLEVEL_DIRS`` (e.g. ``.agentool/``) are
    excluded so our own metadata (edit history etc.) never leaks into
    tool-result file diffs that other tools return to the LLM.
    """
    if not workdir.is_dir():
        return {}
    out: dict[str, FileStat] = {}
    for dirpath, dirs, filenames in os.walk(workdir, followlinks=False):
        # Prune internal metadata dirs at the top level of the workdir.
        # ``os.walk`` checks ``dirs`` after yielding the current level,
        # so mutating it in-place here prevents recursion into them.
        if Path(dirpath) == workdir:
            dirs[:] = [d for d in dirs if d not in _INTERNAL_TOPLEVEL_DIRS]

        for name in filenames:
            abs_p = Path(dirpath) / name
            try:
                st = abs_p.lstat()
            except (FileNotFoundError, OSError):
                # Raced with a concurrent rm, or un-stat-able node — skip.
                continue
            if not _stat.S_ISREG(st.st_mode):
                # FIFO / socket / device / symlink / dir-entry: not a real
                # produced file; skip so it never gets ``read_bytes``-ed.
                continue
            rel = abs_p.relative_to(workdir).as_posix()
            out[rel] = FileStat(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


@dataclass
class CollectedFile:
    """A file produced or modified by a tool call.

    - ``bytes`` is ``None`` for files over ``file_max_bytes``: the caller
      knows something was written, but we don't want to blow up
      ``ToolResult.data`` size.  ``size`` is the real on-disk size either
      way.
    - ``modified`` is always ``True`` when this object exists (only
      produced/changed files end up in a diff).  Keeping the field for
      API symmetry with future "unchanged but read" tracking.
    """

    path: str
    size: int
    mtime_ns: int
    modified: bool = True
    bytes: bytes | None = None
    truncated: bool = False


@dataclass
class DiffResult:
    """What ``diff_workdir`` returns.

    - ``files`` — one ``CollectedFile`` per new/changed relpath, sorted
      by path for deterministic output.
    - ``skipped`` — caps hit ({"workdir_full": [...], "file_too_large":
      [...], "file_count_exceeded": [...]}), each value is a list of
      relpaths that were observed but not included.  Surfacing this lets
      the tool layer append a line to ``stderr`` so the LLM knows some
      outputs were dropped.
    """

    files: list[CollectedFile] = field(default_factory=list)
    skipped: dict[str, list[str]] = field(default_factory=dict)


def diff_workdir(
    workdir: Path,
    before: dict[str, FileStat],
    *,
    file_max_bytes: int,
    workdir_max_bytes: int,
    max_files: int,
    inline_max_bytes: int | None = None,
) -> DiffResult:
    """Diff the current workdir against *before* and return the new /
    modified files, applying the workdir-level caps.

    Ordering rules applied when caps bite:

    1. Files strictly larger than ``file_max_bytes`` are listed with
       ``bytes=None`` + ``truncated=True`` (caller sees them but doesn't
       get the content inline).  They still count against
       ``workdir_max_bytes`` because the bytes exist on disk.
    2. ``workdir_max_bytes`` is measured against the **sum of sizes of
       collected files**.  Once we cross it, further files are dropped
       entirely (reported in ``skipped["workdir_full"]``).
    3. ``max_files`` is the count of collected entries, regardless of
       size.  Files beyond the cap are dropped to ``skipped["file_count_exceeded"]``.
    4. ``inline_max_bytes`` (defaults to ``file_max_bytes``) is the
       threshold for embedding ``bytes`` in the result vs. sending only
       metadata.  Separating it lets callers cap inline transport while
       still surfacing large files.
    """
    if inline_max_bytes is None:
        inline_max_bytes = file_max_bytes

    after = snapshot_workdir(workdir)
    changed_paths = sorted(
        p for p, st in after.items()
        if before.get(p) != st
    )

    files: list[CollectedFile] = []
    skipped: dict[str, list[str]] = {}
    total_collected_size = 0

    for rel in changed_paths:
        st = after[rel]

        if len(files) >= max_files:
            skipped.setdefault("file_count_exceeded", []).append(rel)
            continue

        if st.size > file_max_bytes:
            # Oversize: metadata only, still counts against workdir budget.
            if total_collected_size + st.size > workdir_max_bytes:
                skipped.setdefault("workdir_full", []).append(rel)
                continue
            files.append(CollectedFile(
                path=rel, size=st.size, mtime_ns=st.mtime_ns,
                modified=True, bytes=None, truncated=True,
            ))
            total_collected_size += st.size
            continue

        if total_collected_size + st.size > workdir_max_bytes:
            skipped.setdefault("workdir_full", []).append(rel)
            continue

        # Small enough to inline.
        abs_p = workdir / rel
        # PATCH(diff_workdir pipe_wait hang) — defense-in-depth on top of the
        # snapshot-time S_ISREG filter: open non-blocking + re-verify regular
        # file via fstat before reading, so a node that turned into a FIFO/
        # socket between snapshot and now can never block ``read_bytes`` in
        # ``pipe_wait`` (which freezes the whole event loop). See
        try:
            fd = os.open(abs_p, os.O_RDONLY | os.O_NONBLOCK)
        except (FileNotFoundError, OSError):
            continue
        try:
            fst = os.fstat(fd)
            if not _stat.S_ISREG(fst.st_mode):
                os.close(fd)
                skipped.setdefault("non_regular_file", []).append(rel)
                continue
            # Clear O_NONBLOCK for the regular-file read (harmless for regular
            # files, but keeps semantics identical to a plain blocking read).
            os.set_blocking(fd, True)
            data = os.read(fd, inline_max_bytes + 1)
        except OSError:
            os.close(fd)
            continue
        else:
            os.close(fd)

        truncated = False
        if len(data) > inline_max_bytes:
            # Defensive: ``inline_max_bytes`` < ``file_max_bytes`` path.
            data = data[:inline_max_bytes]
            truncated = True

        files.append(CollectedFile(
            path=rel, size=st.size, mtime_ns=st.mtime_ns,
            modified=True, bytes=data, truncated=truncated,
        ))
        total_collected_size += st.size

    return DiffResult(files=files, skipped=skipped)


# ---------------------------------------------------------------------------
# Writing caller-supplied input files
# ---------------------------------------------------------------------------


def write_input_files(
    workdir: Path,
    files: dict[str, bytes] | None,
    *,
    file_max_bytes: int,
    workdir_max_bytes: int,
    max_files: int,
) -> None:
    """Write caller-supplied input files into *workdir*.

    Validates each ``relpath`` (must be safe relative), enforces per-file
    and total caps, and creates parent dirs as needed.  Raises
    ``InvalidPathError`` on validation failure (before any file is
    written), or ``ValueError`` on quota overrun (after partial writes;
    we don't roll back because the session itself is ephemeral and will
    be torn down on failure).
    """
    if not files:
        return
    if len(files) > max_files:
        raise ValueError(
            f"too many input files: got {len(files)}, limit {max_files}"
        )

    # Validate all paths up front so we fail before writing anything.
    normalised = {validate_relpath(p): data for p, data in files.items()}

    total = 0
    for rel, data in normalised.items():
        if not isinstance(data, (bytes, bytearray)):
            raise InvalidPathError(
                f"input file {rel!r} must be bytes, got {type(data).__name__}"
            )
        if len(data) > file_max_bytes:
            raise ValueError(
                f"input file {rel!r} is {len(data)} bytes, "
                f"exceeds per-file limit {file_max_bytes}"
            )
        total += len(data)
    if total > workdir_max_bytes:
        raise ValueError(
            f"input files total {total} bytes, "
            f"exceeds workdir limit {workdir_max_bytes}"
        )

    for rel, data in normalised.items():
        abs_p = workdir / rel
        abs_p.parent.mkdir(parents=True, exist_ok=True)
        abs_p.write_bytes(bytes(data))


# ---------------------------------------------------------------------------
# stdout / stderr truncation
# ---------------------------------------------------------------------------


def truncate_stream(data: str, max_bytes: int) -> tuple[str, bool]:
    """Truncate *data* to *max_bytes* (encoded) and return ``(text, truncated)``.

    We measure in encoded *bytes* not *characters* because the agent
    framework will serialize this over the wire and the byte count is
    what matters for transport.  A trailing marker makes truncation
    visible to the LLM.
    """
    encoded = data.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return data, False
    # Decode the truncated prefix back to str, tolerating a split mid-rune.
    prefix = encoded[:max_bytes].decode("utf-8", errors="replace")
    marker = f"\n... [output truncated: showed {max_bytes} of {len(encoded)} bytes]"
    return prefix + marker, True


# Matches ANSI escape sequences — most commonly SGR colour codes
# (``\x1b[0;31m`` / ``\x1b[38;5;196m`` / ``\x1b[0m``) but also other
# CSI / C1 controls a traceback might emit.  Covers:
#
#   - 7-bit C1 Fe codes: ``\x1b`` + one byte in ``@-Z`` or ``\-_``
#   - CSI sequences:     ``\x1b[`` + params ``[0-?]*`` + intermediate
#                        ``[ -/]*`` + final ``[@-~]``
#
# Using a single compiled regex rather than a dependency on a third-
# party package keeps the sandbox layer free of extra pip deps.
_ANSI_ESCAPE_RE = re.compile(
    r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])"
)


def strip_ansi(data: str) -> str:
    """Remove ANSI escape sequences from *data*.

    Motivation: tool output meant for an LLM should never contain
    terminal control codes — the LLM can't render them, they inflate
    token counts by 30-50% on typical coloured tracebacks, and they
    make logs unreadable (coloured tracebacks, ``rich`` output, ...).

    The stripping runs on the already-decoded string (after UTF-8
    decode) so half-encoded byte sequences from binary stdout are
    safe.  Preserves everything that isn't an escape — Unicode,
    whitespace, real control characters like ``\\n`` / ``\\t`` all
    pass through.
    """
    if not data or "\x1B" not in data:
        # Fast path: no ESC anywhere → nothing to strip.  Most
        # agent-facing output hits this path.
        return data
    return _ANSI_ESCAPE_RE.sub("", data)
