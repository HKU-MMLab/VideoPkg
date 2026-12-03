"""Per-sample sandbox session primitives."""

from cavh.sandbox.session.files import (
    CollectedFile,
    DiffResult,
    FileStat,
    InvalidPathError,
    diff_workdir,
    snapshot_workdir,
    strip_ansi,
    truncate_stream,
    validate_relpath,
    validate_sample_id,
    write_input_files,
)
from cavh.sandbox.session.manager import (
    SessionError,
    SessionHandle,
    SessionManager,
    default_manager,
)
from cavh.sandbox.session.result import build_exec_data, exec_result_to_data
from cavh.sandbox.session.sandbox import (
    DockerSandbox,
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxLimits,
    SandboxUnavailableError,
    build_sandbox,
)

__all__ = [
    # files
    "InvalidPathError",
    "FileStat",
    "CollectedFile",
    "DiffResult",
    "validate_sample_id",
    "validate_relpath",
    "snapshot_workdir",
    "diff_workdir",
    "write_input_files",
    "truncate_stream",
    "strip_ansi",
    # sandbox
    "Sandbox",
    "DockerSandbox",
    "SandboxLimits",
    "ExecResult",
    "SandboxError",
    "SandboxUnavailableError",
    "build_sandbox",
    # manager
    "SessionError",
    "SessionHandle",
    "SessionManager",
    "default_manager",
    # result
    "build_exec_data",
    "exec_result_to_data",
]
