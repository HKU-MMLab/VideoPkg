#!/usr/bin/env python3
"""Jupyter kernel driver.  Lives inside the sandbox image.

Invoked once per ``JupyterClient.execute(...)`` call as::

    python3 /opt/agentool/jupyter_driver.py <conn_file> <timeout_s> < <code_via_stdin>

It connects to the already-running ipykernel (started on first use by
``JupyterClient``) via the connection file, submits one ``execute_request``
with the code read from stdin, and streams the result back as a series of
**one-JSON-per-line** messages to stdout.  The calling
``JupyterClient`` on the host side parses those lines into
``ToolResult.data["rich_outputs"]``.

Why driver-in-container instead of host→kernel ZMQ
--------------------------------------------------
The sandbox runs with ``--network=none`` by default, so the host can't
reach the kernel's ZMQ sockets at all.  Keeping the client inside the
container side-steps that: the ZMQ connection is loopback-only, and the
host talks to the driver over plain stdout via ``docker exec``.

Why a new driver per call (instead of a persistent one)
-------------------------------------------------------
- Keeps the protocol trivial: one stdout line = one "event", no framing.
- Keeps the state model simple: kernel is the one long-lived process;
  the driver is a thin client.  When the driver crashes it doesn't take
  the kernel's variables with it.
- Per-call startup cost is ~100-200 ms (jupyter_client import) which is
  well below typical LLM-agent per-turn latency.

Exit codes
----------
- 0    — execute_reply status == "ok".
- 1    — execute_reply status == "error" (user code raised).  Details
         are in the stream of JSON lines ("error" type).
- 9    — kernel was not ready / connection file invalid.  Host will
         restart the kernel and retry.
- 124  — timeout; the cell was interrupted.  Matches GNU timeout's
         exit code so the sandbox layer's ``timed_out`` flag can reuse
         the same code.
"""

from __future__ import annotations

import json
import sys
import time
from queue import Empty

from jupyter_client import BlockingKernelClient


def _emit(obj: dict) -> None:
    """Write a single event as one JSON line, flushed immediately so
    the host sees partial output on long cells."""
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.stdout.flush()


def main() -> int:
    if len(sys.argv) < 2:
        _emit({"type": "driver_error", "message": "usage: jupyter_driver.py <conn_file> [timeout_s]"})
        return 2

    conn_file = sys.argv[1]
    timeout_s = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    code = sys.stdin.read()

    kc = BlockingKernelClient()
    try:
        kc.load_connection_file(conn_file)
    except Exception as exc:
        _emit({"type": "driver_error", "message": f"cannot load connection file: {exc}"})
        return 9

    kc.start_channels()
    try:
        try:
            kc.wait_for_ready(timeout=5)
        except RuntimeError as exc:
            _emit({"type": "driver_error", "message": f"kernel not ready: {exc}"})
            return 9

        msg_id = kc.execute(code, silent=False, store_history=True, stop_on_error=True)

        iopub_done = False       # set True when we see status: idle for our msg_id
        shell_done = False       # set True when execute_reply arrives
        reply_status: str | None = None

        deadline = time.monotonic() + timeout_s

        while not (iopub_done and shell_done):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # Cell ran past budget.  Ask the kernel to interrupt
                # (not kill) so variables survive.
                _emit({"type": "timeout", "timeout_s": timeout_s})
                try:
                    # BlockingKernelClient doesn't expose interrupt
                    # directly; send a control message via its session.
                    from jupyter_client.manager import KernelManager  # noqa: F401
                    # Fall back to signalling the kernel's PID when
                    # available; otherwise the best we can do is stop
                    # reading.  The host will SIGKILL the docker exec
                    # anyway on our non-zero return.
                    kc.session.send(
                        kc.control_channel.socket,
                        "interrupt_request", {},
                    )
                except Exception:
                    pass
                return 124

            # --- iopub: stdout / stderr / display_data / execute_result / error ---
            try:
                msg = kc.get_iopub_msg(timeout=min(0.5, remaining))
            except Empty:
                msg = None
            if msg is not None and msg.get("parent_header", {}).get("msg_id") == msg_id:
                t = msg["msg_type"]
                c = msg.get("content", {})
                if t == "stream":
                    _emit({
                        "type": "stream",
                        "name": c.get("name", "stdout"),
                        "text": c.get("text", ""),
                    })
                elif t in ("display_data", "execute_result", "update_display_data"):
                    _emit({
                        "type": t,
                        "data": c.get("data", {}),
                        "metadata": c.get("metadata", {}),
                        "execution_count": c.get("execution_count"),
                    })
                elif t == "error":
                    _emit({
                        "type": "error",
                        "ename": c.get("ename", ""),
                        "evalue": c.get("evalue", ""),
                        "traceback": c.get("traceback", []),
                    })
                elif t == "status":
                    if c.get("execution_state") == "idle":
                        iopub_done = True

            # --- shell: execute_reply (final status + execution_count) ---
            try:
                reply = kc.get_shell_msg(timeout=0.05)
            except Empty:
                reply = None
            if reply is not None and reply.get("parent_header", {}).get("msg_id") == msg_id:
                rc = reply.get("content", {})
                reply_status = rc.get("status")
                _emit({
                    "type": "reply",
                    "status": reply_status,
                    "execution_count": rc.get("execution_count"),
                })
                shell_done = True
    finally:
        try:
            kc.stop_channels()
        except Exception:
            pass

    # Map jupyter's status to a unix-style exit code so the tool layer
    # can branch on sandbox.exec_result.exit_code the same way it does
    # for code/terminal.
    if reply_status == "ok":
        return 0
    if reply_status == "error":
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
