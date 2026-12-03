"""Tool runtime: builds the VideoPkg-2B tool registry and runs one sample's tool calls.

The tool registry runs in-process and :class:`SampleTools` gives each sample
its own lifecycle:

    open   init_registry -> registry.setup_sample -> set_video_context
    exec   registry.execute(name, raw_arguments) -> register returned images
    close  registry.cleanup_sample -> clear_registry -> clear_video_context

Every per-sample state lives in ContextVars (image registry, video context,
sandbox cell), so a sample must be run inside its own asyncio task; concurrent
samples are isolated from each other.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .config import Config

logger = logging.getLogger(__name__)

TOOLSETS = {
    "video_web": ["video_sandbox", "web_search", "link_reader_raw"],
    "video": ["video_sandbox"],
}

_IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")

# Per-sample sandbox workdirs.  The host<->sandbox bridge listens on
# <sessions_root>/<sandbox_id>/.agentool/c.sock and a Unix socket path is limited
# to 107 bytes, so this must stay SHORT.  With media.transport=file the model server must be
# able to read it (published clips are referenced by path).
DEFAULT_SESSIONS_ROOT = "/tmp/videopkg_sessions"
_SANDBOX_ID_MAX = 41           # sandbox_sample_id(): <=32 chars + "_" + 8 hex
_SOCKET_SUFFIX = "/.agentool/c.sock"


def check_sessions_root(path: Path) -> None:
    worst = len(str(Path(path).resolve())) + 1 + _SANDBOX_ID_MAX + len(_SOCKET_SUFFIX)
    if worst > 107:
        raise ToolRuntimeError(
            f"tools.sandbox.sessions_root={path} is too long for the sandbox bridge socket "
            f"(worst case {worst} > 107 bytes); use a short directory such as {DEFAULT_SESSIONS_ROOT}"
        )


class ToolRuntimeError(RuntimeError):
    """The tool runtime cannot start (docker, image, weights or credentials)."""


def _set(name: str, value: Any) -> None:
    if value is None:
        return
    os.environ[name] = str(value)


def configure_environment(cfg: Config, output_dir: Path) -> dict[str, str]:
    """Translate the run config into the environment the vendored code reads.

    Must run before the vendored packages are imported (some read the
    environment at import time).  Returns the values that were set, with
    secrets removed, for the run manifest.
    """
    tools = cfg.tools
    sandbox = tools["sandbox"]
    experts = tools["experts"]
    model = cfg.model
    weights = cfg.path(experts["weights_dir"])
    transport = cfg.media["transport"]

    # --- expert models (all local, offline) -------------------------------
    _set("HF_HUB_OFFLINE", "1")
    _set("TRANSFORMERS_OFFLINE", "1")
    _set("VA_CACHE_DIR", weights)                                   # languagebind/
    _set("VIDEOAGENT_HF_WHISPER_DIR", weights / "hf_whisper_base")
    _set("VIDEOAGENT_GROUNDING_DINO_MODEL", weights / "grounding-dino-tiny")
    devices = str(experts.get("devices", "auto")).strip().lower()
    if devices == "cpu":
        _set("CUDA_VISIBLE_DEVICES", "")
        _set("VIDEOAGENT_GPU_DEVICES", "")
    elif devices not in ("", "auto"):
        _set("VIDEOAGENT_GPU_DEVICES", devices)
    _set("VA_SAMPLE_CONCURRENCY", cfg.run.get("concurrency", 1))

    # --- expert VLM for describe_clip / inspect_frame ----------------------
    # Default: the model server itself (no sampling params, thinking disabled).
    _set("LLM_EXPERT_BASE_URL", experts.get("llm_base_url") or model["base_url"])
    _set("LLM_EXPERT_MODEL", experts.get("llm_model") or model["name"])
    api_key = experts.get("llm_api_key") or os.environ.get("VIDEOPKG_API_KEY") or model.get("api_key")
    if api_key and api_key != "EMPTY":
        _set("LLM_EXPERT_API_KEY", api_key)
    else:
        os.environ.pop("LLM_EXPERT_API_KEY", None)
    _set("LLM_EXPERT_DISABLE_THINKING", "1")
    _set("LLM_EXPERT_MAX_TOKENS", experts.get("llm_max_tokens", 4096))
    if transport == "file":
        _set("CAVH_PUBLISH_LOCAL_PATH", "1")
    else:
        os.environ.pop("CAVH_PUBLISH_LOCAL_PATH", None)

    # --- sandbox (cavh) -------------------------------------------
    if sandbox.get("docker_host"):
        _set("DOCKER_HOST", sandbox["docker_host"])
    _set("CAVH_SANDBOX_IMAGE", sandbox["image"])
    sessions = cfg.path(sandbox.get("sessions_root")) or Path(DEFAULT_SESSIONS_ROOT)
    check_sessions_root(sessions)
    sessions.mkdir(parents=True, exist_ok=True)
    _set("CAVH_SESSIONS_ROOT", sessions)
    _set("CAVH_SANDBOX_MEMORY_MB", sandbox.get("memory_mb"))
    _set("CAVH_SANDBOX_CPUS", sandbox.get("cpus"))
    _set("CAVH_SANDBOX_PIDS_LIMIT", sandbox.get("pids_limit"))
    _set("CAVH_SANDBOX_NETWORK", "none")

    from cavh.config import get_settings
    get_settings.cache_clear()             # pick up the CAVH_* values set above

    keys = ("HF_HUB_OFFLINE VA_CACHE_DIR VIDEOAGENT_HF_WHISPER_DIR VIDEOAGENT_GROUNDING_DINO_MODEL "
            "VIDEOAGENT_GPU_DEVICES CUDA_VISIBLE_DEVICES LLM_EXPERT_BASE_URL "
            "LLM_EXPERT_MODEL LLM_EXPERT_DISABLE_THINKING LLM_EXPERT_MAX_TOKENS "
            "CAVH_PUBLISH_LOCAL_PATH DOCKER_HOST CAVH_SANDBOX_IMAGE "
            "CAVH_SESSIONS_ROOT CAVH_SANDBOX_MEMORY_MB CAVH_SANDBOX_CPUS CAVH_SANDBOX_PIDS_LIMIT "
            "CAVH_SANDBOX_NETWORK CAVH_SERPER_BASE_URL CAVH_JINA_BASE_URL CAVH_LENS_UPLOAD").split()
    return {k: os.environ[k] for k in keys if k in os.environ}


def web_credentials_status() -> dict[str, str | None]:
    """Why each web tool is unusable, or ``None`` when it is configured."""
    from cavh.config import get_settings

    s = get_settings()
    serper = bool(s.serper_api_key)
    jina = bool(s.jina_api_key)
    return {
        "web_search": None if serper else
        "web search is not available in this deployment (no search API key configured).",
        "link_reader_raw": None if jina else
        "the link reader is not available in this deployment (no reader API key configured).",
    }


class ToolRuntime:
    """Process-wide tool registry (one per run, shared by concurrent samples)."""

    def __init__(self, cfg: Config, output_dir: Path):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.env = configure_environment(cfg, self.output_dir)
        toolset = cfg.tools["toolset"]
        if toolset not in TOOLSETS:
            raise ToolRuntimeError(f"unknown toolset {toolset!r}; choose from {sorted(TOOLSETS)}")
        self.tool_keys = TOOLSETS[toolset]
        self._check_weights()

        from cavh.tools import create_tool_registry, load_schemas

        schemas = load_schemas(cfg.path(cfg.tools["schema_file"]))
        settings: dict[str, dict] = {
            "video_sandbox": {
                "va_cache_dir": self.env["VA_CACHE_DIR"],
                "grounding_dino_model": self.env["VIDEOAGENT_GROUNDING_DINO_MODEL"],
                "default_timeout_s": int(cfg.tools["sandbox"]["default_timeout_s"]),
                "publish_video_fps": float(cfg.tools["sandbox"]["publish_video_fps"]),
            },
            # Default web tool settings (see schemas/tools.json).
            "web_search": {},
            "link_reader_raw": {
                "max_output_chars": int(cfg.tools["web"]["link_reader_max_output_chars"]),
                "strip_inline_links": True,
            },
        }
        self.web_status: dict[str, str | None] = {}
        if any(k in self.tool_keys for k in ("web_search", "link_reader_raw")):
            self.web_status = {k: v for k, v in web_credentials_status().items() if k in self.tool_keys}
            missing = {k: v for k, v in self.web_status.items() if v}
            if missing:
                policy = cfg.tools["web"]["on_missing_credentials"]
                if policy == "error":
                    raise ToolRuntimeError(
                        "web tools are enabled (toolset video_web) but credentials are "
                        f"missing: {sorted(missing)}. Set CAVH_SERPER_API_KEY / CAVH_JINA_API_KEY "
                        "(see .env.example), or choose tools.web.on_missing_credentials=unavailable "
                        "(tools stay in the schema and return an explicit 'unavailable' error), or "
                        "--toolset video (the model will not see the web tools at all)."
                    )
                for key, reason in missing.items():
                    settings[key]["unavailable_reason"] = reason
        self.registry = create_tool_registry(self.tool_keys, schemas, settings)
        self.openai_tools = self.registry.get_openai_tools()

    def _check_weights(self) -> None:
        missing = [k for k in ("VA_CACHE_DIR", "VIDEOAGENT_HF_WHISPER_DIR", "VIDEOAGENT_GROUNDING_DINO_MODEL")
                   if not Path(self.env[k]).exists()]
        if missing:
            raise ToolRuntimeError(
                "expert weights are missing: " + ", ".join(f"{k}={self.env[k]}" for k in missing)
                + " (run scripts/download_experts.py; see README.md)"
            )

    def new_sample(self, sample_id: str, source_video: Path, proxy_video: Path,
                   question: str, sample_dir: Path) -> "SampleTools":
        return SampleTools(self, sample_id, source_video, proxy_video, question, sample_dir)

    async def aclose(self) -> None:
        await self.registry.aclose_all()


def sandbox_sample_id(sample_id: str) -> str:
    """A sandbox/session id: ``[A-Za-z0-9][A-Za-z0-9_-]{0,63}`` and unique per run."""
    base = re.sub(r"[^A-Za-z0-9_-]", "_", sample_id).strip("_-") or "sample"
    return f"{base[:32]}_{uuid.uuid4().hex[:8]}"


class SampleTools:
    """Tool lifecycle of ONE sample.  Use inside the sample's own asyncio task."""

    def __init__(self, runtime: ToolRuntime, sample_id: str, source_video: Path, proxy_video: Path,
                 question: str, sample_dir: Path):
        self.runtime = runtime
        self.sandbox_id = sandbox_sample_id(sample_id)
        self.source_video = Path(source_video)
        self.proxy_video = Path(proxy_video)
        self.question = question
        self.sample_dir = Path(sample_dir)
        self.opened = False

    def open(self) -> None:
        from cavh.video.video_sandbox_tool import CELL_RECORD_DIR
        from cavh.tools.video_context import set_video_context
        from cavh.tools.image_registry import init_registry

        init_registry()
        self.runtime.registry.setup_sample(None, self.sandbox_id)
        # The proxy is the sample "video" (lens/time checks), the original is what
        # the sandbox and all helpers decode.  Reference answers are never passed to tools.
        set_video_context(
            [{"path": str(self.proxy_video), "id": self.source_video.stem}],
            {"source_video_path": str(self.source_video),
             "input_video_path": str(self.proxy_video),
             "question": self.question},
        )
        CELL_RECORD_DIR.set(str(self.sample_dir / "sandbox_cell"))
        self.opened = True

    async def execute(self, name: str, arguments: str, timeout_s: float | None) -> tuple[Any, str, str | None, float]:
        """Run one tool call.  Returns ``(content, status, detail, seconds)``."""
        started = time.monotonic()
        registry = self.runtime.registry
        try:
            if timeout_s is not None and timeout_s <= 0:
                content = "Error: tool execution skipped: trajectory time reserved for final answer."
                status, detail = "skipped_time_budget", None
            elif timeout_s is not None:
                content, status, detail = await asyncio.wait_for(
                    registry.execute_with_status(name, arguments), timeout_s)
            else:
                content, status, detail = await registry.execute_with_status(name, arguments)
        except asyncio.TimeoutError:
            # Timeout text shown to the model.
            content = f"Error: tool execution failed: timed out after {float(timeout_s):.0f}s"
            status, detail = "timeout", None
        register_tool_images(content, name)
        return content, status, detail, time.monotonic() - started

    async def close(self) -> None:
        if not self.opened:
            return
        from cavh.tools.video_context import clear_video_context
        from cavh.tools.image_registry import clear_registry

        try:
            await self.runtime.registry.cleanup_sample()
        finally:
            clear_registry()
            clear_video_context()
            self.opened = False


def register_tool_images(result: Any, tool_name: str) -> None:
    """Register images a tool returned so ``lens`` can name them by filename.

    Called after every execute.
    """
    from cavh.tools.image_registry import get_registry

    registry = get_registry()
    if registry is None or not isinstance(result, list):
        return
    names: list[str] = []
    for block in result:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        txt = str(block.get("text") or "")
        for m in re.finditer(r"\[files produced:\s*([^\]]+)\]", txt):
            for part in m.group(1).split(","):
                cand = part.strip()
                if cand.lower().endswith(_IMG_EXT):
                    names.append(cand)
        if not names:
            for m in re.finditer(r"['\"]path['\"]\s*:\s*['\"]([^'\"]+)['\"]", txt):
                cand = m.group(1).strip()
                if cand.lower().endswith(_IMG_EXT):
                    names.append(cand)
        break
    img_seen = 0
    for block in result:
        if isinstance(block, dict) and block.get("type") == "image_url":
            url = (block.get("image_url") or {}).get("url", "")
            if url:
                registry.register(url, source=tool_name)
                if img_seen < len(names) and names[img_seen]:
                    registry.register_named(names[img_seen], url)
            img_seen += 1
