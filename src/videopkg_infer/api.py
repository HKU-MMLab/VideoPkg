"""Python API: ``VideoPkgInference(...).run(video=..., question=...)``."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable

from .agent import Agent, Sample, result_summary
from .client import ChatClient
from .config import Config, load_config
from .tools import ToolRuntime

logger = logging.getLogger(__name__)


def _redacted(cfg: dict) -> dict:
    """Config for run_manifest.json without secrets (api keys become "***")."""
    for section in cfg.values():
        if isinstance(section, dict):
            for sub in [section, *(v for v in section.values() if isinstance(v, dict))]:
                for k in list(sub):
                    if "api_key" in k and sub[k] not in (None, "", "EMPTY"):
                        sub[k] = "***"
    return cfg


class VideoPkgInference:
    """Owns the model client and the tool runtime for one run.

    The same object serves both deployments: point ``model.base_url`` at an
    existing OpenAI-compatible server, or at the vLLM started by
    ``scripts/serve_vllm.sh``.
    """

    def __init__(self, config: str | Path | Config | None = None, overrides: dict | None = None,
                 output_dir: str | Path | None = None):
        self.cfg = config if isinstance(config, Config) else load_config(config, overrides)
        out = output_dir or self.cfg.run.get("output_dir") or "outputs"
        self.output_dir = Path(out).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._client: ChatClient | None = None
        self._tools: ToolRuntime | None = None

    async def _ensure(self) -> Agent:
        if self._client is None:
            m = self.cfg.model
            self._client = ChatClient(m["base_url"], m["name"], m.get("api_key"),
                                      float(m.get("request_timeout_s", 1800)))
        if self._tools is None:
            self._tools = ToolRuntime(self.cfg, self.output_dir)
            self._write_manifest()
        return Agent(self.cfg, self._client, self._tools)

    def _write_manifest(self) -> None:
        manifest = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config": _redacted(self.cfg.to_dict()),
            "tool_environment": self._tools.env if self._tools else {},
            "tools": [t["function"]["name"] for t in (self._tools.openai_tools if self._tools else [])],
            "web_tools_unavailable": {k: v for k, v in (self._tools.web_status if self._tools else {}).items() if v},
        }
        (self.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    async def arun(self, samples: Iterable[Sample | dict], concurrency: int | None = None) -> list[dict]:
        """Run samples (each in its own task, so per-sample state is isolated)."""
        agent = await self._ensure()
        items = [s if isinstance(s, Sample) else Sample.from_dict(s) for s in samples]
        sem = asyncio.Semaphore(max(1, int(concurrency or self.cfg.run.get("concurrency", 1))))
        results_path = self.output_dir / "results.jsonl"

        async def one(sample: Sample) -> dict:
            async with sem:
                result = await agent.run(sample, self.output_dir)
            with open(results_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result_summary(result), ensure_ascii=False) + "\n")
            return result

        return list(await asyncio.gather(*(asyncio.create_task(one(s)) for s in items)))

    def run(self, video: str, question: str, id: str | None = None, subtitles: Any = None) -> dict:
        """Synchronous single-sample convenience wrapper."""
        sample = Sample.from_dict({"id": id, "video": video, "question": question, "subtitles": subtitles})

        async def main() -> dict:
            try:
                return (await self.arun([sample]))[0]
            finally:
                await self.aclose()

        return asyncio.run(main())

    async def aclose(self) -> None:
        if self._tools is not None:
            await self._tools.aclose()
            self._tools = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
