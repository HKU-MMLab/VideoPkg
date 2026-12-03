"""Command line interface: ``videopkg-infer {run,doctor,prepare-video}``."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
from pathlib import Path

from .agent import Sample, result_summary
from .config import load_config


def _overrides(a: argparse.Namespace) -> dict:
    return {
        "model.base_url": a.base_url,
        "model.name": a.model,
        "model.api_key": a.api_key,
        "model.count_tokens": a.count_tokens,
        "generation.temperature": a.temperature,
        "tools.toolset": a.toolset,
        "tools.experts.devices": a.expert_devices,
        "tools.sandbox.docker_host": a.docker_host,
        "tools.web.on_missing_credentials": a.on_missing_web_credentials,
        "media.transport": a.transport,
        "run.output_dir": a.output_dir,
        "run.concurrency": a.concurrency,
    }


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="run config (default: configs/videopkg-2b.yaml)")
    p.add_argument("--env-file", help=".env with credentials (default: <release>/.env)")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--model", help="served model name")
    p.add_argument("--api-key")
    p.add_argument("--count-tokens", choices=["vllm_tokenize", "none"])
    p.add_argument("--temperature", type=float)
    p.add_argument("--toolset", choices=["video_web", "video"])
    p.add_argument("--transport", choices=["file", "base64"])
    p.add_argument("--expert-devices", help="auto | cpu | comma-separated GPU ids")
    p.add_argument("--docker-host", help="e.g. unix:///tmp/videopkg-docker/docker.sock")
    p.add_argument("--on-missing-web-credentials", choices=["error", "unavailable"])
    p.add_argument("--output-dir")
    p.add_argument("--concurrency", type=int)
    p.add_argument("-v", "--verbose", action="store_true")


def _load_samples(a: argparse.Namespace) -> list[Sample]:
    if a.input:
        path = Path(a.input)
        text = path.read_text(encoding="utf-8")
        rows = [json.loads(text)] if path.suffix == ".json" else \
            [json.loads(line) for line in text.splitlines() if line.strip()]
        if path.suffix == ".json" and isinstance(rows[0], list):
            rows = rows[0]
        return [Sample.from_dict(r, base_dir=path.parent.resolve()) for r in rows]
    if not (a.video and a.question):
        raise SystemExit("give --video and --question, or --input samples.jsonl")
    subtitles = None
    if a.subtitles:
        sp = Path(a.subtitles)
        subtitles = json.loads(sp.read_text()) if sp.suffix == ".json" else sp.read_text()
    return [Sample.from_dict({"id": a.id, "video": a.video, "question": a.question,
                              "subtitles": subtitles, "system_prompt_index": a.system_prompt_index})]


def cmd_run(a: argparse.Namespace) -> int:
    from .api import VideoPkgInference

    cfg = load_config(a.config, _overrides(a), a.env_file)
    samples = _load_samples(a)
    engine = VideoPkgInference(cfg)

    async def main() -> list[dict]:
        try:
            return await engine.arun(samples)
        finally:
            await engine.aclose()

    results = asyncio.run(main())
    for r in results:
        print(json.dumps(result_summary(r), ensure_ascii=False))
    print(f"outputs: {engine.output_dir}", file=sys.stderr)
    return 0 if all(r["status"] != "error" for r in results) else 1


def cmd_prepare_video(a: argparse.Namespace) -> int:
    from .media import build_proxy, probe_video

    cfg = load_config(a.config)
    out = build_proxy(a.video, a.out_dir, cfg.media["proxy"])
    print(json.dumps({"source": probe_video(a.video), "proxy": str(out), "proxy_info": probe_video(out)}, indent=1))
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    cfg = load_config(a.config, _overrides(a), a.env_file)
    checks: list[tuple[str, bool, str]] = []

    for binary in ("ffmpeg", "ffprobe"):
        checks.append((binary, shutil.which(binary) is not None, shutil.which(binary) or "not on PATH"))

    weights = cfg.path(cfg.tools["experts"]["weights_dir"])
    for sub in ("languagebind", "hf_whisper_base", "grounding-dino-tiny"):
        checks.append((f"weights/{sub}", (weights / sub).exists(), str(weights / sub)))
    ckpt = cfg.root / "models" / "VideoPkg-2B" / "model.safetensors"
    checks.append(("models/VideoPkg-2B", ckpt.is_file(), str(ckpt)))

    async def model_check() -> tuple[bool, str]:
        from .client import ChatClient
        m = cfg.model
        client = ChatClient(m["base_url"], m["name"], m.get("api_key"), 30)
        try:
            ids = await client.list_models()
            return m["name"] in ids, f"{m['base_url']} serves {ids}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{m['base_url']}: {type(exc).__name__}: {exc}"
        finally:
            await client.aclose()

    ok, detail = asyncio.run(model_check())
    checks.append(("model server", ok, detail))

    from .tools import configure_environment, web_credentials_status
    out_dir = Path(cfg.run.get("output_dir") or "outputs").resolve()
    configure_environment(cfg, out_dir)
    if cfg.tools["toolset"] == "video_web":
        for key, reason in web_credentials_status().items():
            checks.append((f"credentials/{key}", reason is None, reason or "configured"))

    try:
        import docker  # noqa: F401
        client = docker.from_env()
        client.ping()
        image = cfg.tools["sandbox"]["image"]
        try:
            img = client.images.get(image)
            checks.append(("docker image", True, f"{image} {img.id}"))
        except Exception as exc:  # noqa: BLE001
            checks.append(("docker image", False, f"{image}: {exc}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("docker daemon", False, f"{type(exc).__name__}: {exc}"))

    width = max(len(c[0]) for c in checks)
    for name, passed, info in checks:
        print(f"[{'ok ' if passed else 'FAIL'}] {name.ljust(width)}  {info}")
    return 0 if all(c[1] for c in checks) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="videopkg-infer", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="answer questions about videos")
    _common(p)
    p.add_argument("--video")
    p.add_argument("--question")
    p.add_argument("--id")
    p.add_argument("--subtitles", help="text file (verbatim) or JSON list of {start, text}")
    p.add_argument("--system-prompt-index", type=int)
    p.add_argument("--input", help="JSON (one sample or a list) or JSONL with {id, video, question[, subtitles]}")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("doctor", help="check model server, sandbox, weights and credentials")
    _common(p)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("prepare-video", help="build the first-turn proxy video only")
    p.add_argument("--config")
    p.add_argument("--video", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_prepare_video)

    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if getattr(a, "verbose", False) else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
