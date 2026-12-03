"""The VideoPkg agent loop (one implementation for every deployment).

The default protocol (budgets, stop rule, closure) is the one VideoPkg-2B is
meant to be run with, over an OpenAI-compatible chat API.  See README.md.

Per sample:

1. build the 2 fps / <=2048-frame proxy of the input video (first-turn input);
2. messages = [system prompt, user(question [+subtitles], video)];
3. repeat: count prompt tokens -> generate -> stop at the first \\boxed{} ->
   parse <tool_call> blocks -> run the tools sequentially -> append observations;
4. close when the model answers, or force a closure (budget / time / no answer):
   soft reminder turn, then a prefilled ``Therefore, the answer is \\boxed{``;
5. always release the sandbox, decoders and per-sample state.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .client import ChatClient, ModelRequestError
from .config import Config
from .media import build_proxy, decode_data_uri, extension_for, probe_video, video_block
from .parsing import boxed_answer_end, final_answer, salvage_tool_calls
from .tools import ToolRuntime

logger = logging.getLogger(__name__)

# Text shown to the model when a tool's media could not be processed.
MEDIA_FAILURE_NOTE = ("\nTool media processing failed ({kind}). This media was not available to the model. "
                      "Use the remaining evidence or try a valid media request.\n")
SUBTITLE_HEADER = "[Subtitle] (time-aligned transcript)"


@dataclass
class Sample:
    """One inference request.  Only ``video`` and ``question`` are required."""

    id: str
    video: str
    question: str
    subtitles: Any = None              # str (used verbatim) or [{"start": s, "text": t}, ...]
    system_prompt_index: int | None = None

    @classmethod
    def from_dict(cls, row: dict, base_dir: Path | None = None) -> "Sample":
        missing = [k for k in ("video", "question") if not row.get(k)]
        if missing:
            raise ValueError(f"sample is missing {missing}: {row}")
        video = Path(str(row["video"])).expanduser()
        if base_dir is not None and not video.is_absolute():
            video = (base_dir / video).resolve()
        sid = str(row.get("id") or hashlib.sha1(f"{video}|{row['question']}".encode()).hexdigest()[:12])
        return cls(id=sid, video=str(video), question=str(row["question"]),
                   subtitles=row.get("subtitles"), system_prompt_index=row.get("system_prompt_index"))


def render_user_text(sample: Sample) -> str:
    """Question text, plus subtitles (time-aligned transcript block)."""
    text = sample.question
    subs = sample.subtitles
    if not subs:
        return text
    if isinstance(subs, str):
        body = subs.strip()
    else:
        body = "\n".join(f"[{float(s['start']):.1f}s] {str(s['text']).strip()}" for s in subs)
    return f"{text}\n\n{SUBTITLE_HEADER}\n{body}"


def pick_system_prompt(cfg: Config, sample: Sample) -> tuple[int, str]:
    pool = json.loads(cfg.path(cfg.prompt["system_prompts"]).read_text(encoding="utf-8"))["prompts"]
    index = sample.system_prompt_index if sample.system_prompt_index is not None else cfg.prompt["system_prompt_index"]
    if index == "hash":
        index = int(hashlib.sha1(sample.id.encode()).hexdigest(), 16) % len(pool)
    index = int(index)
    if not 0 <= index < len(pool):
        raise ValueError(f"system_prompt_index must be in [0, {len(pool)})")
    return index, pool[index]


class Trace:
    """``trace.jsonl`` writer plus ``artifacts/`` for media the model saw."""

    def __init__(self, sample_dir: Path):
        self.dir = sample_dir
        self.artifacts = sample_dir / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self._fh = open(sample_dir / "trace.jsonl", "w", encoding="utf-8")
        self.t0 = time.monotonic()

    def event(self, kind: str, **data: Any) -> None:
        rec = {"event": kind, "t": round(time.monotonic() - self.t0, 3), **data}
        self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def save_media(self, block: dict, stem: str) -> str | None:
        """Copy one image/video block to artifacts/; return its relative path."""
        kind = "image_url" if block.get("type") == "image_url" else "video_url"
        url = str((block.get(kind) or {}).get("url") or "")
        try:
            if url.startswith("data:"):
                mime, data = decode_data_uri(url)
                path = self.artifacts / f"{stem}{extension_for(mime)}"
                path.write_bytes(data)
            elif url.startswith("file://"):
                src = Path(url[len("file://"):])
                path = self.artifacts / f"{stem}{src.suffix or '.bin'}"
                shutil.copyfile(src, path)
            else:
                return None
        except Exception as exc:  # noqa: BLE001 — a trace copy must never fail the sample
            logger.warning("could not save artifact %s: %s", stem, exc)
            return None
        return str(path.relative_to(self.dir))

    def close(self) -> None:
        self._fh.close()


def _media_blocks(content: Any) -> list[dict]:
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict) and b.get("type") in ("image_url", "video_url")]


def _summarise(content: Any, limit: int = 2000) -> str:
    if isinstance(content, str):
        text = content
    else:
        text = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return text if len(text) <= limit else text[:limit] + f"...[{len(text) - limit} more chars]"


# Tool-call statuses that are not the model's fault (see ToolRegistry.execute_with_status).
INFRA_STATUSES = {"infrastructure_error", "tool_exception", "timeout", "unavailable", "upstream_error"}
# videoagent_tools helper error codes that mean an expert/infrastructure failure.
HELPER_INFRA_CODES = {"EXPERT_CONFIG_ERROR", "EXPERT_FAILED", "EXPERT_TRANSIENT",
                      "EXPERT_UNUSABLE_RESPONSE", "INFRA_ERROR", "MEDIA_DECODE_FAILED"}


@dataclass
class RunState:
    calls: int = 0
    tool_calls: int = 0
    tool_statuses: dict = field(default_factory=dict)
    tool_failures: list = field(default_factory=list)
    origin: str = "none"               # natural | reminded | prefilled | none
    closure_reason: str | None = None
    final_text: str | None = None
    answer: str | None = None
    rejected_observations: list = field(default_factory=list)
    media_failures: list = field(default_factory=list)


class Agent:
    def __init__(self, cfg: Config, client: ChatClient, tools: ToolRuntime):
        self.cfg = cfg
        self.client = client
        self.tools = tools
        self.b = cfg.budget
        self.sampling = dict(cfg.generation)
        self.transport = cfg.media["transport"]

    # ------------------------------------------------------------------ helpers
    async def _count(self, messages: list[dict], continue_final: bool = False) -> int | None:
        if self.cfg.model.get("count_tokens", "vllm_tokenize") != "vllm_tokenize":
            return None
        res = await self.client.count_tokens(messages, self.tools.openai_tools,
                                             continue_final_message=continue_final)
        return None if res is None else res[0]

    def _to_message_content(self, content: Any, state: RunState, trace: Trace, stem: str) -> tuple[Any, list]:
        """Tool result -> chat ``content`` (block order kept) and artifact refs."""
        if not isinstance(content, list):
            return str(content), []          # plain str (also for ToolErrorText)
        blocks: list[dict] = []
        refs: list[dict] = []
        for k, blk in enumerate(content):
            if not isinstance(blk, dict):
                continue
            t = blk.get("type")
            if t == "text":
                blocks.append({"type": "text", "text": blk.get("text") or ""})
            elif t in ("image_url", "video_url"):
                kind = "image" if t == "image_url" else "video"
                blk = copy.deepcopy(blk)
                url = str((blk.get(t) or {}).get("url") or "")
                if self.transport == "base64" and url.startswith("file://"):
                    try:
                        from .media import media_url
                        blk[t]["url"] = media_url(url[len("file://"):], "base64",
                                                  "video/mp4" if kind == "video" else None)
                        blk[t].pop("fps", None)
                    except Exception as exc:  # noqa: BLE001
                        state.media_failures.append({"type": kind, "source": url, "detail": str(exc)})
                        blocks.append({"type": "text", "text": MEDIA_FAILURE_NOTE.format(kind=kind)})
                        continue
                ref = trace.save_media(blk, f"{stem}_{k}_{kind}")
                refs.append({"type": kind, "artifact": ref})
                blocks.append(blk)
        if not _media_blocks(blocks):
            # text-only list renders exactly like the joined string
            return "".join(b.get("text", "") for b in blocks), refs
        return blocks, refs

    def _strip_media(self, messages: list[dict], start: int, reason: str, body: str, state: RunState) -> bool:
        """Replace media in tool messages from *start* on with the failure note."""
        changed = False
        for i in range(start, len(messages)):
            m = messages[i]
            if m.get("role") != "tool" or not _media_blocks(m.get("content")):
                continue
            kept = []
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") in ("image_url", "video_url"):
                    kind = "image" if b["type"] == "image_url" else "video"
                    state.media_failures.append({"type": kind, "message_index": i, "detail": body[:500]})
                    kept.append({"type": "text", "text": MEDIA_FAILURE_NOTE.format(kind=kind)})
                else:
                    kept.append(b)
            m["content"] = kept
            changed = True
        return changed

    # ------------------------------------------------------------------ main loop
    async def run(self, sample: Sample, out_dir: Path) -> dict:
        sample_dir = Path(out_dir) / _safe_name(sample.id)
        if sample_dir.exists():
            shutil.rmtree(sample_dir)
        sample_dir.mkdir(parents=True)
        trace = Trace(sample_dir)
        state = RunState()
        result: dict[str, Any] = {"id": sample.id, "status": "error", "answer": None,
                                  "finish_reason": None, "error": None}
        messages: list[dict] = []
        sample_tools = None
        started = time.monotonic()
        try:
            src = Path(sample.video).expanduser().resolve(strict=True)
            info = await asyncio.to_thread(probe_video, src)
            cache = self.cfg.path(self.cfg.media.get("cache_dir")) or (Path(out_dir) / "_proxy_cache")
            proxy = await asyncio.to_thread(build_proxy, src, cache, self.cfg.media["proxy"])
            proxy_info = await asyncio.to_thread(probe_video, proxy)
            sp_index, system_prompt = pick_system_prompt(self.cfg, sample)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": render_user_text(sample)},
                    video_block(proxy, self.transport),
                ]},
            ]
            trace.event("sample_start", id=sample.id, video=str(src), video_info=info,
                        proxy=str(proxy), proxy_info=proxy_info, system_prompt_index=sp_index,
                        tools=[t["function"]["name"] for t in self.tools.openai_tools],
                        model=self.client.model, sampling=self.sampling, budget=self.b,
                        transport=self.transport)
            sample_tools = self.tools.new_sample(sample.id, src, proxy, sample.question, sample_dir)
            sample_tools.open()
            deadline = time.monotonic() + float(self.b["sample_timeout_s"])
            await self._loop(messages, state, trace, sample_tools, deadline)
            if state.final_text is None and state.closure_reason:
                await self._closure(messages, state, trace, deadline)
            state.answer = final_answer(state.final_text)
            result.update(status="completed" if state.answer else "no_answer",
                          finish_reason="answer" if state.closure_reason is None else state.closure_reason)
        except Exception as exc:  # noqa: BLE001
            logger.exception("sample %s failed", sample.id)
            result.update(status="error", finish_reason="error",
                          error=f"{type(exc).__name__}: {exc}")
            trace.event("error", error=result["error"], traceback=traceback.format_exc())
        finally:
            if sample_tools is not None:
                try:
                    await sample_tools.close()
                except Exception as exc:  # noqa: BLE001
                    trace.event("cleanup_error", error=f"{type(exc).__name__}: {exc}")
                    if result["status"] != "error":
                        result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        helper = _helper_failures(sample_dir / "sandbox_cell" / "package_trace.json")
        degraded = state.tool_failures or helper["infrastructure"]
        if result["status"] == "completed" and degraded:
            # A tool or expert failed for reasons outside the model's control;
            # the answer exists but was produced with less evidence than intended.
            result["status"] = "completed_degraded"
        result.update(
            tool_statuses=state.tool_statuses,
            tool_failures=state.tool_failures,
            helper_calls=helper["calls"],
            helper_failures=helper["failures"],
            answer=state.answer,
            final_text=state.final_text,
            completion_origin=state.origin,
            model_calls=state.calls,
            tool_calls=state.tool_calls,
            rejected_observations=state.rejected_observations,
            media_failures=state.media_failures,
            wall_seconds=round(time.monotonic() - started, 2),
        )
        trace.event("sample_end", **{k: result[k] for k in ("status", "answer", "finish_reason", "completion_origin",
                                                             "model_calls", "tool_calls", "error")})
        trace.close()
        (sample_dir / "messages.json").write_text(
            json.dumps(_messages_for_disk(messages), ensure_ascii=False, indent=1), encoding="utf-8")
        (sample_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        return result

    async def _generate(self, messages, state, trace, *, max_tokens, timeout_s, mode,
                        continue_final=False, stop=None, counted=None) -> dict:
        t = time.monotonic()
        resp = await self.client.chat(messages, self.tools.openai_tools, max_tokens=max_tokens,
                                      sampling=self.sampling, timeout_s=timeout_s,
                                      continue_final_message=continue_final, stop=stop)
        state.calls += 1
        raw = resp["text"]
        text = raw
        stopped_at_boxed = False
        if mode != "prefilled" and (self.b.get("stop_at_boxed", True) or mode == "reminded"):
            # Every turn ends at its first completed \boxed{} (budget.stop_at_boxed);
            # the soft closure turn always does.
            end = boxed_answer_end(text)
            if end is not None and end < len(text):
                text, stopped_at_boxed = text[:end], True
            elif end is not None:
                stopped_at_boxed = True
        trace.event("model_call", call=state.calls, mode=mode, prompt_tokens_counted=counted,
                    max_tokens=max_tokens, usage=resp["usage"], finish_reason=resp["finish_reason"],
                    stopped_at_boxed=stopped_at_boxed, seconds=round(time.monotonic() - t, 3),
                    text=text, discarded_after_boxed=raw[len(text):] if stopped_at_boxed else "")
        return {"text": text, "finish_reason": resp["finish_reason"], "stopped_at_boxed": stopped_at_boxed}

    async def _with_media_recovery(self, fn, messages, state, trace, since: int):
        """Run *fn*; if the server rejects freshly added tool media, drop it once and retry."""
        try:
            return await fn()
        except ModelRequestError as exc:
            body = exc.body or str(exc)
            if exc.status == 400 and "context length" not in body.lower() and \
                    self._strip_media(messages, since, "server_rejected_media", body, state):
                trace.event("media_rejected", detail=body[:1000])
                return await fn()
            raise

    async def _loop(self, messages, state: RunState, trace: Trace, tools, deadline: float) -> None:
        b = self.b
        total = int(b["total_tokens"])
        reserve = int(b["closure_reserve_tokens"])
        turn_max = int(b["max_tokens_per_turn"])
        last_obs_start = len(messages)
        while True:
            now = time.monotonic()
            if state.calls > 0 and state.calls >= int(b["closure_trigger_calls"]):
                state.closure_reason = "turn_budget"
                return
            if now >= deadline - float(b["closure_reserve_s"]):
                state.closure_reason = "time_budget"
                return
            n = await self._with_media_recovery(lambda: self._count(messages), messages, state, trace,
                                                last_obs_start)
            if n is not None and total - n < reserve:
                state.closure_reason = "context_budget"
                return
            cap = turn_max if n is None else min(turn_max, total - n - reserve)
            if cap <= 0:
                state.closure_reason = "context_budget"
                return
            timeout = deadline - time.monotonic() - float(b["closure_reserve_s"])
            try:
                out = await self._with_media_recovery(
                    lambda: self._generate(messages, state, trace, max_tokens=cap, timeout_s=timeout,
                                           mode="normal", counted=n),
                    messages, state, trace, last_obs_start)
            except ModelRequestError as exc:
                if exc.status == 400 and "context length" in (exc.body or "").lower():
                    # Only reachable without exact token counting: drop the
                    # observation that overflowed.
                    if any(m.get("role") == "tool" for m in messages[last_obs_start:]):
                        state.rejected_observations.append({"after_call": state.calls,
                                                            "n_messages": len(messages) - last_obs_start})
                        del messages[last_obs_start:]
                        trace.event("observation_rejected", reason="server_context_length")
                    state.closure_reason = "context_budget"
                    return
                raise
            except asyncio.TimeoutError:
                state.closure_reason = "generation_timeout"
                return
            text = out["text"]
            messages.append({"role": "assistant", "content": text})
            if out["finish_reason"] == "length" and not out["stopped_at_boxed"] and cap == turn_max:
                state.closure_reason = "generation_token_limit"     # truncated turn
                return
            calls = [] if out["stopped_at_boxed"] else salvage_tool_calls(text)
            if not calls:
                if final_answer(text):
                    state.final_text, state.origin = text, "natural"
                    return
                state.closure_reason = "generation_ended_without_answer"
                return
            # ---- tools: sequential, at most max_tool_calls_per_turn ----
            last_obs_start = len(messages)
            for i, (name, arguments) in enumerate(calls[: int(b["max_tool_calls_per_turn"])]):
                left = deadline - float(b["closure_reserve_s"]) - time.monotonic()
                content, status, detail, secs = await tools.execute(
                    name, arguments, timeout_s=(left - 2.0) if left > 0 else 0)
                state.tool_calls += 1
                state.tool_statuses[status] = state.tool_statuses.get(status, 0) + 1
                if status in INFRA_STATUSES:
                    state.tool_failures.append({"call": state.calls, "tool": name, "status": status,
                                                "detail": detail, "message": _summarise(content, 300)})
                msg_content, refs = self._to_message_content(content, state, trace, f"c{state.calls:02d}_t{i}")
                messages.append({"role": "tool", "tool_call_id": f"call_{state.calls}_{i}",
                                 "name": name, "content": msg_content})
                trace.event("tool_call", call=state.calls, index=i, name=name, arguments=_json_or_raw(arguments),
                            status=status, detail=detail, seconds=round(secs, 3),
                            output_text=_summarise(content), media=refs)
            # ---- reject an observation that leaves no room for the closure ----
            n2 = await self._with_media_recovery(lambda: self._count(messages), messages, state, trace,
                                                 last_obs_start)
            if n2 is not None and n2 + reserve >= total:
                rejected = messages[last_obs_start:]
                del messages[last_obs_start:]
                state.rejected_observations.append({"after_call": state.calls, "prompt_tokens": n2,
                                                    "n_messages": len(rejected)})
                trace.event("observation_rejected", reason="context_budget", prompt_tokens=n2)
                state.closure_reason = "tool_context_budget"
                return

    async def _closure(self, messages, state: RunState, trace: Trace, deadline: float) -> None:
        """Soft reminder turn, then a prefilled ``\\boxed{`` completion."""
        b, c = self.b, self.cfg.closure
        total = int(b["total_tokens"])
        max_calls = int(b["max_model_calls"])
        trace.event("closure_start", reason=state.closure_reason, calls=state.calls)
        hard_tokens = int(c["prefix_max_tokens"]) + 128           # room for the hard closure
        allowance = deadline - time.monotonic()
        if state.calls < max_calls - 1 and allowance > 61.0:
            candidate = messages + [{"role": "user", "content": c["reminder"]}]
            n = await self._count(candidate)
            available = (total - n - hard_tokens) if n is not None else int(c["reminder_max_tokens"])
            cap = min(int(c["reminder_max_tokens"]), available)
            if cap >= 32:
                messages.append({"role": "user", "content": c["reminder"]})
                try:
                    out = await self._generate(messages, state, trace, max_tokens=cap,
                                               timeout_s=max(1.0, allowance - 60.0), mode="reminded", counted=n)
                    messages.append({"role": "assistant", "content": out["text"]})
                    if final_answer(out["text"]):
                        state.final_text, state.origin = out["text"], "reminded"
                        return
                except (asyncio.TimeoutError, ModelRequestError) as exc:
                    trace.event("closure_soft_failed", error=f"{type(exc).__name__}: {exc}")
            else:
                trace.event("closure_soft_skipped", reason="token_budget", available=available)
        else:
            trace.event("closure_soft_skipped", reason="call_or_time_budget")
        # hard: weld the answer prefix and let the model complete only the answer
        if state.calls >= max_calls:
            trace.event("closure_hard_skipped", reason="call_budget")
            return
        prefill = messages + [{"role": "assistant", "content": c["answer_prefix"]}]
        n = await self._count(prefill, continue_final=True)
        if n is not None and n + int(c["prefix_max_tokens"]) >= total:
            trace.event("closure_hard_skipped", reason="token_budget", prompt_tokens=n)
            return
        out = await self._generate(prefill, state, trace, max_tokens=int(c["prefix_max_tokens"]),
                                   timeout_s=max(20.0, deadline - time.monotonic()), mode="prefilled",
                                   continue_final=True, stop=["}"], counted=n)
        text = c["answer_prefix"] + out["text"]
        messages.append({"role": "assistant", "content": text})
        state.final_text, state.origin = text, "prefilled"


def _helper_failures(path: Path) -> dict:
    """Summarise videoagent_tools helper outcomes from the bridge trace."""
    out = {"calls": {}, "failures": [], "infrastructure": False}
    if not path.is_file():
        return out
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return out
    for e in entries if isinstance(entries, list) else []:
        fn = str(e.get("package_function") or e.get("canonical_tool") or "?")
        out["calls"][fn] = out["calls"].get(fn, 0) + 1
        summary = e.get("result_summary") if isinstance(e.get("result_summary"), dict) else {}
        err = summary.get("error") if isinstance(summary.get("error"), dict) else {}
        failed = e.get("ok") is False or summary.get("ok") is False
        if not failed:
            continue
        code = err.get("code") or ("INFRA_ERROR" if e.get("infra_error") else "ERROR")
        out["failures"].append({"function": fn, "code": code,
                                "message": str(err.get("message") or e.get("error") or "")[:300]})
        if code in HELPER_INFRA_CODES or e.get("infra_error"):
            out["infrastructure"] = True
    return out


def _json_or_raw(arguments: str) -> Any:
    try:
        return json.loads(arguments)
    except Exception:  # noqa: BLE001
        return arguments


def _safe_name(sample_id: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in sample_id)
    return keep[:120] or "sample"


def _messages_for_disk(messages: list[dict]) -> list[dict]:
    """Messages with media URLs shortened (data URIs would make the file huge)."""
    out = []
    for m in messages:
        m = copy.deepcopy(m)
        if isinstance(m.get("content"), list):
            for blk in m["content"]:
                for key in ("image_url", "video_url"):
                    if isinstance(blk, dict) and isinstance(blk.get(key), dict):
                        url = str(blk[key].get("url") or "")
                        if url.startswith("data:"):
                            blk[key]["url"] = f"{url[:40]}...[{len(url)} chars]"
        out.append(m)
    return out


def result_summary(result: dict) -> dict:
    keys = ("id", "status", "answer", "finish_reason", "completion_origin", "model_calls", "tool_calls",
            "wall_seconds", "error")
    return {k: result.get(k) for k in keys}


__all__ = ["Agent", "Sample", "render_user_text", "pick_system_prompt", "result_summary", "asdict"]
