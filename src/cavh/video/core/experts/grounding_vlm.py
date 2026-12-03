"""inspect_frame backend: single-frame QA with the VLM expert.

The reply is JSON ``{"answer": ..., "detections": [{"box_2d": [xmin,ymin,xmax,ymax], ...}]}``
with boxes normalized to 0-1000; they are converted to [x1,y1,x2,y2] in [0,1]."""

from __future__ import annotations

import json
import re

from PIL import Image

from ..config import LLMConfig
from ..session.errors import ExpertUnusableResponse
from .base import GroundingExpert, Region
from .vlm_client import VLMClient, image_block_for

_ANALYZE = (
    "Look at this single video frame and answer: {query}\n"
    'Return ONLY JSON: {{"answer": "<concise>", "detections": [{{"box_2d": [xmin,ymin,xmax,ymax], '
    '"label": "...", "confidence": 0.0}}]}} — box_2d normalized to 0-1000, ORDER IS x-first. '
    "Empty list if none."
)
def _scan_json(text: str, oc: str, cc: str):
    """从第一个 `oc` 起做括号配平扫描, 返回第一个【完整闭合】的 JSON 片段。

    为什么不能用 text.rfind(cc): 那会取【最后一个】闭括号, 于是模型在 JSON 之后
    又补了一句自然语言时, 尾巴会被一起吞进来导致解析失败。例如专家返回
        {"answer": "yellow", "detections": [...]}\nThe grass has a strong yellow tint...
    JSON 本身完全合法, 却被判成 EXPERT_UNUSABLE_RESPONSE。
    配平扫描只吃到第一个对象闭合为止, 后面的散文自然被丢掉。
    字符串内的括号不计数(带 \\ 转义处理), 否则 answer 里出现 "}" 就会提前收尾。
    """
    start = text.find(oc)
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == oc:
            depth += 1
        elif ch == cc:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _salvage_truncated(text: str):
    """输出被 max_tokens 截断时, 至少把 answer 抢救出来。

    专家是被测模型自己(2B)且带 reasoning, 4096 预算经常在正文写到一半就耗尽,
    留下 `{"answer": "A man is shown cutting into a grilled lobster with a knife and` 这种
    没有闭合的串。整条判失败的话, 这一轮的观测就全丢了, 模型只能重试 ——
    而重试大概率还是截断。能读出多少是多少, 比 EXPERT_UNUSABLE 更有用。
    """
    m = re.search(r'"answer"\s*:\s*"', text)
    if not m:
        return None
    out = []
    esc = False
    for ch in text[m.end():]:
        if esc:
            out.append({"n": "\n", "t": "\t", "r": "\r"}.get(ch, ch))
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            break
        else:
            out.append(ch)
    ans = "".join(out).strip()
    return {"answer": ans, "detections": [], "_truncated": True} if ans else None


def _extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) > 1:
            text = parts[1]
            text = text[4:].strip() if text.lstrip().lower().startswith("json") else text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # 括号配平扫描: 吃到第一个完整对象为止, 忽略后面的自然语言尾巴。
    for oc, cc in (("{", "}"), ("[", "]")):
        frag = _scan_json(text, oc, cc)
        if frag:
            try:
                return json.loads(frag)
            except Exception:
                continue
    # 兜底: 老逻辑(first..last), 对"多个对象串在一起"这类还管用。
    for oc, cc in (("[", "]"), ("{", "}")):
        s, e = text.find(oc), text.rfind(cc)
        if 0 <= s < e:
            try:
                return json.loads(text[s:e + 1])
            except Exception:
                continue
    # 最后才认输: 被截断的输出至少把 answer 捞出来。
    return _salvage_truncated(text)

def _box2d_to_xyxy(box):
    """box_2d [xmin,ymin,xmax,ymax] in 0-1000 -> normalized xyxy (order-tolerant, clamped)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    xmin, ymin, xmax, ymax = (float(v) / 1000.0 for v in box)
    x1, x2 = sorted((xmin, xmax))
    y1, y2 = sorted((ymin, ymax))
    cl = lambda v: max(0.0, min(1.0, v))  # noqa: E731
    return [cl(x1), cl(y1), cl(x2), cl(y2)]


def _to_regions(entries, default_label=""):
    out = []
    for r in entries or []:
        xyxy = _box2d_to_xyxy(r.get("box_2d") or r.get("bbox"))
        if xyxy:
            out.append(Region(bbox=xyxy, label=r.get("label", default_label),
                              description=r.get("description", ""),
                              confidence=float(r.get("confidence", 0.0) or 0.0)))
    return out


class VLMGroundingExpert(GroundingExpert):
    def __init__(self, cfg: LLMConfig, max_tokens: int | None = None):
        self.client = VLMClient(cfg)
        self.cfg = cfg
        self.max_tokens = max_tokens  # None -> cfg.expert_max_tokens

    def analyze(self, frame: Image.Image, query: str):
        text = self.client.complete(
            [{"type": "text", "text": _ANALYZE.format(query=query)},
             image_block_for(self.cfg, frame)],
            max_tokens=self.max_tokens,
        )
        data = _extract_json(text)
        if not isinstance(data, dict):
            # Previously `return text, []`: the unparsed reply became the frame's
            # "answer", so a truncated JSON fragment — or an empty body — was handed to
            # the model as a genuine observation. Fail loudly instead; the facade still
            # writes the decoded frame so the model can look at it itself.
            raise ExpertUnusableResponse(
                "expert returned no parseable JSON object"
                + (f" (raw: {text.strip()[:160]!r})" if text and text.strip()
                   else " (empty response body — the token budget may have been consumed "
                        "by reasoning; raise LLM_EXPERT_MAX_TOKENS)"),
                "Read the frame yourself via crop_frame, or retry with a simpler question.",
            )
        answer = str(data.get("answer") or "").strip()
        if not answer:
            raise ExpertUnusableResponse(
                f"expert returned JSON without a non-empty 'answer' (keys: {sorted(data)})",
                "Read the frame yourself via crop_frame, or retry with a simpler question.",
            )
        return answer, _to_regions(data.get("detections"))
