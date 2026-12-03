"""Text-level protocol helpers shared by the agent loop.

``salvage_tool_calls`` parses the model's ``<tool_call>`` blocks,
``boxed_answer_end`` implements the stop-at-boxed rule, and the ``*_boxed`` /
``final_answer`` helpers extract the reported answer.
"""
from __future__ import annotations

import json
import re
from typing import Optional

# Hermes-style tool calls, as rendered by the Qwen3-VL chat template.
TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def salvage_tool_calls(text: Optional[str]) -> list[tuple[str, str]]:
    """Return ``[(name, arguments_json), ...]`` for every ``<tool_call>`` block.

    Valid JSON blocks are taken as-is (identical to the hermes parser).  A block
    whose JSON is broken only because a string argument (usually ``code``)
    contains unescaped double quotes is repaired.
    """
    out: list[tuple[str, str]] = []
    for blk in TOOL_CALL_BLOCK.findall(text or ""):
        try:                                  # well-formed: identity
            obj = json.loads(blk)
            name = str(obj.get("name") or "")
            if name:
                out.append((name, json.dumps(obj.get("arguments") or {}, ensure_ascii=False)))
            continue
        except Exception:  # noqa: BLE001
            pass
        m = re.search(r'"name"\s*:\s*"([A-Za-z_][\w-]*)"', blk)
        km = re.search(r'"arguments"\s*:\s*\{\s*"(\w+)"\s*:\s*"', blk)
        if not m or not km:
            continue
        key, start = km.group(1), km.end()
        tail = blk.rfind('"}')
        if tail <= start:
            continue
        raw = blk[start:tail]
        try:
            val = json.loads('"' + raw + '"')
        except Exception:  # noqa: BLE001
            try:
                val = json.loads('"' + re.sub(r'(?<!\\)"', r'\\"', raw) + '"')
            except Exception:  # noqa: BLE001
                continue
        out.append((m.group(1), json.dumps({key: val}, ensure_ascii=False)))
    return out


_TAG = re.compile(r"<think>|</think>|<tool_call>|</tool_call>|\\boxed\{")


def boxed_answer_end(text: str) -> Optional[int]:
    """Character index just after the first completed ``\\boxed{...}`` answer.

    Only a ``\\boxed{`` outside ``<think>`` and before any ``<tool_call>``
    counts, and the answer ends at the first ``}`` (not brace-balanced) —
    the stop-at-boxed rule.
    """
    thinking = False
    tool_seen = False
    for m in _TAG.finditer(text):
        tag = m.group()
        if tag == "<think>":
            thinking = True
        elif tag == "</think>":
            thinking = False
        elif tag == "<tool_call>":
            tool_seen = True
        elif tag == r"\boxed{" and not thinking and not tool_seen:
            end = text.find("}", m.end())
            return end + 1 if end >= 0 else None
    return None


_BOXED_OPEN = "\\boxed{"
_BRACED = re.compile(r"\{([^{}\n]{1,200})\}")


def extract_boxed(text: Optional[str]) -> Optional[str]:
    """Content of the LAST ``\\boxed{...}`` (depth-aware; an unterminated box
    returns its tail)."""
    if not text:
        return None
    i = text.rfind(_BOXED_OPEN)
    if i == -1:
        return None
    start = i + len(_BOXED_OPEN)
    depth = 0
    for j in range(start, len(text)):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return text[start:j].strip()
            depth -= 1
    return text[start:].strip()


def answer_span(text: Optional[str]) -> tuple[Optional[str], bool]:
    """``(answer, answered)``: the last ``\\boxed{}``, else the last ``{...}``."""
    b = extract_boxed(text)
    if b is not None:
        return b, True
    m = _BRACED.findall(text or "")
    if m:
        return m[-1].strip(), True
    return None, False


def final_answer(turn_text: Optional[str]) -> Optional[str]:
    """The answer of ONE assistant turn, or ``None``.

    A turn that still contains a ``<tool_call>`` has not answered; otherwise
    the last ``\\boxed{}`` (or ``{...}``) must hold a non-empty answer.
    """
    if not turn_text or "<tool_call>" in turn_text:
        return None
    answer, answered = answer_span(turn_text)
    if answered and answer and answer.strip():
        return answer.strip()
    return None
