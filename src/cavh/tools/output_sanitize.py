"""output_sanitize.py — replace local ABSOLUTE filesystem paths
(``/data/.../x.mp4``, ``/tmp/...``) in tool results with ``<path>`` so host
paths never reach the model.

Only text blocks are touched; image/video blocks of multimodal results are
passed through unchanged.  Relative file names and slash-containing evidence
text ("4/F", "30/40", "image/png") are deliberately NOT rewritten: the model
needs file names to refer back to its own outputs, and such text can be the answer.
"""
from __future__ import annotations

import re

# 绝对路径 + 文件名, 例如 /data/videos/.../example.mp4
# (可能被引号包裹, 或后跟 ": No such file" 之类标点)。
# 前置 (?<![\w.]) 防止把 "4/F" "30/40" "image/png" 这类**非路径**的斜杠内容
# 误判成路径 —— 它们前面是字母/数字, 真正的绝对路径前面不会是。
_ABS_PATH_RE = re.compile(r"(?<![\w.])/(?:[\w.\-+]+/)+[\w.\-+]*\.[\w]+")

# 常见根目录下的绝对目录前缀, 即便不带扩展名
# (traceback、cwd、"No such file or directory: '/.../a/b'")。
# 限定在已知的根目录名下, 避免误伤普通文本里的斜杠。
_ABS_DIR_RE = re.compile(
    r"(?<![\w.])/(?:opt|tmp|home|root|data|mnt|usr|var|etc|srv|"
    r"workspace|proc|sys|dev|media|run|snap|lib|lib64|bin|sbin)(?:/[\w.\-+]+)+"
)



def _scrub_text(text: str) -> str:
    if not text:
        return text
    text = _ABS_PATH_RE.sub("<path>", text)
    text = _ABS_DIR_RE.sub("<path>", text)
    return text


def sanitize_tool_output(result):
    """清洗工具返回(支持 str 或多模态 list[dict], 只动文本块)。

    非 str/list 原样返回。
    """
    if isinstance(result, str):
        return _scrub_text(result)
    if isinstance(result, list):
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                block["text"] = _scrub_text(block.get("text") or "")
        return result
    return result
