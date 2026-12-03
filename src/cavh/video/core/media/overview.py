"""Overview collage: k uniformly-sampled frames tiled into one image, each tile
labeled with its GLOBAL timestamp."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

from .source import VideoSource


def _fmt_time(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    frac = int((t - int(t)) * 10)
    return f"{h:d}:{m:02d}:{s:02d}.{frac}" if h else f"{m:d}:{s:02d}.{frac}"


def _font():
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except Exception:
        return ImageFont.load_default()


def build_overview(source: VideoSource, start: float, end: float, k: int, *,
                   tile_width: int = 320, clip_id: str | None = None):
    times, frames = source.sample_uniform(start, end, k)
    cols = math.ceil(math.sqrt(k))
    rows = math.ceil(k / cols)
    fw, fh = frames[0].size
    tile_h = max(1, round(tile_width * fh / fw))
    pad, label_h = 4, 22
    canvas = Image.new("RGB", (cols * tile_width + (cols + 1) * pad,
                               rows * (tile_h + label_h) + (rows + 1) * pad), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)
    font = _font()
    for i, (t, frame) in enumerate(zip(times, frames)):
        r, c = divmod(i, cols)
        x = pad + c * (tile_width + pad)
        y = pad + r * (tile_h + label_h + pad)
        canvas.paste(frame.resize((tile_width, tile_h)), (x, y + label_h))
        label = _fmt_time(t) + (f"  [{clip_id}]" if clip_id else "")
        draw.text((x + 2, y + 2), label, fill=(255, 255, 0), font=font)
    return canvas, times
