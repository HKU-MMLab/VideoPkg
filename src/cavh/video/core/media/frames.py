"""Time / frame sampling helpers, honoring [start, end) semantics."""

from __future__ import annotations


def uniform_times(start: float, end: float, k: int) -> list[float]:
    if k <= 0:
        raise ValueError("k must be > 0")
    if end <= start:
        raise ValueError(f"invalid range [{start}, {end})")
    step = (end - start) / k
    return [start + step * (i + 0.5) for i in range(k)]


def even_boundaries(start: float, end: float, k: int) -> list[tuple[float, float]]:
    if k <= 0:
        raise ValueError("k must be > 0")
    if end <= start:
        raise ValueError(f"invalid range [{start}, {end})")
    edges = [start + (end - start) * i / k for i in range(k + 1)]
    edges[-1] = end
    return [(edges[i], edges[i + 1]) for i in range(k)]


def clamp_time(t: float, start: float, end: float) -> float:
    if t < start:
        return start
    if t >= end:
        return max(start, end - 1e-3)
    return t
