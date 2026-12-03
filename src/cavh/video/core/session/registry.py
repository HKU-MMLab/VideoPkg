"""ClipRegistry: clip lifecycle (dedup, coverage-based parent auto-exit, delete)."""

from __future__ import annotations

from .clip import Clip
from .errors import ClipNotActive, ClipNotFound, InvalidTimeRange

_EPS = 1e-3


def merge_ranges(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + _EPS:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


class ClipRegistry:
    def __init__(self, duration: float):
        self.duration = duration
        self._clips: dict[str, Clip] = {}
        self._counter = 0
        self._root = self._new_clip(0.0, duration, parent_id=None, created_by="root")

    def _new_clip(self, start: float, end: float, parent_id: str | None, created_by: str) -> Clip:
        if parent_id is None:
            cid = "root"
        else:
            self._counter += 1
            cid = f"clip_{self._counter}"
        clip = Clip(id=cid, origin_start=start, origin_end=end, parent_id=parent_id, created_by=created_by)
        self._clips[cid] = clip
        return clip

    def root(self) -> Clip:
        return self._root

    def create(self, parent_id: str, start: float, end: float, created_by: str) -> Clip:
        parent = self.require_active(parent_id)
        if not (parent.origin_start - _EPS <= start < end <= parent.origin_end + _EPS):
            raise InvalidTimeRange(
                f"[{start}, {end}) is not within parent {parent_id} "
                f"[{parent.origin_start}, {parent.origin_end}).",
                "clamp the range to the parent's bounds.")
        for c in self._clips.values():
            if c.active and abs(c.origin_start - start) < _EPS and abs(c.origin_end - end) < _EPS:
                return c
        return self._new_clip(start, end, parent_id=parent_id, created_by=created_by)

    def active_children(self, parent_id: str) -> list[Clip]:
        return [c for c in self._clips.values() if c.parent_id == parent_id and c.active]

    def normalize_parent(self, parent_id: str) -> None:
        parent = self._clips.get(parent_id)
        if parent is None or not parent.active:
            return
        covered = merge_ranges([(c.origin_start, c.origin_end) for c in self.active_children(parent_id)])
        for s, e in covered:
            if s - _EPS <= parent.origin_start and e + _EPS >= parent.origin_end:
                parent.active = False
                return

    def deactivate(self, clip_ids: list[str]) -> list[str]:
        removed = []
        for cid in clip_ids:
            clip = self._clips.get(cid)
            if clip is None:
                raise ClipNotFound(f"clip {cid} does not exist.")
            if clip.active:
                clip.active = False
                removed.append(cid)
        return removed

    def get(self, clip_id: str) -> Clip:
        clip = self._clips.get(clip_id)
        if clip is None:
            raise ClipNotFound(f"clip {clip_id} does not exist.")
        return clip

    def require_active(self, clip_id: str) -> Clip:
        clip = self.get(clip_id)
        if not clip.active:
            raise ClipNotActive(f"clip {clip_id} has been deleted or fully split.",
                                "use get_clips() to see current active clips.")
        return clip

    def get_active(self) -> list[Clip]:
        return sorted((c for c in self._clips.values() if c.active),
                      key=lambda c: (c.origin_start, c.origin_end, c.id))
