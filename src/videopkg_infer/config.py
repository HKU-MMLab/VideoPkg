"""Run configuration.

All defaults live in ``configs/videopkg-2b.yaml`` (documented per key).  Relative paths in
the config are resolved against the release root.  Secrets (search / reader /
image-upload keys) are read only from the environment or a ``.env`` file — never from
the YAML.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent


def release_root() -> Path:
    """The release directory (holds configs/, schemas/, models/)."""
    env = os.environ.get("VIDEOPKG_HOME")
    root = Path(env).expanduser().resolve() if env else PACKAGE_DIR.parents[1]
    if not (root / "configs").is_dir():
        raise RuntimeError(
            f"cannot locate the release root (looked at {root}); install with "
            "`pip install -e .` from the release directory or set VIDEOPKG_HOME"
        )
    return root


DEFAULT_CONFIG = "configs/videopkg-2b.yaml"


def _deep_update(base: dict, other: dict) -> dict:
    for key, value in (other or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@dataclass
class Config:
    """Thin attribute view over the merged YAML dict (``cfg.budget["total_tokens"]``)."""

    raw: dict[str, Any]
    root: Path = field(default_factory=release_root)

    def __getattr__(self, name: str) -> Any:
        try:
            return self.raw[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def path(self, value: str | os.PathLike | None) -> Path | None:
        """Resolve a config path (relative paths are relative to the release root)."""
        if value in (None, ""):
            return None
        p = Path(os.path.expandvars(str(value))).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.raw)


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None,
                env_file: str | os.PathLike | None = None) -> Config:
    """Load the YAML config, a ``.env`` file (if present) and dotted overrides.

    ``overrides`` maps dotted keys to values, e.g. ``{"model.base_url": "..."}``.
    """
    root = release_root()
    _load_env_file(Path(env_file) if env_file else root / ".env")
    cfg_path = Path(path) if path else root / DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    extends = raw.pop("extends", None)
    if extends:
        base_path = (cfg_path.parent / extends).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
        raw = _deep_update(base, raw)
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return Config(raw=raw, root=root)


def _load_env_file(path: Path) -> None:
    """Minimal ``KEY=VALUE`` loader; existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
