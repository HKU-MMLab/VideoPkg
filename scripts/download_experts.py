"""Download perception expert weights from Hugging Face and PyPI.

    python scripts/download_experts.py                 # inference env (huggingface_hub)
    python scripts/download_experts.py --dir /data/experts   # then set tools.experts.weights_dir

Revisions are pinned to the ones VideoPkg-2B was evaluated with.  Set HF_ENDPOINT
to use a mirror.  The run itself never downloads anything (HF_HUB_OFFLINE=1).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

# (sub dir, repo, revision, how it is stored, allow / ignore patterns)
EXPERTS = [
    ("hf_whisper_base", "openai/whisper-base", "e37978b90ca9030d5170a5c07aadb050351a65bb",
     "local_dir", {"ignore_patterns": ["*.msgpack", "*.h5", "pytorch_model.bin"]}),
    ("grounding-dino-tiny", "IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71",
     "local_dir", {"ignore_patterns": ["pytorch_model.bin"]}),
    # LanguageBind is loaded from a Hugging Face cache layout (cache_dir=languagebind/)
    ("languagebind", "LanguageBind/LanguageBind_Video_FT", "13f52c20ce666a7d017bcd00522039f4ab034a66",
     "cache_dir", {}),
    ("languagebind/tok", "lb203/LanguageBind_Image", "d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e",
     "cache_dir", {"allow_patterns": ["tokenizer.json", "tokenizer_config.json", "vocab.json",
                                      "merges.txt", "special_tokens_map.json"]}),
]


TRANSNET_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/85/be/"
    "bb14f9015d357c9dff395a065bd658d1f7a199eb1f8d3abb9f4792416f11/"
    "transnetv2_pytorch-1.0.5-py3-none-any.whl"
)
TRANSNET_WHEEL_SHA256 = "9f8e72085526aaa95383d219b6750b1fa45b865fd10d840cafa12ef78ab3bf27"
TRANSNET_WEIGHT_SHA256 = "a313d0b3bebfa9a71914b375bfdf918a30b5c3b1e6be51972d35dd8078b442de"
TRANSNET_DEST = HERE / "src/cavh/video/vendor/transnetv2_pytorch/transnetv2-pytorch-weights.pth"


def download_transnet(destination: Path = TRANSNET_DEST) -> None:
    """Extract only the pinned shot-detector weight; do not install the wheel."""
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == TRANSNET_WEIGHT_SHA256:
        print(f"TransNetV2: verified existing weights at {destination}", flush=True)
        return
    print(f"TransNetV2 (PyPI 1.0.5) -> {destination}", flush=True)
    with urllib.request.urlopen(TRANSNET_WHEEL_URL, timeout=120) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != TRANSNET_WHEEL_SHA256:
        raise RuntimeError("TransNetV2 package SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(archive)) as wheel:
        members = [n for n in wheel.namelist() if n.endswith("/transnetv2-pytorch-weights.pth")]
        if len(members) != 1:
            raise RuntimeError("Expected one TransNetV2 weight file in the package")
        weight = wheel.read(members[0])
    if hashlib.sha256(weight).hexdigest() != TRANSNET_WEIGHT_SHA256:
        raise RuntimeError("TransNetV2 weight SHA-256 mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(weight)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=HERE / "models" / "experts")
    ap.add_argument("--transnet-only", action="store_true", help="Download only the TransNetV2 shot detector")
    a = ap.parse_args()
    download_transnet()
    if a.transnet_only:
        return 0
    from huggingface_hub import snapshot_download

    for sub, repo, rev, layout, patterns in EXPERTS:
        dst = a.dir / sub
        print(f"{repo}@{rev[:7]} -> {dst}", flush=True)
        snapshot_download(repo, revision=rev, **{layout: str(dst)}, **patterns)
        # LanguageBind is resolved through refs/main in the cache
        if layout == "cache_dir":
            ref = dst / f"models--{repo.replace('/', '--')}" / "refs" / "main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(rev)
    print(f"done: {a.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
