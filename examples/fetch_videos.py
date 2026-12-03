"""Download the example videos listed in videos.json into examples/videos/.

    python examples/fetch_videos.py            # needs yt-dlp and ffmpeg on PATH

The recorded trajectories in trajectories/ were produced from the benchmark
copies of these videos (sha256 in videos.json).  The LVBench copies are the
YouTube download re-encoded to H.264 without audio; this script applies the same
re-encode.  A download can still differ from the benchmark copy (YouTube serves
other encodes over time); the run then works the same way, but the model may
take a different path than the recorded trajectory.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECODE = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    for tool in ("yt-dlp", "ffmpeg"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    for v in json.loads((HERE / "videos.json").read_text()):
        rec = v["recorded_with"]
        dst = HERE / v["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            raw = dst.with_suffix(".download.mp4")
            subprocess.run(["yt-dlp", "-f", f"bv*[height<={rec['height']}]+ba/b[height<={rec['height']}]",
                            "--merge-output-format", "mp4", "-o", str(raw), v["url"]], check=True)
            if "note" in rec:
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw), *RECODE, str(dst)], check=True)
                raw.unlink()
            else:
                raw.rename(dst)
        same = sha256(dst) == rec["sha256"]
        print(f"{v['id']:32s} {dst.relative_to(HERE)}  "
              + ("identical to the recorded copy" if same else "differs from the recorded copy (see the note above)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
