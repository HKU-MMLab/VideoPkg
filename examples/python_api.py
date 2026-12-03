"""Run the examples through the Python API (model server must be running).

    python examples/python_api.py [base_url]        # videos first: python examples/fetch_videos.py
"""
import asyncio
import json
import sys
from pathlib import Path

from videopkg_infer import VideoPkgInference

here = Path(__file__).resolve().parent
engine = VideoPkgInference(
    overrides={"model.base_url": sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1",
               "model.name": "VideoPkg-2B"},
    output_dir=here.parent / "outputs" / "examples",
)
samples = [json.loads(line) for line in (here / "samples.jsonl").read_text().splitlines()]
for s in samples:
    s["video"] = str(here / s["video"])              # paths in samples.jsonl are relative to examples/
answers = {v["id"]: v["answer"] for v in json.loads((here / "videos.json").read_text())}


async def main():
    try:
        return await engine.arun(samples, concurrency=2)
    finally:
        await engine.aclose()

for r in asyncio.run(main()):
    print(json.dumps({k: r[k] for k in ("id", "status", "answer", "finish_reason", "model_calls")}
                     | {"expected": answers[r["id"]]}, ensure_ascii=False))
