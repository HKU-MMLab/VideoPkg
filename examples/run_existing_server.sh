#!/usr/bin/env bash
# Use a model server that is already running (any OpenAI-compatible endpoint
# serving models/VideoPkg-2B with the settings of scripts/serve_vllm.sh).
# Videos first: python examples/fetch_videos.py
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL="${MODEL:-VideoPkg-2B}"

videopkg-infer run --base-url "${BASE_URL}" --model "${MODEL}" \
  --input "${HERE}/samples.jsonl" --concurrency 2 \
  --output-dir "${HERE}/../outputs/examples"
