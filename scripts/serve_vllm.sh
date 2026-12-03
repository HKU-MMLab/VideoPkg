#!/usr/bin/env bash
# Serve models/VideoPkg-2B with vLLM using the recommended server settings.
#
#   scripts/serve_vllm.sh                # GPU 0, port 8000
#   CUDA_VISIBLE_DEVICES=3 PORT=8100 scripts/serve_vllm.sh
#
# Then:  videopkg-infer run --base-url http://127.0.0.1:8000/v1 --model VideoPkg-2B ...
#
# Settings (and why):
#   --max-model-len 262144          the 256K total-token budget of the agent protocol
#   --allowed-local-media-path     the agent sends file:// URLs for the first-turn
#                                  proxy video and for published clips (media.transport=file);
#                                  restrict it with MEDIA_ROOT to the directories holding
#                                  your videos and the run's output dir
#   --media-io-kwargs              decode every frame of the (already 2 fps / <=2048-frame)
#                                  proxy
#   --mm-processor-kwargs          per-video pixel budget longest_edge=64Mi / shortest_edge=4096
#                                  (the pixel budget VideoPkg-2B expects)
#   --limit-mm-per-prompt          up to 2048 images / 64 videos per request (published media)
#   no --enable-auto-tool-choice   tool calls are parsed client-side from the raw text
#   generation config "auto"       generation_config.json (temp 0.7/top_p 0.8/top_k 20) is
#                                  the default for requests that send no sampling params,
#                                  i.e. the describe_clip / inspect_frame expert calls; the
#                                  agent itself sends temperature 0 (greedy)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${HERE}/models/VideoPkg-2B}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
NAME="${SERVED_MODEL_NAME:-VideoPkg-2B}"
MEDIA_ROOT="${MEDIA_ROOT:-/}"
GPU_UTIL="${GPU_MEMORY_UTILIZATION:-0.65}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# CUDA 13 user-space libraries.  torch/vLLM cu130 wheels need a CUDA 13 driver
# (>= 580).  On an older data-centre driver point CUDA_COMPAT_DIR
# at a cuda-compat-13 package (libcuda.so.580.x).  The pip nvidia/cu13 libs are needed by torchcodec.
PY_SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
LD_EXTRA="${PY_SITE}/nvidia/cu13/lib:${PY_SITE}/torch/lib"
if [ -n "${CUDA_COMPAT_DIR:-}" ]; then LD_EXTRA="${CUDA_COMPAT_DIR}:${LD_EXTRA}"; fi
export LD_LIBRARY_PATH="${LD_EXTRA}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

exec vllm serve "${MODEL_DIR}" \
  --served-model-name "${NAME}" \
  --host "${HOST}" --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 262144 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --max-num-seqs "${MAX_NUM_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}" \
  --allowed-local-media-path "${MEDIA_ROOT}" \
  --limit-mm-per-prompt '{"image":2048,"video":64}' \
  --media-io-kwargs '{"video":{"num_frames":-1,"max_frames":2048}}' \
  --mm-processor-kwargs '{"size":{"longest_edge":67108864,"shortest_edge":4096},"max_frames":2048}' \
  --mm-processor-cache-gb 8 \
  --generation-config auto \
  ${API_KEY:+--api-key "${API_KEY}"} \
  "$@"
