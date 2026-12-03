#!/usr/bin/env bash
# Start vLLM on models/VideoPkg-2B (serving env), run the same agent (inference env), stop vLLM.
#   SERVING_PY=/path/to/serving/env/bin  INFER_PY=/path/to/inference/env/bin  examples/run_local_vllm.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
PORT="${PORT:-8000}"
LOG="${ROOT}/outputs/vllm_${PORT}.log"
mkdir -p "${ROOT}/outputs"

PATH="${SERVING_PY:+${SERVING_PY}:}${PATH}" PORT="${PORT}" "${ROOT}/scripts/serve_vllm.sh" > "${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT

echo "waiting for vLLM (log: ${LOG}) ..."
for _ in $(seq 1 600); do
  curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null && break
  kill -0 ${SERVER_PID} 2>/dev/null || { echo "vLLM exited, see ${LOG}" >&2; exit 1; }
  sleep 2
done

PATH="${INFER_PY:+${INFER_PY}:}${PATH}" videopkg-infer run \
  --base-url "http://127.0.0.1:${PORT}/v1" --model VideoPkg-2B \
  --input "${HERE}/samples.jsonl" --concurrency 2 --output-dir "${ROOT}/outputs/examples"
