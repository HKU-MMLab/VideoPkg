#!/usr/bin/env bash
# Build (or rebuild) the cavh-sandbox image used by the code / terminal
# / jupyter tools.  Run from anywhere; this script figures out its own
# directory.  Override the tag with ``IMAGE=<tag> ./build.sh``.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-cavh-sandbox:latest}"

echo "[build] building ${IMAGE} from ${HERE}"
docker build -t "${IMAGE}" -f "${HERE}/Dockerfile" "${HERE}"

echo "[build] done. image summary:"
docker images "${IMAGE}" --format "  {{.Repository}}:{{.Tag}}  size={{.Size}}  created={{.CreatedSince}}"
