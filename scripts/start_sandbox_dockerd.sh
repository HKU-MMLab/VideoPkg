#!/usr/bin/env bash
# Start a PRIVATE docker daemon for the python sandbox (rootful hosts / containers
# where you cannot or do not want to use the system docker).
#
# Everything is namespaced under one name so it never touches another daemon:
#   socket   unix:///tmp/<name>/docker.sock
#   pidfile  /tmp/<name>/docker.pid
#   data     ${DOCKERD_DATA_ROOT:-/dev/shm/<name>}/data     (overlay2 works on tmpfs)
#   exec     ${DOCKERD_DATA_ROOT:-/dev/shm/<name>}/exec
# --bridge=none --iptables=false: the sandbox runs with network=none anyway, and
# many container hosts cannot create bridges or edit iptables.
#
# Usage:  scripts/start_sandbox_dockerd.sh [name]       (default name: videopkg-docker)
#         export DOCKER_HOST=unix:///tmp/<name>/docker.sock
#         docker load -i docker/CAVH-Sandbox.tar
# Stop:   kill "$(cat /tmp/<name>/docker.pid)"
#
# Requires dockerd/containerd/runc on PATH (Docker Engine >= 24; tested with 28.4.0).
set -euo pipefail

NAME="${1:-videopkg-docker}"
SOCK_DIR="/tmp/${NAME}"
ROOT="${DOCKERD_DATA_ROOT:-/dev/shm/${NAME}}"
SOCK="unix://${SOCK_DIR}/docker.sock"

mkdir -p "${SOCK_DIR}" "${ROOT}"
if [ -S "${SOCK_DIR}/docker.sock" ] && DOCKER_HOST="${SOCK}" docker version >/dev/null 2>&1; then
  echo "dockerd already running at ${SOCK}"
  exit 0
fi
command -v dockerd >/dev/null || { echo "dockerd not on PATH" >&2; exit 1; }

setsid nohup dockerd \
  --host="${SOCK}" \
  --data-root="${ROOT}/data" \
  --exec-root="${ROOT}/exec" \
  --pidfile="${SOCK_DIR}/docker.pid" \
  --iptables=false --bridge=none \
  > "${SOCK_DIR}/dockerd.log" 2>&1 < /dev/null &

for _ in $(seq 1 60); do
  if DOCKER_HOST="${SOCK}" docker version >/dev/null 2>&1; then
    echo "dockerd ready: export DOCKER_HOST=${SOCK}"
    exit 0
  fi
  sleep 1
done
echo "dockerd did not come up; see ${SOCK_DIR}/dockerd.log" >&2
exit 1
