# Sandbox image for the `python` tool (one fresh process per call).
#
# Per-sample containers are spawned from this image by
# ``SessionManager.open(sample_id)`` and stay alive until ``close``.
# Multiple tool calls within a sample share this container via
# ``docker exec``, so the image has to carry *everything* the LLM's code
# might reasonably need — we never ``pip install`` at call-time.
#
# Layering rationale:
#   1. system libs (C deps for pillow / matplotlib / opencv)
#   2. requirements.txt (heavy, rarely-changing Python packages)
#   3. the agent user (very cheap, goes last so above layers cache)
#
# Build:
#   docker build -t cavh-sandbox:latest docker/sandbox      (or docker/sandbox/build.sh)
#
# ``FROM python:...`` is pulled from the daemon's configured registry
# (Docker Hub or a mirror); no custom prefix is needed.

FROM python:3.11-slim

# --- OS packages: C libs required by matplotlib / pillow / opencv / lxml /
#                 cairosvg / tesseract / shapely / ffmpeg / soundfile,
#                 plus ripgrep used by CodeSearchClient.grep ---
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        libfreetype6 libfreetype6-dev \
        libpng-dev libjpeg-dev \
        libopenblas-dev liblapack-dev \
        libgl1 libglib2.0-0 \
        libxml2-dev libxslt1-dev \
        libcairo2 libpango-1.0-0 libpangocairo-1.0-0 \
        libgdk-pixbuf-2.0-0 shared-mime-info \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-chi-sim \
        libgeos-dev libproj-dev \
        ffmpeg libsndfile1 \
        curl git ca-certificates \
        ripgrep \
 && rm -rf /var/lib/apt/lists/* /tmp/*

# --- Python packages (scientific + image + ...) ---
# Override with --build-arg PIP_INDEX_URL=<your mirror> if needed.
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        --default-timeout 120 \
        --retries 10 \
        --prefer-binary \
        -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

# Silence matplotlib's first-run font cache warning and put its cache in
# a writable place (rootfs is read-only at runtime).
#
# Cap BLAS / OpenMP thread counts so a single container with 1 CPU +
# pids_limit=128 doesn't drown in threads.  numpy's OpenBLAS defaults to
# ``nproc`` threads per call, which on a 32-core host blows past
# ``pids_limit`` before the first ``import`` even finishes.  4 threads
# is plenty for the ``cpus=1.0`` budget and leaves room for Python's
# own threads.
ENV MPLCONFIGDIR=/tmp/.matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=4 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 \
    HOME=/tmp/home

# --- Jupyter driver (part of the published image; not used by VideoPkg) ---
# Kept so a rebuild matches the shipped image layer by layer
# without needing to write a file into the ephemeral tmpfs on each call.
# Placed under /opt (outside /workspace) so it isn't shadowed by the
# bind-mounted workdir and doesn't show up in the workdir file diff.
COPY jupyter_driver.py /opt/agentool/jupyter_driver.py
RUN chmod 0555 /opt/agentool/jupyter_driver.py

# --- Non-root user ---
# uid=10001 is an arbitrary high UID unlikely to collide with anything
# mounted from the host.  Even with docker isolation we drop root as a
# second line of defence against LLM-generated ``apt install ...`` / etc.
# The sandbox actually runs as the *host* uid (see ``DockerSandbox._create_sync``),
# but we keep this user in the image for reproducibility and for any
# tooling that opts out of the ``-u`` override.
RUN useradd --create-home --uid 10001 --shell /bin/bash agent

# /workspace is where the host-side sample workdir is mounted; the image
# just provides the mount point and makes sure the agent user owns it
# before the mount replaces it at runtime.
RUN mkdir -p /workspace && chown agent:agent /workspace
USER agent
WORKDIR /workspace

# Long-lived placeholder.  SessionManager runs the container with
# ``sleep infinity``; all real work arrives via ``docker exec``.
CMD ["sleep", "infinity"]
