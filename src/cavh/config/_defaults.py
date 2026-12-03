"""Built-in default values for the CAVH configuration."""

DEFAULT_SERPER_BASE_URL = "https://google.serper.dev"
DEFAULT_SEARCH_MAX_IMAGES = 5
DEFAULT_SEARCH_MAX_IMAGE_PIXELS = 1024 * 1024
DEFAULT_IMAGE_DOWNLOAD_TIMEOUT = 15
# Pillow's PNG decoder caps decompressed text-chunk (iCCP/iTXt/zTXt)
# size to guard against zip-bomb style attacks.  Default is 1 MiB
# which trips on legitimate Wikipedia / DSLR photos that carry
# multi-MB embedded ICC color profiles, raising
# ``Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK``
# on the receiving model server.  16 MiB comfortably absorbs every
# real-world camera profile we've seen.
DEFAULT_IMAGE_MAX_TEXT_CHUNK = 16 * 1024 * 1024

DEFAULT_JINA_BASE_URL = "https://r.jina.ai"
DEFAULT_JINA_TIMEOUT = 60
DEFAULT_JINA_AUTO_FALLBACK = True
# --- HTTP ---
DEFAULT_HTTP_TIMEOUT = 30
# Sized so 512+ concurrent search/lens calls
# doesn't bottleneck on httpx's built-in 100-connection default and
# raise PoolTimeout.
DEFAULT_HTTP_POOL_MAX_CONNECTIONS = 1024
DEFAULT_HTTP_POOL_MAX_KEEPALIVE_CONNECTIONS = 256
# httpx defaults to ``python-httpx/<ver>`` which several CDNs (notably
# Wikimedia) reject with HTTP 403.  Any non-default identifying UA
# bypasses that filter — keep this string short and free of internal
# URLs since it goes out on every outbound request.
DEFAULT_HTTP_USER_AGENT = "cavh/0.1"

DEFAULT_HTTP_PROXY = ""
DEFAULT_NO_PROXY = ""

# --- Session / Sandbox -------------------------------------------------------
#
# A ``session`` groups one or more tool calls for a single conversation
# (``sample_id``) that share a workdir and a persistent container; see
# the concrete default numbers below.

# Where per-sample workdirs live on the host.  ``/tmp/cavh/sessions/``
# is a deliberate pick: ``/tmp`` is writable everywhere and gets cleaned
# on reboot, which is a helpful safety net for leaked workdirs.  Override
# to ``/data/...`` on hosts with a small ``/tmp``.
DEFAULT_SESSIONS_ROOT = "/tmp/cavh/sessions"

DEFAULT_SESSION_TTL_HOURS = 24
DEFAULT_SESSION_GC_INTERVAL_SECONDS = 60

# Hard cap on simultaneously open sessions.  Guards against runaway
# upstream code that ``open``s without ``close``ing.
DEFAULT_SESSION_MAX_ACTIVE = 1000

# --- Sandbox backend ---
# Only ``"docker"`` is implemented today; the setting exists so we can
# add ``"subprocess"`` / ``"remote"`` backends later without changing the
# public API.
DEFAULT_SANDBOX_BACKEND = "docker"

# The image spawned per session: ``docker load -i docker/CAVH-Sandbox.tar``
# or build it with ``docker/sandbox/build.sh``.
DEFAULT_SANDBOX_IMAGE = "cavh-sandbox:latest"

# --- Per-container resource limits ---
# Defaults are sized for "LLM writes a 20-line pandas / matplotlib
# snippet" — sufficient for the common case without letting one runaway
# container starve the host.  Override per-session via ``SessionManager.open()``.
DEFAULT_SANDBOX_MEMORY_MB = 512
DEFAULT_SANDBOX_CPUS = 1.0
DEFAULT_SANDBOX_PIDS_LIMIT = 128
DEFAULT_SANDBOX_NETWORK = "none"        # "none" (isolated) | "bridge" (host-natted)
DEFAULT_SANDBOX_TMPFS_MB = 64           # size of in-container /tmp

# --- Workdir quotas (enforced in application code, not docker) ---
# These guard against the "LLM writes a 10 GB CSV" scenario.  We run the
# check at product time rather than mount a quota-ed filesystem because
# the latter needs root + specific fs support; easier to just diff
# before/after and trim in Python.
DEFAULT_SANDBOX_WORKDIR_MAX_MB = 100
DEFAULT_SANDBOX_FILE_MAX_MB = 20
DEFAULT_SANDBOX_MAX_FILES = 1024

# --- stdout / stderr truncation ---
# Protects the agent loop from being flooded by a runaway print loop.
# 1 MiB each is generous for real-world tool output; we truncate with an
# explicit marker so the LLM knows output was cut.
DEFAULT_STDOUT_MAX_BYTES = 1_048_576
DEFAULT_STDERR_MAX_BYTES = 1_048_576

# --- Default code timeout (the python tool passes its own) ---
DEFAULT_CODE_TIMEOUT_SECONDS = 30
# --- Transient-error retry ---
# ``max_retries=2`` → up to 3 HTTP calls total.  Worst-case added
# latency at base_delay=1s is ``1+2=3s`` plus jitter — acceptable
# for a call that would otherwise fail hard.
DEFAULT_JINA_RETRY_MAX = 2
DEFAULT_JINA_RETRY_BASE_DELAY_S = 1.0
DEFAULT_JINA_RETRY_JITTER_S = 0.3
DEFAULT_SERPER_RETRY_MAX = 2
DEFAULT_SERPER_RETRY_BASE_DELAY_S = 1.0
DEFAULT_SERPER_RETRY_JITTER_S = 0.3
