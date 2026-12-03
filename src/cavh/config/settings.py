"""cavh settings: ``CAVH_*`` environment variables (no config files)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from cavh.config._defaults import (
    DEFAULT_CODE_TIMEOUT_SECONDS,
    DEFAULT_HTTP_POOL_MAX_CONNECTIONS,
    DEFAULT_HTTP_POOL_MAX_KEEPALIVE_CONNECTIONS,
    DEFAULT_HTTP_PROXY,
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_HTTP_USER_AGENT,
    DEFAULT_IMAGE_DOWNLOAD_TIMEOUT,
    DEFAULT_IMAGE_MAX_TEXT_CHUNK,
    DEFAULT_JINA_AUTO_FALLBACK,
    DEFAULT_JINA_BASE_URL,
    DEFAULT_JINA_RETRY_BASE_DELAY_S,
    DEFAULT_JINA_RETRY_JITTER_S,
    DEFAULT_JINA_RETRY_MAX,
    DEFAULT_JINA_TIMEOUT,
    DEFAULT_NO_PROXY,
    DEFAULT_SANDBOX_BACKEND,
    DEFAULT_SANDBOX_CPUS,
    DEFAULT_SANDBOX_FILE_MAX_MB,
    DEFAULT_SANDBOX_IMAGE,
    DEFAULT_SANDBOX_MAX_FILES,
    DEFAULT_SANDBOX_MEMORY_MB,
    DEFAULT_SANDBOX_NETWORK,
    DEFAULT_SANDBOX_PIDS_LIMIT,
    DEFAULT_SANDBOX_TMPFS_MB,
    DEFAULT_SANDBOX_WORKDIR_MAX_MB,
    DEFAULT_SEARCH_MAX_IMAGES,
    DEFAULT_SEARCH_MAX_IMAGE_PIXELS,
    DEFAULT_SERPER_BASE_URL,
    DEFAULT_SERPER_RETRY_BASE_DELAY_S,
    DEFAULT_SERPER_RETRY_JITTER_S,
    DEFAULT_SERPER_RETRY_MAX,
    DEFAULT_SESSIONS_ROOT,
    DEFAULT_SESSION_GC_INTERVAL_SECONDS,
    DEFAULT_SESSION_MAX_ACTIVE,
    DEFAULT_SESSION_TTL_HOURS,
    DEFAULT_STDERR_MAX_BYTES,
    DEFAULT_STDOUT_MAX_BYTES,
)


class Settings(BaseSettings):
    """Every field is set by ``CAVH_<FIELD>`` (e.g. ``CAVH_SERPER_API_KEY``)."""

    model_config = SettingsConfigDict(env_prefix="CAVH_", extra="ignore")

    # --- web search (Serper) ---
    serper_api_key: str = ""
    serper_base_url: str = DEFAULT_SERPER_BASE_URL
    serper_retry_max: int = DEFAULT_SERPER_RETRY_MAX
    serper_retry_base_delay_s: float = DEFAULT_SERPER_RETRY_BASE_DELAY_S
    serper_retry_jitter_s: float = DEFAULT_SERPER_RETRY_JITTER_S
    search_max_images: int = DEFAULT_SEARCH_MAX_IMAGES
    search_max_image_pixels: int = DEFAULT_SEARCH_MAX_IMAGE_PIXELS
    image_download_timeout: int = DEFAULT_IMAGE_DOWNLOAD_TIMEOUT
    image_max_text_chunk: int = DEFAULT_IMAGE_MAX_TEXT_CHUNK

    # --- link reader (Jina) ---
    jina_api_key: str = ""
    jina_base_url: str = DEFAULT_JINA_BASE_URL
    jina_timeout: int = DEFAULT_JINA_TIMEOUT
    jina_auto_fallback: bool = DEFAULT_JINA_AUTO_FALLBACK
    jina_retry_max: int = DEFAULT_JINA_RETRY_MAX
    jina_retry_base_delay_s: float = DEFAULT_JINA_RETRY_BASE_DELAY_S
    jina_retry_jitter_s: float = DEFAULT_JINA_RETRY_JITTER_S

    # --- lens image upload (cavh/web/image_host.py) ---
    lens_upload: str = "none"            # none | serpapi | s3 | public_dir
    serpapi_api_key: str = ""            # lens_upload=serpapi: image goes to SerpApi only (no public URL)
    serpapi_base_url: str = "https://serpapi.com"
    s3_bucket: str = ""
    s3_endpoint_url: str = ""            # empty = AWS; set for R2 / MinIO / other S3-compatible stores
    s3_region: str = ""
    s3_prefix: str = "lens"
    s3_public_base_url: str = ""         # empty = presigned GET URL
    s3_url_expires_s: int = 3600
    lens_public_dir: str = ""
    lens_public_base_url: str = ""

    # --- HTTP ---
    http_timeout: int = DEFAULT_HTTP_TIMEOUT
    http_pool_max_connections: int = DEFAULT_HTTP_POOL_MAX_CONNECTIONS
    http_pool_max_keepalive_connections: int = DEFAULT_HTTP_POOL_MAX_KEEPALIVE_CONNECTIONS
    http_user_agent: str = DEFAULT_HTTP_USER_AGENT
    http_proxy: str = DEFAULT_HTTP_PROXY
    no_proxy: str = DEFAULT_NO_PROXY

    # --- sandbox sessions ---
    sessions_root: str = DEFAULT_SESSIONS_ROOT
    session_ttl_hours: int = DEFAULT_SESSION_TTL_HOURS
    session_gc_interval_seconds: int = DEFAULT_SESSION_GC_INTERVAL_SECONDS
    session_max_active: int = DEFAULT_SESSION_MAX_ACTIVE
    sandbox_backend: str = DEFAULT_SANDBOX_BACKEND
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE
    sandbox_memory_mb: int = DEFAULT_SANDBOX_MEMORY_MB
    sandbox_cpus: float = DEFAULT_SANDBOX_CPUS
    sandbox_pids_limit: int = DEFAULT_SANDBOX_PIDS_LIMIT
    sandbox_network: str = DEFAULT_SANDBOX_NETWORK
    sandbox_tmpfs_mb: int = DEFAULT_SANDBOX_TMPFS_MB
    sandbox_workdir_max_mb: int = DEFAULT_SANDBOX_WORKDIR_MAX_MB
    sandbox_file_max_mb: int = DEFAULT_SANDBOX_FILE_MAX_MB
    sandbox_max_files: int = DEFAULT_SANDBOX_MAX_FILES
    stdout_max_bytes: int = DEFAULT_STDOUT_MAX_BYTES
    stderr_max_bytes: int = DEFAULT_STDERR_MAX_BYTES
    code_timeout_seconds: int = DEFAULT_CODE_TIMEOUT_SECONDS


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
