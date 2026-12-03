from __future__ import annotations

import os
from typing import Any

import httpx

from cavh.config import get_settings


def _apply_proxy_env_from_settings(settings: Any | None = None) -> None:
    """Populate proxy env vars from ``CAVH_HTTP_PROXY`` / ``CAVH_NO_PROXY``
    (an explicit shell ``HTTP_PROXY`` export always wins)."""
    if settings is None:
        settings = get_settings()
    if settings.http_proxy:
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ.setdefault(k, settings.http_proxy)
    if settings.no_proxy:
        for k in ("no_proxy", "NO_PROXY"):
            os.environ.setdefault(k, settings.no_proxy)


class HttpClient:
    """Thin async HTTP wrapper backed by httpx.

    Reads timeout and connection-pool defaults from the global settings
    (sized for >=512 concurrent calls — see ``Settings.http_pool_*``).
    Per-instance overrides via ``HttpClient(max_connections=N, ...)``
    win over the settings defaults.

    ``trust_env`` (default ``True``): honour ``HTTP_PROXY`` / ``NO_PROXY``.
    """

    def __init__(self, **overrides: Any) -> None:
        _apply_proxy_env_from_settings()
        settings = get_settings()
        self._timeout = overrides.pop("timeout", settings.http_timeout)
        self._max_connections = overrides.pop(
            "max_connections", settings.http_pool_max_connections,
        )
        self._max_keepalive_connections = overrides.pop(
            "max_keepalive_connections",
            settings.http_pool_max_keepalive_connections,
        )
        self._user_agent = overrides.pop("user_agent", settings.http_user_agent)
        self._trust_env: bool = overrides.pop("trust_env", True)
        self._extra_headers: dict[str, str] = overrides.pop("headers", {}) or {}
        self._client: httpx.AsyncClient | None = None
        self._overrides = overrides

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_keepalive_connections,
            )
            headers: dict[str, str] = {"User-Agent": self._user_agent}
            headers.update(self._extra_headers)
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                limits=limits,
                headers=headers,
                trust_env=self._trust_env,
                **self._overrides,
            )
        return self._client

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        client = await self._get_client()
        return await client.get(url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        client = await self._get_client()
        return await client.post(url, **kwargs)

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> HttpClient:
        await self._get_client()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()
