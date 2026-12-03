"""Make a local image reachable by URL for ``web_search(search_type="lens")``.

Google Lens (through Serper) only accepts an image URL, so an image given as
bytes (a sandbox file or a video frame) must first be put somewhere the
search service can fetch it from.  Select a backend with
``CAVH_LENS_UPLOAD``:

``none`` (default)
    Lens works only on image URLs; local images get a "not configured" error.
``s3``
    Any S3-compatible object store (AWS S3, Cloudflare R2, MinIO, Backblaze
    B2, Alibaba OSS, ...).  Needs ``boto3`` (``pip install boto3``).
    ``CAVH_S3_BUCKET`` (required), ``CAVH_S3_ENDPOINT_URL`` (non-AWS
    stores), ``CAVH_S3_REGION``, ``CAVH_S3_PREFIX``; credentials via
    the standard ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` (or any
    boto3 credential source).  The returned URL is a presigned GET link valid
    for ``CAVH_S3_URL_EXPIRES_S`` seconds, so the bucket can stay private;
    set ``CAVH_S3_PUBLIC_BASE_URL`` to return ``<base>/<key>`` instead.
``public_dir``
    Write the file into ``CAVH_LENS_PUBLIC_DIR``, a directory that you
    already serve over HTTP(S) at ``CAVH_LENS_PUBLIC_BASE_URL``.

File names are the SHA-256 of the bytes, so the same image is stored once.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

from cavh.config import get_settings

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}


class ImageHostNotConfigured(ValueError):
    """No usable upload backend (the message says what to set)."""


class ImageUploadFailed(RuntimeError):
    """The configured upload backend failed (network / service error)."""


def _name(data: bytes, suffix: str) -> str:
    return hashlib.sha256(data).hexdigest()[:32] + (suffix or ".png")


def _upload_public_dir(data: bytes, suffix: str) -> str:
    s = get_settings()
    if not s.lens_public_dir or not s.lens_public_base_url:
        raise ImageHostNotConfigured(
            "lens image upload not configured: CAVH_LENS_UPLOAD=public_dir needs "
            "CAVH_LENS_PUBLIC_DIR and CAVH_LENS_PUBLIC_BASE_URL.")
    root = Path(s.lens_public_dir)
    root.mkdir(parents=True, exist_ok=True)
    name = _name(data, suffix)
    target = root / name
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, target)
    return f"{s.lens_public_base_url.rstrip('/')}/{name}"


_S3_CLIENT = None


def _s3_client():
    global _S3_CLIENT
    if _S3_CLIENT is None:
        try:
            import boto3
        except ImportError as exc:
            raise ImageHostNotConfigured(
                "lens image upload not configured: CAVH_LENS_UPLOAD=s3 needs boto3 "
                "(pip install boto3).") from exc
        s = get_settings()
        _S3_CLIENT = boto3.client("s3", endpoint_url=s.s3_endpoint_url or None,
                                  region_name=s.s3_region or None)
    return _S3_CLIENT


def _upload_s3(data: bytes, suffix: str) -> str:
    s = get_settings()
    if not s.s3_bucket:
        raise ImageHostNotConfigured(
            "lens image upload not configured: CAVH_LENS_UPLOAD=s3 needs CAVH_S3_BUCKET.")
    client = _s3_client()
    key = f"{s.s3_prefix.strip('/')}/{_name(data, suffix)}" if s.s3_prefix else _name(data, suffix)
    client.put_object(Bucket=s.s3_bucket, Key=key, Body=data,
                      ContentType=_MIME.get((suffix or "").lower(), "application/octet-stream"))
    if s.s3_public_base_url:
        return f"{s.s3_public_base_url.rstrip('/')}/{key}"
    return client.generate_presigned_url("get_object", Params={"Bucket": s.s3_bucket, "Key": key},
                                         ExpiresIn=int(s.s3_url_expires_s))


def upload_image_sync(data: bytes, *, suffix: str = ".png") -> str:
    """Store *data* with the configured backend and return a fetchable URL."""
    backend = (get_settings().lens_upload or "none").strip().lower()
    if backend == "s3":
        return _upload_s3(data, suffix)
    if backend == "public_dir":
        return _upload_public_dir(data, suffix)
    if backend in ("", "none"):
        raise ImageHostNotConfigured(
            "lens image upload not configured: lens on a local image or video frame needs "
            "CAVH_LENS_UPLOAD=serpapi, s3 or public_dir (see .env.example); image URLs work without it.")
    raise ImageHostNotConfigured(f"lens image upload not configured: unknown CAVH_LENS_UPLOAD={backend!r}.")


async def upload_image(data: bytes, *, suffix: str = ".png") -> str:
    return await asyncio.to_thread(upload_image_sync, data, suffix=suffix)
