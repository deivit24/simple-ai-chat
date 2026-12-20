"""S3-compatible object storage (MinIO locally, AWS S3 in production).

Storage failures are translated into `app.core.exceptions` types, like LLM failures in
`app.core.llm`: a missing object is `NotFound`, an unreachable or failing store is
`ServiceUnavailable`. Callers (and Celery's `autoretry_for`) never need botocore's types.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import IO, Any

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.exceptions import NotFound, ServiceUnavailable

_MISSING = {"404", "NoSuchKey", "NotFound"}
_DELETE_BATCH = 1000  # S3's limit for one DeleteObjects call


def _client(endpoint_url: str | None) -> BaseClient:
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
        region_name=settings.S3_REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


@lru_cache
def s3() -> BaseClient:
    """Client used by the backend itself (talks to http://minio:9000 in Docker)."""
    return _client(settings.S3_ENDPOINT_URL)


@lru_cache
def _public_s3() -> BaseClient:
    """Client used only to sign URLs that browsers can reach (http://localhost:9000)."""
    return _client(settings.S3_PUBLIC_ENDPOINT_URL or settings.S3_ENDPOINT_URL)


@contextmanager
def _translate_errors(key: str) -> Iterator[None]:
    try:
        yield
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in _MISSING:
            raise NotFound(f"Object '{key}' not found") from exc
        raise ServiceUnavailable("Object storage refused the request") from exc
    except BotoCoreError as exc:  # connection errors, timeouts...
        raise ServiceUnavailable("Object storage is unavailable") from exc


def ensure_bucket() -> None:
    try:
        s3().head_bucket(Bucket=settings.S3_BUCKET)
    except ClientError:
        s3().create_bucket(Bucket=settings.S3_BUCKET)


async def upload(key: str, fileobj: IO[bytes], content_type: str) -> None:
    with _translate_errors(key):
        await run_in_threadpool(
            s3().upload_fileobj,
            fileobj,
            settings.S3_BUCKET,
            key,
            ExtraArgs={"ContentType": content_type},
        )


async def download(key: str, fileobj: IO[bytes]) -> None:
    """Stream the object into `fileobj` (e.g. a temporary file), never all in memory."""
    with _translate_errors(key):
        await run_in_threadpool(s3().download_fileobj, settings.S3_BUCKET, key, fileobj)


async def put_text(key: str, text: str, content_type: str = "text/markdown") -> None:
    with _translate_errors(key):
        await run_in_threadpool(
            s3().put_object,
            Bucket=settings.S3_BUCKET,
            Key=key,
            Body=text.encode(),
            ContentType=f"{content_type}; charset=utf-8",
        )


async def get_text(key: str) -> str:
    with _translate_errors(key):
        response = await run_in_threadpool(s3().get_object, Bucket=settings.S3_BUCKET, Key=key)
        body: bytes = await run_in_threadpool(response["Body"].read)
    return body.decode()


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    content_type: str | None
    last_modified: datetime


async def head(key: str) -> ObjectInfo:
    """Size and type of an object. Raises NotFound when it does not exist."""
    with _translate_errors(key):
        meta = await run_in_threadpool(s3().head_object, Bucket=settings.S3_BUCKET, Key=key)
    return ObjectInfo(key, meta["ContentLength"], meta.get("ContentType"), meta["LastModified"])


async def delete(key: str) -> None:
    with _translate_errors(key):
        await run_in_threadpool(s3().delete_object, Bucket=settings.S3_BUCKET, Key=key)


async def delete_many(keys: list[str]) -> None:
    """Delete objects; keys that do not exist are ignored."""
    for start in range(0, len(keys), _DELETE_BATCH):
        batch = keys[start : start + _DELETE_BATCH]
        with _translate_errors(batch[0]):
            await run_in_threadpool(
                s3().delete_objects,
                Bucket=settings.S3_BUCKET,
                Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True},
            )


async def list_objects(prefix: str) -> list[ObjectInfo]:
    """Every object under `prefix`, for cleanup jobs."""

    def _list() -> list[ObjectInfo]:
        pages = (
            s3().get_paginator("list_objects_v2").paginate(Bucket=settings.S3_BUCKET, Prefix=prefix)
        )
        return [
            ObjectInfo(o["Key"], o["Size"], None, o["LastModified"])
            for page in pages
            for o in page.get("Contents", [])
        ]

    with _translate_errors(prefix):
        return await run_in_threadpool(_list)


def presigned_url(key: str, expires_in: int = 3600, *, filename: str | None = None) -> str:
    """A GET link for browsers. With `filename`, the download is saved under that name."""
    params: dict[str, Any] = {"Bucket": settings.S3_BUCKET, "Key": key}
    if filename:
        safe = filename.replace('"', "").replace("\\", "")
        params["ResponseContentDisposition"] = f'inline; filename="{safe}"'
    url: str = _public_s3().generate_presigned_url(
        "get_object", Params=params, ExpiresIn=expires_in
    )
    return url


@dataclass(frozen=True)
class PresignedPost:
    """Browsers send a multipart/form-data POST to `url` with `fields` first, then `file`."""

    url: str
    fields: dict[str, str]


def presigned_post(
    key: str, max_bytes: int, content_type: str, expires_in: int = 3600
) -> PresignedPost:
    """A direct browser upload of one object, limited in size and pinned to one content type.

    The policy is enforced by S3/MinIO itself, so a too-big file never reaches the API.
    """
    post = _public_s3().generate_presigned_post(
        Bucket=settings.S3_BUCKET,
        Key=key,
        Fields={"Content-Type": content_type},
        Conditions=[{"Content-Type": content_type}, ["content-length-range", 1, max_bytes]],
        ExpiresIn=expires_in,
    )
    return PresignedPost(url=post["url"], fields=post["fields"])
