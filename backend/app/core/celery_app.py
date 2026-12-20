"""Celery application. Task modules are imported by `app.worker`."""

from celery import Celery
from celery.schedules import crontab

from app.core.config import settings

celery_app = Celery(
    "app",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    # In tests, run tasks inline so their effects can be asserted.
    task_always_eager=settings.ENVIRONMENT == "test",
    task_eager_propagates=True,
    # Workers pick queues with -Q: `default,llm` for the main worker and `ingest` for
    # worker-ingest (see compose files). Exact names win over patterns, so the chat cleanup
    # job stays off the LLM queue.
    task_routes={
        "chat.purge_orphan_streams": {"queue": "default"},
        "documents.*": {"queue": "ingest"},
        "chat.*": {"queue": "llm"},
        "*": {"queue": "default"},
    },
    task_default_queue="default",
    beat_schedule={
        "purge-expired-refresh-tokens": {
            "task": "auth.purge_expired_refresh_tokens",
            "schedule": crontab(hour=3, minute=0),
        },
        "purge-orphan-streams": {
            "task": "chat.purge_orphan_streams",
            "schedule": crontab(minute="*/5"),
        },
        "reap-stuck-documents": {
            "task": "documents.reap_stuck",
            "schedule": crontab(minute="*/10"),
        },
        "purge-deleted-documents": {
            "task": "documents.purge_deleted",
            "schedule": crontab(hour=4, minute=0),
        },
    },
)
