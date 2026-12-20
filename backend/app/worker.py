"""Celery entrypoint: `celery -A app.worker worker`.

Importing `app.wiring` imports every router -> service -> task module, so all
tasks are registered with the Celery app.
"""

import app.core.email
import app.wiring  # noqa: F401
from app.core.celery_app import celery_app

__all__ = ["celery_app"]
