"""Outgoing email. Always sent from a Celery task, never inside a request."""

import logging
import smtplib
from email.message import EmailMessage

from app.core.celery_app import celery_app
from app.core.config import settings

logger = logging.getLogger(__name__)

# EMAIL_BACKEND=memory collects messages here (used by the test-suite).
outbox: list[EmailMessage] = []


def build_message(to: str, subject: str, body: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = settings.EMAILS_FROM
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)
    return message


def deliver(message: EmailMessage) -> None:
    if settings.EMAIL_BACKEND == "memory":
        outbox.append(message)
        return
    if settings.EMAIL_BACKEND == "console":
        logger.info("Email to %s: %s\n%s", message["To"], message["Subject"], message.get_content())
        return
    smtp_cls = smtplib.SMTP_SSL if settings.SMTP_SSL else smtplib.SMTP
    with smtp_cls(settings.SMTP_HOST, settings.SMTP_PORT, timeout=30) as smtp:
        if settings.SMTP_STARTTLS:
            smtp.starttls()
        if settings.SMTP_USER and settings.SMTP_PASSWORD:
            smtp.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        smtp.send_message(message)


@celery_app.task(
    name="core.send_email",
    autoretry_for=(OSError, smtplib.SMTPException),
    retry_backoff=True,
    max_retries=5,
)
def send_email(to: str, subject: str, body: str) -> None:
    deliver(build_message(to, subject, body))
