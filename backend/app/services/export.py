"""Conversation export: one branch as Markdown or JSON. Pure functions, no I/O."""

import re
from dataclasses import dataclass
from datetime import datetime

from app.models.conversation import MessageRole, MessageStatus
from app.schemas.conversation import (
    ConversationExport,
    ConversationRead,
    ExportFormat,
    MessageRead,
)

UNTITLED = "Untitled conversation"
_NOT_SLUG = re.compile(r"[^a-z0-9]+")
MEDIA_TYPES = {ExportFormat.MARKDOWN: "text/markdown", ExportFormat.JSON: "application/json"}


@dataclass(frozen=True)
class ExportFile:
    filename: str  # ASCII only, safe in a Content-Disposition header
    media_type: str
    content: str


def export_filename(title: str | None, export_format: ExportFormat) -> str:
    slug = _NOT_SLUG.sub("-", (title or "").lower()).strip("-")[:80].rstrip("-")
    return f"{slug or 'conversation'}.{export_format.value}"


def _source(citation_filename: str, page: int | None) -> str:
    return f"{citation_filename}, p.{page}" if page else citation_filename


def to_markdown(
    conversation: ConversationRead, messages: list[MessageRead], exported_at: datetime
) -> str:
    lines = [
        f"# {conversation.title or UNTITLED}",
        "",
        f"- Model: {conversation.model}",
        f"- Exported: {exported_at.isoformat(timespec='seconds')}",
    ]
    for message in messages:
        if message.role == MessageRole.USER:
            lines += ["", "---", "", "### You", "", message.content]
            continue
        lines += ["", f"### Assistant ({message.model or conversation.model})", ""]
        if message.content:
            lines.append(message.content)
        if message.retrieval_error:
            lines += ["", f"*Answered without the knowledge base: {message.retrieval_error}*"]
        if message.citations:
            lines += ["", "Sources:", ""]
            lines += [f"{c.n}. {_source(c.filename, c.page)}" for c in message.citations]
        if message.status == MessageStatus.CANCELLED:
            lines += ["", "*(stopped)*"]
        elif message.status == MessageStatus.ERROR:
            lines += ["", f"*The reply failed: {message.error or 'unknown error'}*"]
    return "\n".join(lines).strip() + "\n"


def export_conversation(
    conversation: ConversationRead,
    messages: list[MessageRead],
    export_format: ExportFormat,
    exported_at: datetime,
) -> ExportFile:
    if export_format == ExportFormat.JSON:
        body = ConversationExport(
            conversation=conversation, messages=messages, exported_at=exported_at
        )
        content = body.model_dump_json(indent=2) + "\n"
    else:
        content = to_markdown(conversation, messages, exported_at)
    return ExportFile(
        filename=export_filename(conversation.title, export_format),
        media_type=MEDIA_TYPES[export_format],
        content=content,
    )
