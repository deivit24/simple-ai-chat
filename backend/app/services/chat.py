import dataclasses
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Any

import anyio
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core import llm
from app.core.db import SessionLocal
from app.core.exceptions import (
    AppError,
    BadGateway,
    BadRequest,
    NotFound,
    PayloadTooLarge,
    ServiceUnavailable,
    TooManyRequests,
)
from app.core.models import utcnow
from app.core.redis import redis_client
from app.core.sse import sse_event
from app.models.conversation import Conversation, Message, MessageRole, MessageStatus
from app.models.user import User
from app.models.workspace import WorkspaceRole
from app.repositories.message import MessageRepository
from app.schemas.chat import MessageCreate, RegenerateRequest
from app.schemas.conversation import Citation
from app.services.conversation import ConversationService
from app.services.llm import check_model
from app.services.prompt import Prompt, build_prompt, join_prompts
from app.services.retrieval import (
    RetrievedChunk,
    has_ready_documents,
    retrieve,
    search_query,
)
from app.services.workspace import WorkspaceService
from app.tasks.chat import generate_title, summarize_conversation

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 200  # messages of the branch read for the prompt; the token budget trims further
STOP_CHECK_EVERY = 5  # chunks between checks for a stop request or a gone client
STOP_KEY_SECONDS = 600
# A summary covers all but the newest turns, so the prompts after it have room again instead
# of overflowing (and summarizing) on every message.
SUMMARY_KEEP_MESSAGES = 6
SUMMARY_QUEUE_SECONDS = 120  # one summary job per conversation at a time

# The `code` of an `error` event, so the client can react without parsing messages.
ERROR_CODES: tuple[tuple[type[AppError], str], ...] = (
    (PayloadTooLarge, "context_window"),
    (TooManyRequests, "rate_limited"),
    (BadRequest, "bad_request"),
    (ServiceUnavailable, "unavailable"),
    (BadGateway, "provider_error"),
)

type DisconnectCheck = Callable[[], Awaitable[bool]]


def stop_key(message_id: uuid.UUID) -> str:
    """Redis key that asks the stream writing `message_id` to stop (works across replicas)."""
    return f"stop:{message_id}"


def summary_key(conversation_id: uuid.UUID) -> str:
    """Redis key held while a summary of the conversation is queued."""
    return f"summarize:{conversation_id}"


def error_code(exc: AppError) -> str:
    return next((code for kind, code in ERROR_CODES if isinstance(exc, kind)), "provider_error")


def citations(context: tuple[RetrievedChunk, ...]) -> list[dict[str, Any]]:
    """The passages of a prompt as saved on the reply and sent in the `retrieval` event."""
    return [
        Citation(
            n=n,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            score=round(chunk.score, 6),
        ).model_dump(mode="json")
        for n, chunk in enumerate(context, start=1)
    ]


@dataclass(frozen=True)
class History:
    """The branch a reply continues, as the model will see it."""

    messages: list[llm.ChatMessage]  # oldest first
    ids: tuple[uuid.UUID, ...]  # the message behind each of `messages`
    summary: str | None = None  # stands for the branch's messages before `messages`


@dataclass(frozen=True)
class _Plan:
    """What a reply needs to know before it is created."""

    model: str
    system_prompt: str | None
    search_workspace_id: uuid.UUID | None


class ChatService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.conversations = ConversationService(session)
        self.messages = MessageRepository(session)

    async def send(
        self, user: User, conversation_id: uuid.UUID, data: MessageCreate
    ) -> "ChatStream":
        """Commit the question and an empty `streaming` reply, and return the stream to run.

        Everything that can fail cleanly (404, unknown model, too long) fails here, as a normal
        HTTP error, before any event is sent. The stream itself never uses this session.

        The question follows `data.parent_id` (an earlier reply: an edit makes a new branch),
        or by default the newest message. The history is that branch, read up from there.
        """
        conversation = await self.conversations.get(user, conversation_id)
        parent = await self._parent(conversation.id, data)
        plan = await self._prepare(user, conversation, data.content, data.model, data.use_kb)
        history = await self._history(conversation, parent.id if parent else None)
        question = self.messages.add(
            Message(
                conversation_id=conversation.id,
                parent_id=parent.id if parent else None,
                role=MessageRole.USER,
                content=data.content,
            )
        )
        return await self._open(user, conversation, question, plan, history)

    async def regenerate(
        self,
        user: User,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        data: RegenerateRequest,
    ) -> "ChatStream":
        """Answer a question again: the new reply is a sibling of the old one.

        `message_id` is the reply to replace, or a question (when its reply failed or is
        missing). The history is the branch above the question.
        """
        conversation = await self.conversations.get(user, conversation_id)
        target = await self.messages.get_in_conversation(conversation.id, message_id)
        if target is None:
            raise NotFound("Message not found")
        question: Message | None = target
        if target.role != MessageRole.USER and target.parent_id is not None:
            question = await self.messages.get_in_conversation(conversation.id, target.parent_id)
        if question is None or question.role != MessageRole.USER:
            raise BadRequest("Only the reply to a question can be regenerated")
        plan = await self._prepare(user, conversation, question.content, data.model, data.use_kb)
        history = await self._history(conversation, question.parent_id)
        return await self._open(user, conversation, question, plan, history)

    async def _parent(self, conversation_id: uuid.UUID, data: MessageCreate) -> Message | None:
        if "parent_id" not in data.model_fields_set:
            return await self.messages.latest(conversation_id)
        if data.parent_id is None:
            return None  # a new first message
        parent = await self.messages.get_in_conversation(conversation_id, data.parent_id)
        if parent is None:
            raise NotFound("Message not found")
        if parent.role != MessageRole.ASSISTANT:
            raise BadRequest("A message can only follow a reply")
        return parent

    async def _prepare(
        self,
        user: User,
        conversation: Conversation,
        question: str,
        model: str | None,
        use_kb: bool,
    ) -> _Plan:
        """Membership, model and the 413 check. The knowledge base is searched when the
        conversation has a workspace, `use_kb` is set and the workspace has a ready document;
        the search itself runs in the stream."""
        workspace_prompt = None
        search_workspace_id = None
        if conversation.workspace_id:
            # Checked on every message: someone removed from the workspace loses access now.
            access = await WorkspaceService(self.session).require_role(
                user, conversation.workspace_id, WorkspaceRole.VIEWER
            )
            workspace_prompt = access.workspace.system_prompt
            if use_kb and await has_ready_documents(self.session, conversation.workspace_id):
                search_workspace_id = conversation.workspace_id
        chosen = check_model(model) if model else conversation.model
        system_prompt = join_prompts(workspace_prompt, conversation.system_prompt)
        # Raises the 413 now if the question alone doesn't fit. Context and history only use
        # what is left, so the prompt the stream builds later always fits.
        build_prompt(
            question=question,
            history=[],
            model=chosen,
            system_prompt=system_prompt,
            context=[] if search_workspace_id else None,
        )
        return _Plan(chosen, system_prompt, search_workspace_id)

    async def _history(self, conversation: Conversation, leaf_id: uuid.UUID | None) -> History:
        """The branch ending at `leaf_id`, cut where the conversation's summary takes over
        (only when the summarized message is on this branch)."""
        if leaf_id is None:
            return History(messages=[], ids=())
        upto = conversation.summary_upto_message_id
        branch = await self.messages.branch(
            conversation.id, leaf_id, limit=HISTORY_LIMIT, stop_at=upto
        )
        summary = None
        if upto is not None and branch and branch[-1].id == upto:
            summary, branch = conversation.summary, branch[:-1]
        turns = [m for m in reversed(branch) if m.in_history]
        return History(
            messages=[{"role": m.role, "content": m.content} for m in turns],
            ids=tuple(m.id for m in turns),
            summary=summary,
        )

    async def _open(
        self,
        user: User,
        conversation: Conversation,
        question: Message,
        plan: _Plan,
        history: History,
    ) -> "ChatStream":
        now = utcnow()
        reply = self.messages.add(
            Message(
                conversation_id=conversation.id,
                parent_id=question.id,
                role=MessageRole.ASSISTANT,
                status=MessageStatus.STREAMING,
                model=plan.model,
                # Strictly after the question, so ordering by created_at never swaps them.
                created_at=max(now, question.created_at + timedelta(microseconds=1)),
            )
        )
        conversation.model = plan.model  # the picker's choice sticks for the next message
        conversation.last_message_at = now
        await self.session.commit()
        params: dict[str, Any] = {}
        if conversation.temperature is not None:
            params["temperature"] = conversation.temperature
        return ChatStream(
            conversation_id=conversation.id,
            user_message_id=question.id,
            parent_id=question.parent_id,
            assistant_message_id=reply.id,
            user_id=str(user.id),
            model=plan.model,
            question=question.content,
            history=history,
            system_prompt=plan.system_prompt,
            search_workspace_id=plan.search_workspace_id,
            params=params,
            needs_title=conversation.title is None,
        )

    async def request_stop(
        self, user: User, conversation_id: uuid.UUID, message_id: uuid.UUID
    ) -> None:
        conversation = await self.conversations.get(user, conversation_id)
        message = await self.messages.get_in_conversation(conversation.id, message_id)
        if message is None:
            raise NotFound("Message not found")
        if message.status == MessageStatus.STREAMING:
            await redis_client.set(stop_key(message.id), "1", ex=STOP_KEY_SECONDS)


@dataclass
class _Reply:
    """What a stream has produced so far. Anything that doesn't finish counts as cancelled."""

    parts: list[str] = dataclasses.field(default_factory=list)
    status: MessageStatus = MessageStatus.CANCELLED
    usage: llm.Usage | None = None
    error: str | None = None
    error_code: str | None = None
    prompt_tokens: int = 0
    citations: list[dict[str, Any]] | None = None  # None: no retrieval ran
    retrieval_error: str | None = None  # answered without the knowledge base, and why
    started: float = dataclasses.field(default_factory=time.perf_counter)

    @property
    def content(self) -> str:
        return "".join(self.parts)

    def fail(self, code: str, message: str) -> None:
        self.status, self.error_code, self.error = MessageStatus.ERROR, code, message


@dataclass(frozen=True)
class ChatStream:
    """One assistant reply, streamed as server-sent events and saved when it ends."""

    conversation_id: uuid.UUID
    user_message_id: uuid.UUID
    parent_id: uuid.UUID | None  # the question's parent
    assistant_message_id: uuid.UUID
    user_id: str
    model: str
    question: str
    history: History
    system_prompt: str | None
    search_workspace_id: uuid.UUID | None  # the knowledge base to search, if any
    params: dict[str, Any]
    needs_title: bool

    async def events(self, is_disconnected: DisconnectCheck) -> AsyncGenerator[str]:
        """message.created, retrieval (with a knowledge base), delta*, then usage + done, or
        error.

        The reply is saved in `finally`, so a stop, a provider error, a disconnect (the stream
        is cancelled or closed) and a normal finish all leave the message in a final state.
        """
        yield sse_event(
            "message.created",
            {
                "user_message_id": self.user_message_id,
                "assistant_message_id": self.assistant_message_id,
                "parent_id": self.parent_id,
            },
        )
        reply = _Reply()
        try:
            context: list[RetrievedChunk] | None = None
            unavailable: str | None = None
            query = self.question
            if self.search_workspace_id is not None:
                query = await search_query(
                    self.question, self.history.messages, user_id=self.user_id
                )
                context, unavailable = await self._retrieve(self.search_workspace_id, query)
            prompt = await self._prompt(context, unavailable is not None)
            reply.prompt_tokens = prompt.prompt_tokens
            if self.search_workspace_id is not None:
                if unavailable is None:
                    reply.citations = citations(prompt.context)
                    yield sse_event(
                        "retrieval", {"status": "ok", "citations": reply.citations, "query": query}
                    )
                else:
                    reply.retrieval_error = unavailable
                    yield sse_event(
                        "retrieval",
                        {
                            "status": "unavailable",
                            "citations": [],
                            "message": unavailable,
                            "query": query,
                        },
                    )
            async with aclosing(self._generate(prompt, reply, is_disconnected)) as texts:
                async for text in texts:
                    yield sse_event("delta", {"text": text})
        except AppError as exc:
            reply.fail(error_code(exc), exc.detail)
        except Exception:
            logger.exception("Chat stream for message %s failed", self.assistant_message_id)
            reply.fail("internal", "Something went wrong while writing the reply")
        finally:
            with anyio.CancelScope(shield=True):
                usage = await self._save(reply)
        if reply.status == MessageStatus.ERROR:
            yield sse_event("error", {"message": reply.error, "code": reply.error_code})
            return
        yield sse_event(
            "usage",
            {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cost_usd": usage.cost_usd,
            },
        )
        yield sse_event("done", {"status": reply.status})

    async def _retrieve(
        self, workspace_id: uuid.UUID, query: str
    ) -> tuple[list[RetrievedChunk] | None, str | None]:
        """(passages, None), or (None, why) when the knowledge base can't be searched.

        A failed search never fails the message: the reply is written without context, and
        the `retrieval` event and the system prompt say so. The usual cause is the embedding
        model being unreachable; a chat model that is down too fails at the next step anyway.
        """
        try:
            async with SessionLocal() as session:
                chunks = await retrieve(session, workspace_id, query, user_id=self.user_id)
        except AppError as exc:
            logger.warning(
                "Retrieval for message %s failed: %s", self.assistant_message_id, exc.detail
            )
            return None, f"The knowledge base could not be searched: {exc.detail}"
        except Exception:
            logger.exception("Retrieval for message %s failed", self.assistant_message_id)
            return None, "The knowledge base could not be searched"
        return chunks, None

    async def _prompt(self, context: list[RetrievedChunk] | None, unavailable: bool) -> Prompt:
        prompt = build_prompt(
            question=self.question,
            history=self.history.messages,
            model=self.model,
            system_prompt=self.system_prompt,
            context=context,
            context_unavailable=unavailable,
            summary=self.history.summary,
        )
        if prompt.dropped:
            logger.info(
                "Conversation %s: %s older messages left out of the prompt",
                self.conversation_id,
                prompt.dropped,
            )
            await self._queue_summary(prompt.dropped)
        return prompt

    async def _queue_summary(self, dropped: int) -> None:
        """Summarize the history that overflowed (and a little more), once at a time.

        The prompt is already built without those messages, so this only helps the next ones;
        a failure here is logged and never reaches the chat.
        """
        ids = self.history.ids
        cut = max(dropped, len(ids) - SUMMARY_KEEP_MESSAGES)
        if cut <= 0:
            return
        try:
            key = summary_key(self.conversation_id)
            if await redis_client.set(key, "1", nx=True, ex=SUMMARY_QUEUE_SECONDS):
                summarize_conversation.delay(str(self.conversation_id), str(ids[cut - 1]))
        except Exception:
            logger.exception("Could not queue a summary for %s", self.conversation_id)

    async def _generate(
        self, prompt: Prompt, reply: _Reply, is_disconnected: DisconnectCheck
    ) -> AsyncGenerator[str]:
        chunks = llm.stream_chat(
            prompt.messages, model=self.model, user_id=self.user_id, **self.params
        )
        async with aclosing(chunks):  # stopping early must close the provider's HTTP stream
            index = 0
            async for chunk in chunks:
                if usage := llm.chunk_usage(chunk, model=self.model):
                    reply.usage = usage
                if text := llm.chunk_text(chunk):
                    reply.parts.append(text)
                    yield text
                index += 1
                if index % STOP_CHECK_EVERY == 0 and await self._should_stop(is_disconnected):
                    return  # reply.status stays CANCELLED
        reply.status = MessageStatus.COMPLETE

    async def _should_stop(self, is_disconnected: DisconnectCheck) -> bool:
        if await is_disconnected():
            return True
        return bool(await redis_client.exists(stop_key(self.assistant_message_id)))

    def _final_usage(self, reply: _Reply) -> llm.Usage:
        """The provider's usage, or an estimate when it sent none (e.g. the stream was cut)."""
        if reply.usage is not None:
            return reply.usage
        content = reply.content
        completion_tokens = (
            llm.count_tokens([{"role": "assistant", "content": content}], model=self.model)
            if content
            else 0
        )
        prompt_tokens = reply.prompt_tokens
        cost = llm.token_cost(prompt_tokens, completion_tokens, model=self.model)
        return llm.Usage(prompt_tokens, completion_tokens, cost)

    async def _save(self, reply: _Reply) -> llm.Usage:
        """Write the final reply in a short session of its own, then queue the title."""
        usage = self._final_usage(reply)
        try:
            async with SessionLocal() as session:
                message = await MessageRepository(session).get(self.assistant_message_id)
                if message is not None:  # None: the conversation was deleted meanwhile
                    message.content = reply.content
                    message.status = reply.status
                    message.error = reply.error
                    message.citations = reply.citations
                    message.retrieval_error = reply.retrieval_error
                    message.prompt_tokens = usage.prompt_tokens
                    message.completion_tokens = usage.completion_tokens
                    message.cost_usd = (
                        None if usage.cost_usd is None else Decimal(str(round(usage.cost_usd, 6)))
                    )
                    message.latency_ms = round((time.perf_counter() - reply.started) * 1000)
                    await session.commit()
            await redis_client.delete(stop_key(self.assistant_message_id))
        except Exception:
            # Left `streaming`: the chat.purge_orphan_streams job marks it failed later.
            logger.exception("Could not save message %s", self.assistant_message_id)
            return usage
        if reply.status == MessageStatus.COMPLETE and self.needs_title:
            try:
                generate_title.delay(str(self.conversation_id))
            except Exception:  # a missing title must never break a chat
                logger.exception("Could not queue a title for %s", self.conversation_id)
        return usage
