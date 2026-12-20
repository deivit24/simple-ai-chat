import uuid

from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import settings
from app.core.exceptions import BadRequest, NotFound
from app.core.models import utcnow
from app.core.schemas import Page
from app.models.conversation import Conversation, Message, MessageFeedback, MessageRole
from app.models.user import User
from app.models.workspace import WorkspaceRole
from app.repositories.conversation import ConversationRepository
from app.repositories.feedback import FeedbackRepository
from app.repositories.message import MessageRepository
from app.schemas.conversation import (
    ConversationCreate,
    ConversationDetail,
    ConversationRead,
    ConversationUpdate,
    ExportFormat,
    FeedbackCreate,
    FeedbackRead,
    MessageRead,
)
from app.services.export import ExportFile, export_conversation
from app.services.llm import check_model
from app.services.workspace import WorkspaceService

EXPORT_MAX_MESSAGES = 10_000  # how far up one branch an export reads


class ConversationService:
    """Conversations belong to one user: anyone else gets a 404, as if they didn't exist.

    A conversation in a workspace also needs its user to be a member (any role) of it.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)
        self.feedback = FeedbackRepository(session)
        self.workspaces = WorkspaceService(session)

    async def get(self, user: User, conversation_id: uuid.UUID) -> Conversation:
        conversation = await self.conversations.get_for_user(conversation_id, user.id)
        if conversation is None:
            raise NotFound("Conversation not found")
        return conversation

    async def list_page(
        self,
        user: User,
        *,
        archived: bool,
        query: str | None,
        workspace_id: uuid.UUID | None = None,
        limit: int,
        offset: int,
    ) -> Page[ConversationRead]:
        rows, total = await self.conversations.list_page(
            user.id,
            archived=archived,
            query=query,
            workspace_id=workspace_id,
            limit=limit,
            offset=offset,
        )
        items = [ConversationRead.model_validate(c) for c in rows]
        return Page(items=items, total=total, limit=limit, offset=offset)

    async def create(self, user: User, data: ConversationCreate) -> Conversation:
        """A new conversation. In a workspace, the model defaults to the workspace's."""
        default_model = settings.LLM_CHAT_MODEL
        if data.workspace_id:
            access = await self.workspaces.require_role(
                user, data.workspace_id, WorkspaceRole.VIEWER
            )
            default_model = access.workspace.default_model or default_model
        conversation = self.conversations.add(
            Conversation(
                user_id=user.id,
                workspace_id=data.workspace_id,
                model=check_model(data.model or default_model),
                system_prompt=data.system_prompt,
                temperature=data.temperature,
            )
        )
        await self.session.commit()
        return conversation

    async def detail(self, user: User, conversation_id: uuid.UUID) -> ConversationDetail:
        """The conversation and every message of every branch, with your feedback."""
        conversation = await self.get(user, conversation_id)
        messages = await self.messages.list_for_conversation(conversation.id)
        return ConversationDetail(
            **ConversationRead.model_validate(conversation).model_dump(),
            messages=await self._read(user, messages),
        )

    async def _read(self, user: User, messages: list[Message]) -> list[MessageRead]:
        feedback = await self.feedback.for_messages([m.id for m in messages], user.id)
        out = []
        for message in messages:
            read = MessageRead.model_validate(message)
            if (rating := feedback.get(message.id)) is not None:
                read.feedback = FeedbackRead.model_validate(rating)
            out.append(read)
        return out

    async def export(
        self,
        user: User,
        conversation_id: uuid.UUID,
        export_format: ExportFormat,
        leaf_id: uuid.UUID | None = None,
    ) -> ExportFile:
        """One branch, oldest first: the one ending at `leaf_id`, or else the newest one."""
        conversation = await self.get(user, conversation_id)
        if leaf_id is not None:
            leaf = await self.messages.get_in_conversation(conversation.id, leaf_id)
            if leaf is None:
                raise NotFound("Message not found")
        else:
            leaf = await self.messages.latest(conversation.id)
        branch = (
            []
            if leaf is None
            else await self.messages.branch(conversation.id, leaf.id, limit=EXPORT_MAX_MESSAGES)
        )
        messages = [m for m in reversed(branch) if m.content or m.error]
        return export_conversation(
            ConversationRead.model_validate(conversation),
            await self._read(user, messages),
            export_format,
            utcnow(),
        )

    async def _own_reply(self, user: User, message_id: uuid.UUID) -> Message:
        """A reply in one of your conversations; anyone else's is a 404, as if it didn't exist."""
        message = await self.messages.get(message_id)
        if message is None or not await self.conversations.get_for_user(
            message.conversation_id, user.id
        ):
            raise NotFound("Message not found")
        if message.role != MessageRole.ASSISTANT:
            raise BadRequest("Only replies can be rated")
        return message

    async def rate(self, user: User, message_id: uuid.UUID, data: FeedbackCreate) -> FeedbackRead:
        """Set (or change) your rating of a reply."""
        message = await self._own_reply(user, message_id)
        feedback = await self.feedback.get(message.id, user.id)
        if feedback is None:
            feedback = self.feedback.add(
                MessageFeedback(message_id=message.id, user_id=user.id, rating=data.rating)
            )
        feedback.rating = data.rating
        feedback.comment = (data.comment or "").strip() or None
        await self.session.commit()
        return FeedbackRead.model_validate(feedback)

    async def unrate(self, user: User, message_id: uuid.UUID) -> None:
        message = await self._own_reply(user, message_id)
        feedback = await self.feedback.get(message.id, user.id)
        if feedback is not None:
            await self.feedback.delete(feedback)
            await self.session.commit()

    async def update(
        self, user: User, conversation_id: uuid.UUID, data: ConversationUpdate
    ) -> Conversation:
        conversation = await self.get(user, conversation_id)
        changes = data.model_dump(exclude_unset=True)
        if "archived" in changes:
            archived = changes.pop("archived")
            if archived and conversation.archived_at is None:
                conversation.archived_at = utcnow()
            elif archived is False:
                conversation.archived_at = None
        if changes.get("model") is not None:
            check_model(changes["model"])
        if changes.get("workspace_id") is not None:
            await self.workspaces.require_role(user, changes["workspace_id"], WorkspaceRole.VIEWER)
        for name in ("model", "pinned"):  # not nullable: null means "leave as is"
            if name in changes and changes[name] is None:
                del changes[name]
        if "title" in changes and changes["title"] is not None:
            changes["title"] = changes["title"].strip() or None
        for name, value in changes.items():
            setattr(conversation, name, value)
        await self.session.commit()
        return conversation

    async def delete(self, user: User, conversation_id: uuid.UUID) -> None:
        conversation = await self.get(user, conversation_id)
        await self.conversations.delete(conversation)
        await self.session.commit()
