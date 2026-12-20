"""The contract between this code structure and the shared core.

`app.main`, `app.cli`, `app.worker` and `alembic/env.py` import only from here,
which is what lets the flat / layered / domain-driven layouts share them.
"""

from fastapi import APIRouter
from sqlmodel.ext.asyncio.session import AsyncSession

from app.api.routes.auth import auth_router
from app.api.routes.conversations import conversations_router, messages_router
from app.api.routes.documents import documents_router
from app.api.routes.llm import llm_router
from app.api.routes.users import users_router
from app.api.routes.workspaces import workspaces_router
from app.models.user import User
from app.seed import seed_database
from app.services.user import UserService

api_router = APIRouter()
for router in (
    auth_router,
    users_router,
    llm_router,
    conversations_router,
    messages_router,
    workspaces_router,
    documents_router,
):
    api_router.include_router(router)


async def create_superuser(
    session: AsyncSession, username: str, email: str, password: str
) -> tuple[User, bool]:
    return await UserService(session).create_superuser(username, email, password)


__all__ = ["api_router", "create_superuser", "seed_database"]
