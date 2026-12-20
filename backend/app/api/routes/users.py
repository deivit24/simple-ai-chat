import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.deps import CurrentUser, SuperUser
from app.core.db import SessionDep
from app.core.pagination import PaginationDep
from app.core.schemas import Page
from app.schemas.user import PasswordChange, UserAdminUpdate, UserRead, UserUpdateMe
from app.services.user import UserService

users_router = APIRouter(prefix="/users", tags=["users"])


def get_user_service(session: SessionDep) -> UserService:
    return UserService(session)


UserServiceDep = Annotated[UserService, Depends(get_user_service)]


@users_router.get("/me", response_model=UserRead)
async def read_me(user: CurrentUser) -> UserRead:
    return UserRead.model_validate(user)


@users_router.patch("/me", response_model=UserRead)
async def update_me(data: UserUpdateMe, user: CurrentUser, service: UserServiceDep) -> UserRead:
    return UserRead.model_validate(await service.update_me(user, data))


@users_router.post("/me/password", status_code=status.HTTP_204_NO_CONTENT)
async def change_password(data: PasswordChange, user: CurrentUser, service: UserServiceDep) -> None:
    await service.change_password(user, data)


@users_router.get("", response_model=Page[UserRead])
async def list_users(_: SuperUser, page: PaginationDep, service: UserServiceDep) -> Page[UserRead]:
    return await service.list_users(page.limit, page.offset)


@users_router.get("/{user_id}", response_model=UserRead)
async def get_user(user_id: uuid.UUID, _: SuperUser, service: UserServiceDep) -> UserRead:
    return UserRead.model_validate(await service.get_user(user_id))


@users_router.patch("/{user_id}", response_model=UserRead)
async def update_user(
    user_id: uuid.UUID, data: UserAdminUpdate, _: SuperUser, service: UserServiceDep
) -> UserRead:
    return UserRead.model_validate(await service.admin_update(user_id, data))
