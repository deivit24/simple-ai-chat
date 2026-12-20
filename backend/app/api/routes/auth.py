from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm

from app.core.db import SessionDep
from app.core.rate_limit import RateLimit
from app.core.schemas import Message
from app.schemas.auth import (
    EmailRequest,
    PasswordResetConfirm,
    RefreshRequest,
    TokenPair,
    TokenRequest,
)
from app.schemas.user import UserCreate, UserRead
from app.services.auth import AuthService

auth_router = APIRouter(prefix="/auth", tags=["auth"])


def get_auth_service(session: SessionDep) -> AuthService:
    return AuthService(session)


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


@auth_router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimit("register", limit=10, window=3600))],
)
async def register(data: UserCreate, service: AuthServiceDep) -> UserRead:
    return UserRead.model_validate(await service.register(data))


@auth_router.post(
    "/login",
    response_model=TokenPair,
    dependencies=[Depends(RateLimit("login", limit=10, window=60))],
)
async def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], service: AuthServiceDep
) -> TokenPair:
    """OAuth2 password flow. `username` may be the username or the email address."""
    return await service.login(form.username, form.password)


@auth_router.post(
    "/refresh",
    response_model=TokenPair,
    dependencies=[Depends(RateLimit("refresh", limit=30, window=60))],
)
async def refresh(data: RefreshRequest, service: AuthServiceDep) -> TokenPair:
    return await service.refresh(data.refresh_token)


@auth_router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(data: RefreshRequest, service: AuthServiceDep) -> None:
    await service.logout(data.refresh_token)


@auth_router.post("/verify-email", response_model=UserRead)
async def verify_email(data: TokenRequest, service: AuthServiceDep) -> UserRead:
    return UserRead.model_validate(await service.verify_email(data.token))


@auth_router.post(
    "/resend-verification",
    response_model=Message,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(RateLimit("resend-verification", limit=3, window=600))],
)
async def resend_verification(data: EmailRequest, service: AuthServiceDep) -> Message:
    await service.resend_verification(data.email)
    return Message(detail="If that account needs verification, an email is on its way.")


@auth_router.post(
    "/forgot-password",
    response_model=Message,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(RateLimit("forgot-password", limit=3, window=600))],
)
async def forgot_password(data: EmailRequest, service: AuthServiceDep) -> Message:
    await service.forgot_password(data.email)
    return Message(detail="If that account exists, a reset link is on its way.")


@auth_router.post(
    "/reset-password",
    response_model=Message,
    dependencies=[Depends(RateLimit("reset-password", limit=10, window=600))],
)
async def reset_password(data: PasswordResetConfirm, service: AuthServiceDep) -> Message:
    await service.reset_password(data.token, data.new_password)
    return Message(detail="Password updated. Please log in again.")
