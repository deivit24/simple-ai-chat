import uuid

from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.exceptions import BadRequest, NotFound
from app.core.schemas import Page
from app.core.security import hash_password, verify_password
from app.models.user import User
from app.repositories.refresh_token import RefreshTokenRepository
from app.repositories.user import UserRepository
from app.schemas.user import PasswordChange, UserAdminUpdate, UserRead, UserUpdateMe
from app.services.workspace import WorkspaceService


class UserService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.users = UserRepository(session)

    async def update_me(self, user: User, data: UserUpdateMe) -> User:
        for field, value in data.model_dump(exclude_unset=True).items():
            setattr(user, field, value)
        await self.session.commit()
        return user

    async def change_password(self, user: User, data: PasswordChange) -> None:
        if not verify_password(data.current_password, user.hashed_password):
            raise BadRequest("Current password is incorrect")
        user.hashed_password = hash_password(data.new_password)
        await RefreshTokenRepository(self.session).revoke_all_for_user(user.id)
        await self.session.commit()

    async def list_users(self, limit: int, offset: int) -> Page[UserRead]:
        users, total = await self.users.list_page(limit, offset)
        items = [UserRead.model_validate(u) for u in users]
        return Page(items=items, total=total, limit=limit, offset=offset)

    async def get_user(self, user_id: uuid.UUID) -> User:
        user = await self.users.get(user_id)
        if user is None:
            raise NotFound("User not found")
        return user

    async def admin_update(self, user_id: uuid.UUID, data: UserAdminUpdate) -> User:
        user = await self.get_user(user_id)
        for field, value in data.model_dump(exclude_unset=True).items():
            setattr(user, field, value)
        await self.session.commit()
        return user

    async def create_superuser(self, username: str, email: str, password: str) -> tuple[User, bool]:
        """Create a superuser, or promote + reset the password of an existing user."""
        user = await self.users.get_by_username(username) or await self.users.get_by_email(email)
        created = user is None
        if user is None:
            user = self.users.add(
                User(username=username.lower(), email=email.lower(), hashed_password="")
            )
        user.hashed_password = hash_password(password)
        user.is_superuser = True
        user.is_verified = True
        user.is_active = True
        await self.session.commit()
        await WorkspaceService(self.session).ensure_personal(user)
        return user, created
