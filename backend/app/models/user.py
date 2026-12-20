from sqlmodel import Field

from app.core.models import Timestamps, UUIDPrimaryKey


class User(UUIDPrimaryKey, Timestamps, table=True):
    __tablename__ = "users"

    username: str = Field(max_length=32, unique=True, index=True)
    email: str = Field(max_length=255, unique=True, index=True)
    full_name: str | None = Field(default=None, max_length=255)
    hashed_password: str
    is_active: bool = True
    is_verified: bool = False
    is_superuser: bool = False
