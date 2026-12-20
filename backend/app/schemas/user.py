import uuid
from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field

Username = Annotated[
    str,
    Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$"),
    AfterValidator(str.lower),
]
Password = Annotated[str, Field(min_length=8, max_length=128)]
Email = Annotated[EmailStr, AfterValidator(str.lower)]


class UserCreate(BaseModel):
    username: Username
    email: Email
    password: Password
    full_name: str | None = Field(default=None, max_length=255)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    username: str
    email: str
    full_name: str | None
    is_active: bool
    is_verified: bool
    is_superuser: bool
    created_at: datetime


class UserUpdateMe(BaseModel):
    full_name: str | None = Field(default=None, max_length=255)


class UserAdminUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=255)
    is_active: bool | None = None
    is_verified: bool | None = None
    is_superuser: bool | None = None


class PasswordChange(BaseModel):
    current_password: str
    new_password: Password
