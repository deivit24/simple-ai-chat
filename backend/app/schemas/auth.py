from pydantic import BaseModel

from app.schemas.user import Email, Password


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenRequest(BaseModel):
    token: str


class EmailRequest(BaseModel):
    email: Email


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: Password
