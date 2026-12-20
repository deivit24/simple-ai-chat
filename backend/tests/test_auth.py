import pytest
from httpx import AsyncClient

from app.core.config import settings
from app.core.email import outbox
from tests.conftest import API, PASSWORD, bearer, login, register, token_from_last_email

pytestmark = pytest.mark.anyio


async def test_register_sends_verification_email(client: AsyncClient) -> None:
    user = await register(client, "bob", verify=False)
    assert user["is_verified"] is False
    assert outbox[-1]["To"] == "bob@example.com"
    assert "verify-email?token=" in outbox[-1].get_content()


async def test_login_requires_verified_email(client: AsyncClient) -> None:
    await register(client, "bob", verify=False)
    response = await client.post(
        f"{API}/auth/login", data={"username": "bob", "password": PASSWORD}
    )
    assert response.status_code == 403

    response = await client.post(
        f"{API}/auth/verify-email", json={"token": token_from_last_email()}
    )
    assert response.json()["is_verified"] is True
    await login(client, "bob")


async def test_login_with_email_and_case_insensitive(client: AsyncClient) -> None:
    await register(client, "bob")
    await login(client, "BOB@example.com")


async def test_duplicate_registration_is_rejected(client: AsyncClient) -> None:
    await register(client, "bob")
    response = await client.post(
        f"{API}/auth/register",
        json={"username": "Bob", "email": "other@example.com", "password": PASSWORD},
    )
    assert response.status_code == 409


async def test_wrong_password(client: AsyncClient) -> None:
    await register(client, "bob")
    response = await client.post(f"{API}/auth/login", data={"username": "bob", "password": "nope"})
    assert response.status_code == 401


async def test_invalid_verification_token(client: AsyncClient) -> None:
    response = await client.post(f"{API}/auth/verify-email", json={"token": "garbage"})
    assert response.status_code == 400


async def test_resend_verification(client: AsyncClient) -> None:
    await register(client, "bob", verify=False)
    outbox.clear()
    response = await client.post(
        f"{API}/auth/resend-verification", json={"email": "bob@example.com"}
    )
    assert response.status_code == 202
    assert len(outbox) == 1


async def test_refresh_rotates_and_detects_reuse(client: AsyncClient) -> None:
    await register(client, "bob")
    first = await login(client, "bob")

    response = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]}
    )
    assert response.status_code == 200
    second = response.json()

    # Re-using the rotated token revokes the whole family...
    reused = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]}
    )
    assert reused.status_code == 401
    # ...including the token that was issued legitimately.
    response = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": second["refresh_token"]}
    )
    assert response.status_code == 401


async def test_logout_revokes_refresh_token(client: AsyncClient) -> None:
    await register(client, "bob")
    tokens = await login(client, "bob")
    response = await client.post(
        f"{API}/auth/logout", json={"refresh_token": tokens["refresh_token"]}
    )
    assert response.status_code == 204
    response = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert response.status_code == 401


async def test_password_reset_flow(client: AsyncClient) -> None:
    await register(client, "bob")
    tokens = await login(client, "bob")

    response = await client.post(f"{API}/auth/forgot-password", json={"email": "bob@example.com"})
    assert response.status_code == 202
    reset_token = token_from_last_email()

    new_password = "a-brand-new-password"
    response = await client.post(
        f"{API}/auth/reset-password", json={"token": reset_token, "new_password": new_password}
    )
    assert response.status_code == 200
    await login(client, "bob", new_password)

    # Reset links are single-use, and old sessions are logged out.
    response = await client.post(
        f"{API}/auth/reset-password", json={"token": reset_token, "new_password": "another-one-123"}
    )
    assert response.status_code == 400
    response = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert response.status_code == 401


async def test_forgot_password_does_not_reveal_accounts(client: AsyncClient) -> None:
    response = await client.post(
        f"{API}/auth/forgot-password", json={"email": "nobody@example.com"}
    )
    assert response.status_code == 202
    assert outbox == []


async def test_access_token_cannot_be_used_as_refresh_token(client: AsyncClient) -> None:
    await register(client, "bob")
    tokens = await login(client, "bob")
    response = await client.post(
        f"{API}/auth/refresh", json={"refresh_token": tokens["access_token"]}
    )
    assert response.status_code == 401
    response = await client.get(
        f"{API}/users/me", headers=bearer({"access_token": tokens["refresh_token"]})
    )
    assert response.status_code == 401


async def test_login_is_rate_limited(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    codes = [
        (
            await client.post(f"{API}/auth/login", data={"username": "x", "password": "y"})
        ).status_code
        for _ in range(11)
    ]
    assert codes[:10] == [401] * 10
    assert codes[10] == 429
