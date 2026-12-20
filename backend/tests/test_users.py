import pytest
from httpx import AsyncClient

from tests.conftest import API, PASSWORD, login

pytestmark = pytest.mark.anyio


async def test_read_and_update_me(client: AsyncClient, user_headers: dict) -> None:
    response = await client.get(f"{API}/users/me", headers=user_headers)
    assert response.status_code == 200
    assert response.json()["username"] == "alice"

    response = await client.patch(
        f"{API}/users/me", json={"full_name": "Alice Liddell"}, headers=user_headers
    )
    assert response.json()["full_name"] == "Alice Liddell"


async def test_me_requires_auth(client: AsyncClient) -> None:
    assert (await client.get(f"{API}/users/me")).status_code == 401


async def test_change_password(client: AsyncClient, user_headers: dict) -> None:
    response = await client.post(
        f"{API}/users/me/password",
        json={"current_password": "wrong-password", "new_password": "new-password-123"},
        headers=user_headers,
    )
    assert response.status_code == 400

    response = await client.post(
        f"{API}/users/me/password",
        json={"current_password": PASSWORD, "new_password": "new-password-123"},
        headers=user_headers,
    )
    assert response.status_code == 204
    await login(client, "alice", "new-password-123")


async def test_only_superusers_manage_users(
    client: AsyncClient, user_headers: dict, admin_headers: dict
) -> None:
    assert (await client.get(f"{API}/users", headers=user_headers)).status_code == 403

    response = await client.get(f"{API}/users", headers=admin_headers)
    assert response.status_code == 200
    assert response.json()["total"] == 2

    alice = next(u for u in response.json()["items"] if u["username"] == "alice")
    response = await client.patch(
        f"{API}/users/{alice['id']}", json={"is_active": False}, headers=admin_headers
    )
    assert response.json()["is_active"] is False
    # Deactivated users are locked out immediately.
    assert (await client.get(f"{API}/users/me", headers=user_headers)).status_code == 401
