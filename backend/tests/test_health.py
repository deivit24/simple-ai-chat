import pytest
from httpx import AsyncClient

from tests.conftest import API

pytestmark = pytest.mark.anyio


async def test_health(client: AsyncClient) -> None:
    response = await client.get(f"{API}/health")
    assert response.json() == {"status": "ok"}
