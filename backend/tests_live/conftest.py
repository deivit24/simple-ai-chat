"""Live smoke tests against the real LLM endpoint: `make test-live`.

They make real (tiny) calls through `app.core.llm`, with the same settings as the app, and are
skipped unless LLM_API_BASE is set. `make test` and CI never collect them: pytest's
`testpaths` is `tests` only, and tests/conftest.py points the LLM at an unreachable host.
"""

import pytest

from app.core.config import settings


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if settings.LLM_API_BASE:
        return
    skip = pytest.mark.skip(reason="LLM_API_BASE is not set: nothing to smoke-test")
    for item in items:
        item.add_marker(skip)
