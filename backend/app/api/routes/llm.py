from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import CurrentUser, SuperUser
from app.schemas.llm import LLMHealth, ModelList
from app.services.llm import LLMService

llm_router = APIRouter(tags=["llm"])


def get_llm_service() -> LLMService:
    return LLMService()


LLMServiceDep = Annotated[LLMService, Depends(get_llm_service)]


@llm_router.get("/models", response_model=ModelList)
async def list_models(_: CurrentUser, service: LLMServiceDep) -> ModelList:
    """Models the chat model picker may offer."""
    return await service.list_models()


@llm_router.get(
    "/health/llm",
    response_model=LLMHealth,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": LLMHealth}},
)
async def llm_health(_: SuperUser, response: Response, service: LLMServiceDep) -> LLMHealth:
    """One tiny completion and one embedding against the real endpoint. Useful after deploys."""
    health = await service.health()
    if health.status != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return health
