"""Fixed-window rate limiting backed by Redis.

Usage:
    @router.post("/login", dependencies=[Depends(RateLimit("login", limit=5, window=60))])

`RateLimit` counts per client IP. To count per signed-in user instead, call `check()` with the
user's id from a dependency that knows the current user (see `UserRateLimit` in the API deps).
"""

from fastapi import HTTPException, Request, status

from app.core.config import settings
from app.core.redis import redis_client


class RateLimit:
    def __init__(self, scope: str, limit: int, window: int) -> None:
        self.scope = scope
        self.limit = limit
        self.window = window

    async def __call__(self, request: Request) -> None:
        await self.check(request.client.host if request.client else "unknown")

    async def check(self, identity: str) -> None:
        """Count one request for `identity`; raise 429 once it is over the limit."""
        if not settings.RATE_LIMIT_ENABLED:
            return
        key = f"ratelimit:{self.scope}:{identity}"
        async with redis_client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, self.window, nx=True)
            count, _ = await pipe.execute()
        if count > self.limit:
            retry_after = await redis_client.ttl(key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests, try again later.",
                headers={"Retry-After": str(max(retry_after, 1))},
            )
