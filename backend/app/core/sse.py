"""Server-sent events: the wire format and a response that always finishes its stream.

Usage:
    async def events() -> AsyncIterator[str]:
        yield sse_event("delta", {"text": "Hi"})

    return EventStreamResponse(events())
"""

import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Send

# no-cache: never store a live stream. X-Accel-Buffering: stops nginx from buffering it.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def sse_event(event: str, data: Any) -> str:
    """One event in the text/event-stream format. `data` is sent as compact JSON."""
    payload = json.dumps(data, separators=(",", ":"), default=str)
    return f"event: {event}\ndata: {payload}\n\n"


class EventStreamResponse(StreamingResponse):
    """A text/event-stream response that closes its generator however the stream ends.

    When the client goes away, Starlette either cancels the stream or gets an OSError from
    `send`. In the second case the generator is left suspended at a `yield` and its `finally`
    would only run whenever it is garbage collected. Closing it here runs that cleanup now,
    shielded from the cancellation, so a generator can rely on `finally` to save its state.
    """

    media_type = "text/event-stream"

    def __init__(self, content: AsyncIterator[str], status_code: int = 200) -> None:
        super().__init__(content, status_code=status_code, headers=SSE_HEADERS)
        self._events = content

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self._events, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    await aclose()
