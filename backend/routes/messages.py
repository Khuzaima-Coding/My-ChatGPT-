from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.dependencies import get_chat_service, get_user_id
from schemas.messages import SendMessageRequest
from services.chat_service import ChatService

router = APIRouter(prefix="/conversations", tags=["messages"])


@router.post("/{conversation_id}/messages")
async def send_message(
    conversation_id: str,
    body: SendMessageRequest,
    user_id: str = Depends(get_user_id),
    service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    # Run initial validation/ownership/lock checks before opening the SSE stream
    # so 400/404/409 return proper HTTP status codes.
    stream = service.stream_reply(
        user_id=user_id,
        conversation_id=conversation_id,
        message_id=body.message_id,
        content=body.content,
        model=body.model,
    )
    first_event = await anext(stream)

    async def event_generator():
        yield first_event
        async for chunk in stream:
            yield chunk

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
