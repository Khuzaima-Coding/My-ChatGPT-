from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from backend.dependencies import get_conversation_service, get_user_id
from schemas.conversations import (
    ConversationDetailResponse,
    ConversationSummaryResponse,
    CreateConversationRequest,
    MessageResponse,
    RenameConversationRequest,
)
from services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationSummaryResponse, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    body: CreateConversationRequest | None = None,
    user_id: str = Depends(get_user_id),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummaryResponse:
    conv = await service.create_conversation(
        user_id=user_id,
        title=body.title if body else None,
    )
    return ConversationSummaryResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("", response_model=list[ConversationSummaryResponse])
async def list_conversations(
    user_id: str = Depends(get_user_id),
    service: ConversationService = Depends(get_conversation_service),
) -> list[ConversationSummaryResponse]:
    convs = await service.list_conversations(user_id=user_id)
    return [
        ConversationSummaryResponse(
            conversation_id=c.conversation_id,
            title=c.title,
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
    ]


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    conv, messages = await service.get_conversation(
        user_id=user_id,
        conversation_id=conversation_id,
    )
    return ConversationDetailResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[
            MessageResponse(
                message_id=m.message_id,
                conversation_id=m.conversation_id,
                role=m.role,
                content=m.content,
                created_at=m.created_at,
            )
            for m in messages
        ],
    )


@router.patch("/{conversation_id}", response_model=ConversationSummaryResponse)
async def rename_conversation(
    conversation_id: str,
    body: RenameConversationRequest,
    user_id: str = Depends(get_user_id),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummaryResponse:
    conv = await service.rename_conversation(
        user_id=user_id,
        conversation_id=conversation_id,
        title=body.title,
    )
    return ConversationSummaryResponse(
        conversation_id=conv.conversation_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
    service: ConversationService = Depends(get_conversation_service),
) -> Response:
    await service.delete_conversation(
        user_id=user_id,
        conversation_id=conversation_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
