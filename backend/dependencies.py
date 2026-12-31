from __future__ import annotations

from fastapi import Header, Request

from config.settings import Settings
from services.chat_service import ChatService
from services.conversation_service import ConversationService
from services.memory_service import MemoryService
from utilities.errors import ValidationError
from utilities.ids import is_valid_uuid4


def get_user_id(x_user_id: str | None = Header(default=None, alias="X-User-Id")) -> str:
    if not x_user_id or not is_valid_uuid4(x_user_id.strip()):
        raise ValidationError("A valid UUID4 X-User-Id header is required.")
    return x_user_id.strip()


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_conversation_service(request: Request) -> ConversationService:
    return request.app.state.conversation_service


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def get_memory_service(request: Request) -> MemoryService:
    return request.app.state.memory_service
