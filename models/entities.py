from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class User:
    user_id: str
    created_at: str


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    user_id: str
    thread_id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Message:
    message_id: str
    conversation_id: str
    role: MessageRole
    content: str
    created_at: str


@dataclass(frozen=True)
class Memory:
    memory_id: str
    user_id: str
    memory_content: str
    created_at: str
    updated_at: str
