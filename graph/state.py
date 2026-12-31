from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from langgraph.graph import MessagesState


class MemoryWriterProtocol(Protocol):
    async def list_memories_for_prompt(self, user_id: str, limit: int) -> list[dict[str, str]]: ...

    async def save_extracted_memory(
        self,
        *,
        user_id: str,
        content: str,
        replace_memory_id: str | None = None,
    ) -> Any: ...


class ChatState(MessagesState):
    """Conversation state persisted via checkpointer.

    `retrieved_memories` is transient per-turn context loaded by `load_memory`.
    `user_id` and `model` live in ChatContext (runtime), never in state.
    """

    retrieved_memories: list[str]


@dataclass(frozen=True)
class ChatContext:
    """Immutable per-run runtime context passed via `context=` to astream/ainvoke."""

    user_id: str
    model: str
    memory_writer: MemoryWriterProtocol | None = None
