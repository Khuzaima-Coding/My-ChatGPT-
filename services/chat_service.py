from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import HumanMessage

from agents.llm_factory import validate_model_id
from config.settings import Settings
from database.conversations_repo import ConversationsRepository
from database.messages_repo import MessagesRepository
from graph.state import ChatContext, MemoryWriterProtocol
from services.conversation_service import DEFAULT_CHAT_TITLE, make_title_from_message
from utilities.errors import (
    AppError,
    ConflictError,
    LLMError,
    NotFoundError,
    is_retryable_llm_error,
    map_groq_error,
)
from utilities.ids import new_id
from utilities.logging import get_logger

logger = get_logger(__name__)


def format_sse(event: str, payload: dict[str, Any]) -> str:
    """Format a Server-Sent Event with JSON-encoded payload so newlines survive."""
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


def _extract_chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        conversations_repo: ConversationsRepository,
        messages_repo: MessagesRepository,
        graph: Any,
        memory_writer: MemoryWriterProtocol | None = None,
    ):
        self.settings = settings
        self.conversations_repo = conversations_repo
        self.messages_repo = messages_repo
        self.graph = graph
        self.memory_writer = memory_writer
        self._active_conversations: set[str] = set()
        self._guard = asyncio.Lock()

    async def _acquire(self, conversation_id: str) -> None:
        async with self._guard:
            if conversation_id in self._active_conversations:
                raise ConflictError("A response is already being generated for this conversation.")
            self._active_conversations.add(conversation_id)

    async def _release(self, conversation_id: str) -> None:
        async with self._guard:
            self._active_conversations.discard(conversation_id)

    async def stream_reply(
        self,
        *,
        user_id: str,
        conversation_id: str,
        message_id: str,
        content: str,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Validate, persist user turn idempotently, stream LLM tokens over SSE, then save assistant turn."""
        chosen_model = validate_model_id(model, self.settings)

        conv = await self.conversations_repo.get_by_id(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        if conv is None:
            raise NotFoundError("Conversation not found.")

        await self._acquire(conversation_id)
        try:
            existing = await self.messages_repo.get_by_id(message_id)
            if existing is not None:
                if existing.conversation_id != conversation_id or existing.role != "user":
                    raise ConflictError("message_id is already used by another message.")
                history = await self.messages_repo.list_by_conversation(conversation_id)
                idx = next((i for i, m in enumerate(history) if m.message_id == message_id), -1)
                if idx != -1 and idx < len(history) - 1:
                    # Already answered: do not insert or regenerate again.
                    existing_reply = next(
                        (m for m in history[idx + 1 :] if m.role == "assistant"),
                        None,
                    )
                    yield format_sse(
                        "done",
                        {
                            "conversation_id": conversation_id,
                            "user_message_id": message_id,
                            "assistant_message_id": existing_reply.message_id if existing_reply else None,
                            "model": chosen_model,
                            "title": conv.title,
                            "duplicate": True,
                        },
                    )
                    return
                # Previous attempt saved user message but failed before assistant completion:
                # allow retry using the same message_id without re-inserting.
                user_text = existing.content
            else:
                await self.messages_repo.create(
                    message_id=message_id,
                    conversation_id=conversation_id,
                    role="user",
                    content=content,
                )
                user_text = content
                # Auto-title a brand new conversation from its first user message.
                count = await self.messages_repo.count_by_conversation(conversation_id)
                if count == 1 and conv.title == DEFAULT_CHAT_TITLE:
                    new_title = make_title_from_message(content)
                    updated = await self.conversations_repo.update_title(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        title=new_title,
                    )
                    if updated is not None:
                        conv = updated
                else:
                    await self.conversations_repo.touch(
                        conversation_id=conversation_id,
                        user_id=user_id,
                    )

            config = {"configurable": {"thread_id": conv.thread_id}}
            context = ChatContext(
                user_id=user_id,
                model=chosen_model,
                memory_writer=self.memory_writer,
            )
            payload = {"messages": [HumanMessage(id=message_id, content=user_text)]}

            max_attempts = max(1, self.settings.llm_max_retries + 1)
            collected_parts: list[str] = []

            for attempt in range(max_attempts):
                emitted_any = False
                try:
                    async for chunk, metadata in self.graph.astream(
                        payload,
                        config=config,
                        context=context,
                        stream_mode="messages",
                    ):
                        # Forward chunks from the llm node only so memory extraction never leaks.
                        if metadata.get("langgraph_node") != "llm":
                            continue
                        token = _extract_chunk_text(chunk)
                        if not token:
                            continue
                        emitted_any = True
                        collected_parts.append(token)
                        yield format_sse("token", {"token": token})
                    break
                except AppError as exc:
                    if not emitted_any and attempt < max_attempts - 1 and is_retryable_llm_error(exc):
                        await asyncio.sleep(min(2**attempt * 0.5, 2.0))
                        continue
                    yield format_sse("error", {"code": exc.code, "message": exc.message})
                    return
                except Exception as exc:
                    mapped: LLMError = map_groq_error(exc)
                    logger.warning(
                        "LLM stream error in conversation %s (attempt %d): %s",
                        conversation_id,
                        attempt + 1,
                        type(exc).__name__,
                    )
                    if not emitted_any and attempt < max_attempts - 1 and is_retryable_llm_error(exc):
                        await asyncio.sleep(min(2**attempt * 0.5, 2.0))
                        continue
                    yield format_sse("error", {"code": mapped.code, "message": mapped.message})
                    return

            full_reply = "".join(collected_parts).strip()
            if not full_reply:
                yield format_sse(
                    "error",
                    {
                        "code": "empty_response",
                        "message": "The model returned an empty response. Please try again.",
                    },
                )
                return

            assistant_message_id = new_id()
            await self.messages_repo.create(
                message_id=assistant_message_id,
                conversation_id=conversation_id,
                role="assistant",
                content=full_reply,
            )
            await self.conversations_repo.touch(
                conversation_id=conversation_id,
                user_id=user_id,
            )
            yield format_sse(
                "done",
                {
                    "conversation_id": conversation_id,
                    "user_message_id": message_id,
                    "assistant_message_id": assistant_message_id,
                    "model": chosen_model,
                    "title": conv.title,
                    "duplicate": False,
                },
            )
        finally:
            await self._release(conversation_id)
