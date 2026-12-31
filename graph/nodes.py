from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agents.llm_factory import ModelFactory, create_groq_chat_model
from agents.prompts import MEMORY_EXTRACTION_PROMPT, build_system_message
from config.settings import Settings, get_settings
from graph.state import ChatContext, ChatState
from memory.long_term import list_recent_store_memories
from utilities.logging import get_logger

logger = get_logger(__name__)

_SECRET_RE = re.compile(
    r"(gsk_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{12,}|api[_\s-]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|bearer\s+[A-Za-z0-9._-]{12,})",
    re.IGNORECASE,
)


class ExtractedMemory(BaseModel):
    content: str = Field(..., description="Short, standalone durable fact or preference about the user.")
    replace_memory_id: str | None = Field(
        default=None,
        description="Existing memory id to update if this supersedes or refines it; otherwise null.",
    )


class MemoryExtractionResult(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)


def _contains_secret(text: str) -> bool:
    return bool(_SECRET_RE.search(text))


def _latest_human_message(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            content = msg.content
            return content if isinstance(content, str) else str(content)
    return ""


def make_nodes(
    *,
    settings: Settings | None = None,
    model_factory: ModelFactory | None = None,
):
    cfg = settings or get_settings()
    factory = model_factory or (
        lambda *, model, streaming=True, temperature=0.7: create_groq_chat_model(
            model=model,
            settings=cfg,
            streaming=streaming,
            temperature=temperature,
        )
    )

    async def load_memory(state: ChatState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
        """Load the user's most recent long-term memories from Store into prompt state."""
        user_id = runtime.context.user_id
        memories: list[str] = []
        try:
            if runtime.store is not None:
                records = await list_recent_store_memories(
                    runtime.store,
                    user_id=user_id,
                    limit=cfg.max_memories_in_prompt,
                )
                memories = [r["content"] for r in records if r["content"]]
        except Exception as exc:
            logger.warning("Failed to load memories for user %s: %s", user_id, type(exc).__name__)
        return {"retrieved_memories": memories}

    async def llm(state: ChatState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
        """Call the selected model with system prompt, memories, and trimmed history."""
        chat_model = factory(
            model=runtime.context.model,
            streaming=True,
            temperature=0.7,
        )
        trimmed_history = trim_messages(
            state["messages"],
            max_tokens=cfg.max_history_messages,
            token_counter=len,
            strategy="last",
            allow_partial=False,
        )
        system_prompt = build_system_message(state.get("retrieved_memories") or [])
        prompt_messages: list[BaseMessage] = [SystemMessage(content=system_prompt), *trimmed_history]
        response = await chat_model.ainvoke(prompt_messages)
        return {"messages": [response]}

    async def save_memory(state: ChatState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
        """Extract durable non-secret facts from the latest user message. Never fails the reply."""
        writer = runtime.context.memory_writer
        if writer is None:
            return {}

        latest_text = _latest_human_message(state.get("messages") or []).strip()
        if not latest_text or _contains_secret(latest_text):
            return {}

        try:
            existing: list[dict[str, str]] = []
            if runtime.store is not None:
                existing = await list_recent_store_memories(
                    runtime.store,
                    user_id=runtime.context.user_id,
                    limit=30,
                )
            existing_block = (
                "\n".join(f"- id={r['memory_id']}: {r['content']}" for r in existing)
                if existing
                else "(none)"
            )

            extractor_llm = factory(
                model=runtime.context.model,
                streaming=False,
                temperature=0.0,
            )
            if not hasattr(extractor_llm, "with_structured_output"):
                return {}

            structured_llm = extractor_llm.with_structured_output(MemoryExtractionResult)
            result = await structured_llm.ainvoke(
                [
                    SystemMessage(content=MEMORY_EXTRACTION_PROMPT),
                    HumanMessage(
                        content=(
                            f"Existing memories:\n{existing_block}\n\n"
                            f"Latest user message:\n{latest_text}"
                        )
                    ),
                ]
            )
            if not isinstance(result, MemoryExtractionResult):
                return {}

            valid_existing_ids = {r["memory_id"] for r in existing}
            for item in result.memories:
                content = item.content.strip()
                if not content or _contains_secret(content):
                    continue
                replace_id = (
                    item.replace_memory_id
                    if item.replace_memory_id in valid_existing_ids
                    else None
                )
                await writer.save_extracted_memory(
                    user_id=runtime.context.user_id,
                    content=content,
                    replace_memory_id=replace_id,
                )
        except Exception as exc:
            logger.warning(
                "Memory extraction skipped due to error: %s",
                type(exc).__name__,
            )
        return {}

    return load_memory, llm, save_memory
