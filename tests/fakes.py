from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda

from graph.nodes import ExtractedMemory, MemoryExtractionResult


def parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if ev and data_lines:
            events.append((ev, json.loads("\n".join(data_lines))))
    return events


class FakeChatModel(BaseChatModel):
    """Deterministic fake chat model so tests require no Groq API key."""

    model_name: str = "fake-chat-model"
    fail_with: Exception | None = None
    fail_extraction: bool = False
    _call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _build_reply(self, messages: list[BaseMessage]) -> str:
        sys_parts = [str(m.content) for m in messages if isinstance(m, SystemMessage)]
        sys_text = "\n".join(sys_parts)
        human_msgs = [str(m.content) for m in messages if isinstance(m, HumanMessage)]

        memories_section = ""
        if "Known facts and preferences about this user:" in sys_text:
            memories_section = sys_text.split("Known facts and preferences about this user:", 1)[1].strip()

        reply_lines = [
            f"Turns:{len(human_msgs)}",
            f"History:{' | '.join(human_msgs)}",
        ]
        if memories_section:
            reply_lines.append(f"Memories:{memories_section}")
        return "\n".join(reply_lines)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("Use async methods in tests.")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail_with is not None:
            raise self.fail_with
        text = self._build_reply(messages)
        if run_manager:
            mid = len(text) // 2
            await run_manager.on_llm_new_token(text[:mid])
            await run_manager.on_llm_new_token(text[mid:])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail_with is not None:
            raise self.fail_with
        text = self._build_reply(messages)
        mid = len(text) // 2
        for piece in (text[:mid], text[mid:]):
            if run_manager:
                await run_manager.on_llm_new_token(piece)
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def with_structured_output(self, schema, **kwargs):
        fail = self.fail_extraction

        async def _extract(messages: list[BaseMessage]):
            if fail:
                raise RuntimeError("extraction exploded")
            combined = str(messages[-1].content) if messages else ""
            marker = "Latest user message:"
            latest = combined.split(marker, 1)[1].strip() if marker in combined else combined
            extracted: list[ExtractedMemory] = []

            m_like = re.search(r"remember that (.+)", latest, re.IGNORECASE)
            if m_like:
                fact = m_like.group(1).strip().rstrip(".")
                extracted.append(ExtractedMemory(content=fact))

            return MemoryExtractionResult(memories=extracted)

        return RunnableLambda(_extract)
