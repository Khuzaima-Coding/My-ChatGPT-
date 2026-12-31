from __future__ import annotations

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from database.conversations_repo import ConversationsRepository
from database.messages_repo import MessagesRepository
from database.users_repo import UsersRepository
from memory.checkpointer import delete_thread_checkpoints
from models.entities import Conversation, Message
from utilities.errors import NotFoundError
from utilities.ids import new_id


DEFAULT_CHAT_TITLE = "New chat"


def make_title_from_message(content: str, max_len: int = 56) -> str:
    single_line = " ".join(content.split())
    if not single_line:
        return DEFAULT_CHAT_TITLE
    if len(single_line) <= max_len:
        return single_line
    return single_line[: max_len - 1].rstrip() + "…"


class ConversationService:
    def __init__(
        self,
        *,
        users_repo: UsersRepository,
        conversations_repo: ConversationsRepository,
        messages_repo: MessagesRepository,
        checkpointer: AsyncSqliteSaver,
    ):
        self.users_repo = users_repo
        self.conversations_repo = conversations_repo
        self.messages_repo = messages_repo
        self.checkpointer = checkpointer

    async def create_conversation(
        self,
        *,
        user_id: str,
        title: str | None = None,
    ) -> Conversation:
        await self.users_repo.ensure_user(user_id)
        return await self.conversations_repo.create(
            conversation_id=new_id(),
            user_id=user_id,
            thread_id=new_id(),
            title=title or DEFAULT_CHAT_TITLE,
        )

    async def list_conversations(self, *, user_id: str) -> list[Conversation]:
        return await self.conversations_repo.list_by_user(user_id)

    async def get_conversation(
        self,
        *,
        user_id: str,
        conversation_id: str,
    ) -> tuple[Conversation, list[Message]]:
        conv = await self.conversations_repo.get_by_id(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        if conv is None:
            raise NotFoundError("Conversation not found.")
        messages = await self.messages_repo.list_by_conversation(conversation_id)
        return conv, messages

    async def rename_conversation(
        self,
        *,
        user_id: str,
        conversation_id: str,
        title: str,
    ) -> Conversation:
        conv = await self.conversations_repo.update_title(
            conversation_id=conversation_id,
            user_id=user_id,
            title=title,
        )
        if conv is None:
            raise NotFoundError("Conversation not found.")
        return conv

    async def delete_conversation(
        self,
        *,
        user_id: str,
        conversation_id: str,
    ) -> None:
        thread_id = await self.conversations_repo.delete(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        if thread_id is None:
            raise NotFoundError("Conversation not found.")
        await delete_thread_checkpoints(self.checkpointer, thread_id)
