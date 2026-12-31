from __future__ import annotations

from pathlib import Path

from database.connection import get_connection
from models.entities import Message, MessageRole
from utilities.ids import utc_now_iso


class MessagesRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    @staticmethod
    def _to_entity(row) -> Message:
        return Message(
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )

    async def create(
        self,
        *,
        message_id: str,
        conversation_id: str,
        role: MessageRole,
        content: str,
    ) -> Message:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO messages (message_id, conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, now),
            )
            await conn.commit()
        return Message(
            message_id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=now,
        )

    async def get_by_id(self, message_id: str) -> Message | None:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT message_id, conversation_id, role, content, created_at
                FROM messages
                WHERE message_id = ?
                """,
                (message_id,),
            )
            row = await cursor.fetchone()
        return self._to_entity(row) if row is not None else None

    async def list_by_conversation(self, conversation_id: str) -> list[Message]:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT message_id, conversation_id, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            )
            rows = await cursor.fetchall()
        return [self._to_entity(r) for r in rows]

    async def count_by_conversation(self, conversation_id: str) -> int:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            row = await cursor.fetchone()
        return int(row["cnt"])
