from __future__ import annotations

from pathlib import Path

from database.connection import get_connection
from models.entities import Conversation
from utilities.ids import utc_now_iso


class ConversationsRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    @staticmethod
    def _to_entity(row) -> Conversation:
        return Conversation(
            conversation_id=row["conversation_id"],
            user_id=row["user_id"],
            thread_id=row["thread_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def create(
        self,
        *,
        conversation_id: str,
        user_id: str,
        thread_id: str,
        title: str,
    ) -> Conversation:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO conversations (conversation_id, user_id, thread_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, user_id, thread_id, title, now, now),
            )
            await conn.commit()
        return Conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            thread_id=thread_id,
            title=title,
            created_at=now,
            updated_at=now,
        )

    async def list_by_user(self, user_id: str) -> list[Conversation]:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT conversation_id, user_id, thread_id, title, created_at, updated_at
                FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC, rowid DESC
                """,
                (user_id,),
            )
            rows = await cursor.fetchall()
        return [self._to_entity(r) for r in rows]

    async def get_by_id(self, *, conversation_id: str, user_id: str) -> Conversation | None:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT conversation_id, user_id, thread_id, title, created_at, updated_at
                FROM conversations
                WHERE conversation_id = ? AND user_id = ?
                """,
                (conversation_id, user_id),
            )
            row = await cursor.fetchone()
        return self._to_entity(row) if row is not None else None

    async def update_title(
        self,
        *,
        conversation_id: str,
        user_id: str,
        title: str,
    ) -> Conversation | None:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
                """,
                (title, now, conversation_id, user_id),
            )
            await conn.commit()
            if cursor.rowcount == 0:
                return None
            fetch = await conn.execute(
                """
                SELECT conversation_id, user_id, thread_id, title, created_at, updated_at
                FROM conversations
                WHERE conversation_id = ? AND user_id = ?
                """,
                (conversation_id, user_id),
            )
            row = await fetch.fetchone()
        return self._to_entity(row) if row is not None else None

    async def touch(self, *, conversation_id: str, user_id: str) -> None:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            await conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
                """,
                (now, conversation_id, user_id),
            )
            await conn.commit()

    async def delete(self, *, conversation_id: str, user_id: str) -> str | None:
        """Delete a conversation scoped to user_id and return its thread_id if found."""
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT thread_id FROM conversations
                WHERE conversation_id = ? AND user_id = ?
                """,
                (conversation_id, user_id),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            thread_id = row["thread_id"]
            await conn.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = ? AND user_id = ?
                """,
                (conversation_id, user_id),
            )
            await conn.commit()
        return thread_id
