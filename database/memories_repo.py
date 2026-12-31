from __future__ import annotations

from pathlib import Path

from database.connection import get_connection
from models.entities import Memory
from utilities.ids import utc_now_iso


class MemoriesRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    @staticmethod
    def _to_entity(row) -> Memory:
        return Memory(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            memory_content=row["memory_content"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def create(
        self,
        *,
        memory_id: str,
        user_id: str,
        memory_content: str,
    ) -> Memory:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO permanent_memory (memory_id, user_id, memory_content, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, memory_content, now, now),
            )
            await conn.commit()
        return Memory(
            memory_id=memory_id,
            user_id=user_id,
            memory_content=memory_content,
            created_at=now,
            updated_at=now,
        )

    async def list_by_user(self, user_id: str) -> list[Memory]:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT memory_id, user_id, memory_content, created_at, updated_at
                FROM permanent_memory
                WHERE user_id = ?
                ORDER BY updated_at DESC, rowid DESC
                """,
                (user_id,),
            )
            rows = await cursor.fetchall()
        return [self._to_entity(r) for r in rows]

    async def list_all(self) -> list[Memory]:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT memory_id, user_id, memory_content, created_at, updated_at
                FROM permanent_memory
                ORDER BY updated_at DESC, rowid DESC
                """
            )
            rows = await cursor.fetchall()
        return [self._to_entity(r) for r in rows]

    async def get_by_id(self, *, memory_id: str, user_id: str) -> Memory | None:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                SELECT memory_id, user_id, memory_content, created_at, updated_at
                FROM permanent_memory
                WHERE memory_id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            row = await cursor.fetchone()
        return self._to_entity(row) if row is not None else None

    async def update(
        self,
        *,
        memory_id: str,
        user_id: str,
        memory_content: str,
    ) -> Memory | None:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                UPDATE permanent_memory
                SET memory_content = ?, updated_at = ?
                WHERE memory_id = ? AND user_id = ?
                """,
                (memory_content, now, memory_id, user_id),
            )
            await conn.commit()
            if cursor.rowcount == 0:
                return None
            fetch = await conn.execute(
                """
                SELECT memory_id, user_id, memory_content, created_at, updated_at
                FROM permanent_memory
                WHERE memory_id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            row = await fetch.fetchone()
        return self._to_entity(row) if row is not None else None

    async def delete(self, *, memory_id: str, user_id: str) -> bool:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                """
                DELETE FROM permanent_memory
                WHERE memory_id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            await conn.commit()
            return cursor.rowcount > 0
