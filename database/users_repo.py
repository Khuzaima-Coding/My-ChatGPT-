from __future__ import annotations

from pathlib import Path

from database.connection import get_connection
from models.entities import User
from utilities.ids import utc_now_iso


class UsersRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    async def ensure_user(self, user_id: str) -> User:
        now = utc_now_iso()
        async with get_connection(self.db_path) as conn:
            await conn.execute(
                "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
                (user_id, now),
            )
            await conn.commit()
            cursor = await conn.execute(
                "SELECT user_id, created_at FROM users WHERE user_id = ?",
                (user_id,),
            )
            row = await cursor.fetchone()
        return User(user_id=row["user_id"], created_at=row["created_at"])

    async def get_user(self, user_id: str) -> User | None:
        async with get_connection(self.db_path) as conn:
            cursor = await conn.execute(
                "SELECT user_id, created_at FROM users WHERE user_id = ?",
                (user_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return User(user_id=row["user_id"], created_at=row["created_at"])
