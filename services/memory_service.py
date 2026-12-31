from __future__ import annotations

from langgraph.store.sqlite.aio import AsyncSqliteStore

from database.memories_repo import MemoriesRepository
from database.users_repo import UsersRepository
from memory.long_term import (
    delete_store_memory,
    list_recent_store_memories,
    memory_namespace,
    put_store_memory,
)
from models.entities import Memory
from utilities.errors import NotFoundError
from utilities.ids import new_id
from utilities.logging import get_logger

logger = get_logger(__name__)


class MemoryService:
    """Single writer for long-term memory.

    `permanent_memory` in app.db is the source of truth.
    `AsyncSqliteStore` is its synced searchable copy keyed by `memory_id`.
    """

    def __init__(
        self,
        *,
        users_repo: UsersRepository,
        memories_repo: MemoriesRepository,
        store: AsyncSqliteStore,
    ):
        self.users_repo = users_repo
        self.memories_repo = memories_repo
        self.store = store

    async def list_memories(self, *, user_id: str) -> list[Memory]:
        return await self.memories_repo.list_by_user(user_id)

    async def add_memory(self, *, user_id: str, content: str) -> Memory:
        await self.users_repo.ensure_user(user_id)
        cleaned = content.strip()
        memory = await self.memories_repo.create(
            memory_id=new_id(),
            user_id=user_id,
            memory_content=cleaned,
        )
        await put_store_memory(
            self.store,
            user_id=user_id,
            memory_id=memory.memory_id,
            content=memory.memory_content,
            updated_at=memory.updated_at,
        )
        return memory

    async def update_memory(
        self,
        *,
        user_id: str,
        memory_id: str,
        content: str,
    ) -> Memory:
        cleaned = content.strip()
        memory = await self.memories_repo.update(
            memory_id=memory_id,
            user_id=user_id,
            memory_content=cleaned,
        )
        if memory is None:
            raise NotFoundError("Memory not found.")
        await put_store_memory(
            self.store,
            user_id=user_id,
            memory_id=memory.memory_id,
            content=memory.memory_content,
            updated_at=memory.updated_at,
        )
        return memory

    async def delete_memory(self, *, user_id: str, memory_id: str) -> None:
        deleted = await self.memories_repo.delete(
            memory_id=memory_id,
            user_id=user_id,
        )
        if not deleted:
            raise NotFoundError("Memory not found.")
        await delete_store_memory(
            self.store,
            user_id=user_id,
            memory_id=memory_id,
        )

    async def list_memories_for_prompt(self, user_id: str, limit: int) -> list[dict[str, str]]:
        return await list_recent_store_memories(self.store, user_id=user_id, limit=limit)

    async def save_extracted_memory(
        self,
        *,
        user_id: str,
        content: str,
        replace_memory_id: str | None = None,
    ) -> Memory:
        """Persist a memory extracted from chat, updating duplicates instead of adding them."""
        cleaned = content.strip()
        if replace_memory_id:
            existing = await self.memories_repo.get_by_id(
                memory_id=replace_memory_id,
                user_id=user_id,
            )
            if existing is not None:
                return await self.update_memory(
                    user_id=user_id,
                    memory_id=replace_memory_id,
                    content=cleaned,
                )

        # Case-insensitive duplicate check against existing rows.
        lowered = cleaned.lower()
        for row in await self.memories_repo.list_by_user(user_id):
            if row.memory_content.strip().lower() == lowered:
                return row

        return await self.add_memory(user_id=user_id, content=cleaned)

    async def rebuild_store_from_table(self) -> int:
        """Ensure AsyncSqliteStore matches permanent_memory (the source of truth)."""
        rows = await self.memories_repo.list_all()
        expected: dict[tuple[str, str], Memory] = {
            (r.user_id, r.memory_id): r for r in rows
        }

        # Remove any stale entries in Store that no longer exist in permanent_memory.
        try:
            existing_items = await self.store.asearch(("memories",), limit=10000)
            for item in existing_items:
                if len(item.namespace) >= 2 and item.namespace[0] == "memories":
                    uid = item.namespace[1]
                    if (uid, item.key) not in expected:
                        await self.store.adelete(memory_namespace(uid), item.key)
        except Exception as exc:
            logger.warning("Store stale-entry cleanup warning: %s", type(exc).__name__)

        # Upsert all authoritative rows from permanent_memory into Store.
        for row in rows:
            await put_store_memory(
                self.store,
                user_id=row.user_id,
                memory_id=row.memory_id,
                content=row.memory_content,
                updated_at=row.updated_at,
            )
        return len(rows)
