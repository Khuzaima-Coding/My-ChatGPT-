from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.store.sqlite.aio import AsyncSqliteStore


def memory_namespace(user_id: str) -> tuple[str, str]:
    return ("memories", user_id)


@asynccontextmanager
async def open_store(db_path: str | Path) -> AsyncIterator[AsyncSqliteStore]:
    """Open AsyncSqliteStore once for app lifespan and ensure its schema is initialized."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteStore.from_conn_string(str(path)) as store:
        await store.setup()
        yield store


async def put_store_memory(
    store: AsyncSqliteStore,
    *,
    user_id: str,
    memory_id: str,
    content: str,
    updated_at: str,
) -> None:
    await store.aput(
        memory_namespace(user_id),
        memory_id,
        {"memory_id": memory_id, "content": content, "updated_at": updated_at},
    )


async def delete_store_memory(
    store: AsyncSqliteStore,
    *,
    user_id: str,
    memory_id: str,
) -> None:
    await store.adelete(memory_namespace(user_id), memory_id)


async def list_recent_store_memories(
    store: AsyncSqliteStore,
    *,
    user_id: str,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Fetch memories for user_id ordered by most recently updated first."""
    items = await store.asearch(memory_namespace(user_id), limit=max(limit * 4, 100))
    records = [
        {
            "memory_id": item.key,
            "content": str(item.value.get("content", "")).strip(),
            "updated_at": str(item.value.get("updated_at", "")),
        }
        for item in items
        if item.value and str(item.value.get("content", "")).strip()
    ]
    records.sort(key=lambda r: r["updated_at"], reverse=True)
    return records[:limit]
