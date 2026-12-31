from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@asynccontextmanager
async def open_checkpointer(db_path: str | Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Open AsyncSqliteSaver once for app lifespan and ensure its schema is initialized."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


async def delete_thread_checkpoints(checkpointer: AsyncSqliteSaver, thread_id: str) -> None:
    """Remove all checkpoints and writes for a LangGraph thread."""
    await checkpointer.adelete_thread(thread_id)
