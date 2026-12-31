from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agents.llm_factory import ModelFactory
from backend.routes import conversations, memories, messages, models
from config.settings import Settings, get_settings
from database.connection import init_db
from database.conversations_repo import ConversationsRepository
from database.memories_repo import MemoriesRepository
from database.messages_repo import MessagesRepository
from database.users_repo import UsersRepository
from graph.builder import build_chat_graph
from memory.checkpointer import open_checkpointer
from memory.long_term import open_store
from services.chat_service import ChatService
from services.conversation_service import ConversationService
from services.memory_service import MemoryService
from utilities.errors import AppError
from utilities.logging import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    model_factory: ModelFactory | None = None,
) -> FastAPI:
    configure_logging()
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_db = cfg.resolve_path(cfg.app_db_path)
        ckpt_db = cfg.resolve_path(cfg.checkpoint_db_path)
        store_db = cfg.resolve_path(cfg.store_db_path)

        await init_db(app_db)
        users_repo = UsersRepository(app_db)
        conversations_repo = ConversationsRepository(app_db)
        messages_repo = MessagesRepository(app_db)
        memories_repo = MemoriesRepository(app_db)

        async with open_checkpointer(ckpt_db) as checkpointer, open_store(store_db) as store:
            graph = build_chat_graph(
                checkpointer=checkpointer,
                store=store,
                settings=cfg,
                model_factory=model_factory,
            )
            app.state.settings = cfg
            app.state.users_repo = users_repo
            app.state.conversations_repo = conversations_repo
            app.state.messages_repo = messages_repo
            app.state.memories_repo = memories_repo
            app.state.checkpointer = checkpointer
            app.state.store = store
            app.state.graph = graph
            memory_service = MemoryService(
                users_repo=users_repo,
                memories_repo=memories_repo,
                store=store,
            )
            synced_count = await memory_service.rebuild_store_from_table()
            app.state.memory_service = memory_service
            app.state.conversation_service = ConversationService(
                users_repo=users_repo,
                conversations_repo=conversations_repo,
                messages_repo=messages_repo,
                checkpointer=checkpointer,
            )
            app.state.chat_service = ChatService(
                settings=cfg,
                conversations_repo=conversations_repo,
                messages_repo=messages_repo,
                graph=graph,
                memory_writer=memory_service,
            )
            logger.info("ChatGPT clone API initialized (%d memories synced).", synced_count)
            yield

    app = FastAPI(title="ChatGPT Clone API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        msg = first.get("msg", "Invalid request.")
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": msg}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred. Please try again.",
                }
            },
        )

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(models.router)
    app.include_router(conversations.router)
    app.include_router(messages.router)
    app.include_router(memories.router)
    return app
