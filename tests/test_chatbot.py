from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import httpx

from backend.app import create_app
from config.settings import Settings
from database.conversations_repo import ConversationsRepository
from memory.long_term import list_recent_store_memories
from tests.fakes import FakeChatModel, parse_sse
from utilities.errors import InvalidAPIKeyError, RateLimitError, map_groq_error
from utilities.ids import new_id


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        groq_api_key="",
        app_db_path=str(tmp_path / "app.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        store_db_path=str(tmp_path / "store.db"),
        llm_max_retries=1,
        **overrides,
    )


def test_new_chat_gets_unique_ids_and_empty_context(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"X-User-Id": new_id()}
                c1 = (await client.post("/conversations", headers=headers)).json()
                c2 = (await client.post("/conversations", headers=headers)).json()

                assert c1["conversation_id"] != c2["conversation_id"]
                assert "thread_id" not in c1 and "thread_id" not in c2

                r1 = await app.state.conversations_repo.get_by_id(
                    conversation_id=c1["conversation_id"],
                    user_id=headers["X-User-Id"],
                )
                r2 = await app.state.conversations_repo.get_by_id(
                    conversation_id=c2["conversation_id"],
                    user_id=headers["X-User-Id"],
                )
                assert r1 is not None and r2 is not None
                assert r1.thread_id != r2.thread_id

                detail1 = (await client.get(f"/conversations/{c1['conversation_id']}", headers=headers)).json()
                assert detail1["messages"] == []

                s1 = await app.state.graph.aget_state({"configurable": {"thread_id": r1.thread_id}})
                assert not s1.values.get("messages")

    asyncio.run(scenario())


def test_messages_never_leak_between_conversations(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"X-User-Id": new_id()}
                c1 = (await client.post("/conversations", headers=headers)).json()["conversation_id"]
                c2 = (await client.post("/conversations", headers=headers)).json()["conversation_id"]

                await client.post(
                    f"/conversations/{c1}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "Secret alpha code 123"},
                )
                resp2 = await client.post(
                    f"/conversations/{c2}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "Hello in chat two"},
                )
                reply2 = "".join(d["token"] for e, d in parse_sse(resp2.text) if e == "token")
                assert "Turns:1" in reply2
                assert "Secret alpha code 123" not in reply2

                detail2 = (await client.get(f"/conversations/{c2}", headers=headers)).json()
                assert all("alpha code" not in m["content"] for m in detail2["messages"])

    asyncio.run(scenario())


def test_resume_after_app_restart_keeps_thread_and_context(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        uid = new_id()
        headers = {"X-User-Id": uid}

        # First app instance
        app1 = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app1.router.lifespan_context(app1):
            transport = httpx.ASGITransport(app=app1)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                cid = (await client.post("/conversations", headers=headers)).json()["conversation_id"]
                orig = await app1.state.conversations_repo.get_by_id(conversation_id=cid, user_id=uid)
                assert orig is not None
                thread_id_before = orig.thread_id
                await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "First message before restart"},
                )

        # Simulated full restart: brand new app instance pointing at the same SQLite DBs
        app2 = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app2.router.lifespan_context(app2):
            transport = httpx.ASGITransport(app=app2)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                after = await app2.state.conversations_repo.get_by_id(conversation_id=cid, user_id=uid)
                assert after is not None
                assert after.thread_id == thread_id_before

                detail = (await client.get(f"/conversations/{cid}", headers=headers)).json()
                assert len(detail["messages"]) == 2

                resp = await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "Second message after restart"},
                )
                reply = "".join(d["token"] for e, d in parse_sse(resp.text) if e == "token")
                assert "Turns:2" in reply
                assert "First message before restart" in reply
                assert "Second message after restart" in reply

    asyncio.run(scenario())


def test_memory_persists_across_conversations_and_is_isolated_per_user(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        u1 = new_id()
        u2 = new_id()
        h1 = {"X-User-Id": u1}
        h2 = {"X-User-Id": u2}

        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Extract memory from chat A for user 1
                c1 = (await client.post("/conversations", headers=h1)).json()["conversation_id"]
                await client.post(
                    f"/conversations/{c1}/messages",
                    headers=h1,
                    json={"message_id": new_id(), "content": "Please remember that my favorite editor is Neovim."},
                )

                # Secret message must NOT be stored
                await client.post(
                    f"/conversations/{c1}/messages",
                    headers=h1,
                    json={"message_id": new_id(), "content": "Remember that api_key=gsk_1234567890abcdef"},
                )

                mems_u1 = (await client.get("/memories", headers=h1)).json()
                assert len(mems_u1) == 1
                assert "neovim" in mems_u1[0]["memory_content"].lower()
                assert (await client.get("/memories", headers=h2)).json() == []

                # Other user cannot edit or delete user 1's memory
                mid = mems_u1[0]["memory_id"]
                assert (await client.patch(f"/memories/{mid}", headers=h2, json={"memory_content": "hack"})).status_code == 404
                assert (await client.delete(f"/memories/{mid}", headers=h2)).status_code == 404

                # Chat B for user 1 sees the memory
                c2 = (await client.post("/conversations", headers=h1)).json()["conversation_id"]
                r2 = await client.post(
                    f"/conversations/{c2}/messages",
                    headers=h1,
                    json={"message_id": new_id(), "content": "Hi again"},
                )
                reply_u1 = "".join(d["token"] for e, d in parse_sse(r2.text) if e == "token")
                assert "Neovim" in reply_u1

                # Chat C for user 2 does NOT see user 1's memory
                c3 = (await client.post("/conversations", headers=h2)).json()["conversation_id"]
                r3 = await client.post(
                    f"/conversations/{c3}/messages",
                    headers=h2,
                    json={"message_id": new_id(), "content": "Hi again"},
                )
                reply_u2 = "".join(d["token"] for e, d in parse_sse(r3.text) if e == "token")
                assert "Neovim" not in reply_u2

                # Store sync rebuild matches authoritative permanent_memory table
                await app.state.store.adelete(("memories", u1), mid)
                assert await list_recent_store_memories(app.state.store, user_id=u1) == []
                synced = await app.state.memory_service.rebuild_store_from_table()
                assert synced == 1
                rebuilt = await list_recent_store_memories(app.state.store, user_id=u1)
                assert len(rebuilt) == 1 and rebuilt[0]["memory_id"] == mid

    asyncio.run(scenario())


def test_delete_chat_removes_messages_and_checkpoints_but_keeps_memory(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        uid = new_id()
        headers = {"X-User-Id": uid}

        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                cid = (await client.post("/conversations", headers=headers)).json()["conversation_id"]
                conv = await app.state.conversations_repo.get_by_id(conversation_id=cid, user_id=uid)
                assert conv is not None
                tid = conv.thread_id

                await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "Remember that I use Windows."},
                )
                assert len((await client.get("/memories", headers=headers)).json()) == 1
                assert await app.state.messages_repo.count_by_conversation(cid) == 2

                # Delete chat
                del_resp = await client.delete(f"/conversations/{cid}", headers=headers)
                assert del_resp.status_code == 204
                assert (await client.get(f"/conversations/{cid}", headers=headers)).status_code == 404

                # Messages & checkpoints removed
                assert await app.state.messages_repo.count_by_conversation(cid) == 0
                state = await app.state.graph.aget_state({"configurable": {"thread_id": tid}})
                assert not state.values.get("messages")

                # Permanent memory preserved
                mems = (await client.get("/memories", headers=headers)).json()
                assert len(mems) == 1 and "windows" in mems[0]["memory_content"].lower()

    asyncio.run(scenario())


def test_repeated_message_id_creates_no_duplicate(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        uid = new_id()
        headers = {"X-User-Id": uid}

        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                cid = (await client.post("/conversations", headers=headers)).json()["conversation_id"]
                conv = await app.state.conversations_repo.get_by_id(conversation_id=cid, user_id=uid)
                assert conv is not None

                mid = new_id()
                r1 = await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": mid, "content": "Count me once"},
                )
                assert r1.status_code == 200
                e1 = parse_sse(r1.text)
                assert any(name == "token" for name, _ in e1)
                done1 = [data for name, data in e1 if name == "done"][0]
                assert done1["duplicate"] is False

                r2 = await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": mid, "content": "Count me once"},
                )
                assert r2.status_code == 200
                e2 = parse_sse(r2.text)
                assert len(e2) == 1 and e2[0][0] == "done" and e2[0][1]["duplicate"] is True

                detail = (await client.get(f"/conversations/{cid}", headers=headers)).json()
                assert len(detail["messages"]) == 2

                state = await app.state.graph.aget_state({"configurable": {"thread_id": conv.thread_id}})
                assert len(state.values["messages"]) == 2

    asyncio.run(scenario())


def test_memory_extraction_failure_does_not_fail_reply(tmp_path: Path):
    async def scenario():
        cfg = _make_settings(tmp_path)
        headers = {"X-User-Id": new_id()}
        app = create_app(
            settings=cfg,
            model_factory=lambda **kw: FakeChatModel(fail_extraction=True),
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                cid = (await client.post("/conversations", headers=headers)).json()["conversation_id"]
                resp = await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "Remember that I like jazz."},
                )
                events = parse_sse(resp.text)
                assert any(name == "token" for name, _ in events)
                assert any(name == "done" for name, _ in events)
                assert not any(name == "error" for name, _ in events)

    asyncio.run(scenario())


def test_validation_error_mapping_and_foreign_keys(tmp_path: Path):
    assert isinstance(map_groq_error(Exception("401 invalid api key")), InvalidAPIKeyError)
    assert isinstance(map_groq_error(Exception("rate limit exceeded 429")), RateLimitError)

    async def scenario():
        cfg = _make_settings(tmp_path)
        app = create_app(settings=cfg, model_factory=lambda **kw: FakeChatModel())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"X-User-Id": new_id()}
                cid = (await client.post("/conversations", headers=headers)).json()["conversation_id"]

                # Disallowed model -> 400
                bad = await client.post(
                    f"/conversations/{cid}/messages",
                    headers=headers,
                    json={"message_id": new_id(), "content": "hi", "model": "unknown-model"},
                )
                assert bad.status_code == 400

                # Foreign key enforced on app.db
                repo = ConversationsRepository(cfg.resolve_path(cfg.app_db_path))
                try:
                    await repo.create(
                        conversation_id=new_id(),
                        user_id=new_id(),
                        thread_id=new_id(),
                        title="Orphan",
                    )
                    raise AssertionError("Expected IntegrityError for missing user FK")
                except sqlite3.IntegrityError:
                    pass

                # Rename & list ordering
                renamed = await client.patch(
                    f"/conversations/{cid}",
                    headers=headers,
                    json={"title": "Renamed Chat"},
                )
                assert renamed.status_code == 200
                assert renamed.json()["title"] == "Renamed Chat"

    asyncio.run(scenario())
