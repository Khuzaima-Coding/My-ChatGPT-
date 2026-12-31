# ChatGPT Clone (LangGraph + Groq + FastAPI + Streamlit)

A modular ChatGPT-style chatbot with streamed replies, persistent multi-conversation history, model selection, and cross-chat long-term memory.

## Architecture

```text
Streamlit --HTTP/SSE--> FastAPI routes --> services --> LangGraph --> Groq
                                              |            |-- AsyncSqliteSaver (checkpoints.db)
                                              |            '-- AsyncSqliteStore (store.db)
                                              '--> repositories --> app.db
```

- **Frontend (`frontend/`)**: Talks only to the FastAPI backend over HTTP/SSE. It never imports backend code or reads `GROQ_API_KEY`.
- **Database (`app.db`)**: Stores `users`, `conversations`, `messages` (`ON DELETE CASCADE`), and `permanent_memory`, with `PRAGMA foreign_keys=ON` enabled on every connection.
- **Checkpointer (`checkpoints.db`)**: `AsyncSqliteSaver` persists per-thread LangGraph conversation state.
- **Store (`store.db`)**: `AsyncSqliteStore` holds a synced copy of `permanent_memory` keyed by `memory_id` under `("memories", user_id)`. `services/memory_service.py` is the single writer and reconciles Store from the table on startup.
- **Local user identification**: On first launch, a UUID4 `user_id` is saved in `.user_id` and sent as the `X-User-Id` header. **This identifies a local user only and does not authenticate them.**

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create your `.env` from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   (On PowerShell: `Copy-Item .env.example .env`)

3. Add your Groq API key to `.env`:
   ```env
   GROQ_API_KEY=gsk_your_real_key_here
   API_BASE_URL=http://127.0.0.1:8000
   APP_DB_PATH=data/app.db
   CHECKPOINT_DB_PATH=data/checkpoints.db
   STORE_DB_PATH=data/store.db
   ```

4. Allowed models are configured in `config/models.yaml` (default: `openai/gpt-oss-120b`). Any model not in this list is rejected by the API.

## Running the App

Start the FastAPI backend in one terminal:

```bash
uvicorn main:app --reload
```

Start the Streamlit UI in a second terminal:

```bash
streamlit run frontend/app.py
```

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/models` | Allowed Groq models and default |
| `POST` | `/conversations` | Create a new chat |
| `GET` | `/conversations` | List chats (newest first) |
| `GET` | `/conversations/{id}` | Resume chat with full history |
| `PATCH` | `/conversations/{id}` | Rename a chat |
| `DELETE` | `/conversations/{id}` | Delete chat, messages, and checkpoints (keeps memory) |
| `POST` | `/conversations/{id}/messages` | Send message and stream SSE reply (`token`, `done`, `error`) |
| `GET` | `/memories` | List long-term memories |
| `POST` | `/memories` | Add a memory |
| `PATCH` | `/memories/{id}` | Edit a memory |
| `DELETE` | `/memories/{id}` | Delete a memory |

Every conversation and memory route filters by `X-User-Id` and returns `404` for records belonging to another user. Clients never supply `thread_id`.

## Running Tests

Tests use a deterministic fake chat model and require no Groq API key:

```bash
pytest -v
```
