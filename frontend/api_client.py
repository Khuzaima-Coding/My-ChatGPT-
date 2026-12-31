from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class APIError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None, code: str = "api_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def _is_valid_uuid4(value: str) -> bool:
    try:
        parsed = UUID(str(value), version=4)
    except (ValueError, AttributeError, TypeError):
        return False
    return str(parsed) == str(value).lower()


def get_or_create_user_id() -> str:
    """Persist a single local UUID4 user_id in .user_id (no backend imports)."""
    user_id_file = ROOT_DIR / ".user_id"
    if user_id_file.exists():
        raw = user_id_file.read_text(encoding="utf-8").strip()
        if _is_valid_uuid4(raw):
            return raw
    uid = str(uuid4())
    user_id_file.write_text(uid, encoding="utf-8")
    return uid


def get_api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class ChatAPIClient:
    """HTTP/SSE client for the FastAPI backend. Never reads GROQ_API_KEY or imports backend code."""

    def __init__(self, base_url: str | None = None, user_id: str | None = None, timeout: float = 90.0):
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.user_id = user_id or get_or_create_user_id()
        self.timeout = timeout

    @property
    def _headers(self) -> dict[str, str]:
        return {"X-User-Id": self.user_id}

    @staticmethod
    def _extract_error(resp: httpx.Response) -> APIError:
        try:
            body = resp.json()
            err = body.get("error") or {}
            msg = err.get("message") or body.get("detail") or f"Request failed ({resp.status_code})."
            code = err.get("code") or "api_error"
            return APIError(str(msg), status_code=resp.status_code, code=str(code))
        except Exception:
            return APIError(f"Request failed ({resp.status_code}).", status_code=resp.status_code)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                resp = client.request(method, path, headers=self._headers, **kwargs)
        except httpx.RequestError:
            raise APIError(
                f"Cannot reach the API server at {self.base_url}. Make sure `uvicorn main:app` is running.",
                code="connection_error",
            )
        if resp.status_code >= 400:
            raise self._extract_error(resp)
        return resp

    def get_models(self) -> dict[str, Any]:
        return self._request("GET", "/models").json()

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/conversations").json()

    def create_conversation(self, title: str | None = None) -> dict[str, Any]:
        payload = {"title": title} if title else {}
        return self._request("POST", "/conversations", json=payload).json()

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/conversations/{conversation_id}").json()

    def rename_conversation(self, conversation_id: str, title: str) -> dict[str, Any]:
        return self._request("PATCH", f"/conversations/{conversation_id}", json={"title": title}).json()

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/conversations/{conversation_id}")

    def list_memories(self) -> list[dict[str, Any]]:
        return self._request("GET", "/memories").json()

    def add_memory(self, memory_content: str) -> dict[str, Any]:
        return self._request("POST", "/memories", json={"memory_content": memory_content}).json()

    def update_memory(self, memory_id: str, memory_content: str) -> dict[str, Any]:
        return self._request("PATCH", f"/memories/{memory_id}", json={"memory_content": memory_content}).json()

    def delete_memory(self, memory_id: str) -> None:
        self._request("DELETE", f"/memories/{memory_id}")

    def stream_message(
        self,
        *,
        conversation_id: str,
        message_id: str,
        content: str,
        model: str,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield parsed SSE events: (event_name, json_payload)."""
        url = f"/conversations/{conversation_id}/messages"
        body = {"message_id": message_id, "content": content, "model": model}
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                with client.stream("POST", url, headers=self._headers, json=body) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        raise self._extract_error(resp)
                    event_name: str | None = None
                    data_lines: list[str] = []
                    for line in resp.iter_lines():
                        if line == "":
                            if event_name and data_lines:
                                payload = json.loads("\n".join(data_lines))
                                yield event_name, payload
                            event_name = None
                            data_lines = []
                            continue
                        if line.startswith("event:"):
                            event_name = line[6:].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].strip())
                    if event_name and data_lines:
                        payload = json.loads("\n".join(data_lines))
                        yield event_name, payload
        except httpx.RequestError:
            raise APIError(
                f"Lost connection to the API server at {self.base_url}. Please retry.",
                code="connection_error",
            )
