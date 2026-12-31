from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4


def new_id() -> str:
    """Generate a new UUID4 string."""
    return str(uuid4())


def is_valid_uuid4(value: str) -> bool:
    """Return True if value is a canonical UUID4 string."""
    try:
        parsed = UUID(str(value), version=4)
    except (ValueError, AttributeError, TypeError):
        return False
    return str(parsed) == str(value).lower()


def utc_now_iso() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def load_or_create_user_id(path: Path | None = None) -> str:
    """Read local user_id from .user_id, creating one once if missing or invalid."""
    target = path or (Path(__file__).resolve().parent.parent / ".user_id")
    if target.exists():
        existing = target.read_text(encoding="utf-8").strip()
        if is_valid_uuid4(existing):
            return existing
    uid = new_id()
    target.write_text(uid, encoding="utf-8")
    return uid
