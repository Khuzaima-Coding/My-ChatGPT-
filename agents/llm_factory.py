from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_groq import ChatGroq

from config.settings import Settings, get_settings
from utilities.errors import InvalidModelError, MissingAPIKeyError


ModelFactory = Callable[..., Any]


def validate_model_id(model_id: str | None, settings: Settings | None = None) -> str:
    """Validate model_id against config/models.yaml; fall back to default if None."""
    cfg = (settings or get_settings()).load_models_config()
    chosen = (model_id or cfg.default).strip()
    if chosen not in cfg.allowed_ids:
        raise InvalidModelError(
            f"Model '{chosen}' is not allowed. Choose one of: {', '.join(cfg.allowed_ids)}."
        )
    return chosen


def create_groq_chat_model(
    *,
    model: str,
    settings: Settings | None = None,
    streaming: bool = True,
    temperature: float = 0.7,
) -> ChatGroq:
    """Create a validated ChatGroq instance from settings without hardcoding or logging keys."""
    cfg = settings or get_settings()
    validated_model = validate_model_id(model, cfg)
    if not cfg.has_groq_api_key():
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not configured. Add a valid key to your .env file and restart the server."
        )
    return ChatGroq(
        model=validated_model,
        api_key=cfg.groq_api_key.strip(),
        temperature=temperature,
        streaming=streaming,
        timeout=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )
