from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_YAML = ROOT_DIR / "config" / "models.yaml"


class ModelOption(BaseModel):
    id: str
    label: str


class ModelsConfig(BaseModel):
    default: str
    models: list[ModelOption]

    @property
    def allowed_ids(self) -> list[str]:
        return [m.id for m in self.models]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = Field(default="", repr=False)
    api_base_url: str = "http://127.0.0.1:8000"
    app_db_path: str = "data/app.db"
    checkpoint_db_path: str = "data/checkpoints.db"
    store_db_path: str = "data/store.db"
    models_config_path: str = str(DEFAULT_MODELS_YAML)
    max_history_messages: int = 20
    max_memories_in_prompt: int = 12
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else ROOT_DIR / p

    def load_models_config(self) -> ModelsConfig:
        config_path = self.resolve_path(self.models_config_path)
        raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        cfg = ModelsConfig.model_validate(raw)
        if cfg.default not in cfg.allowed_ids:
            raise ValueError(
                f"Default model '{cfg.default}' is not in allowed models list."
            )
        return cfg

    def has_groq_api_key(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and key != "your_groq_api_key_here"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
