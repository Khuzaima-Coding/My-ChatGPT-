from __future__ import annotations

from pydantic import BaseModel


class ModelItemResponse(BaseModel):
    id: str
    label: str


class ModelsListResponse(BaseModel):
    default: str
    models: list[ModelItemResponse]
