from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class CreateMemoryRequest(BaseModel):
    memory_content: str = Field(..., min_length=1, max_length=1000)

    @field_validator("memory_content")
    @classmethod
    def strip_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be blank.")
        return cleaned


class UpdateMemoryRequest(BaseModel):
    memory_content: str = Field(..., min_length=1, max_length=1000)

    @field_validator("memory_content")
    @classmethod
    def strip_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be blank.")
        return cleaned


class MemoryResponse(BaseModel):
    memory_id: str
    memory_content: str
    created_at: str
    updated_at: str
