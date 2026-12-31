from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from utilities.ids import is_valid_uuid4


class SendMessageRequest(BaseModel):
    message_id: str = Field(..., description="Client-generated UUID4 idempotency key.")
    content: str = Field(..., min_length=1, max_length=32000)
    model: str | None = Field(default=None, max_length=120)

    @field_validator("message_id")
    @classmethod
    def validate_message_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not is_valid_uuid4(cleaned):
            raise ValueError("message_id must be a valid UUID4 string.")
        return cleaned

    @field_validator("content")
    @classmethod
    def validate_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message content cannot be blank.")
        return cleaned
