"""Models for the stateless assessment conversation engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.catalog import Assessment


class ConversationMessage(BaseModel):
    """One message supplied as part of the complete conversation history."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message content must not be blank")
        return value


class ConversationResult(BaseModel):
    """Structured output produced by :class:`ConversationPolicy`."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    recommendations: list[Assessment] = Field(default_factory=list)
    end_of_conversation: bool = False
