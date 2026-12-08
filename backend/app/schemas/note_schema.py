from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


def text_must_not_be_empty(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be empty")
    return value


class NoteCreate(BaseModel):
    note_id: str | None = None
    timestamp: float = Field(ge=0)
    note_text: str
    related_event_id: str | None = None
    created_by: str = "system"

    @field_validator("note_text")
    @classmethod
    def note_text_must_not_be_empty(cls, value: str) -> str:
        return text_must_not_be_empty(value)


class NoteOut(BaseModel):
    note_id: str
    session_id: str
    timestamp: float = Field(ge=0)
    note_text: str
    related_event_id: str | None = None
    created_by: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
