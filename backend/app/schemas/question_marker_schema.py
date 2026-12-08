from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


def text_must_not_be_empty(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be empty")
    return value


class QuestionMarkerCreate(BaseModel):
    marker_id: str | None = None
    timestamp: float = Field(ge=0)
    question_text: str
    tag: str | None = None

    @field_validator("question_text")
    @classmethod
    def question_text_must_not_be_empty(cls, value: str) -> str:
        return text_must_not_be_empty(value)


class QuestionMarkerOut(BaseModel):
    marker_id: str
    session_id: str
    timestamp: float = Field(ge=0)
    question_text: str
    tag: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
