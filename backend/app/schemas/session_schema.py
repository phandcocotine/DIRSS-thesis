from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.event_schema import EventResponse
from app.schemas.note_schema import NoteOut
from app.schemas.question_marker_schema import QuestionMarkerOut


ALLOWED_SESSION_STATUSES = {"planned", "in_progress", "completed"}


class SessionCreate(BaseModel):
    session_id: str | None = None
    session_title: str
    session_date: datetime | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: Literal["planned", "completed"] = "planned"
    created_by: str = "system"
    session_purpose: Literal["operational_review"] = "operational_review"
    facial_machine_mode: Literal["v1"] | None = "v1"

    @field_validator("facial_machine_mode")
    @classmethod
    def use_standard_facial_machine(cls, value: Literal["v1"] | None) -> Literal["v1"]:
        return value or "v1"

class SessionStatusUpdate(BaseModel):
    status: str

    @field_validator("status")
    @classmethod
    def status_must_be_allowed(cls, value: str) -> str:
        if value not in ALLOWED_SESSION_STATUSES:
            raise ValueError("Status must be planned, in_progress, or completed")
        return value


class SessionOut(BaseModel):
    session_id: str
    case_id: str
    session_title: str
    session_date: datetime
    started_at: datetime | None
    ended_at: datetime | None
    status: str
    is_archived: bool = False
    created_by: str
    session_purpose: str = "operational_review"
    facial_machine_mode: str = "v1"

    model_config = ConfigDict(from_attributes=True)


class SessionWithEvents(SessionOut):
    events: list[EventResponse] = Field(default_factory=list)
    question_markers: list[QuestionMarkerOut] = Field(default_factory=list)
    notes: list[NoteOut] = Field(default_factory=list)
