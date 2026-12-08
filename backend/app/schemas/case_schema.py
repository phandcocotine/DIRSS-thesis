from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator


ALLOWED_CASE_STATUSES = {"active", "pending", "resolved", "archived"}


class CaseCreate(BaseModel):
    case_id: str | None = None
    student_name: str
    student_id: str
    incident_title: str
    incident_description: str = ""
    status: str = "active"

    @field_validator("status")
    @classmethod
    def status_must_be_allowed(cls, value: str) -> str:
        if value not in ALLOWED_CASE_STATUSES:
            raise ValueError("Status must be active, pending, resolved, or archived")
        return value


class CaseStatusUpdate(BaseModel):
    status: str

    @field_validator("status")
    @classmethod
    def status_must_be_allowed(cls, value: str) -> str:
        if value not in ALLOWED_CASE_STATUSES:
            raise ValueError("Status must be active, pending, resolved, or archived")
        return value


class CaseNotesUpdate(BaseModel):
    case_notes: str = ""


class CaseOut(BaseModel):
    case_id: str
    student_name: str
    student_id: str
    incident_title: str
    incident_description: str
    case_notes: str = ""
    status: str
    created_at: datetime
    updated_at: datetime
    session_count: int = 0
    latest_session_date: datetime | None = None

    model_config = ConfigDict(from_attributes=True)
