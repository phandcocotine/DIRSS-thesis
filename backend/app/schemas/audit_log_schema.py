from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class AuditLogOut(BaseModel):
    id: int
    username: str
    role: str
    action: str
    target_type: str
    target_id: str
    description: str
    details: dict[str, Any]
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def interpret_as_utc(cls, value: datetime) -> datetime:
        # SQLite CURRENT_TIMESTAMP stores UTC without a timezone suffix.
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value

    model_config = ConfigDict(from_attributes=True)
