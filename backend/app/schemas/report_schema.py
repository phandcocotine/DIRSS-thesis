from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.event_schema import ensure_neutral_wording


class ReviewWindow(BaseModel):
    event_id: str
    start_time: float
    end_time: float
    label: str
    priority: str
    nearby_question_markers: list[dict] = Field(default_factory=list)
    nearby_notes: list[dict] = Field(default_factory=list)

    @field_validator("label", "priority")
    @classmethod
    def text_must_remain_neutral(cls, value: str) -> str:
        return ensure_neutral_wording(value)


class ReportOut(BaseModel):
    report_id: str
    session_id: str
    generated_at: datetime
    total_events: int
    high_priority_count: int
    medium_priority_count: int
    low_priority_count: int
    fused_event_count: int
    session_duration_estimate: float = 0.0
    event_counts_by_type: dict[str, int] = Field(default_factory=dict)
    priority_distribution: dict[str, int] = Field(default_factory=dict)
    recommended_review_windows: list[ReviewWindow] = Field(default_factory=list)
    highest_priority_review_windows: list[ReviewWindow] = Field(default_factory=list)
    neutral_summary: str

    model_config = ConfigDict(from_attributes=True)

    @field_validator("neutral_summary")
    @classmethod
    def summary_must_remain_neutral(cls, value: str) -> str:
        return ensure_neutral_wording(value)


class StoredReportOut(BaseModel):
    report_id: str
    session_id: str
    summary_text: str
    analytics: dict
    pdf_path: str | None = None
    csv_path: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
