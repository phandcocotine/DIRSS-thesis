import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.shared.label_mapping import BANNED_UI_LABELS


def ensure_neutral_wording(value: str) -> str:
    """Reject user-facing event text that contains banned wording."""

    normalized = value.strip().lower()
    for banned_label in BANNED_UI_LABELS:
        pattern = r"\b" + re.escape(banned_label.lower()) + r"\b"
        if re.search(pattern, normalized):
            raise ValueError(f"Text contains banned wording: {banned_label}")
    return value


class ClassScore(BaseModel):
    """Model training-category score, never a probability of a person's state."""

    label: str = Field(min_length=1, max_length=120)
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)


class EventCreate(BaseModel):
    event_id: str
    session_id: str
    timestamp: float = Field(ge=0)
    duration: float = Field(ge=0)
    event_type: str
    user_facing_label: str
    confidence: float = Field(ge=0, le=1)
    priority: str
    source: str
    review_start_time: float = Field(ge=0)
    review_end_time: float = Field(ge=0)
    related_child_events: list[dict] = Field(default_factory=list)
    reason: str
    notes: str = ""
    class_scores: list[ClassScore] = Field(default_factory=list, max_length=32)

    @field_validator("user_facing_label", "reason", "notes")
    @classmethod
    def text_must_remain_neutral(cls, value: str) -> str:
        return ensure_neutral_wording(value)

    @field_validator("related_child_events")
    @classmethod
    def child_event_labels_must_remain_neutral(cls, value: list[dict]) -> list[dict]:
        for child_event in value:
            label = child_event.get("label")
            if isinstance(label, str):
                ensure_neutral_wording(label)
        return value

    @model_validator(mode="after")
    def review_window_must_be_valid(self):
        if self.review_end_time < self.review_start_time:
            raise ValueError("review_end_time must be after review_start_time")
        return self


class EventResponse(EventCreate):
    id: int

    model_config = ConfigDict(from_attributes=True)
