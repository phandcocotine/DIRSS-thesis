"""Shared event schema and helper functions.

This file is the backend's single place for building event objects. Mock APIs
use it now, and future ML services should use it later so every event has the
same fields and neutral wording.
"""

from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

from app.shared.label_mapping import (
    ensure_safe_display_label,
    map_internal_label_to_display_label,
)


class EventSource(str, Enum):
    """Where the event came from."""

    facial = "facial"
    audio = "audio"
    fusion = "fusion"
    question_marker = "question_marker"


class EventType(str, Enum):
    """Neutral event category used by the system."""

    behavioral_signal_detected = "behavioral_signal_detected"
    vocal_response_detected = "vocal_response_detected"
    correlated_behavioral_response = "correlated_behavioral_response"
    question_marker = "question_marker"
    segment_recommended_for_review = "segment_recommended_for_review"


class EventContract(BaseModel):
    # Unique ID for this event.
    event_id: str

    # Interview session that owns this event.
    session_id: str

    # Event source: facial, audio, fusion, or question_marker.
    source: EventSource

    # Neutral system category for filtering and analytics.
    event_type: EventType

    # Safe text that can be shown in UI, reports, and exports.
    display_label: str

    # Optional private/debug model output. This is not a conclusion.
    internal_label: str | None = None

    # Start time in seconds from the beginning of the interview session.
    timestamp_start: float = Field(ge=0)

    # End time in seconds from the beginning of the interview session.
    timestamp_end: float = Field(ge=0)

    # Model or rule confidence from 0.0 to 1.0.
    confidence: float = Field(ge=0, le=1)

    # Signal strength from 0.0 to 1.0.
    intensity: float = Field(ge=0, le=1)

    # True when the short segment should be highlighted for human review.
    review_recommended: bool = False

    # Linked event IDs. Fused events use this to point to facial/audio sources.
    related_event_ids: list[str] = Field(default_factory=list)

    # Optional short clip path for post-session review.
    clip_path: str | None = None

    @field_validator("display_label")
    @classmethod
    def display_label_must_be_neutral(cls, value: str) -> str:
        return ensure_safe_display_label(value)

    @model_validator(mode="after")
    def end_time_must_be_valid(self):
        if self.timestamp_end < self.timestamp_start:
            raise ValueError("timestamp_end must be after timestamp_start")
        return self


def build_event(
    *,
    event_id: str,
    session_id: str,
    source: str,
    event_type: str,
    timestamp_start: float,
    timestamp_end: float,
    confidence: float,
    intensity: float,
    internal_label: str | None = None,
    display_label: str | None = None,
    review_recommended: bool = False,
    related_event_ids: list[str] | None = None,
    clip_path: str | None = None,
) -> dict:
    """Build and validate one safe event dictionary.

    If a display label is not supplied, the helper maps the internal label to a
    neutral display label based on the event source.
    """
    safe_display_label = display_label or map_internal_label_to_display_label(
        source,
        internal_label,
    )

    event = EventContract(
        event_id=event_id,
        session_id=session_id,
        source=source,
        event_type=event_type,
        display_label=safe_display_label,
        internal_label=internal_label,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        confidence=confidence,
        intensity=intensity,
        review_recommended=review_recommended,
        related_event_ids=related_event_ids or [],
        clip_path=clip_path,
    )
    return event.model_dump(mode="json")


def validate_event(event: dict) -> EventContract:
    """Validate an existing event dictionary against the shared contract."""
    return EventContract(**event)

