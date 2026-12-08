from datetime import datetime, timedelta

from app.shared.event_schema import build_event
from app.shared.label_mapping import (
    FUSED_EVENT_INTERNAL_LABEL,
    FUSED_EVENT_TYPE,
)


NOW = datetime.utcnow()

MOCK_CASES = [
    {
        "case_id": "CASE-2026-001",
        "student_name": "Alex Rivera",
        "student_id": "STU-10021",
        "incident_title": "Library access card inquiry",
        "incident_description": "Seed case record for local workflow checks.",
        "status": "active",
        "created_at": NOW - timedelta(days=4),
        "updated_at": NOW - timedelta(days=1),
    },
    {
        "case_id": "CASE-2026-002",
        "student_name": "Jordan Lee",
        "student_id": "STU-10042",
        "incident_title": "Laboratory equipment report",
        "incident_description": "Seed case record for local workflow checks.",
        "status": "done",
        "created_at": NOW - timedelta(days=8),
        "updated_at": NOW - timedelta(days=2),
    },
]

MOCK_SESSIONS = [
    {
        "session_id": "SESS-001",
        "case_id": "CASE-2026-001",
        "session_title": "Initial interview",
        "session_date": NOW - timedelta(hours=6),
        "started_at": NOW - timedelta(hours=6),
        "ended_at": NOW - timedelta(hours=5, minutes=35),
        "status": "completed",
        "created_by": "admin",
    },
    {
        "session_id": "SESS-002",
        "case_id": "CASE-2026-002",
        "session_title": "Follow-up interview",
        "session_date": NOW - timedelta(days=2),
        "started_at": NOW - timedelta(days=2, hours=1),
        "ended_at": NOW - timedelta(days=2, minutes=35),
        "status": "completed",
        "created_by": "admin",
    },
]

MOCK_EVENTS = [
    build_event(
        event_id="EVT-F-001",
        session_id="SESS-001",
        source="facial",
        event_type="behavioral_signal_detected",
        internal_label="internal_facial_class_a",
        timestamp_start=32.4,
        timestamp_end=33.2,
        confidence=0.78,
        intensity=0.62,
        review_recommended=True,
    ),
    build_event(
        event_id="EVT-A-001",
        session_id="SESS-001",
        source="audio",
        event_type="vocal_response_detected",
        internal_label="internal_audio_class_b",
        timestamp_start=34.1,
        timestamp_end=35.4,
        confidence=0.74,
        intensity=0.68,
        review_recommended=True,
    ),
    build_event(
        event_id="EVT-X-001",
        session_id="SESS-001",
        source="fusion",
        event_type=FUSED_EVENT_TYPE,
        internal_label=FUSED_EVENT_INTERNAL_LABEL,
        timestamp_start=32.4,
        timestamp_end=35.4,
        confidence=0.76,
        intensity=0.68,
        review_recommended=True,
        related_event_ids=["EVT-F-001", "EVT-A-001"],
    ),
]

MOCK_QUESTION_MARKERS = [
    {
        "marker_id": "QM-001",
        "session_id": "SESS-001",
        "timestamp": 30.0,
        "description": "Question about timeline of arrival.",
        "created_at": NOW - timedelta(hours=5, minutes=55),
    }
]

MOCK_REPORTS = [
    {
        "report_id": "RPT-001",
        "session_id": "SESS-001",
        "summary_text": (
            "Seed summary: one correlated response segment is recommended for "
            "human review with full timeline context."
        ),
        "analytics": {
            "fused_event_count": 1,
            "recommended_review_segments": [{"start": 30.4, "end": 37.4}],
            "average_intensity": 0.66,
        },
        "pdf_path": None,
        "csv_path": None,
        "created_at": NOW - timedelta(hours=5, minutes=30),
    }
]
