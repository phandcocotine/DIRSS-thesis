import json
from pathlib import Path

from sqlalchemy.orm import Session

from app.desktop_paths import resource_path
from app.models.event_model import FusionEvent
from app.schemas.event_schema import EventCreate
from app.services.session_service import get_session_by_id


DEFAULT_FUSION_EXPORT_PATH = resource_path("ml", "fusion", "backend_events_export.json")


class EventImportResult:
    def __init__(
        self,
        events: list[FusionEvent],
        created_count: int,
        updated_count: int,
    ):
        self.events = events
        self.created_count = created_count
        self.updated_count = updated_count

    @property
    def message(self) -> str:
        if self.created_count == 0 and self.updated_count > 0:
            return "Events already existed for this session; existing rows were refreshed"
        return (
            f"Events imported: {self.created_count} created, "
            f"{self.updated_count} refreshed"
        )


def load_events_from_json(file_path: str | Path) -> list[dict]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as file:
        events = json.load(file)

    if not isinstance(events, list):
        raise ValueError(f"Expected a JSON list in {path}.")

    return events


def import_events_from_json(
    db: Session,
    session_id: str,
    file_path: str | Path = DEFAULT_FUSION_EXPORT_PATH,
) -> EventImportResult:
    """Validate and import backend-ready fusion events for one session."""

    if get_session_by_id(db=db, session_id=session_id) is None:
        raise LookupError(f"Session not found: {session_id}")

    raw_events = load_events_from_json(file_path)
    imported_events: list[FusionEvent] = []
    created_count = 0
    updated_count = 0

    for raw_event in raw_events:
        event_data = dict(raw_event)
        event_data["session_id"] = session_id
        event_data["event_id"] = build_session_event_id(
            db=db,
            session_id=session_id,
            raw_event_id=str(raw_event["event_id"]),
        )

        validated_event = EventCreate(**event_data)
        existing_event = (
            db.query(FusionEvent)
            .filter(FusionEvent.event_id == validated_event.event_id)
            .first()
        )

        if existing_event is None:
            event_model = FusionEvent(**validated_event.model_dump())
            db.add(event_model)
            imported_events.append(event_model)
            created_count += 1
            continue

        for field_name, field_value in validated_event.model_dump().items():
            setattr(existing_event, field_name, field_value)
        imported_events.append(existing_event)
        updated_count += 1

    db.commit()

    for event_model in imported_events:
        db.refresh(event_model)

    return EventImportResult(
        events=imported_events,
        created_count=created_count,
        updated_count=updated_count,
    )


def build_session_event_id(db: Session, session_id: str, raw_event_id: str) -> str:
    """Keep event IDs unique when the same export is imported to many sessions."""

    existing_event = (
        db.query(FusionEvent).filter(FusionEvent.event_id == raw_event_id).first()
    )
    if existing_event is None or existing_event.session_id == session_id:
        return raw_event_id

    return f"{session_id}_{raw_event_id}"


def get_events_by_session(db: Session, session_id: str) -> list[FusionEvent]:
    return (
        db.query(FusionEvent)
        .filter(FusionEvent.session_id == session_id)
        .order_by(FusionEvent.timestamp.asc(), FusionEvent.id.asc())
        .all()
    )


def get_event_by_id(db: Session, event_id: str) -> FusionEvent | None:
    return db.query(FusionEvent).filter(FusionEvent.event_id == event_id).first()
