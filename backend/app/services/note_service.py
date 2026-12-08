from datetime import datetime
from uuid import uuid4

from sqlalchemy.orm import Session

from app.models.note import Note
from app.schemas.note_schema import NoteCreate
from app.services.event_service import get_event_by_id
from app.services.session_service import get_session_by_id


def generate_note_id() -> str:
    return f"NOTE-{uuid4().hex[:8].upper()}"


def create_note(
    db: Session,
    session_id: str,
    note_data: NoteCreate,
) -> Note:
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise LookupError(f"Session not found: {session_id}")

    if note_data.related_event_id is not None:
        related_event = get_event_by_id(db=db, event_id=note_data.related_event_id)
        if related_event is None or related_event.session_id != session_id:
            raise ValueError("Related event was not found for this session.")

    note_id = note_data.note_id or generate_note_id()
    existing_note = db.query(Note).filter(Note.note_id == note_id).first()
    if existing_note is not None:
        raise ValueError(f"Note already exists: {note_id}")

    note = Note(
        note_id=note_id,
        case_id=session.case_id,
        session_id=session_id,
        event_id=None,
        timestamp=note_data.timestamp,
        related_event_id=note_data.related_event_id,
        note_text=note_data.note_text,
        created_by=note_data.created_by,
        created_at=datetime.utcnow(),
    )
    db.add(note)
    db.commit()
    db.refresh(note)
    return note


def get_notes_by_session(db: Session, session_id: str) -> list[Note]:
    return (
        db.query(Note)
        .filter(Note.session_id == session_id)
        .order_by(Note.timestamp.asc(), Note.id.asc())
        .all()
    )
