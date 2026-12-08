from datetime import datetime
from uuid import uuid4

from sqlalchemy.orm import Session

from app.models.question_marker import QuestionMarker
from app.schemas.question_marker_schema import QuestionMarkerCreate
from app.services.session_service import get_session_by_id


def generate_marker_id() -> str:
    return f"QM-{uuid4().hex[:8].upper()}"


def create_question_marker(
    db: Session,
    session_id: str,
    marker_data: QuestionMarkerCreate,
) -> QuestionMarker:
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise LookupError(f"Session not found: {session_id}")

    marker_id = marker_data.marker_id or generate_marker_id()
    existing_marker = (
        db.query(QuestionMarker)
        .filter(QuestionMarker.marker_id == marker_id)
        .first()
    )
    if existing_marker is not None:
        raise ValueError(f"Question marker already exists: {marker_id}")

    marker = QuestionMarker(
        marker_id=marker_id,
        session_id=session_id,
        timestamp=marker_data.timestamp,
        description=marker_data.question_text,
        question_text=marker_data.question_text,
        tag=marker_data.tag,
        created_at=datetime.utcnow(),
    )
    db.add(marker)
    db.commit()
    db.refresh(marker)
    return marker


def get_question_markers_by_session(
    db: Session,
    session_id: str,
) -> list[QuestionMarker]:
    return (
        db.query(QuestionMarker)
        .filter(QuestionMarker.session_id == session_id)
        .order_by(QuestionMarker.timestamp.asc(), QuestionMarker.id.asc())
        .all()
    )
