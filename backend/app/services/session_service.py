from datetime import datetime
from uuid import uuid4

from sqlalchemy.orm import Session as DbSession

from app.models.case import Case
from app.models.session import Session as InterviewSession
from app.schemas.session_schema import ALLOWED_SESSION_STATUSES, SessionCreate


def generate_session_id() -> str:
    return f"SESS-{uuid4().hex[:8].upper()}"


def case_exists(db: DbSession, case_id: str) -> bool:
    return db.query(Case).filter(Case.case_id == case_id).first() is not None


def create_session(
    db: DbSession,
    case_id: str,
    session_data: SessionCreate,
) -> InterviewSession:
    if not case_exists(db, case_id):
        raise LookupError(f"Case not found: {case_id}")

    session_id = session_data.session_id or generate_session_id()
    existing_session = (
        db.query(InterviewSession)
        .filter(InterviewSession.session_id == session_id)
        .first()
    )
    if existing_session is not None:
        raise ValueError(f"Session already exists: {session_id}")

    session = InterviewSession(
        session_id=session_id,
        case_id=case_id,
        session_title=session_data.session_title,
        session_date=session_data.session_date or datetime.utcnow(),
        started_at=session_data.started_at,
        ended_at=session_data.ended_at or (datetime.utcnow() if session_data.status == "completed" else None),
        status=session_data.status,
        created_by=session_data.created_by,
        session_purpose=session_data.session_purpose,
        facial_machine_mode=session_data.facial_machine_mode,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_sessions_by_case(db: DbSession, case_id: str) -> list[InterviewSession]:
    return (
        db.query(InterviewSession)
        .filter(InterviewSession.case_id == case_id)
        .order_by(InterviewSession.session_date.desc())
        .all()
    )


def get_session_by_id(
    db: DbSession,
    session_id: str,
) -> InterviewSession | None:
    return (
        db.query(InterviewSession)
        .filter(InterviewSession.session_id == session_id)
        .first()
    )


def update_session_status(
    db: DbSession,
    session_id: str,
    status: str,
) -> InterviewSession:
    if status not in ALLOWED_SESSION_STATUSES:
        raise ValueError("Status must be planned, in_progress, or completed")

    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise LookupError(f"Session not found: {session_id}")

    now = datetime.utcnow()
    session.status = status
    if status == "in_progress" and session.started_at is None:
        session.started_at = now
    if status == "completed" and session.ended_at is None:
        session.ended_at = now

    db.commit()
    db.refresh(session)
    return session
