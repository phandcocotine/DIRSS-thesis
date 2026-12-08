from datetime import datetime
from uuid import uuid4

from sqlalchemy.orm import Session

from app.models.case import Case
from app.schemas.case_schema import ALLOWED_CASE_STATUSES, CaseCreate


def generate_case_id() -> str:
    return f"CASE-{uuid4().hex[:8].upper()}"


def create_case(db: Session, case_data: CaseCreate) -> Case:
    case_id = case_data.case_id or generate_case_id()

    existing_case = db.query(Case).filter(Case.case_id == case_id).first()
    if existing_case is not None:
        raise ValueError(f"Case already exists: {case_id}")

    now = datetime.utcnow()
    case = Case(
        case_id=case_id,
        student_name=case_data.student_name,
        student_id=case_data.student_id,
        incident_title=case_data.incident_title,
        incident_description=case_data.incident_description,
        case_notes="",
        status=case_data.status,
        created_at=now,
        updated_at=now,
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case


def get_cases(db: Session) -> list[Case]:
    return db.query(Case).order_by(Case.created_at.desc()).all()


def get_case_by_id(db: Session, case_id: str) -> Case | None:
    return db.query(Case).filter(Case.case_id == case_id).first()


def update_case_status(db: Session, case_id: str, status: str) -> Case:
    if status not in ALLOWED_CASE_STATUSES:
        raise ValueError("Status must be active, pending, resolved, or archived")

    case = get_case_by_id(db=db, case_id=case_id)
    if case is None:
        raise LookupError(f"Case not found: {case_id}")

    case.status = status
    case.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(case)
    return case


def update_case_notes(db: Session, case_id: str, case_notes: str) -> Case:
    case = get_case_by_id(db=db, case_id=case_id)
    if case is None:
        raise LookupError(f"Case not found: {case_id}")

    case.case_notes = case_notes
    case.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(case)
    return case
