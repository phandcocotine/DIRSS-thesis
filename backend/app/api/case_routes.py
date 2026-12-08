from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.api.responses import success_response
from app.schemas.case_schema import CaseCreate, CaseNotesUpdate, CaseOut, CaseStatusUpdate
from app.schemas.session_schema import SessionCreate, SessionOut
from app.security.current_user import get_current_user_from_headers
from app.services.audit_log_service import create_audit_log
from app.services.case_service import (
    create_case,
    get_case_by_id,
    get_cases,
    update_case_notes,
    update_case_status,
)
from app.services.session_service import create_session, get_sessions_by_case


router = APIRouter(prefix="/cases", tags=["cases"])


def case_to_response(case, sessions=None) -> CaseOut:
    session_rows = sessions or []
    latest_session_date = max(
        (session.session_date for session in session_rows),
        default=None,
    )
    return CaseOut(
        case_id=case.case_id,
        student_name=case.student_name,
        student_id=case.student_id,
        incident_title=case.incident_title,
        incident_description=case.incident_description,
        case_notes=getattr(case, "case_notes", "") or "",
        status=case.status,
        created_at=case.created_at,
        updated_at=case.updated_at,
        session_count=len(session_rows),
        latest_session_date=latest_session_date,
    )


@router.post("")
def create_case_record(
    case_data: CaseCreate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        case = create_case(db=db, case_data=case_data)
        create_audit_log(
            db=db,
            user=current_user,
            action="create_case",
            target_type="case",
            target_id=case.case_id,
            description=f"Created case {case.case_id}",
            details={
                "student_name": case.student_name,
                "incident_title": case.incident_title,
            },
        )
        return success_response(
            data=case_to_response(case),
            message="Case created",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("")
def list_cases(db: Session = Depends(get_db)):
    cases = [
        case_to_response(
            case,
            sessions=get_sessions_by_case(db=db, case_id=case.case_id),
        )
        for case in get_cases(db)
    ]
    return success_response(data=cases)


@router.get("/{case_id}")
def get_case(case_id: str, db: Session = Depends(get_db)):
    case = get_case_by_id(db=db, case_id=case_id)
    if case is not None:
        sessions = get_sessions_by_case(db=db, case_id=case.case_id)
        return success_response(data=case_to_response(case, sessions=sessions))
    raise HTTPException(status_code=404, detail="Case not found")


@router.patch("/{case_id}/status")
def patch_case_status(
    case_id: str,
    status_update: CaseStatusUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        case = update_case_status(
            db=db,
            case_id=case_id,
            status=status_update.status,
        )
        create_audit_log(
            db=db,
            user=current_user,
            action="update_case_status",
            target_type="case",
            target_id=case.case_id,
            description=f"Updated case {case.case_id} status to {case.status}",
            details={"status": case.status},
        )
        return success_response(
            data=case_to_response(
                case,
                sessions=get_sessions_by_case(db=db, case_id=case.case_id),
            ),
            message="Case status updated",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/{case_id}/notes")
def patch_case_notes(
    case_id: str,
    notes_update: CaseNotesUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        case = update_case_notes(
            db=db,
            case_id=case_id,
            case_notes=notes_update.case_notes,
        )
        return success_response(
            data=case_to_response(
                case,
                sessions=get_sessions_by_case(db=db, case_id=case.case_id),
            ),
            message="Case notes updated",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/sessions")
def create_case_session(
    case_id: str,
    session_data: SessionCreate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        session_data.created_by = current_user.username
        session = create_session(db=db, case_id=case_id, session_data=session_data)
        create_audit_log(
            db=db,
            user=current_user,
            action="create_session",
            target_type="session",
            target_id=session.session_id,
            description=f"Created session {session.session_id}",
            details={
                "case_id": case_id,
                "session_title": session.session_title,
                "session_purpose": session.session_purpose,
                "facial_machine_mode": session.facial_machine_mode,
            },
        )
        return success_response(
            data=SessionOut.model_validate(session),
            message="Session created",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/{case_id}/sessions")
def list_case_sessions(
    case_id: str,
    db: Session = Depends(get_db),
):
    if get_case_by_id(db=db, case_id=case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    sessions = [
        SessionOut.model_validate(session)
        for session in get_sessions_by_case(db=db, case_id=case_id)
    ]
    return success_response(data=sessions)
