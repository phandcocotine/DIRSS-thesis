from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.question_marker_schema import QuestionMarkerCreate, QuestionMarkerOut
from app.services.question_marker_service import (
    create_question_marker,
    get_question_markers_by_session,
)
from app.services.session_service import get_session_by_id


router = APIRouter(prefix="/sessions/{session_id}/question-markers", tags=["question markers"])


@router.post("")
def add_question_marker(
    session_id: str,
    marker_data: QuestionMarkerCreate,
    db: Session = Depends(get_db),
):
    try:
        marker = create_question_marker(
            db=db,
            session_id=session_id,
            marker_data=marker_data,
        )
        return success_response(
            data=QuestionMarkerOut.model_validate(marker),
            message="Question marker created",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("")
def list_question_markers(
    session_id: str,
    db: Session = Depends(get_db),
):
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    markers = [
        QuestionMarkerOut.model_validate(marker)
        for marker in get_question_markers_by_session(db=db, session_id=session_id)
    ]
    return success_response(data=markers)
