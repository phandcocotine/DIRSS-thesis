from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.note_schema import NoteCreate, NoteOut
from app.services.note_service import create_note, get_notes_by_session
from app.services.session_service import get_session_by_id


router = APIRouter(prefix="/sessions/{session_id}/notes", tags=["notes"])


@router.post("")
def add_note(
    session_id: str,
    note_data: NoteCreate,
    db: Session = Depends(get_db),
):
    try:
        note = create_note(db=db, session_id=session_id, note_data=note_data)
        return success_response(
            data=NoteOut.model_validate(note),
            message="Note created",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("")
def list_notes(
    session_id: str,
    db: Session = Depends(get_db),
):
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    notes = [
        NoteOut.model_validate(note)
        for note in get_notes_by_session(db=db, session_id=session_id)
    ]
    return success_response(data=notes)
