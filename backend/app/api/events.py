from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.api.responses import success_response
from app.schemas.event_schema import EventResponse
from app.services.event_service import (
    DEFAULT_FUSION_EXPORT_PATH,
    get_event_by_id,
    get_events_by_session,
    import_events_from_json,
)


router = APIRouter(tags=["fusion events"])


@router.post("/sessions/{session_id}/events/import")
def import_session_events(
    session_id: str,
    file_path: str = Query(default=str(DEFAULT_FUSION_EXPORT_PATH)),
    db: Session = Depends(get_db),
):
    try:
        import_result = import_events_from_json(
            db=db,
            session_id=session_id,
            file_path=Path(file_path),
        )
        return success_response(
            data=[EventResponse.model_validate(event) for event in import_result.events],
            message=import_result.message,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Fusion export JSON not found") from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/sessions/{session_id}/events")
def list_events_for_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    events = [
        EventResponse.model_validate(event)
        for event in get_events_by_session(db=db, session_id=session_id)
    ]
    return success_response(data=events)


@router.get("/events/{event_id}")
def get_event(
    event_id: str,
    db: Session = Depends(get_db),
):
    event = get_event_by_id(db=db, event_id=event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return success_response(data=EventResponse.model_validate(event))
