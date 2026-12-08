from fastapi import APIRouter, HTTPException

from app.api.responses import success_response
from app.schemas.event_contract import EventContract
from app.services.mock_data import MOCK_EVENTS


router = APIRouter(tags=["events"])


@router.get("/sessions/{session_id}/events")
def list_events_for_session(session_id: str):
    return success_response(
        data=[event for event in MOCK_EVENTS if event["session_id"] == session_id],
    )


@router.get("/events/{event_id}")
def get_event(event_id: str):
    for event in MOCK_EVENTS:
        if event["event_id"] == event_id:
            return success_response(data=event)
    raise HTTPException(status_code=404, detail="Event not found")
