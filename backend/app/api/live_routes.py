from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.live_schema import LiveAnalyzeWindowRequest, LiveAnalyzeWindowResponse
from app.security.current_user import require_super_admin
from app.services.session_service import get_session_by_id


router = APIRouter(prefix="/sessions/{session_id}/live", tags=["live analysis"])


@router.post("/analyze-window")
def analyze_window(
    session_id: str,
    window_data: LiveAnalyzeWindowRequest,
    db: Session = Depends(get_db),
    _current_user=Depends(require_super_admin),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.is_archived:
        raise HTTPException(409, "Restore the session before starting live capture")
    try:
        from app.services.live_analysis_service import analyze_live_window

        analysis_result = analyze_live_window(
            db=db,
            session_id=session_id,
            window_data=window_data,
        )
        return success_response(
            data=LiveAnalyzeWindowResponse(
                timestamp=window_data.timestamp,
                markers=analysis_result.markers,
                debug_metadata=analysis_result.debug_metadata,
            ),
            message="Live window analyzed",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
