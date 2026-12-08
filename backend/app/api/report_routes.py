from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.schemas.report_schema import ReportOut
from app.database import get_db
from app.security.current_user import get_current_user_from_headers
from app.services.audit_log_service import create_audit_log
from app.services.report_service import (
    build_report_export_pdf,
    generate_session_report,
    get_report_by_id,
    get_reports_by_session,
)
from app.services.ai_summary_service import get_session_analysis_status
from app.services.session_service import get_session_by_id
from app.services.transcription_service import get_session_transcription_status


router = APIRouter(tags=["reports"])


@router.post("/sessions/{session_id}/reports/generate")
def generate_report_for_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        transcription_status = get_session_transcription_status(session_id)
        if transcription_status["is_processing"]:
            raise HTTPException(
                status_code=409,
                detail="Transcript is still being prepared. Wait before generating the report.",
            )
        report = generate_session_report(db=db, session_id=session_id)
        create_audit_log(
            db=db,
            user=current_user,
            action="generate_report",
            target_type="session",
            target_id=session_id,
            description=f"Generated report for session {session_id}",
            details={"report_id": report.report_id},
        )
        return success_response(
            data=report,
            message="Report generated",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/sessions/{session_id}/reports")
def list_reports_for_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    return success_response(data=get_reports_by_session(db=db, session_id=session_id))


@router.post("/sessions/{session_id}/report/export")
def export_report_for_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    try:
        if get_session_by_id(db=db, session_id=session_id) is None:
            raise HTTPException(404, "Session not found")
        if get_session_analysis_status(session_id)["status"] == "processing":
            raise HTTPException(409, "Session analysis is still being prepared.")
        transcription_status = get_session_transcription_status(session_id)
        if transcription_status["is_processing"]:
            raise HTTPException(
                status_code=409,
                detail="Transcript is still being prepared. Wait before generating the report.",
            )
        pdf_bytes, filename = build_report_export_pdf(db=db, session_id=session_id)
        create_audit_log(
            db=db,
            user=current_user,
            action="export_report",
            target_type="session",
            target_id=session_id,
            description=f"Exported report for session {session_id}",
            details={"filename": filename},
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/sessions/{session_id}/ai-summary")
def read_ai_summary_for_session(
    session_id: str,
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user_from_headers),
):
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise HTTPException(404, "Session not found")
    return success_response(data=get_session_analysis_status(session_id))


@router.post("/sessions/{session_id}/ai-summary", status_code=202)
def generate_ai_summary_for_session(
    session_id: str,
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user_from_headers),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.status != "completed":
        raise HTTPException(409, "Complete the session before generating analysis.")
    result = get_session_analysis_status(session_id, start=True)
    if result["status"] == "busy":
        raise HTTPException(503, "Analysis is busy. Try again shortly.")
    return success_response(data=result)


@router.get("/reports/{report_id}")
def get_report(
    report_id: str,
    db: Session = Depends(get_db),
):
    report = get_report_by_id(db=db, report_id=report_id)
    if report is not None:
        return success_response(data=report)
    raise HTTPException(status_code=404, detail="Report not found")
