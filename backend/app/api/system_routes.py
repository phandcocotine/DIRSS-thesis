from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.security.current_user import get_current_user_from_headers, require_super_admin
from app.services.audit_log_service import create_audit_log
from app.services.data_export_service import (
    build_case_spreadsheet_csv,
    export_database_backup_file,
    stage_database_import,
)
from app.services.transcription_service import (
    get_transcription_warmup_status,
    start_transcription_warmup,
)


router = APIRouter(prefix="/system", tags=["system"])


@router.post("/transcription/warmup", status_code=202)
def warm_up_transcription(
    _current_user=Depends(get_current_user_from_headers),
):
    return success_response(
        data=start_transcription_warmup(),
        message="Transcription preparation started",
    )


@router.get("/transcription/status")
def transcription_status(
    _current_user=Depends(get_current_user_from_headers),
):
    return success_response(data=get_transcription_warmup_status())


@router.get("/database/export")
def export_database_backup(
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    try:
        backup_path = export_database_backup_file()
    except RuntimeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    create_audit_log(
        db=db,
        user=current_user,
        action="export_database_backup",
        target_type="database",
        target_id="app.db",
        description="Exported database backup",
        details={"filename": backup_path.name},
    )
    return FileResponse(
        path=backup_path,
        media_type="application/octet-stream",
        filename=backup_path.name,
    )


@router.post("/database/import")
def import_database_backup(
    database_file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    filename = database_file.filename or "database.db"
    if not filename.lower().endswith((".db", ".sqlite", ".sqlite3")):
        raise HTTPException(status_code=400, detail="Upload a SQLite database file.")

    try:
        result = stage_database_import(database_file)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    create_audit_log(
        db=db,
        user=current_user,
        action="stage_database_import",
        target_type="database",
        target_id="pending-import.db",
        description="Staged database import for next app start",
        details={"filename": filename},
    )
    return success_response(data=result, message=result["message"])


@router.get("/cases/export.csv")
def export_case_spreadsheet(
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    csv_text = build_case_spreadsheet_csv(db)
    filename = f"review-support-cases-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}.csv"
    create_audit_log(
        db=db,
        user=current_user,
        action="export_case_spreadsheet",
        target_type="case",
        target_id="all",
        description="Exported case spreadsheet",
        details={"filename": filename},
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
