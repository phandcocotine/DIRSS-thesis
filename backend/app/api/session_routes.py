from pathlib import Path
import os
import re
import shutil
import subprocess

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.desktop_paths import get_runtime_dir
from app.schemas.event_schema import EventResponse
from app.schemas.note_schema import NoteOut
from app.schemas.question_marker_schema import QuestionMarkerOut
from app.schemas.session_schema import SessionOut, SessionStatusUpdate
from app.security.current_user import get_current_user_from_headers, require_super_admin
from app.security.media_access import require_media_user
from pydantic import BaseModel, StrictBool
from app.services.audit_log_service import create_audit_log
from app.services.event_service import get_events_by_session
from app.services.ffmpeg_service import get_ffmpeg_executable
from app.services.note_service import get_notes_by_session
from app.services.question_marker_service import get_question_markers_by_session
from app.services.session_service import (
    get_session_by_id,
    get_sessions_by_case,
    update_session_status,
)
from app.services.transcription_service import (
    flush_session_transcription_batches,
    get_session_transcription_status,
)


router = APIRouter(prefix="/sessions", tags=["sessions"])
MEDIA_DIR = Path(os.getenv("APP_MEDIA_DIR", get_runtime_dir() / "media"))
SESSION_RECORDING_DIR = MEDIA_DIR / "session_recordings"
SESSION_REPLAY_CLIP_DIR = MEDIA_DIR / "session_replay_clips"


class ConsentConfirmation(BaseModel):
    confirmed: StrictBool


class SessionArchiveUpdate(BaseModel):
    archived: StrictBool


@router.patch("/{session_id}/archive")
def patch_session_archive(
    session_id: str, payload: SessionArchiveUpdate,
    db: Session = Depends(get_db), user=Depends(require_super_admin),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.is_archived != payload.archived:
        session.is_archived = payload.archived
        create_audit_log(db=db, user=user,
                         action="archive_session" if payload.archived else "restore_session",
                         target_type="session", target_id=session_id,
                         description="Session archived" if payload.archived else "Session restored")
    return success_response(data=SessionOut.model_validate(session))


@router.get("/{session_id}/transcription/status")
def get_session_transcription_progress(
    session_id: str,
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user_from_headers),
):
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return success_response(data=get_session_transcription_status(session_id))


@router.post("/{session_id}/consent")
def confirm_consent(session_id: str, payload: ConsentConfirmation,
                    db: Session = Depends(get_db), user=Depends(require_media_user)):
    if user.role != "super_admin":
        raise HTTPException(403, "Super administrator access is required")
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise HTTPException(404, "Session not found")
    if not payload.confirmed:
        raise HTTPException(400, "Recording consent must be confirmed")
    create_audit_log(db=db, user=user, action="session_consent_confirmed",
                    target_type="session", target_id=session_id,
                    details={"policy_version": "recording-consent-v1", "operator_attestation": True})
    return success_response(data={"confirmed": True})


def get_recording_path(session_id: str) -> Path:
    safe_session_id = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)
    return SESSION_RECORDING_DIR / f"{safe_session_id}.webm"


def get_replay_clip_name(session_id: str, start_time: float, end_time: float) -> str:
    safe_session_id = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)
    start_tag = int(round(start_time * 100))
    end_tag = int(round(end_time * 100))
    return f"{safe_session_id}_{start_tag}_{end_tag}.webm"


def get_replay_clip_path(session_id: str, start_time: float, end_time: float) -> Path:
    return SESSION_REPLAY_CLIP_DIR / get_replay_clip_name(session_id, start_time, end_time)


def ensure_replay_clip(
    *,
    session_id: str,
    recording_path: Path,
    start_time: float,
    end_time: float,
) -> Path:
    clip_path = get_replay_clip_path(session_id, start_time, end_time)
    if clip_path.exists():
        return clip_path

    SESSION_REPLAY_CLIP_DIR.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end_time - start_time)
    command = [
        get_ffmpeg_executable(),
        "-y",
        "-ss",
        f"{start_time:.3f}",
        "-i",
        str(recording_path),
        "-t",
        f"{duration:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libvpx",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-b:v",
        "1M",
        "-c:a",
        "libopus",
        str(clip_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("FFmpeg is required to generate replay clips.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            error.stderr.strip() or "Could not generate replay clip."
        ) from error

    return clip_path


@router.get("")
def list_sessions(
    case_id: str | None = None,
    db: Session = Depends(get_db),
):
    if case_id:
        sessions = [
            SessionOut.model_validate(session)
            for session in get_sessions_by_case(db=db, case_id=case_id)
        ]
        return success_response(data=sessions)
    raise HTTPException(status_code=400, detail="case_id query parameter is required")


@router.get("/{session_id}")
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is not None:
        session_response = SessionOut.model_validate(session).model_dump()
        session_response["events"] = [
            EventResponse.model_validate(event)
            for event in get_events_by_session(db=db, session_id=session_id)
        ]
        session_response["question_markers"] = get_question_markers_by_session(
            db=db,
            session_id=session_id,
        )
        session_response["notes"] = [
            NoteOut.model_validate(note)
            for note in get_notes_by_session(db=db, session_id=session_id)
        ]
        session_response["question_markers"] = [
            QuestionMarkerOut.model_validate(marker)
            for marker in session_response["question_markers"]
        ]
        return success_response(data=session_response)
    raise HTTPException(status_code=404, detail="Session not found")


@router.get("/{session_id}/replay")
def get_session_replay_window(
    session_id: str,
    timestamp: float = Query(..., ge=0),
    db: Session = Depends(get_db),
    _media_user=Depends(require_media_user),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    recording_path = get_recording_path(session_id)
    video_available = recording_path.exists()
    start_time = round(max(0.0, timestamp - 10.0), 2)
    end_time = round(timestamp + 10.0, 2)
    clip_url = None
    is_full_recording = False
    replay_message = (
        "Replay window metadata is available. Stored video playback is not available yet."
    )
    if video_available:
        try:
            clip_path = ensure_replay_clip(
                session_id=session_id,
                recording_path=recording_path,
                start_time=start_time,
                end_time=end_time,
            )
            clip_url = f"/api/sessions/{session_id}/replay/clips/{clip_path.name}"
            replay_message = "Stored session replay clip is available."
        except RuntimeError as error:
            clip_url = f"/api/sessions/{session_id}/replay/recording"
            is_full_recording = True
            replay_message = (
                "Stored session recording is available. A clipped replay could not "
                f"be generated offline ({str(error)}), so the full recording is shown."
            )

    return success_response(
        data={
            "session_id": session_id,
            "timestamp": round(timestamp, 2),
            "start_time": start_time,
            "end_time": end_time,
            "video_available": video_available,
            "video_url": clip_url,
            "is_full_recording": is_full_recording,
            "clip_duration": round(end_time - start_time, 2) if clip_url else None,
            "message": replay_message,
        }
    )


@router.get("/{session_id}/replay/recording")
def get_session_replay_recording(
    session_id: str,
    db: Session = Depends(get_db),
    _media_user=Depends(require_media_user),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    recording_path = get_recording_path(session_id)
    if not recording_path.exists():
        raise HTTPException(status_code=404, detail="Session recording not found")

    return FileResponse(
        path=recording_path,
        media_type="video/webm",
        filename=recording_path.name,
    )


@router.get("/{session_id}/replay/clips/{clip_name}")
def get_session_replay_clip(
    session_id: str,
    clip_name: str,
    db: Session = Depends(get_db),
    _media_user=Depends(require_media_user),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    safe_clip_name = Path(clip_name).name
    clip_path = SESSION_REPLAY_CLIP_DIR / safe_clip_name
    if not clip_path.exists() or not safe_clip_name.startswith(
        re.sub(r"[^A-Za-z0-9_.-]", "_", session_id) + "_"
    ):
        raise HTTPException(status_code=404, detail="Replay clip not found")

    return FileResponse(
        path=clip_path,
        media_type="video/webm",
        filename=safe_clip_name,
    )


@router.post("/{session_id}/recording")
def upload_session_recording(
    session_id: str,
    recording: UploadFile = File(...),
    db: Session = Depends(get_db),
    _current_user=Depends(require_super_admin),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not (recording.content_type or "").startswith("video/"):
        raise HTTPException(status_code=400, detail="Recording must be a video file")

    SESSION_RECORDING_DIR.mkdir(parents=True, exist_ok=True)
    recording_path = get_recording_path(session_id)
    with recording_path.open("wb") as output_file:
        shutil.copyfileobj(recording.file, output_file)

    return success_response(
        data={
            "session_id": session_id,
            "video_available": True,
            "video_url": f"/api/sessions/{session_id}/recording",
        },
        message="Session recording stored",
    )


@router.get("/{session_id}/recording")
def get_session_recording(
    session_id: str,
    db: Session = Depends(get_db),
    _media_user=Depends(require_media_user),
):
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    recording_path = get_recording_path(session_id)
    if not recording_path.exists():
        raise HTTPException(status_code=404, detail="Session recording not found")

    return FileResponse(
        path=recording_path,
        media_type="video/webm",
        filename=f"{session_id}-recording.webm",
    )


@router.patch("/{session_id}/status")
def patch_session_status(
    session_id: str,
    status_update: SessionStatusUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user_from_headers),
):
    if status_update.status in {"active", "in_progress"} and current_user.role != "super_admin":
        raise HTTPException(
            status_code=403,
            detail="Super administrator access is required to start live sessions",
        )
    try:
        if status_update.status == "in_progress":
            session = get_session_by_id(db=db, session_id=session_id)
            if session is None:
                raise HTTPException(404, "Session not found")
            if session.is_archived or session.status == "completed":
                raise HTTPException(409, "Only unarchived, unfinished sessions can be started")
            if session.facial_machine_mode != "v1" or session.session_purpose != "operational_review":
                raise HTTPException(409, "This session is available for historical review only")
        session = update_session_status(
            db=db,
            session_id=session_id,
            status=status_update.status,
        )
        if status_update.status == "completed":
            flush_session_transcription_batches(session_id)
        return success_response(
            data=SessionOut.model_validate(session),
            message="Session status updated",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
