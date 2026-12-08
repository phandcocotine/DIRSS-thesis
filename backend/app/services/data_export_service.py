from __future__ import annotations

import csv
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from io import StringIO
from pathlib import Path
import shutil

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.database import get_sqlite_database_path
from app.models.case import Case
from app.models.event import Event
from app.models.note import Note
from app.models.question_marker import QuestionMarker
from app.models.report import Report
from app.models.session import Session as InterviewSession


REQUIRED_IMPORT_TABLES = {"cases", "sessions", "events"}


def get_database_backup_dir() -> Path:
    backup_dir = get_sqlite_database_path().parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    return backup_dir


def export_database_backup_file() -> Path:
    database_path = get_sqlite_database_path()
    backup_path = get_database_backup_dir() / (
        f"review-support-database-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}.db"
    )

    source = sqlite3.connect(database_path)
    destination = sqlite3.connect(backup_path)
    try:
        source.backup(destination)
    finally:
        destination.close()
        source.close()
    return backup_path


def stage_database_import(database_file: UploadFile) -> dict[str, str]:
    database_path = get_sqlite_database_path()
    import_dir = database_path.parent / "imports"
    import_dir.mkdir(parents=True, exist_ok=True)
    uploaded_path = import_dir / f"uploaded-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}.db"

    with uploaded_path.open("wb") as output_file:
        shutil.copyfileobj(database_file.file, output_file)

    validate_sqlite_database(uploaded_path)
    pending_path = database_path.parent / "pending-import.db"
    shutil.copy2(uploaded_path, pending_path)

    return {
        "status": "staged",
        "message": "Database import staged. Restart the desktop app to apply it.",
    }


def validate_sqlite_database(database_path: Path) -> None:
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(database_path)
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    except sqlite3.Error as error:
        raise ValueError("Uploaded file is not a readable SQLite database.") from error
    finally:
        if connection is not None:
            connection.close()

    table_names = {row[0] for row in rows}
    missing_tables = sorted(REQUIRED_IMPORT_TABLES - table_names)
    if missing_tables:
        raise ValueError(
            "Uploaded database is missing required tables: "
            + ", ".join(missing_tables)
        )


def build_case_spreadsheet_csv(db: Session) -> str:
    cases = db.query(Case).order_by(Case.created_at.desc()).all()
    sessions = db.query(InterviewSession).all()
    events = db.query(Event).all()
    markers = db.query(QuestionMarker).all()
    notes = db.query(Note).all()
    reports = db.query(Report).all()

    sessions_by_case: dict[str, list[InterviewSession]] = defaultdict(list)
    for session in sessions:
        sessions_by_case[session.case_id].append(session)

    event_counts_by_session: dict[str, Counter[str]] = defaultdict(Counter)
    for event in events:
        event_counts_by_session[event.session_id][normalize_event_source(event)] += 1
        event_counts_by_session[event.session_id]["total"] += 1

    marker_counts_by_session = Counter(marker.session_id for marker in markers)
    note_counts_by_case = Counter(note.case_id for note in notes)
    note_counts_by_session = Counter(note.session_id for note in notes if note.session_id)
    report_counts_by_session = Counter(report.session_id for report in reports)

    output = StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "case_id",
            "student_name",
            "student_id",
            "incident_title",
            "status",
            "created_at",
            "updated_at",
            "session_count",
            "latest_session_date",
            "total_events",
            "facial_events",
            "vocal_events",
            "correlated_events",
            "question_markers",
            "notes",
            "reports",
            "incident_description",
            "case_notes",
        ],
    )
    writer.writeheader()

    for case in cases:
        case_sessions = sessions_by_case.get(case.case_id, [])
        latest_session_date = max(
            (session.session_date for session in case_sessions),
            default=None,
        )
        aggregate_counts = Counter()
        question_marker_count = 0
        session_note_count = 0
        report_count = 0
        for session in case_sessions:
            aggregate_counts.update(event_counts_by_session.get(session.session_id, Counter()))
            question_marker_count += marker_counts_by_session[session.session_id]
            session_note_count += note_counts_by_session[session.session_id]
            report_count += report_counts_by_session[session.session_id]

        writer.writerow(
            {
                "case_id": case.case_id,
                "student_name": case.student_name,
                "student_id": case.student_id,
                "incident_title": case.incident_title,
                "status": case.status,
                "created_at": format_datetime(case.created_at),
                "updated_at": format_datetime(case.updated_at),
                "session_count": len(case_sessions),
                "latest_session_date": format_datetime(latest_session_date),
                "total_events": aggregate_counts["total"],
                "facial_events": aggregate_counts["facial"],
                "vocal_events": aggregate_counts["vocal"],
                "correlated_events": aggregate_counts["fusion"],
                "question_markers": question_marker_count,
                "notes": note_counts_by_case[case.case_id] + session_note_count,
                "reports": report_count,
                "incident_description": case.incident_description,
                "case_notes": getattr(case, "case_notes", "") or "",
            }
        )

    return output.getvalue()


def normalize_event_source(event: Event) -> str:
    source = (event.source or "").lower()
    event_type = (event.event_type or "").lower()
    if "fusion" in source or "fused" in source or event_type == "correlated_behavioral_response":
        return "fusion"
    if "audio" in source or "vocal" in source or "vocal" in event_type:
        return "vocal"
    if "facial" in source or "behavioral_signal" in event_type:
        return "facial"
    return "other"


def format_datetime(value: datetime | None) -> str:
    return value.isoformat(timespec="seconds") if value else ""
