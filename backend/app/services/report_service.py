import json
from pathlib import Path
import struct
from datetime import datetime
from textwrap import wrap
from typing import Any
from uuid import uuid4
import zlib

from sqlalchemy.orm import Session

from app.desktop_paths import resource_path
from app.models.event_model import FusionEvent
from app.models.report import Report
from app.schemas.event_schema import ensure_neutral_wording
from app.schemas.report_schema import ReportOut
from app.services.case_service import get_case_by_id
from app.services.event_service import get_events_by_session
from app.services.note_service import get_notes_by_session
from app.services.question_marker_service import get_question_markers_by_session
from app.services.session_service import get_session_by_id


REVIEW_CONTEXT_WINDOW_PADDING_SECONDS = 2.0
CHART_COLORS = {
    "fusion": "#0b6b45",
    "facial": "#5e8fa3",
    "vocal": "#b96565",
}
TRANSCRIPT_SPEAKER_COLORS = {
    "Investigator": "#173f6b",
    "Interviewee": "#0b5f3a",
    "Unknown Speaker": "#3f4548",
}


def generate_report_id() -> str:
    return f"RPT-{uuid4().hex[:8].upper()}"


def normalize_priority(priority: str) -> str:
    value = priority.strip().lower()
    if value in {"high", "medium", "low"}:
        return value
    return "low"


def find_nearby_question_markers(
    *,
    start_time: float,
    end_time: float,
    question_markers: list,
) -> list[dict]:
    nearby_markers: list[dict] = []
    padded_start = start_time - REVIEW_CONTEXT_WINDOW_PADDING_SECONDS
    padded_end = end_time + REVIEW_CONTEXT_WINDOW_PADDING_SECONDS

    for marker in question_markers:
        if padded_start <= marker.timestamp <= padded_end:
            nearby_markers.append(
                {
                    "marker_id": marker.marker_id,
                    "timestamp": marker.timestamp,
                    "question_text": marker.question_text or marker.description,
                    "tag": marker.tag,
                }
            )

    return nearby_markers


def find_nearby_notes(
    *,
    event_id: str,
    start_time: float,
    end_time: float,
    notes: list,
) -> list[dict]:
    nearby_notes: list[dict] = []
    seen_note_ids: set[str] = set()
    padded_start = start_time - REVIEW_CONTEXT_WINDOW_PADDING_SECONDS
    padded_end = end_time + REVIEW_CONTEXT_WINDOW_PADDING_SECONDS

    for note in notes:
        is_related_note = note.related_event_id == event_id
        is_nearby_note = padded_start <= note.timestamp <= padded_end

        if not is_related_note and not is_nearby_note:
            continue
        if note.note_id in seen_note_ids:
            continue

        seen_note_ids.add(note.note_id)
        nearby_notes.append(
            {
                "note_id": note.note_id,
                "timestamp": note.timestamp,
                "note_text": note.note_text,
                "related_event_id": note.related_event_id,
                "created_by": note.created_by,
            }
        )

    return nearby_notes


def build_recommended_review_windows(
    events: list[FusionEvent],
    question_markers: list,
    notes: list,
) -> list[dict]:
    windows: list[dict] = []

    for event in events:
        priority = normalize_priority(event.priority)
        if priority not in {"high", "medium"}:
            continue

        nearby_markers = find_nearby_question_markers(
            start_time=event.review_start_time,
            end_time=event.review_end_time,
            question_markers=question_markers,
        )
        nearby_notes = find_nearby_notes(
            event_id=event.event_id,
            start_time=event.review_start_time,
            end_time=event.review_end_time,
            notes=notes,
        )
        windows.append(
            {
                "event_id": event.event_id,
                "start_time": event.review_start_time,
                "end_time": event.review_end_time,
                "label": ensure_neutral_wording(event.user_facing_label),
                "priority": priority,
                "nearby_question_markers": nearby_markers,
                "nearby_notes": nearby_notes,
            }
        )

    return windows


def estimate_session_duration(
    *,
    events: list[FusionEvent],
    question_markers: list,
    notes: list,
) -> float:
    latest_times: list[float] = []

    for event in events:
        latest_times.append(event.timestamp + event.duration)
        latest_times.append(event.review_end_time)
    latest_times.extend(marker.timestamp for marker in question_markers)
    latest_times.extend(note.timestamp for note in notes)

    if not latest_times:
        return 0.0
    return round(max(latest_times), 2)


def count_events_by_type(events: list[FusionEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        counts[event.event_type] = counts.get(event.event_type, 0) + 1
    return counts


def find_highest_priority_review_windows(review_windows: list[dict]) -> list[dict]:
    if not review_windows:
        return []

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    highest_rank = min(
        priority_rank.get(window["priority"], 2)
        for window in review_windows
    )
    return [
        window
        for window in review_windows
        if priority_rank.get(window["priority"], 2) == highest_rank
    ]


def build_neutral_summary(
    *,
    total_events: int,
    high_priority_count: int,
    medium_priority_count: int,
    low_priority_count: int,
    fused_event_count: int,
    review_window_count: int,
    session_duration_estimate: float,
) -> str:
    summary = (
        f"This session contains {total_events} stored review-support event(s). "
        f"{fused_event_count} event(s) include cross-modal response patterns. "
        f"Priority counts are high: {high_priority_count}, "
        f"medium: {medium_priority_count}, low: {low_priority_count}. "
        f"{review_window_count} segment(s) are recommended for human review. "
        f"The estimated reviewed timeline length is "
        f"{session_duration_estimate} second(s)."
    )
    return ensure_neutral_wording(summary)


def build_report_payload(
    session_id: str,
    events: list[FusionEvent],
    question_markers: list,
    notes: list,
) -> ReportOut:
    total_events = len(events)
    priority_counts = {"high": 0, "medium": 0, "low": 0}

    for event in events:
        priority_counts[normalize_priority(event.priority)] += 1

    event_counts_by_type = count_events_by_type(events)
    session_duration_estimate = estimate_session_duration(
        events=events,
        question_markers=question_markers,
        notes=notes,
    )
    fused_event_count = sum(
        1 for event in events if event.event_type == "correlated_behavioral_response"
    )
    review_windows = build_recommended_review_windows(
        events,
        question_markers,
        notes,
    )
    highest_priority_windows = find_highest_priority_review_windows(review_windows)
    neutral_summary = build_neutral_summary(
        total_events=total_events,
        high_priority_count=priority_counts["high"],
        medium_priority_count=priority_counts["medium"],
        low_priority_count=priority_counts["low"],
        fused_event_count=fused_event_count,
        review_window_count=len(review_windows),
        session_duration_estimate=session_duration_estimate,
    )

    return ReportOut(
        report_id=generate_report_id(),
        session_id=session_id,
        generated_at=datetime.utcnow(),
        total_events=total_events,
        high_priority_count=priority_counts["high"],
        medium_priority_count=priority_counts["medium"],
        low_priority_count=priority_counts["low"],
        fused_event_count=fused_event_count,
        session_duration_estimate=session_duration_estimate,
        event_counts_by_type=event_counts_by_type,
        priority_distribution=priority_counts,
        recommended_review_windows=review_windows,
        highest_priority_review_windows=highest_priority_windows,
        neutral_summary=neutral_summary,
    )


def save_report(db: Session, report_payload: ReportOut) -> Report:
    analytics = {
        "total_events": report_payload.total_events,
        "high_priority_count": report_payload.high_priority_count,
        "medium_priority_count": report_payload.medium_priority_count,
        "low_priority_count": report_payload.low_priority_count,
        "fused_event_count": report_payload.fused_event_count,
        "session_duration_estimate": report_payload.session_duration_estimate,
        "event_counts_by_type": report_payload.event_counts_by_type,
        "priority_distribution": report_payload.priority_distribution,
        "recommended_review_windows": [
            window.model_dump()
            for window in report_payload.recommended_review_windows
        ],
        "highest_priority_review_windows": [
            window.model_dump()
            for window in report_payload.highest_priority_review_windows
        ],
    }

    report = Report(
        report_id=report_payload.report_id,
        session_id=report_payload.session_id,
        summary_text=report_payload.neutral_summary,
        analytics_json=json.dumps(analytics),
        created_at=report_payload.generated_at,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def generate_session_report(db: Session, session_id: str) -> ReportOut:
    if get_session_by_id(db=db, session_id=session_id) is None:
        raise LookupError(f"Session not found: {session_id}")

    events = get_events_by_session(db=db, session_id=session_id)
    question_markers = get_question_markers_by_session(db=db, session_id=session_id)
    notes = get_notes_by_session(db=db, session_id=session_id)
    report_payload = build_report_payload(
        session_id=session_id,
        events=events,
        question_markers=question_markers,
        notes=notes,
    )
    save_report(db=db, report_payload=report_payload)
    return report_payload


def report_model_to_response(report: Report) -> ReportOut:
    analytics = json.loads(report.analytics_json or "{}")
    return ReportOut(
        report_id=report.report_id,
        session_id=report.session_id,
        generated_at=report.created_at,
        total_events=int(analytics.get("total_events", 0)),
        high_priority_count=int(analytics.get("high_priority_count", 0)),
        medium_priority_count=int(analytics.get("medium_priority_count", 0)),
        low_priority_count=int(analytics.get("low_priority_count", 0)),
        fused_event_count=int(analytics.get("fused_event_count", 0)),
        session_duration_estimate=float(
            analytics.get("session_duration_estimate", 0.0)
        ),
        event_counts_by_type=analytics.get("event_counts_by_type", {}),
        priority_distribution=analytics.get("priority_distribution", {}),
        recommended_review_windows=analytics.get("recommended_review_windows", []),
        highest_priority_review_windows=analytics.get(
            "highest_priority_review_windows",
            [],
        ),
        neutral_summary=report.summary_text,
    )


def get_reports_by_session(db: Session, session_id: str) -> list[ReportOut]:
    reports = (
        db.query(Report)
        .filter(Report.session_id == session_id)
        .order_by(Report.created_at.desc())
        .all()
    )
    return [report_model_to_response(report) for report in reports]


def get_report_by_id(db: Session, report_id: str) -> ReportOut | None:
    report = db.query(Report).filter(Report.report_id == report_id).first()
    if report is None:
        return None
    return report_model_to_response(report)


def escape_pdf_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def build_simple_pdf(lines: list[str]) -> bytes:
    text_commands = ["BT", "/F1 11 Tf", "50 770 Td", "14 TL"]
    for line in lines[:50]:
        text_commands.append(f"({escape_pdf_text(line)}) Tj")
        text_commands.append("T*")
    text_commands.append("ET")

    stream = "\n".join(text_commands).encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def get_event_value(event: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(event, dict):
        return event.get(field_name, default)
    return getattr(event, field_name, default)


def get_chart_event_time(event: Any) -> float:
    return float(
        get_event_value(
            event,
            "timestamp",
            get_event_value(
                event,
                "review_start_time",
                get_event_value(event, "timestamp_start", 0.0),
            ),
        )
        or 0.0
    )


def get_chart_event_confidence(event: Any) -> float:
    return max(0.0, min(1.0, float(get_event_value(event, "confidence", 0.0) or 0.0)))


def get_chart_source_group(event: Any) -> str:
    source = str(get_event_value(event, "source", "") or "").lower()
    event_type = str(get_event_value(event, "event_type", "") or "").lower()
    if (
        "fused" in event_type
        or "fusion" in event_type
        or event_type == "correlated_behavioral_response"
        or "fusion" in source
        or "fused" in source
    ):
        return "fusion"
    if (
        "vocal" in event_type
        or "audio" in event_type
        or "audio" in source
        or "vocal" in source
    ):
        return "vocal"
    if "facial" in event_type or "behavioral_signal" in event_type or "facial" in source:
        return "facial"
    return source or "event"


def build_chart_events(events: list[FusionEvent]) -> list[dict[str, float | str]]:
    source_events: list[Any] = []
    for event in events:
        source_events.append(event)
        source_events.extend(event.related_child_events or [])

    facial_events = [
        event for event in source_events if get_chart_source_group(event) == "facial"
    ]
    vocal_events = [
        event for event in source_events if get_chart_source_group(event) == "vocal"
    ]
    stored_fusion_events = [
        event for event in source_events if get_chart_source_group(event) == "fusion"
    ]
    derived_fusion_events: list[dict[str, float | str]] = []
    if not stored_fusion_events:
        for facial_event in facial_events:
            for vocal_event in vocal_events:
                if abs(get_chart_event_time(facial_event) - get_chart_event_time(vocal_event)) <= 2:
                    timestamp = round(
                        (get_chart_event_time(facial_event) + get_chart_event_time(vocal_event))
                        / 2,
                        2,
                    )
                    confidence = round(
                        (
                            get_chart_event_confidence(facial_event)
                            + get_chart_event_confidence(vocal_event)
                        )
                        / 2,
                        2,
                    )
                    derived_fusion_events.append(
                        {
                            "source": "fusion",
                            "timestamp": timestamp,
                            "confidence": confidence,
                        }
                    )

    chart_events: list[dict[str, float | str]] = []
    for event in [*source_events, *derived_fusion_events]:
        source_group = get_chart_source_group(event)
        if source_group in {"fusion", "facial", "vocal"}:
            chart_events.append(
                {
                    "source": source_group,
                    "timestamp": get_chart_event_time(event),
                    "confidence": get_chart_event_confidence(event),
                }
            )
    return chart_events


def add_wrapped_lines(
    content: list[str],
    lines: list[str],
    *,
    x: int,
    y: int,
    line_height: int = 14,
    max_chars: int = 88,
    size: int = 9,
) -> int:
    current_y = y
    for line in lines:
        wrapped_lines = wrap(line, width=max_chars) or [line]
        for wrapped_line in wrapped_lines:
            content.append(
                f"BT /F1 {size} Tf {x} {current_y} Td "
                f"({escape_pdf_text(wrapped_line)}) Tj ET"
            )
            current_y -= line_height
    return current_y


def estimate_wrapped_line_count(value: str, max_chars: int) -> int:
    return max(1, len(wrap(value, width=max_chars)) or 1)


def hex_to_pdf_rgb(hex_color: str) -> tuple[float, float, float]:
    normalized = hex_color.lstrip("#")
    return (
        int(normalized[0:2], 16) / 255,
        int(normalized[2:4], 16) / 255,
        int(normalized[4:6], 16) / 255,
    )


def append_pdf_rect(
    content: list[str],
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    fill_color: str | None = None,
    stroke_color: str | None = None,
    stroke_width: float = 0.5,
) -> None:
    if fill_color:
        red, green, blue = hex_to_pdf_rgb(fill_color)
        content.append(
            f"{red:.3f} {green:.3f} {blue:.3f} rg "
            f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re f"
        )
    if stroke_color:
        red, green, blue = hex_to_pdf_rgb(stroke_color)
        content.append(
            f"{red:.3f} {green:.3f} {blue:.3f} RG {stroke_width:.2f} w "
            f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re S"
        )


def add_pdf_key_value_table(
    content: list[str],
    rows: list[tuple[str, str]],
    *,
    x: int,
    y: int,
    table_width: int = 512,
    label_width: int = 124,
    font_size: int = 8,
) -> int:
    current_top = y
    value_width = table_width - label_width
    line_height = 9
    padding_y = 5
    label_max_chars = 26
    value_max_chars = 88

    for label, value in rows:
        label_lines = wrap(label, width=label_max_chars) or [label]
        value_lines = wrap(value, width=value_max_chars) or [value]
        row_height = max(len(label_lines), len(value_lines)) * line_height + padding_y * 2
        row_bottom = current_top - row_height

        append_pdf_rect(
            content,
            x=x,
            y=row_bottom,
            width=label_width,
            height=row_height,
            fill_color="#d8efe0",
            stroke_color="#9acaa9",
        )
        append_pdf_rect(
            content,
            x=x + label_width,
            y=row_bottom,
            width=value_width,
            height=row_height,
            fill_color="#ffffff",
            stroke_color="#9acaa9",
        )

        text_y = current_top - padding_y - font_size
        for index, label_line in enumerate(label_lines):
            content.append(
                "0.000 0.247 0.145 rg "
                f"BT /F1 {font_size} Tf {x + 8} {text_y - index * line_height} Td "
                f"({escape_pdf_text(label_line)}) Tj ET"
            )
        for index, value_line in enumerate(value_lines):
            content.append(
                "0.086 0.149 0.110 rg "
                f"BT /F1 {font_size} Tf {x + label_width + 8} {text_y - index * line_height} Td "
                f"({escape_pdf_text(value_line)}) Tj ET"
            )

        current_top = row_bottom

    return current_top


def add_pdf_event_count_table(
    content: list[str],
    event_counts: dict[str, int],
    *,
    x: int,
    y: int,
    table_width: int = 256,
) -> int:
    current_top = y
    row_height = 16
    type_width = 192
    count_width = table_width - type_width

    append_pdf_rect(
        content,
        x=x,
        y=current_top - row_height,
        width=table_width,
        height=row_height,
        fill_color="#0b6b45",
        stroke_color="#0b6b45",
    )
    content.append(f"1 1 1 rg BT /F1 8 Tf {x + 8} {current_top - 11} Td (Event type) Tj ET")
    content.append(f"1 1 1 rg BT /F1 8 Tf {x + type_width + 8} {current_top - 11} Td (Count) Tj ET")
    current_top -= row_height

    rows = sorted(event_counts.items()) or [("No review-support events found", 0)]
    for event_type, count in rows:
        row_bottom = current_top - row_height
        append_pdf_rect(
            content,
            x=x,
            y=row_bottom,
            width=type_width,
            height=row_height,
            fill_color="#ffffff",
            stroke_color="#9acaa9",
        )
        append_pdf_rect(
            content,
            x=x + type_width,
            y=row_bottom,
            width=count_width,
            height=row_height,
            fill_color="#ffffff",
            stroke_color="#9acaa9",
        )
        content.append(
            "0.086 0.149 0.110 rg "
            f"BT /F1 8 Tf {x + 8} {current_top - 11} Td "
            f"({escape_pdf_text(event_type)}) Tj ET"
        )
        content.append(
            "0.086 0.149 0.110 rg "
            f"BT /F1 8 Tf {x + type_width + 22} {current_top - 11} Td "
            f"({count}) Tj ET"
        )
        current_top = row_bottom

    return current_top


def append_pdf_line(
    content: list[str],
    *,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str,
    width: float = 1.0,
) -> None:
    red, green, blue = hex_to_pdf_rgb(color)
    content.append(
        f"{red:.3f} {green:.3f} {blue:.3f} RG {width:.2f} w "
        f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S"
    )


def append_pdf_dot(
    content: list[str],
    *,
    x: float,
    y: float,
    color: str,
) -> None:
    red, green, blue = hex_to_pdf_rgb(color)
    content.append(f"{red:.3f} {green:.3f} {blue:.3f} rg {x - 2:.2f} {y - 2:.2f} 4 4 re f")


def paeth_predictor(left: int, above: int, upper_left: int) -> int:
    predictor = left + above - upper_left
    left_distance = abs(predictor - left)
    above_distance = abs(predictor - above)
    upper_left_distance = abs(predictor - upper_left)
    if left_distance <= above_distance and left_distance <= upper_left_distance:
        return left
    if above_distance <= upper_left_distance:
        return above
    return upper_left


def unfilter_png_scanlines(
    data: bytes,
    *,
    width: int,
    height: int,
    bytes_per_pixel: int,
) -> bytes:
    stride = width * bytes_per_pixel
    rows: list[bytes] = []
    position = 0
    previous = bytearray(stride)
    for _row_index in range(height):
        filter_type = data[position]
        position += 1
        row = bytearray(data[position : position + stride])
        position += stride
        for index in range(stride):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            above = previous[index]
            upper_left = previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            if filter_type == 1:
                row[index] = (row[index] + left) & 0xFF
            elif filter_type == 2:
                row[index] = (row[index] + above) & 0xFF
            elif filter_type == 3:
                row[index] = (row[index] + ((left + above) // 2)) & 0xFF
            elif filter_type == 4:
                row[index] = (row[index] + paeth_predictor(left, above, upper_left)) & 0xFF
        rows.append(bytes(row))
        previous = row
    return b"".join(rows)


def load_png_rgba_for_pdf(path: Path) -> dict[str, bytes | int] | None:
    if not path.exists():
        return None
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None

    position = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    idat_chunks: list[bytes] = []
    while position < len(data):
        length = struct.unpack(">I", data[position : position + 4])[0]
        chunk_type = data[position + 4 : position + 8]
        chunk_data = data[position + 8 : position + 8 + length]
        position += length + 12
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _compression, _filter, interlace = struct.unpack(
                ">IIBBBBB",
                chunk_data,
            )
            if bit_depth != 8 or color_type != 6 or interlace != 0:
                return None
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if not width or not height or not idat_chunks:
        return None

    rgba = unfilter_png_scanlines(
        zlib.decompress(b"".join(idat_chunks)),
        width=width,
        height=height,
        bytes_per_pixel=4,
    )
    rgb = bytearray()
    alpha = bytearray()
    for index in range(0, len(rgba), 4):
        rgb.extend(rgba[index : index + 3])
        alpha.append(rgba[index + 3])
    return {
        "width": width,
        "height": height,
        "rgb": zlib.compress(bytes(rgb)),
        "alpha": zlib.compress(bytes(alpha)),
    }


def build_pdf_from_content(
    content: list[str],
    image: dict[str, bytes | int] | None = None,
) -> bytes:
    return build_pdf_from_pages([content], image=image)


def build_pdf_from_pages(
    pages: list[list[str]],
    image: dict[str, bytes | int] | None = None,
) -> bytes:
    page_streams = [
        "\n".join(page).encode("latin-1", errors="replace")
        for page in pages
    ]
    page_count = len(page_streams)
    page_ids = list(range(3, 3 + page_count))
    font_id = 3 + page_count
    content_ids = list(range(font_id + 1, font_id + 1 + page_count))
    image_id = font_id + 1 + page_count if image else None
    xobject_resource = " /XObject << /Im1 6 0 R >>" if image else ""
    if image_id:
        xobject_resource = f" /XObject << /Im1 {image_id} 0 R >>"

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            f"<< /Type /Pages /Kids "
            f"[{' '.join(f'{page_id} 0 R' for page_id in page_ids)}] "
            f"/Count {page_count} >>"
        ).encode("ascii"),
    ]
    for page_id, content_id in zip(page_ids, content_ids):
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >>{xobject_resource} >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    )
    for stream in page_streams:
        objects.append(
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )
    if image:
        rgb = image["rgb"]
        alpha = image["alpha"]
        width = int(image["width"])
        height = int(image["height"])
        alpha_id = int(image_id or 0) + 1
        objects.extend(
            [
                (
                    f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                    f"/SMask {alpha_id} 0 R /Length {len(rgb)} >>\nstream\n"
                ).encode("ascii")
                + rgb
                + b"\nendstream",
                (
                    f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                    f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                    f"/Length {len(alpha)} >>\nstream\n"
                ).encode("ascii")
                + alpha
                + b"\nendstream",
            ]
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def format_transcript_timestamp(value: Any) -> str:
    seconds = max(0, int(round(float(value or 0))))
    minutes = seconds // 60
    remaining_seconds = seconds % 60
    return f"{minutes:02d}:{remaining_seconds:02d}"


def append_pdf_text(
    content: list[str],
    *,
    text: str,
    x: int,
    y: int,
    size: int,
    color: str,
) -> None:
    red, green, blue = hex_to_pdf_rgb(color)
    content.append(
        f"{red:.3f} {green:.3f} {blue:.3f} rg "
        f"BT /F1 {size} Tf {x} {y} Td ({escape_pdf_text(text)}) Tj ET"
    )


def build_transcript_pdf_pages(transcript: dict[str, Any]) -> list[list[str]]:
    pages: list[list[str]] = []
    current_page: list[str] = []
    current_y = 0

    def start_page(page_number: int) -> None:
        nonlocal current_page, current_y
        current_page = [
            "0.969 0.988 0.973 rg 0 0 612 792 re f",
            "0.780 0.914 0.812 rg 0 735 612 57 re f",
        ]
        title = "AUTO-GENERATED TRANSCRIPT FOR REVIEW"
        if page_number > 1:
            title = "AUTO-GENERATED TRANSCRIPT FOR REVIEW (CONTINUED)"
        append_pdf_text(
            current_page,
            text=title,
            x=50,
            y=758,
            size=13,
            color="#003f25",
        )
        append_pdf_text(
            current_page,
            text="Speaker labels are auto-labeled using estimated speaker profile match when available.",
            x=50,
            y=740,
            size=8,
            color="#283b31",
        )
        current_y = 700

    def finish_page() -> None:
        pages.append(current_page)

    start_page(1)
    segments = transcript.get("segments") or []
    note = transcript.get("note")
    if not segments:
        append_pdf_text(
            current_page,
            text=note or "Transcript generation was unavailable for this report export.",
            x=50,
            y=current_y,
            size=10,
            color="#3f4548",
        )
        finish_page()
        return pages

    if note:
        for line in wrap(str(note), width=92):
            append_pdf_text(current_page, text=line, x=50, y=current_y, size=9, color="#3f4548")
            current_y -= 12
        current_y -= 12

    for segment in segments:
        speaker = str(segment.get("speaker") or "Unknown Speaker")
        start_time = format_transcript_timestamp(segment.get("start"))
        end_time = format_transcript_timestamp(segment.get("end"))
        text = str(segment.get("text") or "").strip()
        wrapped_dialogue = wrap(text, width=92) or [""]
        required_height = 18 + len(wrapped_dialogue) * 12 + 16
        if current_y - required_height < 48:
            finish_page()
            start_page(len(pages) + 1)

        label_color = TRANSCRIPT_SPEAKER_COLORS.get(speaker, "#3f4548")
        append_pdf_text(
            current_page,
            text=f"{speaker.upper()} [{start_time} - {end_time}]",
            x=50,
            y=current_y,
            size=9,
            color=label_color,
        )
        current_y -= 15
        for line in wrapped_dialogue:
            append_pdf_text(
                current_page,
                text=line,
                x=50,
                y=current_y,
                size=10,
                color="#141f1a",
            )
            current_y -= 12
        current_y -= 12

    finish_page()
    return pages


def build_analysis_pdf_pages(analysis: dict[str, Any]) -> list[list[str]]:
    pages: list[list[str]] = []
    current_page: list[str] = []
    current_y = 0

    def start_page(page_number: int) -> None:
        nonlocal current_page, current_y
        current_page = [
            "0.969 0.988 0.973 rg 0 0 612 792 re f",
            "0.780 0.914 0.812 rg 0 735 612 57 re f",
        ]
        title = "SYSTEM-GENERATED SESSION ANALYSIS FOR REVIEW"
        if page_number > 1:
            title = "SYSTEM-GENERATED SESSION ANALYSIS FOR REVIEW (CONTINUED)"
        append_pdf_text(
            current_page,
            text=title,
            x=50,
            y=758,
            size=13,
            color="#003f25",
        )
        append_pdf_text(
            current_page,
            text="Sections are generated from structured findings and are not final professional conclusions.",
            x=50,
            y=740,
            size=8,
            color="#283b31",
        )
        current_y = 700

    def finish_page() -> None:
        pages.append(current_page)

    start_page(1)
    sections = analysis.get("sections") or [
        {
            "title": "Data Summary",
            "text": "No structured analysis sections were available for this report export.",
        }
    ]

    for section in sections:
        title = str(section.get("title") or "Analysis Section").upper()
        text = str(section.get("text") or "").strip()
        wrapped_lines = wrap(text, width=96) or [""]
        required_height = 18 + len(wrapped_lines) * 11 + 16
        if current_y - required_height < 48:
            finish_page()
            start_page(len(pages) + 1)

        append_pdf_text(
            current_page,
            text=title,
            x=50,
            y=current_y,
            size=10,
            color="#003f25",
        )
        current_y -= 15
        for line in wrapped_lines:
            append_pdf_text(
                current_page,
                text=line,
                x=50,
                y=current_y,
                size=9,
                color="#141f1a",
            )
            current_y -= 11
        current_y -= 14

    source = str(analysis.get("source") or "").strip()
    if source:
        source_text = "Source: Local model with rule-based fallback."
        if analysis.get("loaded_from_cache"):
            source_text = "Source: Generated post-session analysis."
        elif source in {"rule_based", "cached_report_rule_based_fallback"}:
            source_text = "Source: Rule-based fallback."
        wrapped_source = wrap(
            source_text,
            width=110,
        )
        if current_y - (len(wrapped_source) * 10 + 8) < 48:
            finish_page()
            start_page(len(pages) + 1)
        for line in wrapped_source:
            append_pdf_text(
                current_page,
                text=line,
                x=50,
                y=current_y,
                size=7,
                color="#3f4548",
            )
            current_y -= 10

    finish_page()
    return pages


def build_chart_pdf(
    *,
    session_id: str,
    case_id: str,
    case_details: dict[str, str],
    duration_estimate: float,
    events: list[FusionEvent],
    event_counts: dict[str, int],
    analysis: dict[str, Any],
    transcript: dict[str, Any] | None = None,
) -> bytes:
    chart_events = build_chart_events(events)
    max_time = max([60.0, *[float(event["timestamp"]) for event in chart_events]])
    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    logo_image = load_png_rgba_for_pdf(
        resource_path("icons", "logo.png")
    )
    content: list[str] = [
        "0.969 0.988 0.973 rg 0 0 612 792 re f",
        "0.780 0.914 0.812 rg 0 718 612 74 re f",
        "q 50 0 0 50 34 730 cm /Im1 Do Q" if logo_image else "0.000 0.420 0.247 rg 34 730 50 50 re f",
        "0.000 0.247 0.145 rg BT /F1 16 Tf 98 759 Td (Our Lady of Fatima University) Tj ET",
        "0.000 0.247 0.145 rg BT /F1 9 Tf 98 743 Td (Disciplinary action investigation review support) Tj ET",
        "0.000 0.247 0.145 rg BT /F1 14 Tf 50 690 Td (Post-Session Review Report) Tj ET",
        "0.086 0.149 0.110 rg",
    ]
    detail_rows = [
        ("Generated at", generated_at),
        ("Session ID", session_id),
        ("Case ID", case_id),
        ("Student name", case_details.get("student_name", "Not provided")),
        ("Incident name", case_details.get("incident_title", "Not provided")),
        ("Incident details", case_details.get("incident_description", "Not provided")),
        ("Duration estimate", f"{duration_estimate} seconds"),
        ("Total events", str(len(events))),
        ("Report analysis", "Structured analysis sections continue before the transcript."),
    ]
    details_bottom = add_pdf_key_value_table(
        content,
        detail_rows,
        x=50,
        y=670,
        table_width=512,
        label_width=124,
        font_size=8,
    )
    event_table_title_y = details_bottom - 18
    content.append(
        "0.000 0.247 0.145 rg "
        f"BT /F1 10 Tf 50 {event_table_title_y} Td (Event Summary) Tj ET"
    )
    add_pdf_event_count_table(
        content,
        event_counts,
        x=50,
        y=event_table_title_y - 8,
        table_width=300,
    )

    chart_x = 70
    chart_y = 115
    chart_width = 470
    chart_height = 155
    content.append("1 1 1 rg 60 95 500 210 re f")
    content.append("0.780 0.914 0.812 RG 1.00 w 60 95 500 210 re S")
    for ratio in [0.25, 0.5, 0.75, 1.0]:
        y = chart_y + ratio * chart_height
        append_pdf_line(
            content,
            x1=chart_x,
            y1=y,
            x2=chart_x + chart_width,
            y2=y,
            color="#2c3e42",
            width=0.35,
        )
    append_pdf_line(
        content,
        x1=chart_x,
        y1=chart_y,
        x2=chart_x + chart_width,
        y2=chart_y,
        color="#1f2a2e",
        width=1.2,
    )
    append_pdf_line(
        content,
        x1=chart_x,
        y1=chart_y,
        x2=chart_x,
        y2=chart_y + chart_height,
        color="#1f2a2e",
        width=1.2,
    )
    content.append("BT /F1 11 Tf 70 322 Td (Event confidence over time) Tj ET")
    content.append("BT /F1 8 Tf 70 102 Td (0s) Tj ET")
    content.append(f"BT /F1 8 Tf 505 102 Td ({round(max_time)}s) Tj ET")
    content.append("BT /F1 8 Tf 40 114 Td (0) Tj ET")
    content.append("BT /F1 8 Tf 40 267 Td (1) Tj ET")

    for source_group in ["fusion", "facial", "vocal"]:
        source_points = sorted(
            [event for event in chart_events if event["source"] == source_group],
            key=lambda event: float(event["timestamp"]),
        )
        plotted_points = [
            (chart_x, chart_y),
            *[
                (
                    chart_x + (float(event["timestamp"]) / max_time) * chart_width,
                    chart_y + float(event["confidence"]) * chart_height,
                )
                for event in source_points
            ],
        ]
        for first, second in zip(plotted_points, plotted_points[1:]):
            append_pdf_line(
                content,
                x1=first[0],
                y1=first[1],
                x2=second[0],
                y2=second[1],
                color=CHART_COLORS[source_group],
                width=2.0,
            )
        for point in plotted_points[1:]:
            append_pdf_dot(content, x=point[0], y=point[1], color=CHART_COLORS[source_group])

    legend_y = 76
    for index, source_group in enumerate(["fusion", "facial", "vocal"]):
        x = 70 + index * 130
        append_pdf_line(
            content,
            x1=x,
            y1=legend_y,
            x2=x + 20,
            y2=legend_y,
            color=CHART_COLORS[source_group],
            width=2,
        )
        content.append(
            f"BT /F1 8 Tf {x + 25} {legend_y - 3} Td "
            f"({source_group.capitalize()}) Tj ET"
        )

    review_lines = [
        "Review guidance:",
        "- Use the chart, notes, and question markers as review-support context.",
        "- The system does not make disciplinary conclusions.",
        "- Review highlighted segments with the full interview context.",
    ]
    add_wrapped_lines(content, review_lines, x=50, y=58, line_height=9, max_chars=110, size=7)
    pages = [content]
    pages.extend(build_analysis_pdf_pages(analysis))
    if transcript is not None:
        pages.extend(build_transcript_pdf_pages(transcript))
    return build_pdf_from_pages(pages, image=logo_image)


def build_report_export_pdf(db: Session, session_id: str) -> tuple[bytes, str]:
    session = get_session_by_id(db=db, session_id=session_id)
    if session is None:
        raise LookupError(f"Session not found: {session_id}")

    events = get_events_by_session(db=db, session_id=session_id)
    case = get_case_by_id(db=db, case_id=session.case_id)
    question_markers = get_question_markers_by_session(db=db, session_id=session_id)
    notes = get_notes_by_session(db=db, session_id=session_id)
    duration_estimate = estimate_session_duration(
        events=events,
        question_markers=question_markers,
        notes=notes,
    )
    event_counts = count_events_by_type(events)
    filename = f"{session.case_id}-{session_id}-report.pdf"
    from app.services.ai_summary_service import get_or_generate_session_ai_summary_for_report
    from app.services.transcription_service import get_or_generate_transcript_for_report

    ai_summary = get_or_generate_session_ai_summary_for_report(
        db=db,
        session_id=session_id,
    )
    transcript = get_or_generate_transcript_for_report(session_id=session_id)
    pdf_bytes = build_chart_pdf(
        session_id=session_id,
        case_id=session.case_id,
        case_details={
            "student_name": case.student_name if case else "",
            "incident_title": case.incident_title if case else "",
            "incident_description": case.incident_description if case else "",
        },
        duration_estimate=duration_estimate,
        events=events,
        event_counts=event_counts,
        analysis=ai_summary,
        transcript=transcript,
    )
    return pdf_bytes, filename
