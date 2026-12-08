from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    note_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    case_id: Mapped[str] = mapped_column(String(60), ForeignKey("cases.case_id"))
    session_id: Mapped[str | None] = mapped_column(
        String(60),
        ForeignKey("sessions.session_id"),
        nullable=True,
    )
    event_id: Mapped[str | None] = mapped_column(
        String(80),
        ForeignKey("events.event_id"),
        nullable=True,
    )
    timestamp: Mapped[float] = mapped_column(Float, default=0.0)
    related_event_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    note_text: Mapped[str] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(80), default="system")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
