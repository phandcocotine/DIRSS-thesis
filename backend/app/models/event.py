from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    event_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("sessions.session_id"),
        index=True,
    )
    source: Mapped[str] = mapped_column(String(40), index=True)
    event_type: Mapped[str] = mapped_column(String(80), index=True)
    display_label: Mapped[str] = mapped_column(String(120))
    internal_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    timestamp_start: Mapped[float] = mapped_column(Float)
    timestamp_end: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    intensity: Mapped[float] = mapped_column(Float)
    review_recommended: Mapped[bool] = mapped_column(Boolean, default=False)
    related_event_ids: Mapped[str] = mapped_column(Text, default="[]")
    clip_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

