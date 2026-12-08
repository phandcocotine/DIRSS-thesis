from sqlalchemy import Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class FusionEvent(Base):
    __tablename__ = "fusion_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    event_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("sessions.session_id"),
        index=True,
    )
    timestamp: Mapped[float] = mapped_column(Float)
    duration: Mapped[float] = mapped_column(Float)
    event_type: Mapped[str] = mapped_column(String(80), index=True)
    user_facing_label: Mapped[str] = mapped_column(String(160))
    confidence: Mapped[float] = mapped_column(Float)
    priority: Mapped[str] = mapped_column(String(40), index=True)
    source: Mapped[str] = mapped_column(String(80), index=True)
    review_start_time: Mapped[float] = mapped_column(Float)
    review_end_time: Mapped[float] = mapped_column(Float)
    related_child_events: Mapped[list[dict]] = mapped_column(JSON, default=list)
    reason: Mapped[str] = mapped_column(Text)
    notes: Mapped[str] = mapped_column(Text, default="")
    class_scores: Mapped[list[dict]] = mapped_column(JSON, default=list)
