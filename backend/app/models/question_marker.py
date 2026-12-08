from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class QuestionMarker(Base):
    __tablename__ = "question_markers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    marker_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("sessions.session_id"),
        index=True,
    )
    timestamp: Mapped[float] = mapped_column(Float)
    description: Mapped[str] = mapped_column(Text)
    question_text: Mapped[str] = mapped_column(Text, default="")
    tag: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
