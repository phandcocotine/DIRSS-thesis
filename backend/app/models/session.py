from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String(60), unique=True, index=True)
    case_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("cases.case_id"),
        index=True,
    )
    session_title: Mapped[str] = mapped_column(String(180))
    session_date: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(40), default="planned")
    is_archived: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    created_by: Mapped[str] = mapped_column(String(80), default="system")
    session_purpose: Mapped[str] = mapped_column(
        String(40), default="operational_review"
    )
    facial_machine_mode: Mapped[str] = mapped_column(String(60), default="v1")

