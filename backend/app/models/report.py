from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    report_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("sessions.session_id"),
        index=True,
    )
    summary_text: Mapped[str] = mapped_column(Text)
    analytics_json: Mapped[str] = mapped_column(Text, default="{}")
    pdf_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    csv_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

