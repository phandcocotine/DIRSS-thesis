from typing import Any

from sqlalchemy.orm import Session

from app.models.audit_log import AuditLog
from app.models.user import User


def create_audit_log(
    *,
    db: Session,
    user: User,
    action: str,
    target_type: str,
    target_id: str,
    description: str = "",
    details: dict[str, Any] | None = None,
) -> AuditLog:
    audit_log = AuditLog(
        username=user.username,
        role=user.role,
        action=action,
        target_type=target_type,
        target_id=str(target_id),
        description=description,
        details=details or {},
    )
    db.add(audit_log)
    db.commit()
    db.refresh(audit_log)
    return audit_log


def get_audit_logs(db: Session, limit: int = 200) -> list[AuditLog]:
    safe_limit = max(1, min(limit, 500))
    return (
        db.query(AuditLog)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(safe_limit)
        .all()
    )
