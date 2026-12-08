"""Operator attestation, stored in existing audit records; not proof of consent."""
from fastapi import HTTPException
from app.models.audit_log import AuditLog


def require_session_consent(db, session_id):
    record = db.query(AuditLog).filter_by(
        action="session_consent_confirmed", target_type="session", target_id=session_id,
    ).first()
    if record is None:
        raise HTTPException(409, "Confirm recording consent in interview setup before capture")
