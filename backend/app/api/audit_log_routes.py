from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.audit_log_schema import AuditLogOut
from app.security.current_user import require_super_admin
from app.services.audit_log_service import get_audit_logs


router = APIRouter(prefix="/audit-logs", tags=["audit logs"])


@router.get("")
def list_audit_logs(
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
    _current_user=Depends(require_super_admin),
):
    return success_response(
        data=[AuditLogOut.model_validate(log) for log in get_audit_logs(db=db, limit=limit)],
    )
