from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User
from app.services.user_service import get_user_by_username


def get_current_user_from_headers(
    db: Session = Depends(get_db),
    username: str | None = Header(default=None, alias="X-Username"),
    role: str | None = Header(default=None, alias="X-User-Role"),
) -> User:
    if not username or not role:
        raise HTTPException(status_code=401, detail="Login is required")

    user = get_user_by_username(db=db, username=username)
    if user is None or not user.is_active or user.role != role:
        raise HTTPException(status_code=403, detail="User role is not authorized")
    return user


def require_super_admin(
    current_user: User = Depends(get_current_user_from_headers),
) -> User:
    if current_user.role != "super_admin":
        raise HTTPException(
            status_code=403,
            detail="Super administrator access is required",
        )
    return current_user
