"""Credential-issued, expiring local media access; restart requires login again."""
import secrets
import time
from threading import Lock

from fastapi import Cookie, Depends, Header, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.services.user_service import get_user_by_username

_tokens = {}
_lock = Lock()
MEDIA_ACCESS_COOKIE = "review_support_media_access"
MEDIA_ACCESS_SECONDS = 8 * 3600


def issue_media_token(username: str) -> str:
    now = time.monotonic()
    with _lock:
        for token, (_, expiry) in list(_tokens.items()):
            if expiry <= now:
                del _tokens[token]
        token = secrets.token_urlsafe(32)
        _tokens[token] = (username, now + MEDIA_ACCESS_SECONDS)
    return token


def revoke_media_token(token: str | None) -> None:
    if not token:
        return
    with _lock:
        _tokens.pop(token, None)


def bearer_media_token(authorization: str | None) -> str:
    return authorization[7:] if authorization and authorization.startswith("Bearer ") else ""


def require_media_user(
    authorization: str | None = Header(default=None),
    media_access_cookie: str | None = Cookie(default=None, alias=MEDIA_ACCESS_COOKIE),
    db: Session = Depends(get_db),
):
    token = bearer_media_token(authorization) or (media_access_cookie or "")
    with _lock:
        entry = _tokens.get(token)
    if not entry or entry[1] <= time.monotonic():
        raise HTTPException(401, "Please log in again to access recordings")
    user = get_user_by_username(db=db, username=entry[0])
    if not user or not user.is_active or user.role not in {"staff", "super_admin"}:
        raise HTTPException(403, "Recording access is not authorized")
    return user
