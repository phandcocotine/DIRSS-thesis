from fastapi import APIRouter, Depends, Header, HTTPException, Response
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.user_schema import (
    LoginRequest,
    PasswordChangeRequest,
    PasswordResetRequest,
    UsernameChangeRequest,
    UserOut,
)
from app.security.current_user import get_current_user_from_headers
from app.security.passwords import DEFAULT_RESET_PASSWORD
from app.security.media_access import (
    MEDIA_ACCESS_COOKIE,
    MEDIA_ACCESS_SECONDS,
    bearer_media_token,
    issue_media_token,
    require_media_user,
    revoke_media_token,
)
from app.services.user_service import (
    DEFAULT_STAFF_PASSWORD,
    DEFAULT_SUPER_ADMIN_PASSWORD,
    authenticate_user,
    change_username,
    change_user_password,
    reset_user_password,
)


router = APIRouter(prefix="/auth", tags=["auth"])


def _set_media_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=MEDIA_ACCESS_COOKIE,
        value=token,
        max_age=MEDIA_ACCESS_SECONDS,
        httponly=True,
        secure=False,
        samesite="strict",
        path="/api",
    )


@router.post("/login")
def login(login_data: LoginRequest, response: Response, db: Session = Depends(get_db)):
    user = authenticate_user(
        db=db,
        username=login_data.username,
        password=login_data.password,
    )
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    user_response = UserOut.model_validate(user).model_dump()
    media_token = issue_media_token(user.username)
    user_response["media_access_token"] = media_token
    _set_media_cookie(response, media_token)
    user_response["uses_default_password"] = login_data.password in {
        DEFAULT_SUPER_ADMIN_PASSWORD,
        DEFAULT_STAFF_PASSWORD,
        DEFAULT_RESET_PASSWORD,
    }
    return success_response(data=user_response, message="Login successful")


@router.post("/media-access")
def activate_media_access_cookie(
    response: Response,
    authorization: str | None = Header(default=None),
    current_user=Depends(require_media_user),
):
    token = bearer_media_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Please log in again to access recordings")
    _set_media_cookie(response, token)
    return success_response(data={"ready": True, "username": current_user.username})


@router.post("/logout")
def logout(
    response: Response,
    authorization: str | None = Header(default=None),
):
    revoke_media_token(bearer_media_token(authorization))
    response.delete_cookie(key=MEDIA_ACCESS_COOKIE, path="/api")
    return success_response(data={"logged_out": True})


@router.post("/forgot-password")
def forgot_password(
    reset_data: PasswordResetRequest,
    db: Session = Depends(get_db),
):
    try:
        user = reset_user_password(db=db, username=reset_data.username)
        return success_response(
            data={
                "username": user.username,
                "default_password": DEFAULT_RESET_PASSWORD,
            },
            message="Password reset to the default password",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/change-password")
def change_password(
    password_data: PasswordChangeRequest,
    db: Session = Depends(get_db),
):
    try:
        user = change_user_password(
            db=db,
            username=password_data.username,
            current_password=password_data.current_password,
            new_password=password_data.new_password,
        )
        return success_response(
            data=UserOut.model_validate(user),
            message="Password changed",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/change-username")
def change_profile_username(
    username_data: UsernameChangeRequest,
    db: Session = Depends(get_db),
    _current_user=Depends(get_current_user_from_headers),
):
    if username_data.username != _current_user.username:
        raise HTTPException(status_code=403, detail="Cannot change another user's username")
    try:
        user = change_username(
            db=db,
            username=username_data.username,
            current_password=username_data.current_password,
            new_username=username_data.new_username,
        )
        return success_response(
            data=UserOut.model_validate(user),
            message="Username changed",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
