from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.responses import success_response
from app.database import get_db
from app.schemas.user_schema import UserCreate, UserOut, UserUpdate
from app.security.current_user import require_super_admin
from app.services.audit_log_service import create_audit_log
from app.services.user_service import (
    create_user,
    delete_user,
    get_users,
    update_user,
)


router = APIRouter(prefix="/users", tags=["users"])


@router.get("")
def list_users(
    db: Session = Depends(get_db),
    _current_user=Depends(require_super_admin),
):
    return success_response(
        data=[UserOut.model_validate(user) for user in get_users(db=db)],
    )


@router.post("")
def create_user_record(
    user_data: UserCreate,
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    try:
        user = create_user(db=db, user_data=user_data)
        create_audit_log(
            db=db,
            user=current_user,
            action="create_user",
            target_type="user",
            target_id=str(user.id),
            description=f"Created user {user.username}",
            details={"username": user.username, "role": user.role},
        )
        return success_response(
            data=UserOut.model_validate(user),
            message="User created",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/{user_id}")
def patch_user_record(
    user_id: int,
    user_data: UserUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    try:
        user = update_user(db=db, user_id=user_id, user_data=user_data)
        create_audit_log(
            db=db,
            user=current_user,
            action="update_user",
            target_type="user",
            target_id=str(user.id),
            description=f"Updated user {user.username}",
            details={
                "username": user.username,
                "role": user.role,
                "is_active": user.is_active,
            },
        )
        return success_response(
            data=UserOut.model_validate(user),
            message="User updated",
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.delete("/{user_id}")
def delete_user_record(
    user_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(require_super_admin),
):
    try:
        delete_user(db=db, user_id=user_id)
        create_audit_log(
            db=db,
            user=current_user,
            action="archive_user",
            target_type="user",
            target_id=str(user_id),
            description=f"Archived user {user_id}",
            details={"user_id": user_id},
        )
        return success_response(data={"archived_user_id": user_id}, message="User archived")
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
