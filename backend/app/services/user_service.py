from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.user import User
from app.schemas.user_schema import UserCreate, UserUpdate
from app.security.passwords import (
    DEFAULT_RESET_PASSWORD,
    hash_password,
    verify_password,
)


DEFAULT_SUPER_ADMIN_USERNAME = "admin"
DEFAULT_SUPER_ADMIN_PASSWORD = "Admin1234"
DEFAULT_STAFF_USERNAME = "staff"
DEFAULT_STAFF_PASSWORD = "Staff1234"


def seed_default_users(db: Session) -> None:
    default_accounts = [
        (
            DEFAULT_SUPER_ADMIN_USERNAME,
            DEFAULT_SUPER_ADMIN_PASSWORD,
            "super_admin",
        ),
        (
            DEFAULT_STAFF_USERNAME,
            DEFAULT_STAFF_PASSWORD,
            "staff",
        ),
    ]
    created_any = False
    for username, password, role in default_accounts:
        if get_user_by_username(db=db, username=username) is None:
            created_any = True
            db.add(
                User(
                    username=username,
                    password_hash=hash_password(password),
                    role=role,
                    is_active=True,
                )
            )
    if created_any:
        db.commit()


def get_users(db: Session) -> list[User]:
    return db.query(User).order_by(User.created_at.desc()).all()


def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.query(User).filter(User.id == user_id).first()


def get_user_by_username(db: Session, username: str) -> User | None:
    return db.query(User).filter(User.username == username.strip()).first()


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    user = get_user_by_username(db=db, username=username)
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def create_user(db: Session, user_data: UserCreate) -> User:
    user = User(
        username=user_data.username.strip(),
        password_hash=hash_password(user_data.password),
        role=user_data.role,
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise ValueError("Username already exists") from error
    return user


def update_user(db: Session, user_id: int, user_data: UserUpdate) -> User:
    user = get_user_by_id(db=db, user_id=user_id)
    if user is None:
        raise LookupError("User not found")

    user.username = user_data.username.strip()
    user.role = user_data.role
    user.is_active = user_data.is_active
    if user_data.password:
        user.password_hash = hash_password(user_data.password)

    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise ValueError("Username already exists") from error
    return user


def delete_user(db: Session, user_id: int) -> None:
    user = get_user_by_id(db=db, user_id=user_id)
    if user is None:
        raise LookupError("User not found")
    user.is_active = False
    db.commit()


def reset_user_password(db: Session, username: str) -> User:
    user = get_user_by_username(db=db, username=username)
    if user is None:
        raise LookupError("Username not found")
    user.password_hash = hash_password(DEFAULT_RESET_PASSWORD)
    db.commit()
    db.refresh(user)
    return user


def change_user_password(
    *,
    db: Session,
    username: str,
    current_password: str,
    new_password: str,
) -> User:
    user = authenticate_user(db=db, username=username, password=current_password)
    if user is None:
        raise ValueError("Current password is not valid")
    user.password_hash = hash_password(new_password)
    db.commit()
    db.refresh(user)
    return user


def change_username(
    *,
    db: Session,
    username: str,
    current_password: str,
    new_username: str,
) -> User:
    user = authenticate_user(db=db, username=username, password=current_password)
    if user is None:
        raise ValueError("Current password is not valid")

    user.username = new_username.strip()
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise ValueError("Username already exists") from error
    return user
