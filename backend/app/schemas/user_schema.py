from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator

from app.security.passwords import validate_password


ALLOWED_USER_ROLES = {"super_admin", "staff"}


class LoginRequest(BaseModel):
    username: str
    password: str

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()


class PasswordResetRequest(BaseModel):
    username: str

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()


class PasswordChangeRequest(BaseModel):
    username: str
    current_password: str
    new_password: str

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()

    @field_validator("new_password")
    @classmethod
    def password_must_be_allowed(cls, value: str) -> str:
        validate_password(value)
        return value


class UsernameChangeRequest(BaseModel):
    username: str
    current_password: str
    new_username: str

    @field_validator("username", "new_username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()


class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "staff"

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()

    @field_validator("password")
    @classmethod
    def password_must_be_allowed(cls, value: str) -> str:
        validate_password(value)
        return value

    @field_validator("role")
    @classmethod
    def role_must_be_allowed(cls, value: str) -> str:
        if value not in ALLOWED_USER_ROLES:
            raise ValueError("Role must be super_admin or staff")
        return value


class UserUpdate(BaseModel):
    username: str
    password: str | None = None
    role: str
    is_active: bool = True

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Username is required")
        return value.strip()

    @field_validator("password")
    @classmethod
    def password_must_be_allowed(cls, value: str | None) -> str | None:
        if value:
            validate_password(value)
        return value

    @field_validator("role")
    @classmethod
    def role_must_be_allowed(cls, value: str) -> str:
        if value not in ALLOWED_USER_ROLES:
            raise ValueError("Role must be super_admin or staff")
        return value


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
