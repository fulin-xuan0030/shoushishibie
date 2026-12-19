from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=6, max_length=72)


class LoginRequest(BaseModel):
    username: str
    password: str


class UserResponse(BaseModel):
    id: int
    username: str
    role: Literal["user", "admin"]
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None = None

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class PasswordChange(BaseModel):
    old_password: str
    new_password: str = Field(min_length=6, max_length=72)


class AdminUserCreate(RegisterRequest):
    role: Literal["user", "admin"] = "user"


class AdminUserUpdate(BaseModel):
    role: Literal["user", "admin"] | None = None
    is_active: bool | None = None


class PasswordReset(BaseModel):
    new_password: str = Field(min_length=6, max_length=72)


class ModelConfig(BaseModel):
    default_model: str


class ControlActionRequest(BaseModel):
    action: Literal[
        "play_pause",
        "enter",
        "escape",
        "next",
        "previous",
        "volume_up",
        "volume_down",
        "mute",
    ]


class GestureBase(BaseModel):
    gesture_name: str = Field(min_length=1, max_length=50)
    confidence: float = Field(ge=0, le=1)


class GestureCreate(GestureBase):
    image_name: str | None = None
    image_path: str | None = None


class GestureUpdate(GestureBase):
    pass


class GestureResponse(GestureBase):
    id: int
    image_name: str | None = None
    image_path: str | None = None
    user_id: int | None = None
    model_key: str | None = None
    predicted_label: str | None = None
    review_status: str | None = None
    backfill_path: str | None = None
    created_at: datetime

    class Config:
        from_attributes = True


class HardCaseResponse(GestureResponse):
    """难例条目：在记录基础上带出是否误判与归属用户。"""
    is_misclassified: bool = False
    username: str | None = None


class HardCaseBackfill(BaseModel):
    label: str = Field(min_length=1, max_length=50)


class HardCaseSkip(BaseModel):
    reason: str | None = None
