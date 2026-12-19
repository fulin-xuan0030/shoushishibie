from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String

from database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(30), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=datetime.now)
    last_login_at = Column(DateTime, nullable=True)


class GestureRecord(Base):
    """手势识别记录；升级前的无归属记录仅管理员可见。"""

    __tablename__ = "gesture_records"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    gesture_name = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    image_name = Column(String(255), nullable=True)
    image_path = Column(String(255), nullable=True)
    user_id = Column(Integer, nullable=True, index=True)
    model_key = Column(String(50), nullable=True)
    predicted_label = Column(String(50), nullable=True)
    review_status = Column(String(20), nullable=True, default="pending")
    backfill_path = Column(String(255), nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.now)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key = Column(String(50), primary_key=True)
    value = Column(String(255), nullable=False)
