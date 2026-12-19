import io
import os
from collections import Counter
from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

import auth
import crud
import models
import predictor
import schemas
from database import engine, get_db, SessionLocal


def initialize_database():
    """创建新表，并为已有数据库做只增不删的字段升级。"""
    models.Base.metadata.create_all(bind=engine)
    columns = {column["name"] for column in inspect(engine).get_columns("gesture_records")}
    with engine.begin() as connection:
        if "user_id" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN user_id INT NULL"))
        if "model_key" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN model_key VARCHAR(50) NULL"))
    indexes = {index["name"] for index in inspect(engine).get_indexes("gesture_records")}
    if "ix_gesture_records_user_id" not in indexes:
        with engine.begin() as connection:
            connection.execute(text("CREATE INDEX ix_gesture_records_user_id ON gesture_records (user_id)"))


def seed_admin(db: Session):
    if db.query(models.User).filter(models.User.role == "admin").first():
        return
    username = os.getenv("ADMIN_USERNAME", "admin")
    user = db.query(models.User).filter(models.User.username == username).first()
    if user:
        user.role = "admin"
        user.is_active = True
    else:
        user = models.User(
            username=username,
            password_hash=auth.hash_password(os.getenv("ADMIN_PASSWORD", "Admin123!")),
            role="admin",
            is_active=True,
        )
        db.add(user)
    db.commit()


initialize_database()
with SessionLocal() as db:
    seed_admin(db)

app = FastAPI(
    title="手语沟通系统",
    description="用户端手语翻译与管理端识别记录、统计、用户和模型配置 API",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_default_model(db: Session):
    setting = db.get(models.SystemSetting, "default_model")
    if setting and setting.value in predictor.MODEL_REGISTRY:
        return setting.value
    return predictor.DEFAULT_MODEL


def get_accessible_record(db: Session, record_id: int, user: models.User):
    record = crud.get_record(db, record_id)
    if record is None or (user.role != "admin" and record.user_id != user.id):
        raise HTTPException(status_code=404, detail="识别记录不存在")
    return record


@app.get("/")
def read_root():
    return {"message": "欢迎使用手语沟通系统 API"}


@app.post("/auth/register", response_model=schemas.TokenResponse)
def register(data: schemas.RegisterRequest, db: Session = Depends(get_db)):
    username = data.username.strip()
    if len(username) < 3:
        raise HTTPException(status_code=422, detail="用户名至少 3 个字符")
    if db.query(models.User).filter(models.User.username == username).first():
        raise HTTPException(status_code=409, detail="用户名已存在")
    user = models.User(
        username=username,
        password_hash=auth.hash_password(data.password),
        role="user",
        is_active=True,
        last_login_at=datetime.now(),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"access_token": auth.create_token(user), "user": user}


@app.post("/auth/login", response_model=schemas.TokenResponse)
def login(data: schemas.LoginRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.username == data.username.strip()).first()
    if user is None or not auth.verify_password(data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="账号已停用，请联系管理员")
    user.last_login_at = datetime.now()
    db.commit()
    return {"access_token": auth.create_token(user), "user": user}


@app.get("/auth/me", response_model=schemas.UserResponse)
def read_me(user: models.User = Depends(auth.get_current_user)):
    return user


@app.post("/auth/change-password")
def change_password(
    data: schemas.PasswordChange,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    if not auth.verify_password(data.old_password, user.password_hash):
        raise HTTPException(status_code=400, detail="原密码错误")
    user.password_hash = auth.hash_password(data.new_password)
    db.commit()
    return {"message": "密码修改成功"}


@app.get("/models")
def read_models(
    db: Session = Depends(get_db), user: models.User = Depends(auth.get_current_user)
):
    return {"default": get_default_model(db), "models": predictor.list_models()}


@app.post("/predict", response_model=schemas.GestureResponse)
async def predict_gesture(
    file: UploadFile = File(...),
    model: str | None = None,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    try:
        image = Image.open(io.BytesIO(await file.read()))
        image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="图片无法解析，请上传 jpg/png 等图片文件")

    model_key = model or get_default_model(db)
    try:
        model_engine = predictor.get_predictor(model_key)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    try:
        gesture_name, confidence = model_engine.predict(image)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    record = schemas.GestureCreate(
        gesture_name=gesture_name,
        confidence=round(confidence, 4),
        image_name=file.filename,
    )
    return crud.create_record(db, record, user.id, model_key)


@app.get("/records", response_model=list[schemas.GestureResponse])
def read_records(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    return crud.get_records(db, user, skip=skip, limit=limit)


@app.get("/records/{record_id}", response_model=schemas.GestureResponse)
def read_record(
    record_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    return get_accessible_record(db, record_id, user)


@app.put("/records/{record_id}", response_model=schemas.GestureResponse)
def update_record(
    record_id: int,
    record: schemas.GestureUpdate,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    db_record = get_accessible_record(db, record_id, user)
    return crud.update_record(db, db_record, record)


@app.delete("/records/{record_id}")
def delete_record(
    record_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    db_record = get_accessible_record(db, record_id, user)
    return {"message": "删除成功", "record": crud.delete_record(db, db_record)}


@app.get("/admin/stats")
def admin_stats(
    db: Session = Depends(get_db), admin: models.User = Depends(auth.require_admin)
):
    records = db.query(models.GestureRecord).all()
    users = db.query(models.User).all()
    today = datetime.now().date()
    days = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    daily_counts = Counter(record.created_at.date() for record in records)
    return {
        "total_records": len(records),
        "today_records": daily_counts[today],
        "total_users": len(users),
        "active_users": sum(user.is_active for user in users),
        "gestures": Counter(record.gesture_name for record in records).most_common(8),
        "models": Counter(record.model_key or "历史记录" for record in records).most_common(),
        "daily": [
            {"date": day.isoformat(), "count": daily_counts[day]}
            for day in days
        ],
    }


@app.get("/admin/users", response_model=list[schemas.UserResponse])
def admin_users(
    db: Session = Depends(get_db), admin: models.User = Depends(auth.require_admin)
):
    return db.query(models.User).order_by(models.User.id).all()


@app.post("/admin/users", response_model=schemas.UserResponse)
def admin_create_user(
    data: schemas.AdminUserCreate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    username = data.username.strip()
    if len(username) < 3:
        raise HTTPException(status_code=422, detail="用户名至少 3 个字符")
    if db.query(models.User).filter(models.User.username == username).first():
        raise HTTPException(status_code=409, detail="用户名已存在")
    user = models.User(
        username=username,
        password_hash=auth.hash_password(data.password),
        role=data.role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.put("/admin/users/{user_id}", response_model=schemas.UserResponse)
def admin_update_user(
    user_id: int,
    data: schemas.AdminUserUpdate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    user = db.get(models.User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    removes_admin = user.role == "admin" and (
        data.role == "user" or data.is_active is False
    )
    if removes_admin:
        admin_count = db.query(models.User).filter(
            models.User.role == "admin", models.User.is_active.is_(True)
        ).count()
        if admin_count <= 1:
            raise HTTPException(status_code=400, detail="必须保留至少一名启用中的管理员")
    if data.role is not None:
        user.role = data.role
    if data.is_active is not None:
        user.is_active = data.is_active
    db.commit()
    db.refresh(user)
    return user


@app.post("/admin/users/{user_id}/reset-password")
def admin_reset_password(
    user_id: int,
    data: schemas.PasswordReset,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    user = db.get(models.User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    user.password_hash = auth.hash_password(data.new_password)
    db.commit()
    return {"message": "密码已重置"}


@app.delete("/admin/users/{user_id}")
def admin_delete_user(
    user_id: int,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="不能删除当前登录的管理员")
    user = db.get(models.User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    if user.role == "admin":
        admin_count = db.query(models.User).filter(models.User.role == "admin").count()
        if admin_count <= 1:
            raise HTTPException(status_code=400, detail="必须保留至少一名管理员")
    db.query(models.GestureRecord).filter(models.GestureRecord.user_id == user.id).delete()
    db.delete(user)
    db.commit()
    return {"message": "用户及其识别记录已删除"}


@app.put("/admin/model", response_model=schemas.ModelConfig)
def admin_set_model(
    data: schemas.ModelConfig,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    if data.default_model not in predictor.MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail="不支持的模型")
    available = {item["key"]: item["available"] for item in predictor.list_models()}
    if not available[data.default_model]:
        raise HTTPException(status_code=400, detail="该模型权重文件未就绪")
    setting = db.get(models.SystemSetting, "default_model")
    if setting is None:
        setting = models.SystemSetting(key="default_model", value=data.default_model)
        db.add(setting)
    else:
        setting.value = data.default_model
    db.commit()
    return data
