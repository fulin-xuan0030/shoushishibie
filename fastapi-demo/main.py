import io
import mimetypes
import os
from collections import Counter
from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

import auth
import captures
import computer_control
import crud
import experiments
import hard_cases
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
        if "image_path" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN image_path VARCHAR(255) NULL"))
        if "predicted_label" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN predicted_label VARCHAR(50) NULL"))
        if "review_status" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN review_status VARCHAR(20) NULL"))
        if "backfill_path" not in columns:
            connection.execute(text("ALTER TABLE gesture_records ADD COLUMN backfill_path VARCHAR(255) NULL"))
    # 历史记录回填：predicted_label 取当时的识别类别，review_status 默认 pending
    with engine.begin() as connection:
        connection.execute(text(
            "UPDATE gesture_records SET predicted_label = gesture_name "
            "WHERE predicted_label IS NULL AND gesture_name IS NOT NULL"
        ))
        connection.execute(text(
            "UPDATE gesture_records SET review_status = 'pending' WHERE review_status IS NULL"
        ))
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
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
        image_format = image.format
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

    image_path = captures.save_capture(raw, captures.suffix_for_format(image_format))
    record = schemas.GestureCreate(
        gesture_name=gesture_name,
        confidence=round(confidence, 4),
        image_name=file.filename,
        image_path=image_path,
    )
    return crud.create_record(db, record, user.id, model_key)


@app.post("/control/actions")
def control_computer(
    data: schemas.ControlActionRequest,
    user: models.User = Depends(auth.get_current_user),
):
    try:
        label = computer_control.execute_action(data.action)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail="本机键盘控制失败：" + str(error))
    return {"message": "已执行：" + label, "action": data.action}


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


@app.get("/records/{record_id}/image")
def read_record_image(
    record_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(auth.get_current_user),
):
    """读取识别时的原图；归属校验与记录一致，防止越权访问他人抓帧。"""
    record = get_accessible_record(db, record_id, user)
    path = captures.resolve_capture(record.image_path)
    if path is None:
        raise HTTPException(status_code=404, detail="该记录没有原图或图片文件已丢失")
    media_type, _ = mimetypes.guess_type(path.name)
    return FileResponse(path, media_type=media_type or "image/jpeg")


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
    deleted = crud.delete_record(db, db_record)
    captures.delete_capture(deleted.image_path)
    return {"message": "删除成功", "record": deleted}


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
    user_records = db.query(models.GestureRecord).filter(
        models.GestureRecord.user_id == user.id
    ).all()
    for record in user_records:
        captures.delete_capture(record.image_path)
    db.query(models.GestureRecord).filter(models.GestureRecord.user_id == user.id).delete()
    db.delete(user)
    db.commit()
    return {"message": "用户及其识别记录、原图已删除"}


@app.get("/admin/hard-cases")
def admin_hard_cases(
    status: str | None = None,
    misclassified: int | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    """带原图的识别记录 = 难例候选池；可按回流状态过滤。"""
    query = (
        db.query(models.GestureRecord, models.User.username)
        .outerjoin(models.User, models.GestureRecord.user_id == models.User.id)
        .filter(models.GestureRecord.image_path.isnot(None))
    )
    all_rows = query.all()
    counts = {"pending": 0, "backfilled": 0, "skipped": 0}
    misclassified = 0
    for record, _ in all_rows:
        state = record.review_status or "pending"
        counts[state] = counts.get(state, 0) + 1
        if record.predicted_label and record.gesture_name != record.predicted_label:
            misclassified += 1

    if status and status in ("pending", "backfilled", "skipped"):
        query = query.filter(models.GestureRecord.review_status == status)
    if misclassified:
        query = query.filter(
            models.GestureRecord.predicted_label.isnot(None),
            models.GestureRecord.gesture_name != models.GestureRecord.predicted_label,
        )
    rows = query.order_by(models.GestureRecord.created_at.desc()).offset(skip).limit(limit).all()

    items = [
        schemas.HardCaseResponse(
            id=record.id,
            gesture_name=record.gesture_name,
            confidence=record.confidence,
            image_name=record.image_name,
            image_path=record.image_path,
            user_id=record.user_id,
            model_key=record.model_key,
            predicted_label=record.predicted_label,
            review_status=record.review_status or "pending",
            backfill_path=record.backfill_path,
            created_at=record.created_at,
            is_misclassified=bool(
                record.predicted_label and record.gesture_name != record.predicted_label
            ),
            username=username,
        )
        for record, username in rows
    ]
    return {
        "summary": {
            "total": len(all_rows),
            "pending": counts["pending"],
            "backfilled": counts["backfilled"],
            "skipped": counts["skipped"],
            "misclassified": misclassified,
        },
        "labels": hard_cases.list_labels(),
        "datasets": hard_cases.dataset_overview(),
        "items": items,
    }


@app.post("/admin/hard-cases/{record_id}/backfill")
def admin_backfill_hard_case(
    record_id: int,
    data: schemas.HardCaseBackfill,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    """把某条难例原图按选定标签写回训练集。"""
    record = db.get(models.GestureRecord, record_id)
    if record is None or not record.image_path:
        raise HTTPException(status_code=404, detail="记录不存在或没有原图")
    source = captures.resolve_capture(record.image_path)
    if source is None:
        raise HTTPException(status_code=404, detail="原图文件已丢失")
    label = data.label.strip()
    if label not in hard_cases.list_labels():
        raise HTTPException(status_code=400, detail="不支持的标签：%s" % label)
    try:
        result = hard_cases.write_back(source, label, record.id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error))

    record.gesture_name = label
    record.review_status = "backfilled"
    record.backfill_path = result["path"]
    db.commit()
    result["record_id"] = record.id
    return result


@app.post("/admin/hard-cases/{record_id}/undo")
def admin_undo_backfill(
    record_id: int,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    """撤销写回：删除训练集里的副本，状态回到待处理。"""
    record = db.get(models.GestureRecord, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    removed = hard_cases.remove_backfill(record.backfill_path)
    record.backfill_path = None
    record.review_status = "pending"
    db.commit()
    return {"message": "已撤销写回" if removed else "已重置状态（训练副本可能已不存在）"}


@app.post("/admin/hard-cases/{record_id}/skip")
def admin_skip_hard_case(
    record_id: int,
    data: schemas.HardCaseSkip,
    db: Session = Depends(get_db),
    admin: models.User = Depends(auth.require_admin),
):
    """标记为已忽略，不再出现在待处理列表。"""
    record = db.get(models.GestureRecord, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    record.review_status = "skipped"
    db.commit()
    return {"message": "已标记忽略"}


@app.get("/admin/experiments")
def admin_experiments(admin: models.User = Depends(auth.require_admin)):
    """训练实验看板：扫描所有模型权重的元数据并汇总。"""
    return experiments.list_experiments()


@app.get("/admin/experiments/{exp_id}/history")
def admin_experiment_history(exp_id: str, admin: models.User = Depends(auth.require_admin)):
    """单个实验的逐 epoch 训练曲线。"""
    try:
        return experiments.get_history(exp_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/admin/experiments/{exp_id}/confusion")
def admin_experiment_confusion(exp_id: str, admin: models.User = Depends(auth.require_admin)):
    """在统一测试集上现算混淆矩阵（带缓存，首次约需数秒）。"""
    try:
        return experiments.compute_confusion(exp_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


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
