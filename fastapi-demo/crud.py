from sqlalchemy.orm import Session

from models import GestureRecord
from schemas import GestureCreate, GestureUpdate


def get_record(db: Session, record_id: int):
    return db.query(GestureRecord).filter(GestureRecord.id == record_id).first()


def get_records(db: Session, user, skip: int = 0, limit: int = 100):
    query = db.query(GestureRecord)
    if user.role != "admin":
        query = query.filter(GestureRecord.user_id == user.id)
    return query.order_by(GestureRecord.id.desc()).offset(skip).limit(limit).all()


def create_record(db: Session, record: GestureCreate, user_id: int, model_key: str):
    db_record = GestureRecord(
        gesture_name=record.gesture_name,
        confidence=record.confidence,
        image_name=record.image_name,
        image_path=record.image_path,
        user_id=user_id,
        model_key=model_key,
        predicted_label=record.gesture_name,
        review_status="pending",
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record


def update_record(db: Session, db_record: GestureRecord, record: GestureUpdate):
    db_record.gesture_name = record.gesture_name
    db_record.confidence = record.confidence
    db.commit()
    db.refresh(db_record)
    return db_record


def delete_record(db: Session, db_record: GestureRecord):
    db.delete(db_record)
    db.commit()
    return db_record
