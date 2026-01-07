from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from settings.config import settings
from ..models.base import Base
from ..models import *


engine = create_engine(settings.get_database_url, echo=False)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Tạo tất cả bảng trong database nếu chưa tồn tại."""
    Base.metadata.create_all(bind=engine)
