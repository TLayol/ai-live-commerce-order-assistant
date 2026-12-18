# ==============================================================================
# FILE: backend/database.py
# MỤC ĐÍCH: Khởi tạo kết nối SQLite và quản lý Session CSDL SQLAlchemy
# ==============================================================================
from __future__ import annotations

from collections.abc import Generator
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

# Đường dẫn thư mục dữ liệu cục bộ data/
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Kết nối file SQLite database commerce.db
DEFAULT_DB_PATH = (DATA_DIR / "commerce.db").as_posix()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip() or f"sqlite:///{DEFAULT_DB_PATH}"

# Với SQLite, cần check_same_thread=False để hỗ trợ đa luồng trong FastAPI
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    if type(dbapi_connection).__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Lớp cơ sở cho toàn bộ các model ORM SQLAlchemy"""
    pass


def get_db() -> Generator[Session, None, None]:
    """Dependency cung cấp session kết nối database cho từng HTTP request"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
