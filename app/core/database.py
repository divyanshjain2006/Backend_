from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import BASE_DIR, settings


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 declarative base for all domain models."""


def resolve_database_url(database_url: str) -> str:
    """Resolve relative SQLite paths against BASE_DIR regardless of launch CWD."""
    if database_url.startswith("sqlite:///./"):
        rel_path = database_url.removeprefix("sqlite:///./")
        abs_path = (BASE_DIR / rel_path).resolve()
        return f"sqlite:///{abs_path}"
    return database_url


def create_db_engine(database_url: str) -> Engine:
    """Create a synchronous SQLAlchemy 2.0 engine for SQLite or PostgreSQL."""
    resolved_url = resolve_database_url(database_url)
    is_sqlite = resolved_url.startswith("sqlite")
    connect_args: dict = {}

    if is_sqlite:
        connect_args["check_same_thread"] = False
        # Ensure parent directory exists for file-backed SQLite databases.
        if resolved_url.startswith("sqlite:///") and ":memory:" not in resolved_url:
            db_path = Path(resolved_url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(resolved_url, connect_args=connect_args, future=True)

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    return create_engine(database_url, pool_pre_ping=True, future=True)


engine = create_db_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


_schema_initialized = False


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables if they do not exist."""
    global _schema_initialized
    import app.models.domain  # noqa: F401

    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    if target_engine is None:
        _schema_initialized = True


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    if not _schema_initialized and not inspect(engine).has_table("raw_assets"):
        init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
