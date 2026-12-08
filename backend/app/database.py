from pathlib import Path
import shutil
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import DATABASE_URL


class Base(DeclarativeBase):
    pass


database_url = make_url(DATABASE_URL)
sqlite_database_path: Path | None = None
if database_url.drivername.startswith("sqlite") and database_url.database:
    sqlite_database_path = Path(database_url.database)
    if sqlite_database_path.name != ":memory:":
        sqlite_database_path.parent.mkdir(parents=True, exist_ok=True)
        pending_import_path = sqlite_database_path.parent / "pending-import.db"
        if pending_import_path.exists():
            backup_dir = sqlite_database_path.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
            if sqlite_database_path.exists():
                backup_path = backup_dir / f"app-before-import-{timestamp}.db"
                shutil.copy2(sqlite_database_path, backup_path)
            shutil.move(str(pending_import_path), str(sqlite_database_path))

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_sqlite_database_path() -> Path:
    if sqlite_database_path is None or sqlite_database_path.name == ":memory:":
        raise RuntimeError("Database file export is only available for file-based SQLite.")
    return sqlite_database_path


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_database_tables():
    # Import models so SQLAlchemy knows which tables to create.
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    add_missing_sqlite_columns()
    seed_default_user_accounts()


def add_missing_sqlite_columns():
    """Add Sprint-phase columns when using an existing local SQLite file."""

    if engine.dialect.name != "sqlite":
        return

    table_columns = {
        "fusion_events": {
            "class_scores": "JSON NOT NULL DEFAULT '[]'",
        },
        "question_markers": {
            "question_text": "TEXT DEFAULT ''",
            "tag": "VARCHAR(80)",
        },
        "notes": {
            "timestamp": "FLOAT DEFAULT 0.0",
            "related_event_id": "VARCHAR(80)",
        },
        "cases": {
            "case_notes": "TEXT DEFAULT ''",
        },
        "sessions": {
            "is_archived": "BOOLEAN NOT NULL DEFAULT 0",
            "session_purpose": "VARCHAR(40) NOT NULL DEFAULT 'operational_review'",
            "facial_machine_mode": "VARCHAR(60) NOT NULL DEFAULT 'v1'",
        },
    }

    with engine.begin() as connection:
        for table_name, expected_columns in table_columns.items():
            existing_rows = connection.execute(text(f"PRAGMA table_info({table_name})"))
            existing_columns = {row[1] for row in existing_rows}
            # create_database_tables() normally creates every mapped table first,
            # but migration helpers are also used by isolated compatibility tests
            # and maintenance tooling. A missing table must not be treated as an
            # empty table, because SQLite cannot ALTER a table that does not exist.
            if not existing_columns:
                continue

            for column_name, column_sql in expected_columns.items():
                if column_name not in existing_columns:
                    connection.execute(
                        text(
                            f"ALTER TABLE {table_name} "
                            f"ADD COLUMN {column_name} {column_sql}"
                        )
                    )


def seed_default_user_accounts():
    from app.services.user_service import seed_default_users

    db = SessionLocal()
    try:
        seed_default_users(db)
    finally:
        db.close()
