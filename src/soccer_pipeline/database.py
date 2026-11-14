"""SQLite database connection and minimal foundation schema."""
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


def create_database_engine(database_url: str, project_root: Path) -> Engine:
    """Create a SQLAlchemy engine; ensure local SQLite directory exists."""
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:////"):
        relative_path = database_url.removeprefix("sqlite:///")
        if relative_path != ":memory:":
            db_path = (project_root / relative_path).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)

    return create_engine(database_url, future=True)


def initialise_database(engine: Engine) -> None:
    """Create a small operational table to verify persistence.

    Match and statistics tables belong to the data-engineering milestone.
    """
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    status TEXT NOT NULL,
                    message TEXT
                )
                """
            )
        )


def check_database_connection(engine: Engine) -> bool:
    with engine.connect() as connection:
        return connection.execute(text("SELECT 1")).scalar_one() == 1
