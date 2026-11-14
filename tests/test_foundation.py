from pathlib import Path

from sqlalchemy import create_engine, text

from soccer_pipeline.config import load_settings
from soccer_pipeline.database import (
    check_database_connection,
    initialise_database,
)


def test_settings_load():
    settings = load_settings()
    assert settings["app"]["name"] == "soccer_prediction_pipeline"
    assert settings["database"]["url"]


def test_database_initialisation(tmp_path: Path):
    db_file = tmp_path / "test_soccer.db"
    engine = create_engine(f"sqlite:///{db_file}", future=True)

    try:
        assert check_database_connection(engine)
        initialise_database(engine)

        with engine.connect() as connection:
            result = connection.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name='pipeline_runs'"
                )
            ).scalar_one_or_none()

        assert result == "pipeline_runs"
    finally:
        engine.dispose()
