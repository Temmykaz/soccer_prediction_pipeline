"""Milestone 1 command-line health check."""
import logging
from pathlib import Path

from soccer_pipeline.config import PROJECT_ROOT, load_settings
from soccer_pipeline.database import (
    check_database_connection,
    create_database_engine,
    initialise_database,
)
from soccer_pipeline.logging_config import configure_logging

logger = logging.getLogger(__name__)


def run_health_check() -> None:
    settings = load_settings()
    configure_logging(PROJECT_ROOT, settings)

    logger.info("Starting %s health check", settings["app"]["name"])
    engine = create_database_engine(settings["database"]["url"], PROJECT_ROOT)

    try:
        if not check_database_connection(engine):
            raise RuntimeError("Database connectivity check returned an unexpected result.")

        initialise_database(engine)
        logger.info("Configuration loaded successfully.")
        logger.info("Database connection successful.")
        logger.info("Database initialised successfully.")
        logger.info("Milestone 1 pipeline health check passed.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    run_health_check()
