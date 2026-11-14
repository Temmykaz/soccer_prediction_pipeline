"""Application logging configuration."""
import logging
from pathlib import Path


def configure_logging(project_root: Path, settings: dict) -> None:
    log_settings = settings.get("logging", {})
    log_dir = project_root / log_settings.get("directory", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / log_settings.get("filename", "pipeline.log")
    level_name = str(log_settings.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
