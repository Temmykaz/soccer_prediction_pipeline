"""Load application settings and environment variables."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_settings(settings_path: Path | None = None) -> dict[str, Any]:
    """Load YAML settings, then apply supported environment overrides."""
    load_dotenv(PROJECT_ROOT / ".env")

    path = settings_path or DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file) or {}

    settings.setdefault("app", {})
    settings.setdefault("database", {})
    settings.setdefault("logging", {})

    settings["app"]["environment"] = os.getenv(
        "APP_ENV", settings["app"].get("environment", "development")
    )
    settings["logging"]["level"] = os.getenv(
        "LOG_LEVEL", settings["logging"].get("level", "INFO")
    )
    settings["database"]["url"] = os.getenv(
        "DATABASE_URL", settings["database"].get("url")
    )

    if not settings["database"]["url"]:
        raise ValueError("Database URL is missing from configuration.")

    return settings
