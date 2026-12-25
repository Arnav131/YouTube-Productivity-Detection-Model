"""
Central configuration for the local-first FastAPI backend.

Supports environment overrides (useful for isolated pytest runs without
polluting live data/events/*.jsonl files).
"""

from __future__ import annotations

import os
from datetime import timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "Kuro YouTube Productivity Intelligence API"
APP_VERSION = "0.3.0"
SCHEMA_VERSION = "1.0"

# Fixed IST (+05:30) fallback avoids missing tzdata issues on Windows minimal installs
DEFAULT_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def get_data_dir() -> Path:
    override = os.getenv("KURO_YT_DATA_DIR")
    return Path(override) if override else ROOT / "data"


def get_events_dir() -> Path:
    return get_data_dir() / "events"


def get_evaluation_dir() -> Path:
    return get_data_dir() / "evaluation"


def get_processed_dir() -> Path:
    return get_data_dir() / "processed"


def get_models_general_dir() -> Path:
    override = os.getenv("KURO_YT_GENERAL_MODELS_DIR")
    return Path(override) if override else ROOT / "backend" / "models" / "general"


def get_models_personal_dir() -> Path:
    override = os.getenv("KURO_YT_PERSONAL_MODELS_DIR")
    return Path(override) if override else ROOT / "backend" / "models" / "personal"


def get_policy_path() -> Path:
    override = os.getenv("KURO_YT_POLICY_PATH")
    return Path(override) if override else ROOT / "config" / "personal_policy.json"


def get_local_admin_token() -> str | None:
    """Optional extra token required for /training/retrain and /training/rollback."""
    val = os.getenv("KURO_YT_ADMIN_TOKEN", "").strip()
    return val or None
