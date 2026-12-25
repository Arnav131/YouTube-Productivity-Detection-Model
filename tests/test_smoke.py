import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_python_version_supported():
    assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version}"


def test_required_directories_exist():
    expected = [
        "config",
        "chrome-extension",
        "backend/api",
        "backend/ml",
        "backend/storage",
        "backend/dashboard",
        "backend/models/general",
        "backend/models/personal",
        "data/original",
        "data/processed",
        "data/events",
        "data/evaluation",
        "notebooks",
        "docs",
        "tests",
    ]
    missing = [rel for rel in expected if not (ROOT / rel).is_dir()]
    assert not missing, f"Missing directories: {missing}"


def test_core_imports_available():
    import datasets  # noqa: F401
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    import joblib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
    import pydantic  # noqa: F401
    import sklearn  # noqa: F401
    import uvicorn  # noqa: F401


def test_personal_policy_schema():
    policy_path = ROOT / "config" / "personal_policy.json"
    assert policy_path.is_file()
    policy = json.loads(policy_path.read_text(encoding="utf-8"))

    assert policy["schema_version"] == "1.0"
    assert 0.0 < policy["confidence_threshold"] < 1.0
    defaults = policy["category_defaults"]
    assert set(defaults.keys()) == {
        "technical_education",
        "other_educational",
        "entertainment",
    }
    assert defaults["technical_education"] == "productive"
    assert defaults["other_educational"] == "uncertain"
    assert defaults["entertainment"] == "unproductive"
    assert policy["retraining"]["min_confirmed_examples"] >= 10
    assert policy["retraining"]["min_per_class"] >= 5


def test_gitignore_protects_private_data_and_raw_dataset():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in [
        ".venv/",
        ".env",
        "data/original/*",
        "data/processed/*",
        "data/events/*",
        "data/evaluation/*",
        "backend/models/personal/*",
    ]:
        assert pattern in gitignore, f"Missing .gitignore safeguard: {pattern}"
