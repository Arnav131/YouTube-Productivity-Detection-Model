import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from backend.ml.preprocessing import FORBIDDEN_FEATURE_COLUMNS, clean_text

ROOT = Path(__file__).resolve().parents[1]
GENERAL_MODELS_DIR = ROOT / "backend" / "models" / "general"


def test_clean_text_removes_urls_and_normalizes_hashtags():
    raw = "  Learn #Python Fast!! https://example.com/course   #AI_Agents\t\n"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "#" not in cleaned
    assert "Python" in cleaned
    assert "AI_Agents" in cleaned
    assert "  " not in cleaned


def test_active_general_model_bundle_and_checksum():
    active_path = GENERAL_MODELS_DIR / "active.json"
    assert active_path.is_file(), "active.json missing"
    active = json.loads(active_path.read_text(encoding="utf-8"))

    manifest_path = GENERAL_MODELS_DIR / active["manifest_path"]
    pipeline_path = GENERAL_MODELS_DIR / active["pipeline_path"]
    assert manifest_path.is_file()
    assert pipeline_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["feature_mode"] == "title_only"
    assert "channel_id" in manifest["excluded_columns"]
    for col in FORBIDDEN_FEATURE_COLUMNS:
        assert col in manifest["excluded_columns"]

    # Verify artifact SHA256 integrity
    h = hashlib.sha256(pipeline_path.read_bytes()).hexdigest()
    assert h == manifest["pipeline_sha256"]


def test_loaded_pipeline_outputs_calibrated_probabilities():
    active = json.loads((GENERAL_MODELS_DIR / "active.json").read_text(encoding="utf-8"))
    pipe = joblib.load(GENERAL_MODELS_DIR / active["pipeline_path"])

    samples = [
        "Build a FastAPI REST API with Python Tutorial",
        "World History of Ancient Rome Documentary",
        "IPL Cricket Final Highlights Funny Moments",
    ]
    preds = pipe.predict(samples)
    probs = pipe.predict_proba(samples)

    assert len(preds) == 3
    assert probs.shape == (3, 3)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # Clear technical title -> class 0, clear entertainment title -> class 2
    assert int(preds[0]) == 0
    assert int(preds[2]) == 2
