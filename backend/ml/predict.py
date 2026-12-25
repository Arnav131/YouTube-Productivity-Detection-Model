"""
General 3-Class YouTube Content Predictor loader & wrapper.

Loads the active versioned scikit-learn Pipeline defined by
backend/models/general/active.json. Raises ModelUnavailableError cleanly
if missing or corrupted so the FastAPI layer can return HTTP 503.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.config import get_models_general_dir
from backend.ml.evaluate import LABEL_NAMES
from backend.ml.preprocessing import clean_text


class ModelUnavailableError(RuntimeError):
    """Raised when no valid general content model can be loaded."""


@dataclass(frozen=True)
class GeneralPrediction:
    content_class: int
    content_category: str
    confidence: float
    class_probabilities: dict[str, float]
    model_version: str


class GeneralContentPredictor:
    def __init__(self, models_dir: Path | None = None):
        self._override_dir = models_dir
        self._lock = threading.Lock()
        self._cached_dir: Path | None = None
        self._cached_version: str | None = None
        self._pipeline = None
        self._manifest: dict[str, Any] = {}

    @property
    def models_dir(self) -> Path:
        return self._override_dir or get_models_general_dir()

    def _load_if_needed(self) -> None:
        base = self.models_dir
        active_path = base / "active.json"
        if not active_path.is_file():
            raise ModelUnavailableError(f"Active model pointer not found: {active_path}")

        try:
            active = json.loads(active_path.read_text(encoding="utf-8"))
            version = active["active_version"]
            manifest_path = base / active["manifest_path"]
            pipeline_path = base / active["pipeline_path"]
        except (KeyError, json.JSONDecodeError, OSError) as exc:
            raise ModelUnavailableError(f"Invalid active model pointer: {exc}") from exc

        if (
            self._pipeline is not None
            and self._cached_dir == base
            and self._cached_version == version
        ):
            return

        if not pipeline_path.is_file() or not manifest_path.is_file():
            raise ModelUnavailableError(f"Model artifact files missing for version {version}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pipe = joblib.load(pipeline_path)
        except Exception as exc:
            raise ModelUnavailableError(f"Failed loading model {version}: {exc}") from exc

        self._cached_dir = base
        self._cached_version = version
        self._manifest = manifest
        self._pipeline = pipe

    def status(self) -> dict[str, Any]:
        with self._lock:
            try:
                self._load_if_needed()
                return {
                    "loaded": True,
                    "active_version": self._cached_version,
                    "model_name": self._manifest.get("model_name"),
                    "model_family": self._manifest.get("model_family"),
                    "feature_mode": self._manifest.get("feature_mode"),
                    "val_metrics": self._manifest.get("val_metrics"),
                    "test_metrics": self._manifest.get("test_metrics"),
                }
            except ModelUnavailableError as exc:
                return {
                    "loaded": False,
                    "active_version": None,
                    "error": str(exc),
                }

    def predict(self, title: str) -> GeneralPrediction:
        cleaned = clean_text(title)
        if not cleaned:
            raise ValueError("Video title cannot be empty after cleaning")

        with self._lock:
            self._load_if_needed()
            pipe = self._pipeline
            version = self._cached_version or "unknown"

        probs = np.asarray(pipe.predict_proba([cleaned])[0], dtype=float)
        probs = np.clip(probs, 0.0, 1.0)
        total = float(probs.sum())
        if total > 0:
            probs = probs / total

        pred_class = int(np.argmax(probs))
        confidence = round(float(probs[pred_class]), 4)
        prob_map = {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(len(LABEL_NAMES))}

        return GeneralPrediction(
            content_class=pred_class,
            content_category=LABEL_NAMES[pred_class],
            confidence=confidence,
            class_probabilities=prob_map,
            model_version=version,
        )


_DEFAULT_PREDICTOR = GeneralContentPredictor()


def get_general_predictor() -> GeneralContentPredictor:
    return _DEFAULT_PREDICTOR
