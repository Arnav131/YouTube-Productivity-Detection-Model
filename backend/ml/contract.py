"""
Reusable v1 classification contract exported for external app integration.

Both the FastAPI endpoint (POST /api/v1/youtube/classify) and any external
caller importing this module produce the exact same JSON schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from backend.config import DEFAULT_TZ, SCHEMA_VERSION
from backend.ml.policy_engine import decide_personal_productivity
from backend.ml.predict import GeneralContentPredictor, get_general_predictor


def classify_video(
    *,
    video_id: str,
    title: str,
    user_override: dict[str, Any] | None = None,
    predictor: GeneralContentPredictor | None = None,
    personal_model_fn=None,
) -> dict[str, Any]:
    pred_engine = predictor or get_general_predictor()
    prediction = pred_engine.predict(title)
    decision = decide_personal_productivity(
        video_id=video_id,
        title=title,
        prediction=prediction,
        user_override=user_override,
        personal_model_fn=personal_model_fn,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "video_id": video_id,
        "content_class": prediction.content_class,
        "content_category": prediction.content_category,
        "confidence": prediction.confidence,
        "class_probabilities": prediction.class_probabilities,
        "personal_productivity": decision.personal_productivity,
        "decision_source": decision.decision_source,
        "needs_feedback": decision.needs_feedback,
        "model_version": prediction.model_version,
        "personal_model_version": decision.personal_model_version,
        "reason": decision.reason,
        "timestamp": datetime.now(DEFAULT_TZ).isoformat(),
    }
