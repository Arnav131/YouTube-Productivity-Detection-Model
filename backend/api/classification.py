from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.ml.contract import classify_video
from backend.ml.personal_model import get_personal_predictor
from backend.ml.predict import ModelUnavailableError
from backend.schemas import ClassifyRequest, ClassifyResponse
from backend.storage.event_store import record_prediction
from backend.storage.feedback_store import latest_feedback_map

router = APIRouter(prefix="/api/v1/youtube", tags=["classification"])


@router.post("/classify", response_model=ClassifyResponse)
def classify_youtube_video(req: ClassifyRequest):
    fb_map = latest_feedback_map()
    user_override = fb_map.get(req.video_id)

    try:
        result = classify_video(
            video_id=req.video_id,
            title=req.title,
            user_override=user_override,
            personal_model_fn=get_personal_predictor().predict,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    record_prediction(
        {
            "video_id": req.video_id,
            "title": req.title,
            "channel": req.channel or "",
            "description": req.description or "",
            "video_url": req.video_url or "",
            "content_prediction": {
                "class": result["content_class"],
                "category": result["content_category"],
                "confidence": result["confidence"],
                "class_probabilities": result["class_probabilities"],
                "model_version": result["model_version"],
            },
            "personal_prediction": {
                "label": result["personal_productivity"],
                "source": result["decision_source"],
                "personal_model_version": result["personal_model_version"],
                "reason": result["reason"],
            },
            "needs_feedback": result["needs_feedback"],
            "timestamp": result["timestamp"],
        }
    )
    return result
