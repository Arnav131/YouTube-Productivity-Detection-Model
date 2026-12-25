from __future__ import annotations

from fastapi import APIRouter, Query

from backend.ml.personal_dataset import load_golden_video_ids
from backend.schemas import FeedbackRequest, FeedbackResponse, ReviewQueueResponse
from backend.storage.event_store import list_predictions
from backend.storage.feedback_store import latest_feedback_map, save_user_feedback

router = APIRouter(prefix="/api/v1/youtube", tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest):
    entry = save_user_feedback(
        video_id=req.video_id,
        user_label=req.user_label,
        title=req.title or "",
        predicted_label=req.predicted_label,
        content_category=req.content_category,
        reason=req.reason or "",
    )
    return FeedbackResponse(
        status="saved",
        feedback_id=entry["feedback_id"],
        video_id=entry["video_id"],
        user_label=entry["user_label"],
        label_source="user_confirmed",
        timestamp=entry["timestamp"],
    )


@router.get("/review-queue", response_model=ReviewQueueResponse)
def get_review_queue(limit: int = Query(default=25, ge=1, le=100)):
    """
    Return unique videos flagged for feedback that are not yet confirmed or in golden_test.
    Sorted by lowest confidence first (active learning priority).
    """
    excluded = set(latest_feedback_map().keys()) | load_golden_video_ids()
    seen: set[str] = set()
    queue: list[dict] = []

    for pred in reversed(list_predictions()):
        vid = pred.get("video_id")
        if not vid or vid in excluded or vid in seen:
            continue
        if not pred.get("needs_feedback"):
            continue
        seen.add(vid)
        queue.append(
            {
                "video_id": vid,
                "title": pred.get("title"),
                "channel": pred.get("channel", ""),
                "content_category": pred.get("content_prediction", {}).get("category"),
                "confidence": pred.get("content_prediction", {}).get("confidence"),
                "personal_prediction": pred.get("personal_prediction", {}).get("label"),
                "reason": pred.get("personal_prediction", {}).get("reason"),
                "timestamp": pred.get("timestamp"),
            }
        )

    queue.sort(key=lambda item: float(item.get("confidence") if item.get("confidence") is not None else 1.0))
    queue = queue[:limit]
    return ReviewQueueResponse(total=len(queue), items=queue)
