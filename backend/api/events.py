from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.ml.contract import classify_video
from backend.ml.personal_model import get_personal_predictor
from backend.ml.predict import ModelUnavailableError
from backend.schemas import HistoryResponse, WatchEventRequest, WatchEventResponse
from backend.storage.event_store import (
    get_latest_prediction_by_video,
    list_history,
    record_watch_session,
)
from backend.storage.feedback_store import latest_feedback_map

router = APIRouter(prefix="/api/v1/youtube", tags=["events"])


@router.post("/event", response_model=WatchEventResponse)
def log_watch_event(req: WatchEventRequest):
    prev_pred = get_latest_prediction_by_video(req.video_id)
    content_cat = None
    personal_label = None

    if prev_pred:
        content_cat = prev_pred.get("content_prediction", {}).get("category")
        personal_label = prev_pred.get("personal_prediction", {}).get("label")
    else:
        try:
            fb_map = latest_feedback_map()
            cls_res = classify_video(
                video_id=req.video_id,
                title=req.title,
                user_override=fb_map.get(req.video_id),
                personal_model_fn=get_personal_predictor().predict,
            )
            content_cat = cls_res["content_category"]
            personal_label = cls_res["personal_productivity"]
        except ModelUnavailableError:
            pass
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Re-apply latest user override if video was corrected after prediction
    fb_override = latest_feedback_map().get(req.video_id)
    if fb_override:
        personal_label = fb_override["user_label"]

    was_recorded, entry = record_watch_session(
        {
            "video_id": req.video_id,
            "session_id": req.session_id,
            "title": req.title,
            "channel": req.channel or "",
            "video_url": req.video_url or "",
            "watch_seconds": req.watch_seconds,
            "wall_seconds": req.wall_seconds,
            "playback_state": req.playback_state,
            "started_at": req.started_at,
            "ended_at": req.ended_at,
            "content_category": content_cat,
            "personal_productivity": personal_label,
        }
    )

    return WatchEventResponse(
        status="recorded" if was_recorded else "duplicate_ignored",
        event_id=entry.get("event_id"),
        video_id=req.video_id,
        session_id=req.session_id,
        watch_seconds=req.watch_seconds,
        content_category=entry.get("content_category"),
        personal_productivity=entry.get("personal_productivity"),
        timestamp=entry["timestamp"],
    )


@router.get("/history", response_model=HistoryResponse)
def get_viewing_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    total, items = list_history(limit=limit, offset=offset)
    return HistoryResponse(total=total, limit=limit, offset=offset, items=items)
