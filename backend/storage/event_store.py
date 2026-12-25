"""
Append-only stores for predictions, watch sessions, and unverified predictions.

Invariant:
- Unverified predictions live strictly in unverified_predictions.jsonl and
  are NEVER mixed into user_feedback.jsonl or personal training exports.
- Watch sessions deduplicate exact (session_id, video_id, started_at, ended_at, watch_seconds)
  submissions to prevent double-counting.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from backend.config import DEFAULT_TZ, get_events_dir
from backend.storage.jsonl_store import append_jsonl, read_jsonl


def _now_iso() -> str:
    return datetime.now(DEFAULT_TZ).isoformat()


def predictions_path():
    return get_events_dir() / "predictions.jsonl"


def watch_sessions_path():
    return get_events_dir() / "watch_sessions.jsonl"


def unverified_predictions_path():
    return get_events_dir() / "unverified_predictions.jsonl"


def record_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    event_id = f"pred_{uuid.uuid4().hex[:12]}"
    entry = {
        "event_id": event_id,
        **payload,
        "timestamp": payload.get("timestamp") or _now_iso(),
    }
    append_jsonl(predictions_path(), entry)

    # Always mirror model-only / unconfirmed predictions separately for safe review
    unverified_entry = {
        "event_id": event_id,
        "video_id": entry.get("video_id"),
        "title": entry.get("title"),
        "channel": entry.get("channel", ""),
        "content_class": entry.get("content_prediction", {}).get("class"),
        "content_category": entry.get("content_prediction", {}).get("category"),
        "confidence": entry.get("content_prediction", {}).get("confidence"),
        "personal_prediction": entry.get("personal_prediction", {}).get("label"),
        "needs_feedback": bool(entry.get("needs_feedback", False)),
        "label_source": "model_unverified",
        "timestamp": entry["timestamp"],
    }
    append_jsonl(unverified_predictions_path(), unverified_entry)
    return entry


def _event_dedup_key(item: dict[str, Any]) -> tuple:
    return (
        item.get("session_id"),
        item.get("video_id"),
        item.get("started_at"),
        item.get("ended_at"),
        item.get("watch_seconds"),
    )


def record_watch_session(payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """
    Append watch session if not an exact duplicate.
    Returns (was_recorded, entry).
    """
    existing = read_jsonl(watch_sessions_path())
    candidate_key = _event_dedup_key(payload)
    if payload.get("started_at") and payload.get("ended_at"):
        for prev in existing:
            if _event_dedup_key(prev) == candidate_key:
                return False, prev

    entry = {
        "event_id": f"sess_{uuid.uuid4().hex[:12]}",
        **payload,
        "timestamp": payload.get("timestamp") or _now_iso(),
    }
    append_jsonl(watch_sessions_path(), entry)
    return True, entry


def get_latest_prediction_by_video(video_id: str) -> dict[str, Any] | None:
    preds = read_jsonl(predictions_path())
    for item in reversed(preds):
        if item.get("video_id") == video_id:
            return item
    return None


def list_history(limit: int = 50, offset: int = 0) -> tuple[int, list[dict[str, Any]]]:
    items = read_jsonl(predictions_path())
    items.reverse()  # newest first
    total = len(items)
    return total, items[offset : offset + limit]


def list_watch_sessions() -> list[dict[str, Any]]:
    return read_jsonl(watch_sessions_path())


def list_predictions() -> list[dict[str, Any]]:
    return read_jsonl(predictions_path())
