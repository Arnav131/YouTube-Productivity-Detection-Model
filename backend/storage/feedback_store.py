"""
Append-only store for explicit user-confirmed feedback (user_feedback.jsonl).

Invariant:
- Only records with label_source == "user_confirmed" are accepted/exported.
- Duplicate feedback for the same video_id keeps the full audit trail append-only,
  while latest-per-video_id resolves the effective override for inference/training.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from backend.config import DEFAULT_TZ, get_events_dir
from backend.storage.jsonl_store import append_jsonl, read_jsonl


def _now_iso() -> str:
    return datetime.now(DEFAULT_TZ).isoformat()


def feedback_path():
    return get_events_dir() / "user_feedback.jsonl"


def save_user_feedback(
    *,
    video_id: str,
    user_label: str,
    title: str = "",
    predicted_label: str | None = None,
    content_category: str | None = None,
    reason: str = "",
) -> dict[str, Any]:
    if user_label not in {"productive", "unproductive"}:
        raise ValueError(f"Invalid user_label: {user_label}")

    entry = {
        "feedback_id": f"fb_{uuid.uuid4().hex[:12]}",
        "video_id": video_id,
        "title": title,
        "predicted_label": predicted_label,
        "user_label": user_label,
        "content_category": content_category,
        "reason": reason,
        "label_source": "user_confirmed",
        "timestamp": _now_iso(),
    }
    append_jsonl(feedback_path(), entry)
    return entry


def list_feedback() -> list[dict[str, Any]]:
    return [
        item
        for item in read_jsonl(feedback_path())
        if item.get("label_source") == "user_confirmed"
        and item.get("user_label") in {"productive", "unproductive"}
    ]


def latest_feedback_map() -> dict[str, dict[str, Any]]:
    """Latest explicit user feedback per video_id (deduplicated view)."""
    out: dict[str, dict[str, Any]] = {}
    for item in list_feedback():
        vid = item.get("video_id")
        if vid:
            out[vid] = item
    return out


def feedback_stats() -> dict[str, Any]:
    all_rows = list_feedback()
    dedup = latest_feedback_map()
    prod_count = sum(1 for r in dedup.values() if r["user_label"] == "productive")
    unprod_count = sum(1 for r in dedup.values() if r["user_label"] == "unproductive")
    corrections = sum(
        1
        for r in all_rows
        if r.get("predicted_label") in {"productive", "unproductive"}
        and r.get("predicted_label") != r.get("user_label")
    )
    return {
        "total_feedback_events": len(all_rows),
        "unique_confirmed_videos": len(dedup),
        "productive_count": prod_count,
        "unproductive_count": unprod_count,
        "correction_count": corrections,
    }
