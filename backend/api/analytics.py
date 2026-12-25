from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta

from fastapi import APIRouter, Query

from backend.config import DEFAULT_TZ
from backend.schemas import DailyAnalyticsResponse
from backend.storage.event_store import list_predictions, list_watch_sessions
from backend.storage.feedback_store import latest_feedback_map, list_feedback

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


def _extract_local_date(ts: str | None) -> str | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=DEFAULT_TZ)
        return dt.astimezone(DEFAULT_TZ).date().isoformat()
    except ValueError:
        return ts[:10] if len(ts) >= 10 else None


def _session_effective_label(session: dict, fb_overrides: dict) -> str:
    vid = session.get("video_id", "")
    if vid in fb_overrides:
        return fb_overrides[vid]["user_label"]
    return session.get("personal_productivity") or "uncertain"


def _confidence_bucket(conf: float | None) -> str:
    if conf is None:
        return "0.60-0.75"
    if conf < 0.60:
        return "<0.60"
    if conf < 0.75:
        return "0.60-0.75"
    if conf < 0.90:
        return "0.75-0.90"
    return "0.90-1.00"


@router.get("/daily", response_model=DailyAnalyticsResponse)
def get_daily_analytics(date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")):
    target_date = date or datetime.now(DEFAULT_TZ).date().isoformat()
    sessions = list_watch_sessions()
    fb_overrides = latest_feedback_map()

    prod_secs = 0
    unprod_secs = 0
    uncertain_secs = 0
    category_secs: dict[str, int] = defaultdict(int)
    unique_vids: set[str] = set()
    seen_window_keys: set[tuple] = set()

    for s in sessions:
        row_date = _extract_local_date(s.get("timestamp") or s.get("started_at"))
        if row_date != target_date:
            continue
        secs = int(s.get("watch_seconds", 0))
        if secs <= 0:
            continue

        # Extra overlap/duplicate guard
        wkey = (s.get("session_id"), s.get("video_id"), s.get("started_at"), s.get("ended_at"))
        if s.get("started_at") and s.get("ended_at"):
            if wkey in seen_window_keys:
                continue
            seen_window_keys.add(wkey)

        vid = s.get("video_id", "")
        if vid:
            unique_vids.add(vid)

        label = _session_effective_label(s, fb_overrides)
        cat = s.get("content_category") or "unknown"
        category_secs[cat] += secs

        if label == "productive":
            prod_secs += secs
        elif label == "unproductive":
            unprod_secs += secs
        else:
            uncertain_secs += secs

    total = prod_secs + unprod_secs + uncertain_secs
    prod_pct = round((prod_secs / total) * 100.0, 2) if total > 0 else 0.0

    fb_today = [
        f for f in list_feedback() if _extract_local_date(f.get("timestamp")) == target_date
    ]
    corrections_today = sum(
        1
        for f in fb_today
        if f.get("predicted_label") in {"productive", "unproductive"}
        and f.get("predicted_label") != f.get("user_label")
    )

    return DailyAnalyticsResponse(
        date=target_date,
        total_active_seconds=total,
        productive_seconds=prod_secs,
        unproductive_seconds=unprod_secs,
        uncertain_seconds=uncertain_secs,
        productive_percentage=prod_pct,
        category_seconds=dict(category_secs),
        unique_videos=len(unique_vids),
        feedback_count_today=len(fb_today),
        correction_count_today=corrections_today,
    )


@router.get("/weekly")
def get_weekly_analytics(
    days: int = Query(default=7, ge=1, le=90),
    end_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
):
    end_dt = (
        datetime.strptime(end_date, "%Y-%m-%d").date()
        if end_date
        else datetime.now(DEFAULT_TZ).date()
    )
    day_list = [(end_dt - timedelta(days=offset)).isoformat() for offset in range(days - 1, -1, -1)]
    day_set = set(day_list)

    by_day: dict[str, dict[str, int]] = {
        d: {
            "productive_seconds": 0,
            "unproductive_seconds": 0,
            "uncertain_seconds": 0,
            "total_seconds": 0,
        }
        for d in day_list
    }
    category_secs: dict[str, int] = defaultdict(int)
    seen_window_keys: set[tuple] = set()
    unique_vids: set[str] = set()
    fb_overrides = latest_feedback_map()

    for s in list_watch_sessions():
        row_date = _extract_local_date(s.get("timestamp") or s.get("started_at"))
        if row_date not in day_set:
            continue
        secs = int(s.get("watch_seconds", 0))
        if secs <= 0:
            continue

        wkey = (s.get("session_id"), s.get("video_id"), s.get("started_at"), s.get("ended_at"))
        if s.get("started_at") and s.get("ended_at"):
            if wkey in seen_window_keys:
                continue
            seen_window_keys.add(wkey)

        vid = s.get("video_id", "")
        if vid:
            unique_vids.add(vid)

        label = _session_effective_label(s, fb_overrides)
        cat = s.get("content_category") or "unknown"
        category_secs[cat] += secs

        bucket = by_day[row_date]
        bucket["total_seconds"] += secs
        if label == "productive":
            bucket["productive_seconds"] += secs
        elif label == "unproductive":
            bucket["unproductive_seconds"] += secs
        else:
            bucket["uncertain_seconds"] += secs

    prod_total = sum(v["productive_seconds"] for v in by_day.values())
    unprod_total = sum(v["unproductive_seconds"] for v in by_day.values())
    uncert_total = sum(v["uncertain_seconds"] for v in by_day.values())
    grand_total = prod_total + unprod_total + uncert_total
    prod_pct = round((prod_total / grand_total) * 100.0, 2) if grand_total > 0 else 0.0

    # Confidence histogram from predictions in window
    conf_buckets = {"<0.60": 0, "0.60-0.75": 0, "0.75-0.90": 0, "0.90-1.00": 0}
    conf_values: list[float] = []
    for p in list_predictions():
        p_date = _extract_local_date(p.get("timestamp"))
        if p_date not in day_set:
            continue
        conf = p.get("content_prediction", {}).get("confidence")
        if isinstance(conf, (int, float)):
            conf_f = float(conf)
            conf_values.append(conf_f)
            conf_buckets[_confidence_bucket(conf_f)] += 1

    # Feedback & correction summary in window
    fb_window = [f for f in list_feedback() if _extract_local_date(f.get("timestamp")) in day_set]
    corrections = [
        f
        for f in fb_window
        if f.get("predicted_label") in {"productive", "unproductive"}
        and f.get("predicted_label") != f.get("user_label")
    ]
    reasons = Counter(
        (f.get("reason") or "").strip() for f in corrections if (f.get("reason") or "").strip()
    )

    sorted_cats = dict(sorted(category_secs.items(), key=lambda kv: kv[1], reverse=True))
    return {
        "days": days,
        "start_date": day_list[0],
        "end_date": day_list[-1],
        "total_active_seconds": grand_total,
        "productive_seconds": prod_total,
        "unproductive_seconds": unprod_total,
        "uncertain_seconds": uncert_total,
        "productive_percentage": prod_pct,
        "unique_videos": len(unique_vids),
        "daily_trend": [{"date": d, **by_day[d]} for d in day_list],
        "category_seconds": sorted_cats,
        "confidence_buckets": conf_buckets,
        "average_confidence": round(sum(conf_values) / len(conf_values), 4) if conf_values else None,
        "feedback_summary": {
            "total_feedback": len(fb_window),
            "correction_count": len(corrections),
            "correction_rate": round(len(corrections) / len(fb_window), 4) if fb_window else 0.0,
            "top_reasons": [{"reason": r, "count": c} for r, c in reasons.most_common(5)],
        },
    }
