import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture()
def isolated_analytics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("YT_PROD_DATA_DIR", str(data_dir))
    monkeypatch.setenv("YT_PROD_PERSONAL_MODELS_DIR", str(tmp_path / "personal_models"))
    return TestClient(app), data_dir


def test_dashboard_serves_offline_html_and_root_links_it(isolated_analytics):
    client, _ = isolated_analytics
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["links"]["dashboard"] == "/dashboard"
    assert root.json()["links"]["demo"] == "/demo"

    demo = client.get("/demo")
    assert demo.status_code == 200
    assert "Live Classifier Demo" in demo.text
    assert "https://cdn" not in demo.text
    assert client.get("/dashboard/static/demo.js").status_code == 200

    html = client.get("/dashboard")
    assert html.status_code == 200
    text = html.text
    assert "YouTube Productivity Intelligence" in text
    # Zero external CDN dependencies
    assert "https://cdn" not in text
    assert "http://cdn" not in text

    css = client.get("/dashboard/static/dashboard.css")
    js = client.get("/dashboard/static/dashboard.js")
    assert css.status_code == 200
    assert js.status_code == 200


def test_weekly_empty_day_handling(isolated_analytics):
    client, _ = isolated_analytics
    r = client.get("/api/v1/analytics/weekly?days=7&end_date=2026-12-25")
    assert r.status_code == 200
    b = r.json()
    assert b["total_active_seconds"] == 0
    assert b["productive_percentage"] == 0.0
    assert len(b["daily_trend"]) == 7
    assert b["average_confidence"] is None
    assert b["feedback_summary"]["correction_rate"] == 0.0


def test_weekly_timezone_boundary_double_count_guard_and_confidence_buckets(isolated_analytics):
    client, data_dir = isolated_analytics
    events_dir = data_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    # 2026-12-24T19:00:00Z == 2026-12-25T00:30:00+05:30 (IST day 25!)
    sessions = [
        {
            "event_id": "s1",
            "session_id": "sess_a",
            "video_id": "v1",
            "watch_seconds": 600,
            "content_category": "technical_education",
            "personal_productivity": "productive",
            "started_at": "2026-12-24T19:00:00Z",
            "ended_at": "2026-12-24T19:10:00Z",
            "timestamp": "2026-12-24T19:10:00Z",
        },
        # Duplicate window -> MUST NOT double count
        {
            "event_id": "s1_dup",
            "session_id": "sess_a",
            "video_id": "v1",
            "watch_seconds": 600,
            "content_category": "technical_education",
            "personal_productivity": "productive",
            "started_at": "2026-12-24T19:00:00Z",
            "ended_at": "2026-12-24T19:10:00Z",
            "timestamp": "2026-12-24T19:10:00Z",
        },
        {
            "event_id": "s2",
            "session_id": "sess_b",
            "video_id": "v2",
            "watch_seconds": 300,
            "content_category": "entertainment",
            "personal_productivity": "unproductive",
            "started_at": "2026-12-23T12:00:00+05:30",
            "ended_at": "2026-12-23T12:05:00+05:30",
            "timestamp": "2026-12-23T12:05:00+05:30",
        },
    ]
    (events_dir / "watch_sessions.jsonl").write_text(
        "\n".join(json.dumps(x) for x in sessions) + "\n", encoding="utf-8"
    )

    preds = [
        {"video_id": "v1", "content_prediction": {"confidence": 0.94}, "timestamp": "2026-12-25T09:00:00+05:30"},
        {"video_id": "v2", "content_prediction": {"confidence": 0.55}, "timestamp": "2026-12-24T09:00:00+05:30"},
    ]
    (events_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8"
    )

    fbs = [
        {
            "feedback_id": "f1",
            "video_id": "v2",
            "predicted_label": "productive",
            "user_label": "unproductive",
            "reason": "Too distracting",
            "label_source": "user_confirmed",
            "timestamp": "2026-12-25T10:00:00+05:30",
        },
        {
            "feedback_id": "f2",
            "video_id": "v1",
            "predicted_label": "productive",
            "user_label": "productive",
            "reason": "",
            "label_source": "user_confirmed",
            "timestamp": "2026-12-25T10:05:00+05:30",
        },
    ]
    (events_dir / "user_feedback.jsonl").write_text(
        "\n".join(json.dumps(x) for x in fbs) + "\n", encoding="utf-8"
    )

    w = client.get("/api/v1/analytics/weekly?days=7&end_date=2026-12-25").json()
    assert w["total_active_seconds"] == 900
    assert w["productive_seconds"] == 600
    assert w["unproductive_seconds"] == 300
    assert w["productive_percentage"] == pytest.approx(66.67, abs=0.01)

    # Confirm UTC 19:10 on Dec 24 rolled into IST Dec 25!
    day_map = {d["date"]: d for d in w["daily_trend"]}
    assert day_map["2026-12-25"]["productive_seconds"] == 600
    assert day_map["2026-12-23"]["unproductive_seconds"] == 300

    assert w["confidence_buckets"] == {"<0.60": 1, "0.60-0.75": 0, "0.75-0.90": 0, "0.90-1.00": 1}
    assert w["average_confidence"] == pytest.approx(0.745, abs=0.001)
    assert w["feedback_summary"]["total_feedback"] == 2
    assert w["feedback_summary"]["correction_count"] == 1
    assert w["feedback_summary"]["correction_rate"] == 0.5
    assert w["feedback_summary"]["top_reasons"] == [{"reason": "Too distracting", "count": 1}]
