import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KURO_YT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KURO_YT_PERSONAL_MODELS_DIR", str(tmp_path / "personal_models"))
    monkeypatch.delenv("KURO_YT_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("KURO_YT_GENERAL_MODELS_DIR", raising=False)
    return TestClient(app), tmp_path / "data"


def test_health_and_models_status(isolated_client):
    client, _ = isolated_client
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["links"]["docs"] == "/docs"

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["schema_version"] == "1.0"
    assert body["general_model_loaded"] is True
    assert body["general_model_version"] == "general_v1"

    ms = client.get("/api/v1/models/status")
    assert ms.status_code == 200
    ms_body = ms.json()
    assert ms_body["general_model"]["loaded"] is True
    assert ms_body["personal_model"]["loaded"] is False
    assert ms_body["feedback_stats"]["unique_confirmed_videos"] == 0


def test_classify_separates_content_category_from_personal_policy(isolated_client):
    client, data_dir = isolated_client

    # 1. Technical tutorial -> class 0, productive
    r1 = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_py_01",
            "title": "Build an AI Agent using Python and LangGraph Full Tutorial",
            "channel": "Dev Example",
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["content_class"] == 0
    assert b1["content_category"] == "technical_education"
    assert b1["personal_productivity"] == "productive"
    assert abs(sum(b1["class_probabilities"].values()) - 1.0) < 0.01

    # 2. Motivation video -> class 1 (other_educational), personal policy -> UNPRODUCTIVE
    r2 = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_mot_01",
            "title": "10 Minute Morning Motivation That Will Change Your Life",
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["content_category"] == "other_educational"
    assert b2["personal_productivity"] == "unproductive"
    assert b2["decision_source"] == "policy_rule_unproductive"

    # 3. Cooking recipe -> class 1, personal policy -> UNPRODUCTIVE
    r3 = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_cook_01",
            "title": "How to Make Crispy Homemade Pasta in 15 Minutes",
        },
    )
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["content_category"] == "other_educational"
    assert b3["personal_productivity"] == "unproductive"

    # 4. Stoicism/Psychology -> class 1, no rule -> UNCERTAIN (asks feedback!)
    r4 = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_stoic_01",
            "title": "Why Stoicism Matters in Daily Life Psychology",
        },
    )
    assert r4.status_code == 200
    b4 = r4.json()
    assert b4["content_category"] == "other_educational"
    assert b4["personal_productivity"] == "uncertain"
    assert b4["needs_feedback"] is True

    # 5. Entertainment -> class 2, unproductive
    r5 = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_ent_01",
            "title": "IPL 2026 Final Highlights Last Over Thriller",
        },
    )
    assert r5.status_code == 200
    b5 = r5.json()
    assert b5["content_category"] == "entertainment"
    assert b5["personal_productivity"] == "unproductive"

    # Verify strict JSONL separation: unverified exists, user_feedback does NOT
    assert (data_dir / "events" / "predictions.jsonl").is_file()
    assert (data_dir / "events" / "unverified_predictions.jsonl").is_file()
    assert not (data_dir / "events" / "user_feedback.jsonl").exists()


def test_user_feedback_overrides_policy_and_updates_review_queue(isolated_client):
    client, data_dir = isolated_client

    # Uncertain video appears in review queue
    client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_review_1",
            "title": "Why Stoicism Matters in Daily Life Psychology",
        },
    )
    rq_before = client.get("/api/v1/youtube/review-queue").json()
    assert rq_before["total"] == 1
    assert rq_before["items"][0]["video_id"] == "vid_review_1"

    # Submit explicit user feedback
    fb = client.post(
        "/api/v1/youtube/feedback",
        json={
            "video_id": "vid_review_1",
            "user_label": "productive",
            "predicted_label": "uncertain",
            "content_category": "other_educational",
            "reason": "Helpful mental model lecture",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["label_source"] == "user_confirmed"

    # Review queue is now empty for that video
    rq_after = client.get("/api/v1/youtube/review-queue").json()
    assert rq_after["total"] == 0

    # Re-classifying uses user_override immediately
    re = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "vid_review_1",
            "title": "Why Stoicism Matters in Daily Life Psychology",
        },
    ).json()
    assert re["personal_productivity"] == "productive"
    assert re["decision_source"] == "user_override"
    assert re["needs_feedback"] is False

    # Verify user_feedback.jsonl only contains user_confirmed rows
    rows = [
        json.loads(line)
        for line in (data_dir / "events" / "user_feedback.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["label_source"] == "user_confirmed"


def test_watch_event_deduplication_and_daily_analytics(isolated_client):
    client, _ = isolated_client

    payload_prod = {
        "video_id": "vid_a",
        "session_id": "sess_1",
        "title": "FastAPI Full Course Python Tutorial",
        "watch_seconds": 600,
        "wall_seconds": 750,
        "playback_state": "ended",
        "started_at": "2026-12-25T10:00:00+05:30",
        "ended_at": "2026-12-25T10:12:30+05:30",
    }
    first = client.post("/api/v1/youtube/event", json=payload_prod).json()
    dup = client.post("/api/v1/youtube/event", json=payload_prod).json()
    assert first["status"] == "recorded"
    assert dup["status"] == "duplicate_ignored"

    payload_unprod = {
        "video_id": "vid_b",
        "session_id": "sess_1",
        "title": "GTA 6 Funny Moments Gameplay Compilation",
        "watch_seconds": 300,
        "playback_state": "ended",
        "started_at": "2026-12-25T10:15:00+05:30",
        "ended_at": "2026-12-25T10:20:00+05:30",
    }
    client.post("/api/v1/youtube/event", json=payload_unprod)

    daily = client.get("/api/v1/analytics/daily").json()
    assert daily["total_active_seconds"] == 900
    assert daily["productive_seconds"] == 600
    assert daily["unproductive_seconds"] == 300
    assert daily["unique_videos"] == 2
    assert daily["productive_percentage"] == pytest.approx(66.67, abs=0.01)

    hist = client.get("/api/v1/youtube/history?limit=10").json()
    assert hist["total"] >= 0


def test_invalid_inputs_return_422(isolated_client):
    client, _ = isolated_client
    assert client.post("/api/v1/youtube/classify", json={"video_id": "", "title": ""}).status_code == 422
    assert (
        client.post(
            "/api/v1/youtube/feedback",
            json={"video_id": "x", "user_label": "maybe"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/youtube/event",
            json={"video_id": "x", "session_id": "s", "title": "t", "watch_seconds": -5},
        ).status_code
        == 422
    )


def test_missing_model_returns_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KURO_YT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KURO_YT_GENERAL_MODELS_DIR", str(tmp_path / "empty_models"))
    client = TestClient(app)

    h = client.get("/health").json()
    assert h["status"] == "degraded"
    assert h["general_model_loaded"] is False

    resp = client.post(
        "/api/v1/youtube/classify",
        json={"video_id": "v1", "title": "Learn Python in 10 Minutes"},
    )
    assert resp.status_code == 503


def test_training_endpoint_localhost_token_and_threshold_gate(isolated_client, monkeypatch: pytest.MonkeyPatch):
    client, _ = isolated_client

    # Without enough confirmed feedback, retrain skips safely
    r = client.post("/api/v1/training/retrain", json={"force": False})
    assert r.status_code == 200
    assert r.json()["status"] == "skipped_insufficient_feedback"

    # Admin token enforcement when configured
    monkeypatch.setenv("KURO_YT_ADMIN_TOKEN", "secret-local-token")
    r_denied = client.post("/api/v1/training/retrain", json={"force": False})
    assert r_denied.status_code == 403

    r_ok = client.post(
        "/api/v1/training/retrain",
        json={"force": False},
        headers={"X-Kuro-Admin-Token": "secret-local-token"},
    )
    assert r_ok.status_code == 200

    # Rollback endpoint responds cleanly when no personal model exists yet
    rb = client.post(
        "/api/v1/training/rollback",
        json={},
        headers={"X-Kuro-Admin-Token": "secret-local-token"},
    )
    assert rb.status_code == 200
    assert rb.json()["status"] == "no_personal_model_version"


def test_training_endpoint_blocks_non_localhost_client(monkeypatch: pytest.MonkeyPatch):
    from starlette.requests import Request
    from fastapi import HTTPException
    from backend.api.training import _require_localhost

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/training/retrain",
        "headers": [],
        "client": ("203.0.113.10", 54321),
    }
    req = Request(scope)
    with pytest.raises(HTTPException) as exc:
        _require_localhost(req)
    assert exc.value.status_code == 403
