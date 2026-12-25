import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    policy_path = tmp_path / "personal_policy.json"
    real_policy = Path(__file__).resolve().parents[1] / "config" / "personal_policy.json"
    policy_path.write_text(real_policy.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setenv("YT_PROD_DATA_DIR", str(data_dir))
    monkeypatch.setenv("YT_PROD_POLICY_PATH", str(policy_path))
    monkeypatch.delenv("YT_PROD_ADMIN_TOKEN", raising=False)
    return TestClient(app), data_dir, policy_path


def test_export_dedups_by_video_id_excludes_unverified_and_golden(isolated_env):
    client, data_dir, _ = isolated_env

    # Classify 3 videos (all create unverified predictions)
    for vid, title in [
        ("v_train_1", "Build FastAPI Backend Tutorial"),
        ("v_unverified", "GTA 6 Gameplay Funny Clips"),
        ("v_golden", "Why Stoicism Matters in Daily Life Psychology"),
    ]:
        assert client.post("/api/v1/youtube/classify", json={"video_id": vid, "title": title}).status_code == 200

    # Confirm v_train_1 TWICE (second confirmation should win in training export)
    client.post(
        "/api/v1/youtube/feedback",
        json={"video_id": "v_train_1", "user_label": "unproductive", "reason": "Wrong click"},
    )
    client.post(
        "/api/v1/youtube/feedback",
        json={"video_id": "v_train_1", "user_label": "productive", "reason": "Actually useful"},
    )

    # Add v_golden to untouched golden test holdout AND also submit feedback for it
    g = client.post(
        "/api/v1/training/golden-test",
        json={
            "video_id": "v_golden",
            "title": "Why Stoicism Matters in Daily Life Psychology",
            "user_label": "productive",
        },
    )
    assert g.status_code == 200
    assert g.json()["status"] == "added"
    # Duplicate golden insert is ignored
    assert (
        client.post(
            "/api/v1/training/golden-test",
            json={
                "video_id": "v_golden",
                "title": "Why Stoicism Matters in Daily Life Psychology",
                "user_label": "productive",
            },
        ).json()["status"]
        == "duplicate_ignored"
    )
    client.post(
        "/api/v1/youtube/feedback",
        json={"video_id": "v_golden", "user_label": "productive"},
    )

    # Export personal training set
    exp = client.post("/api/v1/training/export-personal")
    assert exp.status_code == 200
    body = exp.json()
    assert body["stats"]["total_feedback_events"] == 3
    assert body["stats"]["unique_confirmed_videos"] == 2
    assert body["stats"]["excluded_golden_holdout"] == 1
    assert body["stats"]["exported_rows"] == 1

    df = pd.read_parquet(data_dir / "processed" / "personal_train.parquet")
    assert list(df["video_id"]) == ["v_train_1"]
    assert df.loc[0, "user_label"] == "productive"
    assert int(df.loc[0, "binary_label"]) == 1
    assert df.loc[0, "label_source"] == "user_confirmed"
    assert "v_unverified" not in set(df["video_id"])
    assert "v_golden" not in set(df["video_id"])

    # JSONL export matches Parquet
    jsonl_rows = [
        json.loads(line)
        for line in (data_dir / "processed" / "personal_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(jsonl_rows) == 1
    assert jsonl_rows[0]["video_id"] == "v_train_1"


def test_policy_rule_crud_updates_live_classification(isolated_env):
    client, _, _ = isolated_env

    # Initially class 1 stoicism title is uncertain
    before = client.post(
        "/api/v1/youtube/classify",
        json={"video_id": "vid_st", "title": "Why Stoicism Matters in Daily Life Psychology"},
    ).json()
    assert before["personal_productivity"] == "uncertain"

    # Add "stoicism" as an unproductive rule
    upd = client.post(
        "/api/v1/policy/rules",
        json={
            "list_name": "force_unproductive_keywords",
            "action": "add",
            "keyword": "stoicism",
        },
    )
    assert upd.status_code == 200
    assert "stoicism" in client.get("/api/v1/policy").json()["force_unproductive_keywords"]

    after = client.post(
        "/api/v1/youtube/classify",
        json={"video_id": "vid_st_2", "title": "Why Stoicism Matters in Daily Life Psychology"},
    ).json()
    assert after["personal_productivity"] == "unproductive"
    assert after["decision_source"] == "policy_rule_unproductive"

    # Remove rule cleanly
    rem = client.post(
        "/api/v1/policy/rules",
        json={
            "list_name": "force_unproductive_keywords",
            "action": "remove",
            "keyword": "stoicism",
        },
    )
    assert rem.status_code == 200
    assert "stoicism" not in client.get("/api/v1/policy").json()["force_unproductive_keywords"]


def test_review_queue_prioritizes_lowest_confidence_and_excludes_golden(isolated_env):
    client, data_dir, _ = isolated_env

    # Write synthetic predictions directly to verify deterministic ordering
    preds = [
        {
            "event_id": "e1",
            "video_id": "v_high",
            "title": "High conf uncertain",
            "content_prediction": {"category": "other_educational", "confidence": 0.92},
            "personal_prediction": {"label": "uncertain"},
            "needs_feedback": True,
        },
        {
            "event_id": "e2",
            "video_id": "v_low",
            "title": "Low conf uncertain",
            "content_prediction": {"category": "other_educational", "confidence": 0.51},
            "personal_prediction": {"label": "uncertain"},
            "needs_feedback": True,
        },
        {
            "event_id": "e3",
            "video_id": "v_gold",
            "title": "Golden item",
            "content_prediction": {"category": "other_educational", "confidence": 0.40},
            "personal_prediction": {"label": "uncertain"},
            "needs_feedback": True,
        },
    ]
    pred_file = data_dir / "events" / "predictions.jsonl"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    pred_file.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    client.post(
        "/api/v1/training/golden-test",
        json={"video_id": "v_gold", "title": "Golden item", "user_label": "productive"},
    )

    rq = client.get("/api/v1/youtube/review-queue").json()
    assert [item["video_id"] for item in rq["items"]] == ["v_low", "v_high"]
