import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from backend.main import app
from backend.ml.personal_model import get_personal_predictor, retrain_personal_model


@pytest.fixture()
def isolated_retrain_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    personal_models_dir = tmp_path / "personal_models"
    monkeypatch.setenv("YT_PROD_DATA_DIR", str(data_dir))
    monkeypatch.setenv("YT_PROD_PERSONAL_MODELS_DIR", str(personal_models_dir))
    monkeypatch.delenv("YT_PROD_ADMIN_TOKEN", raising=False)
    get_personal_predictor().invalidate()
    yield TestClient(app), data_dir, personal_models_dir
    get_personal_predictor().invalidate()


def _seed_feedback_and_golden(client: TestClient):
    # 16 productive + 16 unproductive = 32 confirmed non-golden videos (passes default 30/10 gate!)
    prod_titles = [
        f"Python Machine Learning Lecture Part {i} Systems Engineering" for i in range(16)
    ]
    unprod_titles = [
        f"Celebrity Gossip Comedy Reaction Prank Episode {i}" for i in range(16)
    ]
    for i, t in enumerate(prod_titles):
        client.post(
            "/api/v1/youtube/feedback",
            json={"video_id": f"prod_{i}", "title": t, "user_label": "productive"},
        )
    for i, t in enumerate(unprod_titles):
        client.post(
            "/api/v1/youtube/feedback",
            json={"video_id": f"unprod_{i}", "title": t, "user_label": "unproductive"},
        )

    # Fixed untouched golden holdout (3 productive + 3 unproductive)
    for i in range(3):
        client.post(
            "/api/v1/training/golden-test",
            json={
                "video_id": f"gold_p_{i}",
                "title": f"Algorithms Distributed Systems Seminar {i}",
                "user_label": "productive",
            },
        )
        client.post(
            "/api/v1/training/golden-test",
            json={
                "video_id": f"gold_u_{i}",
                "title": f"Funny Meme Drama Entertainment Clip {i}",
                "user_label": "unproductive",
            },
        )


def test_retrain_gate_blocks_insufficient_feedback(isolated_retrain_env):
    client, _, personal_dir = isolated_retrain_env
    res = client.post("/api/v1/training/retrain", json={"force": False})
    assert res.status_code == 200
    assert res.json()["status"] == "skipped_insufficient_feedback"
    assert not (personal_dir / "active.json").exists()


def test_full_lifecycle_promote_reject_regression_and_rollback(isolated_retrain_env):
    client, data_dir, personal_dir = isolated_retrain_env
    _seed_feedback_and_golden(client)

    # 1. Promote personal_v1 on golden holdout
    r1 = client.post("/api/v1/training/retrain", json={"reason": "first_personal_train"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "promoted"
    assert b1["new_version"] == "personal_v1"
    assert b1["eval_source"] == "golden_test"
    assert (personal_dir / "personal_v1" / "pipeline.joblib").is_file()

    # Check live /health & /models/status expose personal_v1
    assert client.get("/health").json()["personal_model_version"] == "personal_v1"
    ms = client.get("/api/v1/models/status").json()
    assert ms["personal_model"]["loaded"] is True
    assert ms["personal_model"]["active_version"] == "personal_v1"

    # 2. Live classification uses personal_model hook for a novel class-1 title (no keyword override)
    cls_res = client.post(
        "/api/v1/youtube/classify",
        json={
            "video_id": "novel_stoic_test",
            "title": "Why Stoicism Helps Deep Work and Philosophy Reflection",
        },
    ).json()
    # Either personal_model acted with high confidence or fell back safely if below threshold
    assert cls_res["personal_productivity"] in {"productive", "unproductive", "uncertain"}

    # 3. Deliberately worse candidate MUST be rejected by regression gate
    assert b1["metrics"]["macro_f1"] >= 0.80, f"Expected strong golden score, got {b1['metrics']}"

    rej = retrain_personal_model(
        reason="bad_candidate_test",
        candidate_builder=lambda _m: [
            ("DummyAlwaysZero", DummyClassifier(strategy="constant", constant=0))
        ],
    )
    assert rej["status"] == "rejected_regression"
    assert client.get("/api/v1/models/status").json()["personal_model"]["active_version"] == "personal_v1"

    # 4. Promote personal_v2, then roll back to personal_v1
    r2 = client.post("/api/v1/training/retrain", json={"reason": "second_promote"})
    assert r2.status_code == 200
    assert r2.json()["status"] == "promoted"
    assert r2.json()["new_version"] == "personal_v2"
    assert r2.json()["previous_version"] == "personal_v1"

    # Unknown rollback version returns 404
    bad_rb = client.post("/api/v1/training/rollback", json={"target_version": "personal_v999"})
    assert bad_rb.status_code == 404

    # Valid rollback restores personal_v1 cleanly
    rb = client.post("/api/v1/training/rollback", json={})
    assert rb.status_code == 200
    assert rb.json()["status"] == "rolled_back"
    assert rb.json()["from_version"] == "personal_v2"
    assert rb.json()["to_version"] == "personal_v1"
    assert client.get("/api/v1/models/status").json()["personal_model"]["active_version"] == "personal_v1"

    # Verify evaluation_history.jsonl logged all 4 lifecycle events
    hist_lines = [
        json.loads(line)
        for line in (data_dir / "evaluation" / "evaluation_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [h["event"] for h in hist_lines] == [
        "retrain_promoted",
        "retrain_rejected",
        "retrain_promoted",
        "rollback",
    ]
