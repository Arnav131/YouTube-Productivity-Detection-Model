"""
Phase 5: Personal Learning Dataset Exporter & Golden Holdout Isolation.

Guarantees:
1. Reads ONLY explicit user-confirmed records (label_source == "user_confirmed")
   from data/events/user_feedback.jsonl. Unverified predictions NEVER enter here.
2. Deduplicates by video_id (latest explicit confirmation wins for training;
   full append-only audit trail remains untouched in user_feedback.jsonl).
3. Excludes any video_id present in data/evaluation/golden_test.jsonl so the
   fixed evaluation holdout stays completely leak-free.
4. Exports both data/processed/personal_train.parquet and personal_train.jsonl.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import DEFAULT_TZ, get_evaluation_dir, get_processed_dir
from backend.ml.predict import get_general_predictor
from backend.storage.event_store import list_predictions
from backend.storage.feedback_store import latest_feedback_map, list_feedback
from backend.storage.jsonl_store import read_jsonl


def golden_test_path() -> Path:
    return get_evaluation_dir() / "golden_test.jsonl"


def load_golden_test_records() -> list[dict[str, Any]]:
    return [
        r
        for r in read_jsonl(golden_test_path())
        if r.get("video_id") and r.get("user_label") in {"productive", "unproductive"}
    ]


def load_golden_video_ids() -> set[str]:
    return {str(r["video_id"]) for r in load_golden_test_records()}


def _latest_predictions_by_video() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in list_predictions():
        vid = p.get("video_id")
        if vid:
            out[vid] = p
    return out


def build_personal_training_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_feedback_count = len(list_feedback())
    dedup_fb = latest_feedback_map()
    golden_ids = load_golden_video_ids()
    pred_map = _latest_predictions_by_video()

    rows: list[dict[str, Any]] = []
    excluded_golden = 0
    missing_title = 0

    for vid, fb in sorted(dedup_fb.items()):
        if vid in golden_ids:
            excluded_golden += 1
            continue

        pred = pred_map.get(vid, {})
        content_pred = pred.get("content_prediction", {})
        probs = content_pred.get("class_probabilities", {})
        title = (fb.get("title") or pred.get("title") or "").strip()
        if not title:
            missing_title += 1
            continue

        user_label = fb["user_label"]
        content_class = content_pred.get("class")
        content_category = fb.get("content_category") or content_pred.get("category") or ""
        general_conf = float(content_pred.get("confidence", 0.0) or 0.0)

        # Backfill missing general-model probabilities so train & eval match 1:1
        if not probs or sum(float(v or 0.0) for v in probs.values()) <= 0.0:
            try:
                gp = get_general_predictor().predict(title)
                probs = gp.class_probabilities
                if content_class is None:
                    content_class = gp.content_class
                if not content_category:
                    content_category = gp.content_category
                if general_conf <= 0.0:
                    general_conf = gp.confidence
            except Exception:
                pass

        rows.append(
            {
                "video_id": vid,
                "title": title,
                "channel": pred.get("channel", ""),
                "user_label": user_label,
                "binary_label": 1 if user_label == "productive" else 0,
                "content_class": content_class,
                "content_category": content_category,
                "general_confidence": general_conf,
                "prob_technical_education": float(probs.get("technical_education", 0.0) or 0.0),
                "prob_other_educational": float(probs.get("other_educational", 0.0) or 0.0),
                "prob_entertainment": float(probs.get("entertainment", 0.0) or 0.0),
                "predicted_label": fb.get("predicted_label") or pred.get("personal_prediction", {}).get("label"),
                "reason": fb.get("reason", ""),
                "label_source": "user_confirmed",
                "timestamp": fb.get("timestamp"),
            }
        )

    prod_count = sum(1 for r in rows if r["binary_label"] == 1)
    unprod_count = sum(1 for r in rows if r["binary_label"] == 0)

    stats = {
        "total_feedback_events": all_feedback_count,
        "unique_confirmed_videos": len(dedup_fb),
        "excluded_golden_holdout": excluded_golden,
        "excluded_missing_title": missing_title,
        "exported_rows": len(rows),
        "productive_count": prod_count,
        "unproductive_count": unprod_count,
        "golden_test_count": len(golden_ids),
    }
    return rows, stats


def export_personal_dataset() -> dict[str, Any]:
    rows, stats = build_personal_training_rows()
    out_dir = get_processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "personal_train.parquet"
    jsonl_path = out_dir / "personal_train.jsonl"

    columns = [
        "video_id",
        "title",
        "channel",
        "user_label",
        "binary_label",
        "content_class",
        "content_category",
        "general_confidence",
        "prob_technical_education",
        "prob_other_educational",
        "prob_entertainment",
        "predicted_label",
        "reason",
        "label_source",
        "timestamp",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df.to_parquet(parquet_path, index=False)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "status": "exported",
        "parquet_path": str(parquet_path),
        "jsonl_path": str(jsonl_path),
        "stats": stats,
        "exported_at": datetime.now(DEFAULT_TZ).isoformat(),
    }
