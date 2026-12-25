"""
Controlled training & rollback endpoints — strictly restricted to localhost.

Full continuous retraining pipeline is implemented in Phase 6; in Phase 3 these
endpoints enforce localhost/token security and report real readiness status.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.config import LOOPBACK_HOSTS, get_local_admin_token
from backend.ml.personal_dataset import export_personal_dataset, golden_test_path, load_golden_video_ids
from backend.ml.personal_model import retrain_personal_model, rollback_personal_model
from backend.ml.policy_engine import load_policy
from backend.schemas import RetrainRequest, RollbackRequest
from backend.storage.feedback_store import feedback_stats
from backend.storage.jsonl_store import append_jsonl
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime
from backend.config import DEFAULT_TZ

router = APIRouter(prefix="/api/v1/training", tags=["training"])


class GoldenTestEntryRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=300)
    user_label: Literal["productive", "unproductive"]
    reason: str | None = Field(default="", max_length=300)


def _require_localhost(request: Request) -> None:
    client_host = request.client.host if request.client else ""
    if client_host not in LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail=f"Training endpoints are restricted to localhost (got '{client_host}').",
        )
    expected_token = get_local_admin_token()
    if expected_token:
        provided = request.headers.get("X-Kuro-Admin-Token", "")
        if provided != expected_token:
            raise HTTPException(status_code=403, detail="Invalid local admin token.")


@router.post("/retrain")
def trigger_retrain(req: RetrainRequest, request: Request):
    _require_localhost(request)
    return retrain_personal_model(
        force=req.force,
        reason=req.reason or "manual_local_trigger",
    )


@router.post("/rollback")
def trigger_rollback(req: RollbackRequest, request: Request):
    _require_localhost(request)
    try:
        return rollback_personal_model(target_version=req.target_version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/export-personal")
def export_personal_training_set(request: Request):
    _require_localhost(request)
    return export_personal_dataset()


@router.post("/golden-test")
def add_golden_test_example(req: GoldenTestEntryRequest, request: Request):
    _require_localhost(request)
    existing_ids = load_golden_video_ids()
    if req.video_id in existing_ids:
        return {"status": "duplicate_ignored", "video_id": req.video_id}
    record = {
        "video_id": req.video_id,
        "title": req.title.strip(),
        "user_label": req.user_label,
        "binary_label": 1 if req.user_label == "productive" else 0,
        "reason": (req.reason or "").strip(),
        "label_source": "user_confirmed_golden",
        "timestamp": datetime.now(DEFAULT_TZ).isoformat(),
    }
    append_jsonl(golden_test_path(), record)
    return {"status": "added", "video_id": req.video_id, "golden_test_count": len(existing_ids) + 1}
