from __future__ import annotations

from fastapi import APIRouter

from backend.config import SCHEMA_VERSION
from backend.ml.personal_model import get_personal_predictor
from backend.ml.policy_engine import load_policy
from backend.ml.predict import get_general_predictor
from backend.schemas import ModelStatusResponse
from backend.storage.feedback_store import feedback_stats

router = APIRouter(prefix="/api/v1/models", tags=["models"])


@router.get("/status", response_model=ModelStatusResponse)
def get_models_status():
    gen_status = get_general_predictor().status()
    personal_status = get_personal_predictor().status()

    policy = load_policy()
    return ModelStatusResponse(
        schema_version=SCHEMA_VERSION,
        general_model=gen_status,
        personal_model=personal_status,
        feedback_stats=feedback_stats(),
        policy_confidence_threshold=float(policy.get("confidence_threshold", 0.60)),
    )
