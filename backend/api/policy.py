"""
Personal Policy management endpoints (view & edit preference rules locally).
Write endpoints are strictly restricted to localhost.
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.api.training import _require_localhost
from backend.config import get_policy_path
from backend.ml.policy_engine import load_policy

router = APIRouter(prefix="/api/v1/policy", tags=["policy"])


class PolicyRuleUpdateRequest(BaseModel):
    list_name: Literal["force_unproductive_keywords", "force_productive_keywords"]
    action: Literal["add", "remove"]
    keyword: str = Field(..., min_length=2, max_length=80)


class ConfidenceThresholdRequest(BaseModel):
    confidence_threshold: float = Field(..., ge=0.3, le=0.95)


@router.get("")
def get_policy():
    return load_policy()


@router.post("/rules")
def update_policy_rule(req: PolicyRuleUpdateRequest, request: Request):
    _require_localhost(request)
    kw = req.keyword.strip().lower()
    if len(kw) < 2:
        raise HTTPException(status_code=422, detail="Keyword must be at least 2 characters.")

    policy = load_policy()
    items = [str(x).strip().lower() for x in policy.get(req.list_name, []) if str(x).strip()]

    if req.action == "add":
        if kw not in items:
            items.append(kw)
    else:
        items = [x for x in items if x != kw]

    policy[req.list_name] = items
    path = get_policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "updated",
        "list_name": req.list_name,
        "action": req.action,
        "keyword": kw,
        "count": len(items),
    }


@router.post("/threshold")
def update_confidence_threshold(req: ConfidenceThresholdRequest, request: Request):
    _require_localhost(request)
    policy = load_policy()
    policy["confidence_threshold"] = round(float(req.confidence_threshold), 3)
    path = get_policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    return {"status": "updated", "confidence_threshold": policy["confidence_threshold"]}
