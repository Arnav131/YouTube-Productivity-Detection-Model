"""
Deterministic Personal Policy Engine layered on top of the 3-class General Content Model.

Precedence order:
1. Explicit user-confirmed override for this video_id (from user_feedback.jsonl)
2. Personal unproductive keyword rules (e.g., motivation, cooking, shorts, highlights)
3. Personal productive keyword rules (e.g., python tutorial, system design, leetcode)
4. Optional personal binary ML model prediction (Phase 6 hook)
5. Low calibrated confidence -> "uncertain" (needs_feedback=True)
6. Category default mapping from config/personal_policy.json
   (technical_education -> productive, other_educational -> uncertain, entertainment -> unproductive)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from backend.config import get_policy_path
from backend.ml.predict import GeneralPrediction


@dataclass(frozen=True)
class PolicyDecision:
    personal_productivity: str  # "productive" | "unproductive" | "uncertain"
    decision_source: str
    needs_feedback: bool
    reason: str | None = None
    personal_model_version: str | None = None


def load_policy() -> dict[str, Any]:
    path = get_policy_path()
    if not path.is_file():
        return {
            "schema_version": "1.0",
            "confidence_threshold": 0.60,
            "category_defaults": {
                "technical_education": "productive",
                "other_educational": "uncertain",
                "entertainment": "unproductive",
            },
            "force_unproductive_keywords": [],
            "force_productive_keywords": [],
            "retraining": {
                "min_confirmed_examples": 30,
                "min_per_class": 10,
                "max_macro_f1_regression": 0.0,
            },
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _match_keyword(text_lower: str, keywords: list[str]) -> str | None:
    for kw in keywords:
        cleaned = kw.strip().lower()
        if not cleaned:
            continue
        pattern = r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)"
        if re.search(pattern, text_lower):
            return cleaned
    return None


def decide_personal_productivity(
    *,
    video_id: str,
    title: str,
    prediction: GeneralPrediction,
    user_override: dict[str, Any] | None = None,
    personal_model_fn: Callable[[str, GeneralPrediction], tuple[str, float, str] | None] | None = None,
) -> PolicyDecision:
    # 1. Explicit user-confirmed override ALWAYS wins
    if user_override and user_override.get("user_label") in {"productive", "unproductive"}:
        return PolicyDecision(
            personal_productivity=user_override["user_label"],
            decision_source="user_override",
            needs_feedback=False,
            reason=user_override.get("reason") or "Confirmed by user feedback",
        )

    policy = load_policy()
    threshold = float(policy.get("confidence_threshold", 0.60))
    title_lower = title.lower()

    # 2. Explicit personal unproductive rules (catches motivation/cooking/shorts even if class 1!)
    bad_kw = _match_keyword(title_lower, policy.get("force_unproductive_keywords", []))
    if bad_kw:
        return PolicyDecision(
            personal_productivity="unproductive",
            decision_source="policy_rule_unproductive",
            needs_feedback=False,
            reason=f"Matched personal unproductive rule: '{bad_kw}'",
        )

    # 3. Explicit personal productive rules (for unambiguous study topics)
    good_kw = _match_keyword(title_lower, policy.get("force_productive_keywords", []))
    if good_kw and prediction.content_category != "entertainment":
        return PolicyDecision(
            personal_productivity="productive",
            decision_source="policy_rule_productive",
            needs_feedback=False,
            reason=f"Matched personal productive rule: '{good_kw}'",
        )

    # 4. Optional Phase 6 personal binary classifier hook
    if personal_model_fn is not None:
        pm_out = personal_model_fn(title, prediction)
        if pm_out is not None:
            label, conf, version = pm_out
            if label in {"productive", "unproductive"} and conf >= threshold:
                return PolicyDecision(
                    personal_productivity=label,
                    decision_source="personal_model",
                    needs_feedback=False,
                    reason=f"Personal model ({version}) confidence={conf:.2f}",
                    personal_model_version=version,
                )

    # 5. Low calibrated confidence -> ask user (active learning!)
    if prediction.confidence < threshold:
        return PolicyDecision(
            personal_productivity="uncertain",
            decision_source="low_confidence",
            needs_feedback=True,
            reason=f"Confidence {prediction.confidence:.2f} below threshold {threshold:.2f}",
        )

    # 6. Default mapping from general 3-class category
    defaults = policy.get("category_defaults", {})
    mapped = defaults.get(prediction.content_category, "uncertain")
    if mapped == "uncertain":
        return PolicyDecision(
            personal_productivity="uncertain",
            decision_source="policy_engine",
            needs_feedback=True,
            reason=f"Category '{prediction.content_category}' requires personal confirmation",
        )

    return PolicyDecision(
        personal_productivity=mapped,
        decision_source="policy_engine",
        needs_feedback=False,
        reason=f"Category default for '{prediction.content_category}'",
    )
