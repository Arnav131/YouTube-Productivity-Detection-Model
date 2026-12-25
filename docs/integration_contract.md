# External Application Integration Contract

This standalone repository (**YouTube Productivity Intelligence System**) serves as a pluggable YouTube classification service/module that can be consumed by any desktop productivity application.

## Recommended Integration Mode: Hybrid Local-First

- Host applications running on constrained free-tier cloud plans do **not** need to bundle `scikit-learn`/`pandas`/`numpy`.
- This service runs locally on `127.0.0.1:8000` (keeping personal viewing history and continuous retraining strictly on the user's PC).
- A browser extension or desktop companion agent forwards classified YouTube predictions using the **Shared JSON Contract (`v1`)** below.
- An optional local `.joblib` adapter can load `backend/models/general/general_v1/pipeline.joblib` directly on self-hosted deployments with sufficient RAM.

## Shared JSON Contract (`schema_version: "1.0"`)

```json
{
  "schema_version": "1.0",
  "video_id": "abc123",
  "content_class": 0,
  "content_category": "technical_education",
  "confidence": 0.91,
  "class_probabilities": {
    "technical_education": 0.91,
    "other_educational": 0.06,
    "entertainment": 0.03
  },
  "personal_productivity": "productive",
  "decision_source": "policy_engine",
  "needs_feedback": false,
  "model_version": "general_v1",
  "personal_model_version": null,
  "timestamp": "2026-12-25T13:00:00+05:30"
}
```
