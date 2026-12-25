# Productivy Kuro Phase 2 Integration Contract

This standalone repository (`kuro_youtube_model`) serves as the YouTube classifier backend/module consumed by **Productivy (`d:\ML_PROJECTS\new project for ui`, branch `feat/kuro-v2`)**.

## Recommended Integration Mode: Hybrid Local-First (`Option C`)

- Productivy's Render backend runs on the free tier without `scikit-learn`/`pandas`/`numpy` dependencies.
- `kuro_youtube_model` runs locally on `127.0.0.1:8000` (keeping personal viewing history and retraining on the user's PC).
- The Chrome extension / Productivy Windows desktop agent forwards classified YouTube predictions using the **Shared JSON Contract (`v1`)** below.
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
