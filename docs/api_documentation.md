# API Documentation (Local FastAPI Backend)

Base URL: `http://127.0.0.1:8000` (local-first; CORS restricted to `chrome-extension://*` and `localhost`/`127.0.0.1`).

## Start Locally (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Endpoints

| Method | Endpoint | Purpose | Protection |
|---|---|---|---|
| `GET` | `/health` | Backend liveness & loaded model status (`ok` / `degraded`) | Local |
| `POST` | `/api/v1/youtube/classify` | Classify video metadata into shared v1 JSON (`503` if model missing) | Local |
| `POST` | `/api/v1/youtube/event` | Record active playback watch session (`duplicate_ignored` on replay) | Local |
| `GET` | `/api/v1/youtube/history?limit=50&offset=0` | Paginated viewing history (newest first) | Local |
| `POST` | `/api/v1/youtube/feedback` | Save explicit `user_confirmed` label (`productive` / `unproductive`) | Local |
| `GET` | `/api/v1/youtube/review-queue?limit=25` | Active learning queue of unconfirmed uncertain videos | Local |
| `GET` | `/dashboard` | Offline-first local productivity analytics dashboard | Local |
| `GET` | `/api/v1/analytics/daily?date=YYYY-MM-DD` | Daily active watch time, productivity %, category split & corrections | Local |
| `GET` | `/api/v1/analytics/weekly?days=7&end_date=YYYY-MM-DD` | 7–90d trend, category split, confidence buckets & correction reasons | Local |
| `GET` | `/api/v1/models/status` | General & personal model status + feedback stats | Local |
| `GET` | `/api/v1/policy` | Inspect personal policy rules & thresholds | Local |
| `POST` | `/api/v1/policy/rules` | Add/remove personal unproductive or productive keywords | **Strict loopback + optional token** |
| `POST` | `/api/v1/policy/threshold` | Update active-learning confidence threshold (`0.30–0.95`) | **Strict loopback + optional token** |
| `POST` | `/api/v1/training/export-personal` | Export deduplicated `personal_train.{parquet,jsonl}` (golden-isolated) | **Strict loopback + optional token** |
| `POST` | `/api/v1/training/golden-test` | Append manually verified item to untouched `golden_test.jsonl` | **Strict loopback + optional token** |
| `POST` | `/api/v1/training/retrain` | Controlled personal model retrain (threshold-gated) | **Strict loopback + optional `X-Kuro-Admin-Token`** |
| `POST` | `/api/v1/training/rollback` | Roll back personal model version | **Strict loopback + optional `X-Kuro-Admin-Token`** |

## Policy Engine Precedence

1. **Explicit user override** (`user_feedback.jsonl` latest entry for `video_id`)
2. **Unproductive personal keywords** (`force_unproductive_keywords`, catches motivation/cooking/shorts even when class `1`)
3. **Productive personal keywords** (`force_productive_keywords`, skipped if class is `entertainment`)
4. **Personal binary model hook** (Phase 6)
5. **Low calibrated confidence** (`< 0.60` → `uncertain`, `needs_feedback: true`)
6. **Category defaults** (`technical_education → productive`, `other_educational → uncertain`, `entertainment → unproductive`)

## JSONL Storage Separation (`data/events/`)

- `predictions.jsonl` — full classification responses
- `unverified_predictions.jsonl` — unconfirmed model outputs (never promoted to training automatically)
- `watch_sessions.jsonl` — active playback delta records
- `user_feedback.jsonl` — explicit `label_source="user_confirmed"` records only

## PowerShell Smoke Example

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/youtube/classify `
  -ContentType 'application/json' `
  -Body '{"video_id":"abc123","title":"Build an AI Agent using Python Full Tutorial"}'
```
