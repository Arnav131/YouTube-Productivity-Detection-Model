# Testing Report

Exact command outputs are recorded here only after execution.

## Phase 0 — Smoke Tests (`2026-12-25`)

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `5 passed, 1 warning in 25.33s`**

```text
platform win32 -- Python 3.10.9, pytest-9.2.0, pluggy-1.7.0
tests/test_smoke.py::test_python_version_supported PASSED                [ 20%]
tests/test_smoke.py::test_required_directories_exist PASSED              [ 40%]
tests/test_smoke.py::test_core_imports_available PASSED                  [ 60%]
tests/test_smoke.py::test_personal_policy_schema PASSED                  [ 80%]
tests/test_smoke.py::test_gitignore_protects_private_data_and_raw_dataset PASSED [100%]
```

Warning (upstream): `DeprecationWarning` from `fastapi/telemetry/_api.py` importing `opentelemetry._logs` (deprecated in `opentelemetry 1.46.0`).

## Phase 1 & Phase 2 — Full Test Suite (`2026-12-25`)

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `11 passed, 1 warning in 3.39s`**

```text
tests/test_dataset.py::test_original_dataset_immutable_and_checksum_matches PASSED [  9%]
tests/test_dataset.py::test_expected_splits_and_metadata_preserved PASSED [ 18%]
tests/test_dataset.py::test_channel_separation_reported PASSED           [ 27%]
tests/test_ml_pipeline.py::test_clean_text_removes_urls_and_normalizes_hashtags PASSED [ 36%]
tests/test_ml_pipeline.py::test_active_general_model_bundle_and_checksum PASSED [ 45%]
tests/test_ml_pipeline.py::test_loaded_pipeline_outputs_calibrated_probabilities PASSED [ 54%]
tests/test_smoke.py::test_python_version_supported PASSED                [ 63%]
tests/test_smoke.py::test_required_directories_exist PASSED              [ 72%]
tests/test_smoke.py::test_core_imports_available PASSED                  [ 81%]
tests/test_smoke.py::test_personal_policy_schema PASSED                  [ 90%]
tests/test_smoke.py::test_gitignore_protects_private_data_and_raw_dataset PASSED [100%]
```

## Phase 3 — FastAPI Backend & Policy Engine (`2026-12-25`)

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `19 passed, 1 warning in 4.13s`**

- Added `tests/test_api.py` (8 tests): `/health` & `/models/status`, category vs personal policy separation (including class-1 motivation/cooking → `unproductive` and stoicism → `uncertain`), explicit user override precedence & review queue clearing, watch-event deduplication & daily analytics math, `422` invalid inputs, `503` missing model, loopback/admin-token `403` guard, and strict JSONL separation (`unverified_predictions.jsonl` isolated from `user_feedback.jsonl`).
- Fixed `config/personal_policy.json` to include `"baking"` and `"homemade"` alongside `"cooking"` / `"recipe"` and converted `backend/main.py` docstring to raw string to eliminate escape warning.

## Phase 4 — Chrome Extension MV3 (`2026-12-25`)

Command:
```powershell
Set-Location chrome-extension
node --check tracker.js; node --check background.js; node --check content.js; node --check popup.js
node --test tests/tracker.test.js
```

Result: **Exit code `0` — `4 pass, 0 fail (308.0ms)`**

- `manifest.json valid (MV3)`
- `syntax OK: tracker.js`, `background.js`, `content.js`, `popup.js`
- Passed: `extractVideoId` (watch/shorts/live/non-video), active foreground playback deltas (ignoring pause/seek/hidden/blur/buffering/large skips), seeking guard, and offline queue cap.

## Phase 5 — Personal Learning & Policy API (`2026-12-25`)

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `22 passed, 1 warning in 6.20s`**

- Added `tests/test_feedback_and_learning.py` (3 tests): `video_id` deduplication (latest explicit confirmation wins), unverified exclusion, golden holdout exclusion from `personal_train.{parquet,jsonl}`, live policy keyword CRUD immediately updating classification, and active-learning review queue sorted lowest-confidence first (excluding golden holdout).

## Phase 6 — Continuous Retraining, Gate & Rollback (`2026-12-25`)

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `24 passed, 1 warning in 7.85s`**

- Added `tests/test_retraining.py` (2 tests): threshold gate blocks premature retrain, full lifecycle `promote v1 -> reject regressed dummy candidate -> promote v2 -> 404 unknown version -> rollback to v1`, and `evaluation_history.jsonl` event audit trail.
- **Bug caught & fixed by tests:** `personal_dataset.py` now backfills missing general-model probability features when feedback was submitted before classification, eliminating a train/eval feature mismatch (`0.3333 -> >=0.80` Macro F1 on unseen golden test titles).

## Phase 7 — Local Analytics Dashboard & Weekly API (`2026-12-25`)

Commands:
```powershell
node --check backend/dashboard/dashboard.js
node --test chrome-extension/tests/tracker.test.js
.\.venv\Scripts\python.exe -m pytest -v
```

Result: **Exit code `0` — `27 passed, 1 warning in 6.74s` (Python) + `4 pass, 0 fail (136.3ms)` (JS)**

- Added `tests/test_analytics.py` (3 tests): offline `/dashboard` HTML/CSS/JS serving (zero external CDNs) + `/` link, empty-day safety, UTC→IST midnight boundary handling, duplicate window double-count guard, confidence histogram buckets, and correction rate/reasons aggregation.
