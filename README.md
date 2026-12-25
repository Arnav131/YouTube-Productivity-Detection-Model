# YouTube Productivity Intelligence System

A **local-first YouTube Productivity Monitoring & Content Classification System** powered by traditional Machine Learning (`TF-IDF Word+Char FeatureUnion + Calibrated LinearSVC`), a **Personal Policy Engine**, a **Continuous Personal Binary Learning Pipeline** (with golden-holdout regression gating & rollback), a **FastAPI backend**, a **Chrome / Brave Manifest V3 extension**, and an **offline-first Live Demo & Analytics Dashboard**.

Built as **both**:
1. A **standalone, reproducible ML portfolio project** with `147` tracked experiments, channel-separated validation, calibrated probabilities, automated tests (`27` Python + `4` JS), and full documentation.
2. A **pluggable YouTube classifier module** that can integrate into any external desktop productivity application via a versioned JSON contract (`schema_version: "1.0"`).

---

## Key Highlights

- **Untouched Test Macro F1:** **`0.8848`** | **Test Accuracy:** **`0.8850`** | **Test Log Loss:** **`0.2623`** (completely unseen YouTube channels)
- **Validation Macro F1:** **`0.9117`** | **Validation Log Loss:** **`0.2466`**
- **Model Artifact Size:** **`3.16 MB`** (`3,164,489` bytes, SHA256-verified, fast CPU inference, zero GPU needed)
- **Strict Leakage Prevention:** `channel_id`, `video_id`, `source_url`, and `license` are **excluded** from model features; official channel-separated splits verified (`0` cross-split channel overlap)
- **Two-Model Architecture:** Objective 3-class content classification is kept strictly separate from subjective personal productivity (`productive` / `unproductive` / `uncertain`)
- **Privacy First:** Zero screen recording, zero keystrokes, zero unrelated browsing; personal feedback & watch logs stay locally on disk (`data/` is gitignored)

---

## System Architecture

```mermaid
flowchart LR
    EXT["Chrome / Brave Extension (MV3)<br/>SPA nav + active playback deltas"] -->|"POST /api/v1/youtube/classify"| API["FastAPI Backend<br/>127.0.0.1:8000"]
    DEMO["Live Demo UI (/demo)<br/>+ Local Dashboard (/dashboard)"] --> API
    API --> GEN["Layer 1: General Content Model<br/>3-Class TF-IDF + Calibrated LinearSVC"]
    API --> POL["Layer 2: Personal Policy Engine<br/>Overrides + Keywords + Binary Personal Model"]
    API --> STORE["Append-Only JSONL Stores<br/>predictions / sessions / feedback / unverified"]
    STORE --> RETRAIN["Controlled Retraining Pipeline<br/>Gate + Golden Holdout + Rollback"]
    RETRAIN --> POL
    API -.->|"Shared JSON Contract v1"| APP["External Productivity App<br/>EnsembleProductivityAuditor"]
```

---

## Dataset & Weak-Label Caveat

- **Source:** [Rodrigo-Martin/productivity_enhancer_common_pile](https://huggingface.co/datasets/Rodrigo-Martin/productivity_enhancer_common_pile)
- **License:** `Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/` (**CC BY 4.0**) — raw dataset files are **not** redistributed in this repository; download reproducibly via `python -m backend.ml.download_dataset`.
- **SHA256 (verified snapshot):** `b562f7959bfb165218d3d5fd37372639ebc156c0e37508e05b15848627eb9d79`
- **Language:** English | **Unique Channels:** `1,278` (1–40 videos/channel, median `2.0`)

| Split | Class `0` (`technical_education`) | Class `1` (`other_educational`) | Class `2` (`entertainment`) | Total |
|---|---:|---:|---:|---:|
| `train` | `1,600` | `1,600` | `1,600` | `4,800` |
| `validation` | `200` | `200` | `200` | `600` |
| `test` | `200` | `200` | `200` | `600` |
| **Total** | **`2,000`** | **`2,000`** | **`2,000`** | **`6,000`** |

**Verified Data Quality & Leakage Audit (`backend/ml/eda.py`):**
- Missing values: `0` across all 8 columns
- Duplicate `video_id` / raw title / normalized title: `0` / `0` / `0`
- Inconsistent duplicate-title labels: `0`
- Cross-split `video_id` overlap: `0` (`train_vs_val`, `test_vs_train`, `test_vs_val`)
- Cross-split `channel_id` overlap: `0` (`train_vs_val`, `test_vs_train`, `test_vs_val`)
- Title length: `11–100` chars (mean `62.39`, `0` empty); Description length: `0–5,000` chars (`273` empty)

> **Important Weak-Label Caveat:** Dataset labels are **AI-generated weak labels derived from `video_title` only**, not manually verified human ground truth. Class `1` (`other_educational`) includes cooking, makeup, dating tips, fitness, and motivation alongside humanities/school guides — which is why we keep a **separate Personal Policy & Binary Model layer** instead of blindly treating all class-`1` videos as productive.

---

## ML Methodology & Training Pipeline

### 1. Text Preprocessing (`backend/ml/preprocessing.py`)
- Unicode NFKC normalization
- URL stripping (`https?://...`, `www....`)
- Hashtag `#` symbol removal while retaining keyword text (`#Python` → `Python`)
- Whitespace collapsing
- **Baseline input:** `video_title` **only** (matching weak-label generation and avoiding the `273` empty descriptions)
- **Strict feature denylist:** `channel_id`, `video_id`, `source_url`, `license`, `productivity_label`, `label_name`, `split`

### 2. Multi-Stage Experimentation (`backend/ml/train.py`, `147` Runs)

| Stage | Purpose | Models Evaluated |
|---|---|---:|
| **Stage 1** | Fast coarse sweep across families, L2/ElasticNet regularization & SGD learning-rate schedules (`optimal`, `adaptive`, `eta0 ∈ {0.0, 0.05, 0.2}`) | `67` |
| **Stage 2** | Refined TF-IDF feature & regularization sweep comparing `word(1,2)`, `word(1,3)`, `min_df ∈ {1, 2}`, and `word(1,2) + char_wb(3,4)` / `(3,5)` | `70` |
| **Stage 3** | Probability calibration (`CalibratedClassifierCV`, **train-only 5-fold CV**, `sigmoid` Platt scaling vs `isotonic`) | `6` |
| **Stage 4** | Separate description-augmented experiment (`title + description[:400]`) | `4` |
| **Stage 5** | Single untouched evaluation on the `test` split (unseen channels) | `1` (winner) |

### 3. Selected Model & Exact Hyperparameters (`general_v1`)

Model: **`Calibrated(LinearSVC(C=1.0) + word(1,2) + char(3,4), method=sigmoid)`**

```python
FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )),
    ("char", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )),
])

CalibratedClassifierCV(
    estimator=LinearSVC(
        C=1.0,
        loss="squared_hinge",
        penalty="l2",
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    ),
    cv=5,
    method="sigmoid",
)
```

- **Environment:** Python `3.10.9`, `scikit-learn==1.6.1`, `pandas==2.3.3`, `numpy==2.2.6`, `joblib==1.6.0`
- **Artifact SHA256:** `abc4d73d0a2d2b17e1ea2841508745cee54bdd0b0231e6abbee44ab80e75780e`

### 4. Hyperparameters Swept

- **`MultinomialNB`:** `alpha ∈ {0.05, 0.1, 0.3, 0.5, 1.0, 2.0}`
- **`ComplementNB`:** `alpha ∈ {0.1, 0.25, 0.3, 0.5, 1.0, 2.0}`
- **`LogisticRegression`:** `C ∈ {0.1, 0.3, 0.5, 1.0, 3.0, 5.0, 10.0}`, `penalty="l2"`, `class_weight="balanced"`, `max_iter=1000`
- **`LinearSVC`:** `C ∈ {0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.0, 5.0}`, `penalty="l2"`, `loss="squared_hinge"`, `class_weight="balanced"`
- **`RidgeClassifier`:** `alpha ∈ {0.3, 0.5, 1.0, 2.0, 3.0, 10.0}`, `class_weight="balanced"`
- **`SGDClassifier`:** `loss ∈ {"log_loss", "hinge", "modified_huber"}`, `alpha ∈ {1e-5, 1e-4, 3e-4, 1e-3}`, `learning_rate ∈ {"optimal", "adaptive"}`, `eta0 ∈ {0.0, 0.05, 0.2}`, plus `elasticnet` (`l1_ratio ∈ {0.15, 0.5}`)
- **Calibration:** `CalibratedClassifierCV(cv=5, method ∈ {"sigmoid", "isotonic"})`

---

## Complete Evaluation Metrics

### Stage 1 — Best per Model Family (Validation Split, Title-Only)

| Model Family | Best Config | Train Time | Val Acc | Val Macro F1 | Overfit Gap | Val Log Loss |
|---|---|---:|---:|---:|---:|---:|
| `SGDClassifier` | `modified_huber, alpha=1e-05, lr=adaptive, eta0=0.05` | `146.0 ms` | `0.9133` | **`0.9136`** | `0.0862` | `0.5113` ⚠️ |
| `LinearSVC` | `C=2.0, l2, squared_hinge` | `99.1 ms` | `0.9050` | `0.9054` | `0.0942` | N/A |
| `LogisticRegression` | `C=10.0, l2` | `299.9 ms` | `0.9050` | `0.9054` | `0.0940` | `0.2624` |
| `RidgeClassifier` | `alpha=1.0` | `133.7 ms` | `0.8983` | `0.8984` | `0.0956` | N/A |
| `MultinomialNB` | `alpha=1.0` | `76.9 ms` | `0.8783` | `0.8779` | `0.0869` | `0.4529` |
| `ComplementNB` | `alpha=1.0` | `84.9 ms` | `0.8783` | `0.8767` | `0.0880` | `0.5224` |

### Stage 3 — Calibration Comparison (Validation Split)

| Config | Val Acc | Val Macro F1 | Val Log Loss | Decision |
|---|---:|---:|---:|---|
| **`Calibrated(LinearSVC(C=1.0)+word(1,2)+char(3,4), sigmoid)`** | **`0.9117`** | **`0.9117`** | `0.2466` | **Selected (`general_v1`)** |
| `Calibrated(LinearSVC(C=1.0)+word(1,2)+char(3,4), isotonic)` | `0.9117` | `0.9114` | **`0.2351`** | Runner-up |
| `ProbNative(LogReg(C=5.0)+word(1,2)+char(3,5))` | `0.9100` | `0.9103` | `0.2530` | Strong baseline |
| `Calibrated(Ridge(alpha=0.5)+word(1,2)_df2, isotonic)` | `0.9033` | `0.9033` | `0.2639` | — |
| `Calibrated(Ridge(alpha=0.5)+word(1,2)_df2, sigmoid)` | `0.9000` | `0.9003` | `0.2680` | — |
| `ProbNative(ComplementNB(alpha=0.5)+word(1,2)+char(3,5))` | `0.8800` | `0.8776` | `0.3267` | — |

> **Why `Calibrated LinearSVC` over `SGD (modified_huber)`?** `SGD` had only `+0.0019` higher validation Macro F1, but its **Log Loss was `0.5113` (more than 2× worse)** — uncalibrated extreme probabilities break active-learning confidence thresholds (`0.60`). `Calibrated LinearSVC` achieves `0.9117` F1 with well-calibrated probabilities (`0.2466` val / `0.2623` test Log Loss).

### Stage 4 — Separate Description-Augmented Experiment (`title + description[:400]`)

| Config | Val Acc | Val Macro F1 | Val Log Loss |
|---|---:|---:|---:|
| `CalibratedLinearSVC(C=0.5) + word(1,2)` | `0.8833` | `0.8832` | `0.3330` |
| `CalibratedLinearSVC(C=0.5) + word(1,2) + char(3,5)` | `0.8817` | `0.8815` | `0.3167` |
| `LogReg(C=1.0) + word(1,2)` | `0.8750` | `0.8748` | `0.4961` |
| `ComplementNB(alpha=0.5) + word(1,2)` | `0.8400` | `0.8374` | `0.5035` |

Adding descriptions **reduced** validation Macro F1 by **`-2.85%`** (`0.9117 → 0.8832`), confirming weak labels reflect titles only and descriptions introduce boilerplate/sponsor noise.

### Stage 5 — Final Untouched Test Set (`600` Rows, Unseen Channels)

| Metric | Validation (`600`) | Untouched Test (`600`) |
|---|---:|---:|
| **Accuracy** | `0.9117` | **`0.8850`** |
| **Macro F1** | `0.9117` | **`0.8848`** |
| **Weighted F1** | `0.9117` | **`0.8848`** |
| **Log Loss** | `0.2466` | **`0.2623`** |

**Per-Class Test Breakdown (`200` samples/class):**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `0` — `technical_education` | **`0.9548`** | **`0.9500`** | **`0.9524`** | `200` |
| `1` — `other_educational` | `0.8617` | `0.8100` | `0.8351` | `200` |
| `2` — `entertainment` | `0.8404` | `0.8950` | `0.8668` | `200` |

**Test Confusion Matrix (`rows = true`, `cols = predicted`):**

| True \ Predicted | `0: tech` | `1: other_edu` | `2: ent` |
|---|---:|---:|---:|
| `0: technical_education` | **`190`** | `7` | `3` |
| `1: other_educational` | `7` | **`162`** | `31` |
| `2: entertainment` | `2` | `19` | **`179`** |

Only **`5` errors (`3 + 2`)** exist between `technical_education` and `entertainment`; most confusion sits in `other_educational ↔ entertainment`, handled by the Personal Policy Engine + user feedback loop.

### Unseen Real-World Sanity Checks (`8 / 8` Correct Content Category)

| Title | Predicted Category | Confidence |
|---|---|---:|
| `Build an AI Agent using Python and LangGraph Full Tutorial` | `0: technical_education` | `0.856` |
| `Dynamic Programming LeetCode Patterns Explained` | `0: technical_education` | `0.858` |
| `Introduction to Linear Algebra Lecture 1 MIT` | `0: technical_education` | `0.910` |
| `10 Minute Morning Motivation That Will Change Your Life` | `1: other_educational` | `0.747` |
| `How to Make Crispy Homemade Pasta in 15 Minutes` | `1: other_educational` | `0.986` |
| `Why Stoicism Matters in Daily Life Psychology` | `1: other_educational` | `0.989` |
| `IPL 2026 Final Highlights Last Over Thriller` | `2: entertainment` | `0.957` |
| `GTA 6 Funny Moments Gameplay Compilation` | `2: entertainment` | `0.993` |

---

## Continuous Learning & Personal Policy Layer

Personal productivity decisions follow a strict precedence order (`backend/ml/policy_engine.py`):
1. **Explicit user override** (`user_feedback.jsonl`, `label_source="user_confirmed"`)
2. **Personal unproductive keywords** (`config/personal_policy.json` — e.g., `motivation`, `cooking`, `recipe`, `baking`, `homemade`, `shorts`)
3. **Personal productive keywords** (skipped if general class is `entertainment`)
4. **Separate Binary Personal Model (`personal_vN`)** — trains only on confirmed feedback (`≥30` unique non-golden videos, `≥10` per class), combining title TF-IDF (`1–2` n-grams) + the 3 calibrated `general_v1` probabilities, gated against `data/evaluation/golden_test.jsonl`, with full version archive & rollback
5. **Low confidence** (`< 0.60`) → `uncertain` (`needs_feedback: true`)
6. **Category defaults** (`technical_education → productive`, `other_educational → uncertain`, `entertainment → unproductive`)

> **Never trains on unverified predictions.** Unconfirmed model outputs live strictly in `data/events/unverified_predictions.jsonl`.

---

## Quickstart — Run the Model as an API, Demo UI & Extension

### 1. Install Dependencies

**Windows PowerShell:**
```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd YouTube-Productivity-Detection-Model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd YouTube-Productivity-Detection-Model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional experimentation deps: `pip install -r requirements-optional.txt`)*

### 2. Start the Local FastAPI Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open in your browser:
- **Live Classifier Demo UI:** `http://127.0.0.1:8000/demo`
- **Local Analytics Dashboard:** `http://127.0.0.1:8000/dashboard`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Model Status:** `http://127.0.0.1:8000/api/v1/models/status`
- **Health Check:** `http://127.0.0.1:8000/health`

### 3. Call the Prediction API

**PowerShell:**
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/youtube/classify `
  -ContentType 'application/json' `
  -Body '{"video_id":"abc123","title":"Build an AI Agent using Python and LangGraph Full Tutorial"}' | ConvertTo-Json -Depth 4
```

**cURL:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/youtube/classify \
  -H "Content-Type: application/json" \
  -d '{"video_id":"abc123","title":"10 Minute Morning Motivation That Will Change Your Life"}'
```

**Example Response (`schema_version: "1.0"`):**
```json
{
  "schema_version": "1.0",
  "video_id": "abc123",
  "content_class": 1,
  "content_category": "other_educational",
  "confidence": 0.7471,
  "class_probabilities": {
    "technical_education": 0.0132,
    "other_educational": 0.7471,
    "entertainment": 0.2397
  },
  "personal_productivity": "unproductive",
  "decision_source": "policy_rule_unproductive",
  "needs_feedback": false,
  "model_version": "general_v1",
  "personal_model_version": null,
  "reason": "Matched personal unproductive rule: 'motivation'",
  "timestamp": "2026-12-25T19:00:00+05:30"
}
```

### 4. Reproduce Dataset Download & Model Training

```powershell
.\.venv\Scripts\python.exe -m backend.ml.download_dataset
.\.venv\Scripts\python.exe -m backend.ml.eda
.\.venv\Scripts\python.exe -m backend.ml.train
```

### 5. Load the Chrome / Brave Extension (Manifest V3)

1. Keep FastAPI running on `http://127.0.0.1:8000`.
2. Open `chrome://extensions` (or `brave://extensions`).
3. Enable **Developer mode** → click **Load unpacked**.
4. Select the `chrome-extension/` folder.
5. Open any YouTube video and click **YouTube Productivity Monitor**.

### 6. Run All Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
node --test chrome-extension/tests/tracker.test.js
```

Latest verified result: **`27 passed, 1 warning`** (Python) and **`4 pass, 0 fail`** (Extension JS).

---

## API Endpoint Summary

| Method | Endpoint | Purpose | Protection |
|---|---|---|---|
| `GET` | `/` | Service info & quick links | Local |
| `GET` | `/demo` | Interactive Live Classifier Demo UI | Local |
| `GET` | `/dashboard` | Offline-first productivity analytics dashboard | Local |
| `GET` | `/health` | Liveness & active model versions | Local |
| `POST` | `/api/v1/youtube/classify` | Classify video metadata into shared v1 contract | Local |
| `POST` | `/api/v1/youtube/event` | Log active playback watch delta (dedup-safe) | Local |
| `GET` | `/api/v1/youtube/history` | Paginated viewing history | Local |
| `POST` | `/api/v1/youtube/feedback` | Save explicit `user_confirmed` feedback | Local |
| `GET` | `/api/v1/youtube/review-queue` | Lowest-confidence active learning queue | Local |
| `GET` | `/api/v1/analytics/daily` | Daily active watch & category breakdown | Local |
| `GET` | `/api/v1/analytics/weekly` | 7–90d trend, confidence histogram & correction rate | Local |
| `GET` | `/api/v1/models/status` | Active general & personal models + feedback stats | Local |
| `GET` | `/api/v1/policy` | View personal policy rules & thresholds | Local |
| `POST` | `/api/v1/policy/rules` | Add/remove personal keywords | Loopback + optional token |
| `POST` | `/api/v1/policy/threshold` | Update confidence threshold (`0.30–0.95`) | Loopback + optional token |
| `POST` | `/api/v1/training/export-personal` | Export `personal_train.{parquet,jsonl}` (golden-isolated) | Loopback + optional token |
| `POST` | `/api/v1/training/golden-test` | Add verified holdout item to `golden_test.jsonl` | Loopback + optional token |
| `POST` | `/api/v1/training/retrain` | Gated personal binary model retrain | Loopback + optional token |
| `POST` | `/api/v1/training/rollback` | Roll back personal model version | Loopback + optional token |

---

## Documentation

- [Architecture](docs/architecture.md)
- [Dataset & EDA Report](docs/dataset.md)
- [ML Experiments & Hinglish Notes](docs/ml_experiments.md)
- [API Documentation](docs/api_documentation.md)
- [External Integration Contract](docs/integration_contract.md)
- [Development Log & Task Tracker](docs/development_log.md)
- [Testing Report](docs/testing_report.md)

---

## Limitations & Future Roadmap (`general_v2`)

- Original training set is English-only; Hinglish/regional titles depend on personal feedback until `general_v2` expands data.
- Split broad `other_educational` into finer categories (`cooking_food`, `motivation_self_help`, `fitness_health`, `finance_business`, `academics_non_stem`).
- Add lightweight local sentence embeddings (`all-MiniLM-L6-v2` + linear head) once personal feedback exceeds `200–500+` confirmed examples to better capture paraphrased titles.
- Integrate this `v1` JSON contract into a broader desktop productivity monitoring application (`EnsembleProductivityAuditor`).

## License

- **Source code:** [MIT License](LICENSE)
- **Training dataset attribution:** `Rodrigo-Martin/productivity_enhancer_common_pile` (CC BY 4.0) — raw dataset files are excluded from Git via `.gitignore`.
