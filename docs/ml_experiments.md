# ML Experiments & Model Selection Report (`general_v1`)

Total models evaluated across Stages 1–4: **`147`** (`67` Stage 1 + `70` Stage 2 + `6` Stage 3 calibrated + `4` Stage 4 description-augmented).  
Leakage rule enforced: **`channel_id`, `video_id`, `source_url`, `license` strictly excluded from features.**  
Splits: `4,800` train / `600` validation / `600` test (official channel-separated splits, `0` cross-split channel overlap).

---

## Stage 1 — Fast Small-Model Sweep (Best per Family, Title-Only, `67` Runs)

| Family | Best Config | Train Time | Val Acc | Val Macro F1 | Overfit Gap | Val Log Loss |
|---|---|---:|---:|---:|---:|---:|
| `SGDClassifier` | `modified_huber, alpha=1e-05, lr=adaptive, eta0=0.05` | `146.0 ms` | `0.9133` | **`0.9136`** | `0.0862` | `0.5113` ⚠️ |
| `LinearSVC` | `C=2.0, l2, squared_hinge` | `99.1 ms` | `0.9050` | `0.9054` | `0.0942` | N/A (margin) |
| `LogisticRegression` | `C=10.0, l2` | `299.9 ms` | `0.9050` | `0.9054` | `0.0940` | **`0.2624`** |
| `RidgeClassifier` | `alpha=1.0` | `133.7 ms` | `0.8983` | `0.8984` | `0.0956` | N/A (margin) |
| `MultinomialNB` | `alpha=1.0` | `76.9 ms` | `0.8783` | `0.8779` | `0.0869` | `0.4529` |
| `ComplementNB` | `alpha=1.0` | `84.9 ms` | `0.8783` | `0.8767` | `0.0880` | `0.5224` |

---

## Stage 2 — Refined TF-IDF & Regularization Sweep (`70` Runs, Word vs Word+Char)

| Rank | Config | Val Acc | Val Macro F1 | Overfit Gap |
|---:|---|---:|---:|---:|
| 1 | `LogReg(C=5.0) + word(1,2) + char(3,5)` | `0.9100` | `0.9103` | `0.0895` |
| 2 | `LogReg(C=5.0) + word(1,2) + char(3,4)` | `0.9100` | `0.9103` | `0.0895` |
| 3 | `LogReg(C=3.0) + word(1,2) + char(3,4)` | `0.9083` | `0.9086` | `0.0906` |
| 4 | `LinearSVC(C=1.0) + word(1,2) + char(3,4)` | `0.9083` | `0.9083` | `0.0915` |
| 5 | `LinearSVC(C=2.0) + word(1,2) + char(3,5)` | `0.9067` | `0.9067` | `0.0933` |

---

## Stage 3 — Probability Calibration (`5-Fold Train-Only CV`)

| Config | Val Acc | Val Macro F1 | Val Log Loss | Selected? |
|---|---:|---:|---:|---|
| `Calibrated(LinearSVC(C=1.0) + word(1,2) + char(3,4), method=sigmoid)` | **`0.9117`** | **`0.9117`** | `0.2466` | **✅ Winner (`general_v1`)** |
| `Calibrated(LinearSVC(C=1.0) + word(1,2) + char(3,4), method=isotonic)` | `0.9117` | `0.9114` | **`0.2351`** | Runner-up |
| `ProbNative(LogReg(C=5.0) + word(1,2) + char(3,5))` | `0.9100` | `0.9103` | `0.2530` | Strong baseline |
| `Calibrated(Ridge(alpha=0.5) + word(1,2)_df2, method=isotonic)` | `0.9033` | `0.9033` | `0.2639` | — |
| `Calibrated(Ridge(alpha=0.5) + word(1,2)_df2, method=sigmoid)` | `0.9000` | `0.9003` | `0.2680` | — |
| `ProbNative(ComplementNB(alpha=0.5) + word(1,2) + char(3,5))` | `0.8800` | `0.8776` | `0.3267` | — |

---

## Stage 4 — Separate Description-Augmented Experiment (`title + description[:400]`)

| Config | Val Acc | Val Macro F1 | Val Log Loss |
|---|---:|---:|---:|
| `DescExp_CalibratedLinearSVC(C=0.5) + word(1,2)` | `0.8833` | `0.8832` | `0.3330` |
| `DescExp_CalibratedLinearSVC(C=0.5) + word(1,2) + char(3,5)` | `0.8817` | `0.8815` | `0.3167` |
| `DescExp_LogReg(C=1.0) + word(1,2)` | `0.8750` | `0.8748` | `0.4961` |
| `DescExp_ComplementNB(alpha=0.5) + word(1,2)` | `0.8400` | `0.8374` | `0.5035` |

> **Empirical finding:** Adding `video_description` **dropped** validation Macro F1 by **`-2.85%`** (`0.9117 → 0.8832`), confirming our hypothesis that descriptions add noise (273 empty, sponsor links, boilerplate) relative to title-only weak labels.

---

## Stage 5 — Final Single Evaluation on Untouched Test Split (`600` Rows, Unseen Channels)

**Model:** `Calibrated(LinearSVC(C=1.0) + word(1,2) + char(3,4), method=sigmoid)`  
**Artifact:** `backend/models/general/general_v1/pipeline.joblib` (`3,164,489` bytes / `3.16 MB`)

- **Test Accuracy:** **`0.8850`**
- **Test Macro F1:** **`0.8848`**
- **Test Log Loss:** **`0.2623`**

### Per-Class Test Metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `0` — `technical_education` | **`0.9548`** | **`0.9500`** | **`0.9524`** | `200` |
| `1` — `other_educational` | `0.8617` | `0.8100` | `0.8351` | `200` |
| `2` — `entertainment` | `0.8404` | `0.8950` | `0.8668` | `200` |

### Test Confusion Matrix (`rows = true`, `cols = pred`)

| True \ Pred | `0: tech` | `1: other_edu` | `2: ent` |
|---|---:|---:|---:|
| `0: technical_education` | **`190`** | `7` | `3` |
| `1: other_educational` | `7` | **`162`** | `31` |
| `2: entertainment` | `2` | `19` | **`179`** |

---

## Unseen Real-World Sanity Checks (`8 / 8` Correct Content Category)

| Title | Pred Class | Category | Calibrated Confidence |
|---|---:|---|---:|
| `Build an AI Agent using Python and LangGraph Full Tutorial` | `0` | `technical_education` | `0.856` |
| `Dynamic Programming LeetCode Patterns Explained` | `0` | `technical_education` | `0.858` |
| `10 Minute Morning Motivation That Will Change Your Life` | `1` | `other_educational` | `0.747` |
| `How to Make Crispy Homemade Pasta in 15 Minutes` | `1` | `other_educational` | `0.986` |
| `IPL 2026 Final Highlights Last Over Thriller` | `2` | `entertainment` | `0.957` |
| `GTA 6 Funny Moments Gameplay Compilation` | `2` | `entertainment` | `0.993` |
| `Introduction to Linear Algebra Lecture 1 MIT` | `0` | `technical_education` | `0.910` |
| `Why Stoicism Matters in Daily Life Psychology` | `1` | `other_educational` | `0.989` |

---

## Key ML Decisions Explained (Hinglish)

1. **Stage 1 → Stage 2 kyun kiya?**
   Pehle `67` fast small models alag-alag learning rates (`optimal`, `adaptive`, `eta0`) aur regularization (`alpha`, `C`, `L2`, `ElasticNet`) par chalaye. Isse clearly dikh gaya ki `NB` (`~0.878`) se linear margin models (`~0.905–0.914`) better perform karte hain, aur `word(1,2) + char(3,4)` subword n-grams spelling variations / technical terms (`py`, `js`, `sql`, `ing`, `tion`) ko achhe se pakadte hain.
2. **SGD (`0.9136`) ki jagah Calibrated LinearSVC (`0.9117`) kyun chuna?**
   SGD `modified_huber` ka validation F1 sirf `+0.0019` zyada tha, par uska **Log Loss `0.5113`** tha — matlab wo bahut overconfident galat probabilities de raha tha! Active learning & confidence threshold (`0.60`) ke liye reliable probability zaroori hai. `CalibratedClassifierCV(LinearSVC(C=1.0), cv=5, method="sigmoid")` ka Log Loss **half (`0.2466`)** hai — isliye confidence score actually trustworthy hai.
3. **Description add karne se score kyun gira (`0.9117 → 0.8832`)?**
   Kyunki dataset ke weak labels sirf **title** dekhkar bane hain, aur `273` videos ki description empty hai jabki baaki mein sponsor links, social handles, aur boilerplate text hota hai jo signal ko dilute kar deta hai.
4. **Biggest remaining error kahan hai?**
   Test confusion matrix mein `technical_education` aur `entertainment` ke beech sirf **`5` errors (`3 + 2`)** hain — solid separation! Zyada errors `other_educational` ↔ `entertainment` (`31 + 19`) mein hain — aur wahi ambiguity hamara **Phase 3 Personal Policy Engine + User Feedback loop** resolve karega!
5. **Regularization & Overfitting note:**
   High-dimensional sparse TF-IDF (word+char) + `4,800` rows par `train_F1 ≈ 0.999` vs `val_F1 = 0.912` (`gap ≈ 0.088`) expected hota hai. `C=1.0` L2 regularization + `min_df=2` + `max_df=0.95` + channel-separated splits ne model ko unseen channels par `0.885` Macro F1 dene mein help ki.
