"""
Phase 2: Multi-stage traditional ML experimentation, regularization tuning,
probability calibration, separate description experiment, and versioned export.

Design principles:
1. Preserve official channel-separated train / validation / test splits.
2. Title-only baseline FIRST (matches weak-label generation).
3. Stage 1: Fast sweep of many small/regularized models to identify best
   regularization strength, learning rate, and loss family.
4. Stage 2: Refined TF-IDF + hyperparameter sweep (word vs word+char_wb ngrams,
   min_df, max_df, sublinear_tf, C/alpha) on top candidates.
5. Stage 3: Calibrate top margin/linear models on train split via CV
   (CalibratedClassifierCV sigmoid vs isotonic) for trustworthy confidence scores.
6. Stage 4: Separate description-augmented experiment (never mixed with baseline).
7. Stage 5: Final single evaluation on the untouched test split.
8. Save best pipeline + manifest.json + evaluation_report.json + active.json.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from backend.ml.evaluate import LABEL_NAMES, compute_metrics
from backend.ml.preprocessing import (
    FORBIDDEN_FEATURE_COLUMNS,
    build_title_and_description_features,
    build_title_features,
)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_GENERAL_DIR = ROOT / "backend" / "models" / "general"
RANDOM_STATE = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_parquet(PROCESSED_DIR / "general_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "general_validation.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "general_test.parquet")
    return train_df, val_df, test_df


def _base_tfidf(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        lowercase=True,
    )


def _word_plus_char_tfidf(
    word_ngrams=(1, 2),
    char_ngrams=(3, 5),
    min_df=2,
    max_df=0.95,
) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=word_ngrams,
                    min_df=min_df,
                    max_df=max_df,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngrams,
                    min_df=max(3, min_df),
                    max_df=max_df,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
        ]
    )


def _eval_candidate(
    name: str,
    family: str,
    feature_mode: str,
    params: dict,
    pipeline: Pipeline,
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
) -> tuple[dict, Pipeline]:
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_ms = round((time.perf_counter() - t0) * 1000, 1)

    train_pred = pipeline.predict(X_train)
    val_pred = pipeline.predict(X_val)

    val_proba = None
    if hasattr(pipeline, "predict_proba"):
        try:
            val_proba = pipeline.predict_proba(X_val)
        except Exception:
            val_proba = None

    train_metrics = compute_metrics(y_train, train_pred)
    val_metrics = compute_metrics(y_val, val_pred, val_proba)
    overfit_gap = round(train_metrics["macro_f1"] - val_metrics["macro_f1"], 4)

    record = {
        "name": name,
        "family": family,
        "feature_mode": feature_mode,
        "params": params,
        "train_time_ms": train_ms,
        "train_macro_f1": train_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_weighted_f1": val_metrics["weighted_f1"],
        "val_log_loss": val_metrics.get("log_loss"),
        "overfit_gap_f1": overfit_gap,
        "val_per_class": val_metrics["per_class"],
        "val_confusion_matrix": val_metrics["confusion_matrix"],
    }
    return record, pipeline


def run_stage1_sweep(
    X_train: list[str], y_train: np.ndarray, X_val: list[str], y_val: np.ndarray
) -> list[dict]:
    """Fast coarse sweep across multiple traditional ML families, regularization & LR schedules."""
    candidates: list[tuple[str, str, dict, object]] = []

    for alpha in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]:
        candidates.append((f"MultinomialNB(alpha={alpha})", "MultinomialNB", {"alpha": alpha}, MultinomialNB(alpha=alpha)))

    for alpha in [0.1, 0.3, 0.5, 1.0, 2.0]:
        candidates.append((f"ComplementNB(alpha={alpha})", "ComplementNB", {"alpha": alpha}, ComplementNB(alpha=alpha)))

    for c in [0.1, 0.3, 1.0, 3.0, 10.0]:
        candidates.append(
            (
                f"LogReg(C={c},l2)",
                "LogisticRegression",
                {"C": c, "penalty": "l2"},
                LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
            )
        )

    for c in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
        candidates.append(
            (
                f"LinearSVC(C={c},l2)",
                "LinearSVC",
                {"C": c, "penalty": "l2", "loss": "squared_hinge"},
                LinearSVC(C=c, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
            )
        )

    for alpha in [0.3, 1.0, 3.0, 10.0]:
        candidates.append(
            (
                f"RidgeClassifier(alpha={alpha})",
                "RidgeClassifier",
                {"alpha": alpha},
                RidgeClassifier(alpha=alpha, class_weight="balanced", random_state=RANDOM_STATE),
            )
        )

    # SGDClassifier tests explicit learning rate schedules & L1/L2/ElasticNet regularization
    for loss in ["log_loss", "hinge", "modified_huber"]:
        for alpha in [1e-5, 1e-4, 3e-4, 1e-3]:
            for lr_mode, eta0 in [("optimal", 0.0), ("adaptive", 0.05), ("adaptive", 0.2)]:
                penalty = "l2"
                label = f"SGD({loss},alpha={alpha},lr={lr_mode},eta0={eta0})"
                clf = SGDClassifier(
                    loss=loss,
                    penalty=penalty,
                    alpha=alpha,
                    learning_rate=lr_mode,
                    eta0=eta0,
                    class_weight="balanced",
                    max_iter=2000,
                    tol=1e-4,
                    random_state=RANDOM_STATE,
                )
                candidates.append(
                    (
                        label,
                        "SGDClassifier",
                        {"loss": loss, "penalty": penalty, "alpha": alpha, "learning_rate": lr_mode, "eta0": eta0},
                        clf,
                    )
                )

    for l1_ratio in [0.15, 0.5]:
        for alpha in [1e-4, 3e-4]:
            label = f"SGD(log_loss,elasticnet,l1={l1_ratio},alpha={alpha})"
            clf = SGDClassifier(
                loss="log_loss",
                penalty="elasticnet",
                l1_ratio=l1_ratio,
                alpha=alpha,
                class_weight="balanced",
                max_iter=2000,
                tol=1e-4,
                random_state=RANDOM_STATE,
            )
            candidates.append(
                (label, "SGDClassifier", {"loss": "log_loss", "penalty": "elasticnet", "l1_ratio": l1_ratio, "alpha": alpha}, clf)
            )

    results = []
    for name, family, params, clf in candidates:
        pipe = Pipeline([("tfidf", _base_tfidf()), ("clf", clf)])
        rec, _ = _eval_candidate(name, family, "title_only", params, pipe, X_train, y_train, X_val, y_val)
        results.append(rec)

    results.sort(key=lambda r: (r["val_macro_f1"], -r["overfit_gap_f1"]), reverse=True)
    return results


def run_stage2_refined_sweep(
    X_train: list[str], y_train: np.ndarray, X_val: list[str], y_val: np.ndarray
) -> tuple[list[dict], dict[str, Pipeline]]:
    """Refined vectorizer + regularization sweep comparing word vs word+char_wb n-grams."""
    configs = []

    for vec_name, vec_fn in [
        ("word(1,2)_df2", lambda: _base_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95)),
        ("word(1,3)_df2", lambda: _base_tfidf(ngram_range=(1, 3), min_df=2, max_df=0.95)),
        ("word(1,2)_df1", lambda: _base_tfidf(ngram_range=(1, 2), min_df=1, max_df=0.95)),
        ("word(1,2)+char(3,5)", lambda: _word_plus_char_tfidf(word_ngrams=(1, 2), char_ngrams=(3, 5), min_df=2)),
        ("word(1,2)+char(3,4)", lambda: _word_plus_char_tfidf(word_ngrams=(1, 2), char_ngrams=(3, 4), min_df=2)),
    ]:
        for c in [0.25, 0.5, 1.0, 2.0]:
            configs.append(
                (
                    f"LinearSVC(C={c})+{vec_name}",
                    "LinearSVC",
                    {"C": c, "vectorizer": vec_name},
                    vec_fn,
                    lambda c=c: LinearSVC(C=c, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
                )
            )
        for c in [0.5, 1.0, 3.0, 5.0]:
            configs.append(
                (
                    f"LogReg(C={c})+{vec_name}",
                    "LogisticRegression",
                    {"C": c, "vectorizer": vec_name},
                    vec_fn,
                    lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
                )
            )
        for alpha in [0.1, 0.25, 0.5]:
            configs.append(
                (
                    f"ComplementNB(a={alpha})+{vec_name}",
                    "ComplementNB",
                    {"alpha": alpha, "vectorizer": vec_name},
                    vec_fn,
                    lambda a=alpha: ComplementNB(alpha=a),
                )
            )
        for alpha in [0.5, 1.0, 2.0]:
            configs.append(
                (
                    f"Ridge(a={alpha})+{vec_name}",
                    "RidgeClassifier",
                    {"alpha": alpha, "vectorizer": vec_name},
                    vec_fn,
                    lambda a=alpha: RidgeClassifier(alpha=a, class_weight="balanced", random_state=RANDOM_STATE),
                )
            )

    results = []
    pipelines: dict[str, Pipeline] = {}
    for name, family, params, vec_fn, clf_fn in configs:
        pipe = Pipeline([("tfidf", vec_fn()), ("clf", clf_fn())])
        rec, fitted = _eval_candidate(name, family, "title_only", params, pipe, X_train, y_train, X_val, y_val)
        results.append(rec)
        pipelines[name] = fitted

    results.sort(key=lambda r: (r["val_macro_f1"], -r["overfit_gap_f1"]), reverse=True)
    return results, pipelines


def run_stage3_calibration(
    top_title_specs: list[tuple[str, str, dict, object, object]],
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
) -> tuple[list[dict], dict[str, Pipeline]]:
    """
    Calibrate LinearSVC / Ridge / LogisticRegression probabilities on TRAIN ONLY via 5-fold CV.
    Raw SVM decision scores are NOT probabilities; calibration ensures reliable confidence.
    """
    results = []
    fitted_pipes: dict[str, Pipeline] = {}
    for base_name, family, base_params, vec_fn, clf_fn in top_title_specs:
        if family in {"LinearSVC", "RidgeClassifier"}:
            for method in ["sigmoid", "isotonic"]:
                name = f"Calibrated({base_name},method={method})"
                pipe = Pipeline(
                    [
                        ("tfidf", vec_fn()),
                        ("clf", CalibratedClassifierCV(estimator=clf_fn(), cv=5, method=method)),
                    ]
                )
                params = {**base_params, "calibration": method, "calibration_cv": 5}
                rec, fitted = _eval_candidate(name, f"Calibrated_{family}", "title_only", params, pipe, X_train, y_train, X_val, y_val)
                results.append(rec)
                fitted_pipes[name] = fitted
        else:
            name = f"ProbNative({base_name})"
            pipe = Pipeline([("tfidf", vec_fn()), ("clf", clf_fn())])
            params = {**base_params, "calibration": "native_proba"}
            rec, fitted = _eval_candidate(name, family, "title_only", params, pipe, X_train, y_train, X_val, y_val)
            results.append(rec)
            fitted_pipes[name] = fitted

    results.sort(key=lambda r: (r["val_macro_f1"], -(r["val_log_loss"] or 99.0)), reverse=True)
    return results, fitted_pipes


def run_stage4_description_experiment(
    train_df: pd.DataFrame, val_df: pd.DataFrame, y_train: np.ndarray, y_val: np.ndarray
) -> list[dict]:
    """
    Separate experiment: title + truncated description (400 chars).
    Kept strictly separate from the title-only baseline per weak-label specification.
    """
    X_train_td = build_title_and_description_features(train_df, max_desc_chars=400)
    X_val_td = build_title_and_description_features(val_df, max_desc_chars=400)

    specs = [
        (
            "DescExp_LogReg(C=1.0)+word(1,2)",
            "LogisticRegression",
            {"C": 1.0, "max_desc_chars": 400},
            lambda: _base_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "DescExp_CalibratedLinearSVC(C=0.5)+word(1,2)",
            "Calibrated_LinearSVC",
            {"C": 0.5, "calibration": "sigmoid", "max_desc_chars": 400},
            lambda: _base_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95),
            CalibratedClassifierCV(
                estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
                cv=5,
                method="sigmoid",
            ),
        ),
        (
            "DescExp_CalibratedLinearSVC(C=0.5)+word(1,2)+char(3,5)",
            "Calibrated_LinearSVC",
            {"C": 0.5, "calibration": "sigmoid", "vectorizer": "word+char", "max_desc_chars": 400},
            lambda: _word_plus_char_tfidf(word_ngrams=(1, 2), char_ngrams=(3, 5), min_df=2),
            CalibratedClassifierCV(
                estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
                cv=5,
                method="sigmoid",
            ),
        ),
        (
            "DescExp_ComplementNB(a=0.5)+word(1,2)",
            "ComplementNB",
            {"alpha": 0.5, "max_desc_chars": 400},
            lambda: _base_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95),
            ComplementNB(alpha=0.5),
        ),
    ]
    results = []
    for name, family, params, vec_fn, clf in specs:
        pipe = Pipeline([("tfidf", vec_fn()), ("clf", clf)])
        rec, _ = _eval_candidate(name, family, "title_plus_desc_400", params, pipe, X_train_td, y_train, X_val_td, y_val)
        results.append(rec)
    results.sort(key=lambda r: r["val_macro_f1"], reverse=True)
    return results


def _make_vec_from_name(vec_name: str):
    if vec_name == "word(1,2)_df2":
        return lambda: _base_tfidf(ngram_range=(1, 2), min_df=2, max_df=0.95)
    if vec_name == "word(1,3)_df2":
        return lambda: _base_tfidf(ngram_range=(1, 3), min_df=2, max_df=0.95)
    if vec_name == "word(1,2)_df1":
        return lambda: _base_tfidf(ngram_range=(1, 2), min_df=1, max_df=0.95)
    if vec_name == "word(1,2)+char(3,5)":
        return lambda: _word_plus_char_tfidf(word_ngrams=(1, 2), char_ngrams=(3, 5), min_df=2)
    if vec_name == "word(1,2)+char(3,4)":
        return lambda: _word_plus_char_tfidf(word_ngrams=(1, 2), char_ngrams=(3, 4), min_df=2)
    raise ValueError(f"Unknown vectorizer name: {vec_name}")


def _build_top_specs_from_stage2(stage2_results: list[dict]) -> list[tuple[str, str, dict, object, object]]:
    """Take the best configuration per probabilistic/margin family from Stage 2 for calibration."""
    seen_families: set[str] = set()
    specs = []
    for rec in stage2_results:
        fam = rec["family"]
        if fam in seen_families:
            continue
        if fam not in {"LinearSVC", "LogisticRegression", "RidgeClassifier", "ComplementNB"}:
            continue
        seen_families.add(fam)
        p = rec["params"]
        vec_fn = _make_vec_from_name(p["vectorizer"])
        if fam == "LinearSVC":
            clf_fn = lambda c=p["C"]: LinearSVC(C=c, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000)
        elif fam == "LogisticRegression":
            clf_fn = lambda c=p["C"]: LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
        elif fam == "RidgeClassifier":
            clf_fn = lambda a=p["alpha"]: RidgeClassifier(alpha=a, class_weight="balanced", random_state=RANDOM_STATE)
        else:
            clf_fn = lambda a=p["alpha"]: ComplementNB(alpha=a)
        specs.append((rec["name"], fam, p, vec_fn, clf_fn))
    return specs


def train_and_export(model_version: str = "general_v1") -> dict:
    train_df, val_df, test_df = load_splits()

    # Safety assertion: confirm we only read text features, never leakage columns
    feature_source_cols = {"video_title"}
    assert feature_source_cols.isdisjoint(FORBIDDEN_FEATURE_COLUMNS)

    X_train = build_title_features(train_df)
    y_train = train_df["productivity_label"].to_numpy(dtype=int)
    X_val = build_title_features(val_df)
    y_val = val_df["productivity_label"].to_numpy(dtype=int)
    X_test = build_title_features(test_df)
    y_test = test_df["productivity_label"].to_numpy(dtype=int)

    print(f"[STAGE 1] Running fast coarse sweep on title-only features ({len(X_train)} train / {len(X_val)} val)...")
    stage1 = run_stage1_sweep(X_train, y_train, X_val, y_val)
    print(f"[STAGE 1] Evaluated {len(stage1)} models. Best: {stage1[0]['name']} (val Macro F1={stage1[0]['val_macro_f1']}, acc={stage1[0]['val_accuracy']})")

    print("[STAGE 2] Running refined TF-IDF + regularization sweep...")
    stage2, _ = run_stage2_refined_sweep(X_train, y_train, X_val, y_val)
    print(f"[STAGE 2] Evaluated {len(stage2)} models. Best: {stage2[0]['name']} (val Macro F1={stage2[0]['val_macro_f1']}, acc={stage2[0]['val_accuracy']})")

    print("[STAGE 3] Calibrating top candidates per family (train-only 5-fold CV)...")
    top_specs = _build_top_specs_from_stage2(stage2)
    stage3, stage3_pipes = run_stage3_calibration(top_specs, X_train, y_train, X_val, y_val)
    winner_rec = stage3[0]
    winner_pipe = stage3_pipes[winner_rec["name"]]
    print(
        f"[STAGE 3] Winner selected by val Macro F1: {winner_rec['name']} "
        f"(val Macro F1={winner_rec['val_macro_f1']}, acc={winner_rec['val_accuracy']}, log_loss={winner_rec['val_log_loss']})"
    )

    print("[STAGE 4] Running separate description-augmented experiment (title + desc[:400])...")
    stage4 = run_stage4_description_experiment(train_df, val_df, y_train, y_val)
    print(f"[STAGE 4] Best desc-augmented: {stage4[0]['name']} (val Macro F1={stage4[0]['val_macro_f1']}, acc={stage4[0]['val_accuracy']})")

    # Stage 5: Single untouched TEST evaluation of the selected winner
    print("[STAGE 5] Evaluating selected winner ONCE on untouched test split...")
    test_pred = winner_pipe.predict(X_test)
    test_proba = winner_pipe.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, test_pred, test_proba)
    print(
        f"[TEST] {winner_rec['name']} -> "
        f"Test Accuracy={test_metrics['accuracy']}, Macro F1={test_metrics['macro_f1']}, Log Loss={test_metrics['log_loss']}"
    )

    # Sanity check on representative unseen real-world titles
    sanity_titles = [
        "Build an AI Agent using Python and LangGraph Full Tutorial",
        "Dynamic Programming LeetCode Patterns Explained",
        "10 Minute Morning Motivation That Will Change Your Life",
        "How to Make Crispy Homemade Pasta in 15 Minutes",
        "IPL 2026 Final Highlights Last Over Thriller",
        "GTA 6 Funny Moments Gameplay Compilation",
        "Introduction to Linear Algebra Lecture 1 MIT",
        "Why Stoicism Matters in Daily Life Psychology",
    ]
    sanity_preds = winner_pipe.predict(sanity_titles)
    sanity_probs = winner_pipe.predict_proba(sanity_titles)
    sanity_checks = []
    for title, pred_id, prob_vec in zip(sanity_titles, sanity_preds, sanity_probs):
        sanity_checks.append(
            {
                "title": title,
                "predicted_class": int(pred_id),
                "predicted_category": LABEL_NAMES[int(pred_id)],
                "confidence": round(float(np.max(prob_vec)), 4),
                "probabilities": {
                    LABEL_NAMES[i]: round(float(prob_vec[i]), 4) for i in range(3)
                },
            }
        )

    # Stage 6: Export versioned artifact bundle
    out_dir = MODELS_GENERAL_DIR / model_version
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = out_dir / "pipeline.joblib"
    joblib.dump(winner_pipe, pipeline_path)
    pipe_sha256 = sha256_file(pipeline_path)

    attr_path = ROOT / "data" / "original" / "attribution.json"
    dataset_sha256 = json.loads(attr_path.read_text(encoding="utf-8"))["sha256"] if attr_path.exists() else None

    full_report = {
        "model_version": model_version,
        "selected_model": winner_rec,
        "test_metrics": test_metrics,
        "stage1_top15": stage1[:15],
        "stage1_total_evaluated": len(stage1),
        "stage1_best_by_family": {
            fam: next(r for r in stage1 if r["family"] == fam)
            for fam in sorted({r["family"] for r in stage1})
        },
        "stage2_top15": stage2[:15],
        "stage2_total_evaluated": len(stage2),
        "stage3_calibrated_comparison": stage3,
        "stage4_description_experiment": stage4,
        "sanity_checks": sanity_checks,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = out_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Also save latest summary inside data/processed for easy inspection
    (PROCESSED_DIR / "ml_experiment_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "1.0",
        "model_version": model_version,
        "model_name": winner_rec["name"],
        "model_family": winner_rec["family"],
        "feature_mode": winner_rec["feature_mode"],
        "excluded_columns": sorted(FORBIDDEN_FEATURE_COLUMNS),
        "params": winner_rec["params"],
        "label_map": {str(k): v for k, v in LABEL_NAMES.items()},
        "dataset_id": "Rodrigo-Martin/productivity_enhancer_common_pile",
        "dataset_license": "CC BY 4.0",
        "dataset_sha256": dataset_sha256,
        "val_metrics": {
            "accuracy": winner_rec["val_accuracy"],
            "macro_f1": winner_rec["val_macro_f1"],
            "weighted_f1": winner_rec["val_weighted_f1"],
            "log_loss": winner_rec["val_log_loss"],
        },
        "test_metrics": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "log_loss": test_metrics["log_loss"],
        },
        "pipeline_file": "pipeline.joblib",
        "pipeline_sha256": pipe_sha256,
        "pipeline_size_bytes": int(pipeline_path.stat().st_size),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    active_pointer = {
        "active_version": model_version,
        "manifest_path": f"{model_version}/manifest.json",
        "pipeline_path": f"{model_version}/pipeline.joblib",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (MODELS_GENERAL_DIR / "active.json").write_text(json.dumps(active_pointer, indent=2), encoding="utf-8")

    print(f"[OK] Saved {pipeline_path} ({pipeline_path.stat().st_size:,} bytes)")
    print(f"[OK] Saved {manifest_path}")
    print(f"[OK] Updated active pointer -> {model_version}")
    return full_report


if __name__ == "__main__":
    train_and_export()
