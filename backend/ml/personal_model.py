"""
Phase 6: Separate Personal Binary Productivity Model, Gated Retraining,
Version Archive, Evaluation History & Instant Rollback.

Design guarantees:
- Trains ONLY on explicit user-confirmed labels exported from user_feedback.jsonl.
- Never mixes personal binary labels with the 3-class Hugging Face dataset.
- Evaluates against untouched data/evaluation/golden_test.jsonl when available
  (>= 2 classes), otherwise uses a stratified internal holdout (logged explicitly).
- Compares candidate vs currently active personal model and blocks regressions.
- Archives every promoted version under backend/models/personal/personal_vN/
  and supports safe rollback via active.json pointer.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.config import (
    DEFAULT_TZ,
    get_evaluation_dir,
    get_models_personal_dir,
)
from backend.ml.personal_dataset import (
    build_personal_training_rows,
    export_personal_dataset,
    load_golden_test_records,
)
from backend.ml.policy_engine import load_policy
from backend.ml.predict import GeneralPrediction, get_general_predictor
from backend.ml.preprocessing import clean_text
from backend.storage.jsonl_store import append_jsonl

RANDOM_STATE = 42
PROB_COLS = [
    "prob_technical_education",
    "prob_other_educational",
    "prob_entertainment",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_history_path() -> Path:
    return get_evaluation_dir() / "evaluation_history.jsonl"


def _build_feature_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "title": clean_text(r.get("title", "")),
                "prob_technical_education": float(r.get("prob_technical_education", 0.0) or 0.0),
                "prob_other_educational": float(r.get("prob_other_educational", 0.0) or 0.0),
                "prob_entertainment": float(r.get("prob_entertainment", 0.0) or 0.0),
            }
            for r in rows
        ]
    )


def _enrich_golden_rows(golden_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    predictor = get_general_predictor()
    enriched: list[dict[str, Any]] = []
    for r in golden_rows:
        probs = {
            "technical_education": 0.0,
            "other_educational": 0.0,
            "entertainment": 0.0,
        }
        try:
            pred = predictor.predict(r["title"])
            probs = pred.class_probabilities
        except Exception:
            pass
        enriched.append(
            {
                **r,
                "prob_technical_education": float(probs.get("technical_education", 0.0)),
                "prob_other_educational": float(probs.get("other_educational", 0.0)),
                "prob_entertainment": float(probs.get("entertainment", 0.0)),
            }
        )
    return enriched


def _make_candidates(min_class_count: int) -> list[tuple[str, Pipeline]]:
    preprocessor = lambda: ColumnTransformer(
        [
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                    lowercase=True,
                ),
                "title",
            ),
            ("general_probs", "passthrough", PROB_COLS),
        ]
    )
    candidates: list[tuple[str, Pipeline]] = [
        (
            "PersonalLogReg(C=1.0)",
            Pipeline(
                [
                    ("features", preprocessor()),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "PersonalLogReg(C=3.0)",
            Pipeline(
                [
                    ("features", preprocessor()),
                    (
                        "clf",
                        LogisticRegression(
                            C=3.0,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
    ]
    if min_class_count >= 3:
        cv = min(3, min_class_count)
        candidates.append(
            (
                f"PersonalCalibratedLinearSVC(C=0.5,cv={cv})",
                Pipeline(
                    [
                        ("features", preprocessor()),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                estimator=LinearSVC(
                                    C=0.5,
                                    class_weight="balanced",
                                    random_state=RANDOM_STATE,
                                    max_iter=5000,
                                ),
                                cv=cv,
                                method="sigmoid",
                            ),
                        ),
                    ]
                ),
            )
        )
    return candidates


def _score_binary_model(pipe: Pipeline, X_eval: pd.DataFrame, y_eval: np.ndarray) -> dict[str, float]:
    preds = pipe.predict(X_eval)
    probs = np.asarray(pipe.predict_proba(X_eval), dtype=float)
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return {
        "accuracy": round(float(accuracy_score(y_eval, preds)), 4),
        "macro_f1": round(float(f1_score(y_eval, preds, average="macro", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_eval, probs, labels=[0, 1])), 4),
        "eval_rows": int(len(y_eval)),
    }


def _next_version_name(base_dir: Path) -> str:
    existing_nums = []
    if base_dir.exists():
        for child in base_dir.iterdir():
            if child.is_dir() and child.name.startswith("personal_v"):
                suffix = child.name.removeprefix("personal_v")
                if suffix.isdigit():
                    existing_nums.append(int(suffix))
    return f"personal_v{(max(existing_nums) + 1) if existing_nums else 1}"


def _read_active_pointer(base_dir: Path) -> dict[str, Any] | None:
    p = base_dir / "active.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class PersonalModelPredictor:
    def __init__(self):
        self._lock = threading.Lock()
        self._cached_dir: Path | None = None
        self._cached_version: str | None = None
        self._pipeline = None
        self._manifest: dict[str, Any] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._cached_version = None
            self._pipeline = None
            self._manifest = {}

    def _load_if_needed(self) -> bool:
        base = get_models_personal_dir()
        active = _read_active_pointer(base)
        if not active:
            self._pipeline = None
            self._cached_version = None
            self._manifest = {}
            return False

        version = active.get("active_version")
        if self._pipeline is not None and self._cached_dir == base and self._cached_version == version:
            return True

        pipe_path = base / active.get("pipeline_path", "")
        man_path = base / active.get("manifest_path", "")
        if not pipe_path.is_file() or not man_path.is_file():
            self._pipeline = None
            self._cached_version = None
            return False

        self._pipeline = joblib.load(pipe_path)
        self._manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self._cached_dir = base
        self._cached_version = version
        return True

    def status(self) -> dict[str, Any]:
        base = get_models_personal_dir()
        active = _read_active_pointer(base)
        with self._lock:
            loaded = self._load_if_needed()
            if not loaded or not active:
                return {
                    "loaded": False,
                    "active_version": None,
                    "previous_version": None,
                    "history": active.get("history", []) if active else [],
                }
            return {
                "loaded": True,
                "active_version": self._cached_version,
                "previous_version": active.get("previous_version"),
                "model_name": self._manifest.get("model_name"),
                "eval_source": self._manifest.get("eval_source"),
                "metrics": self._manifest.get("metrics"),
                "history": active.get("history", []),
            }

    def predict(self, title: str, gen_pred: GeneralPrediction) -> tuple[str, float, str] | None:
        with self._lock:
            if not self._load_if_needed() or self._pipeline is None or not self._cached_version:
                return None
            pipe = self._pipeline
            version = self._cached_version

        X = pd.DataFrame(
            [
                {
                    "title": clean_text(title),
                    "prob_technical_education": float(gen_pred.class_probabilities.get("technical_education", 0.0)),
                    "prob_other_educational": float(gen_pred.class_probabilities.get("other_educational", 0.0)),
                    "prob_entertainment": float(gen_pred.class_probabilities.get("entertainment", 0.0)),
                }
            ]
        )
        probs = np.asarray(pipe.predict_proba(X)[0], dtype=float)
        pred_bin = int(np.argmax(probs))
        label = "productive" if pred_bin == 1 else "unproductive"
        return label, float(probs[pred_bin]), version


_DEFAULT_PERSONAL_PREDICTOR = PersonalModelPredictor()


def get_personal_predictor() -> PersonalModelPredictor:
    return _DEFAULT_PERSONAL_PREDICTOR


def retrain_personal_model(
    *,
    force: bool = False,
    reason: str = "manual_local_trigger",
    candidate_builder=None,
) -> dict[str, Any]:
    policy = load_policy()
    retrain_cfg = policy.get("retraining", {})
    min_total = int(retrain_cfg.get("min_confirmed_examples", 30))
    min_per_class = int(retrain_cfg.get("min_per_class", 10))
    max_regression = float(retrain_cfg.get("max_macro_f1_regression", 0.0))

    # Always refresh clean personal_train.{parquet,jsonl} from user_confirmed rows only
    export_res = export_personal_dataset()
    rows, stats = build_personal_training_rows()

    enough = (
        stats["exported_rows"] >= min_total
        and stats["productive_count"] >= min_per_class
        and stats["unproductive_count"] >= min_per_class
    )
    if not enough and not force:
        return {
            "status": "skipped_insufficient_feedback",
            "reason": (
                f"Need at least {min_total} confirmed non-golden videos "
                f"(>= {min_per_class} productive and >= {min_per_class} unproductive)."
            ),
            "feedback_stats": stats,
            "requirements": {
                "min_confirmed_examples": min_total,
                "min_per_class": min_per_class,
            },
        }

    # Even with force=True, both binary classes must exist
    if stats["productive_count"] < 2 or stats["unproductive_count"] < 2:
        return {
            "status": "skipped_single_or_tiny_class",
            "reason": "Need at least 2 confirmed examples in BOTH productive and unproductive classes.",
            "feedback_stats": stats,
        }

    golden_raw = load_golden_test_records()
    golden_labels = {int(r.get("binary_label", 1 if r["user_label"] == "productive" else 0)) for r in golden_raw}

    if len(golden_raw) >= 4 and len(golden_labels) == 2:
        train_rows = rows
        eval_rows = _enrich_golden_rows(golden_raw)
        eval_source = "golden_test"
    else:
        y_all = np.asarray([int(r["binary_label"]) for r in rows], dtype=int)
        idx = np.arange(len(rows))
        train_idx, eval_idx = train_test_split(
            idx, test_size=0.25, stratify=y_all, random_state=RANDOM_STATE
        )
        train_rows = [rows[i] for i in train_idx]
        eval_rows = [rows[i] for i in eval_idx]
        eval_source = "internal_val_split"

    X_train = _build_feature_df(train_rows)
    y_train = np.asarray([int(r["binary_label"]) for r in train_rows], dtype=int)
    X_eval = _build_feature_df(eval_rows)
    y_eval = np.asarray([int(r.get("binary_label", 1 if r["user_label"] == "productive" else 0)) for r in eval_rows], dtype=int)

    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    candidates = (
        candidate_builder(min_class_count)
        if candidate_builder is not None
        else _make_candidates(min_class_count)
    )

    candidate_scores = []
    fitted_best = None
    best_rec = None
    for name, pipe in candidates:
        pipe.fit(X_train, y_train)
        m = _score_binary_model(pipe, X_eval, y_eval)
        rec = {"name": name, **m}
        candidate_scores.append(rec)
        if best_rec is None or (rec["macro_f1"], -rec["log_loss"]) > (best_rec["macro_f1"], -best_rec["log_loss"]):
            best_rec = rec
            fitted_best = pipe

    base_dir = get_models_personal_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    active = _read_active_pointer(base_dir)
    prev_version = active.get("active_version") if active else None
    prev_metrics = None

    if prev_version and active:
        prev_pipe_path = base_dir / active["pipeline_path"]
        if prev_pipe_path.is_file():
            prev_pipe = joblib.load(prev_pipe_path)
            prev_metrics = _score_binary_model(prev_pipe, X_eval, y_eval)

    # Regression gate: never silently replace a stronger active model
    rejected = False
    if prev_metrics is not None:
        if best_rec["macro_f1"] < prev_metrics["macro_f1"] - max_regression:
            rejected = True

    timestamp = datetime.now(DEFAULT_TZ).isoformat()
    if rejected:
        history_rec = {
            "event": "retrain_rejected",
            "status": "rejected_regression",
            "candidate_name": best_rec["name"],
            "candidate_metrics": best_rec,
            "active_version": prev_version,
            "active_metrics": prev_metrics,
            "eval_source": eval_source,
            "reason": reason,
            "feedback_stats": stats,
            "timestamp": timestamp,
        }
        append_jsonl(_eval_history_path(), history_rec)
        return history_rec

    new_version = _next_version_name(base_dir)
    ver_dir = base_dir / new_version
    ver_dir.mkdir(parents=True, exist_ok=True)
    pipe_path = ver_dir / "pipeline.joblib"
    joblib.dump(fitted_best, pipe_path)
    pipe_sha = _sha256_file(pipe_path)

    manifest = {
        "schema_version": "1.0",
        "model_version": new_version,
        "model_name": best_rec["name"],
        "previous_version": prev_version,
        "eval_source": eval_source,
        "metrics": best_rec,
        "previous_metrics_on_same_eval": prev_metrics,
        "all_candidates": candidate_scores,
        "dataset_stats": stats,
        "export_parquet": export_res["parquet_path"],
        "pipeline_file": "pipeline.joblib",
        "pipeline_sha256": pipe_sha,
        "sklearn_version": sklearn.__version__,
        "reason": reason,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = ver_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    history_versions = list(active.get("history", [])) if active else []
    history_versions.append(new_version)
    new_active = {
        "active_version": new_version,
        "previous_version": prev_version,
        "manifest_path": f"{new_version}/manifest.json",
        "pipeline_path": f"{new_version}/pipeline.joblib",
        "history": history_versions,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (base_dir / "active.json").write_text(json.dumps(new_active, indent=2), encoding="utf-8")
    get_personal_predictor().invalidate()

    history_rec = {
        "event": "retrain_promoted",
        "status": "promoted",
        "new_version": new_version,
        "previous_version": prev_version,
        "model_name": best_rec["name"],
        "metrics": best_rec,
        "previous_metrics": prev_metrics,
        "eval_source": eval_source,
        "all_candidates": candidate_scores,
        "feedback_stats": stats,
        "reason": reason,
        "timestamp": timestamp,
    }
    append_jsonl(_eval_history_path(), history_rec)
    return history_rec


def rollback_personal_model(target_version: str | None = None) -> dict[str, Any]:
    base_dir = get_models_personal_dir()
    active = _read_active_pointer(base_dir)
    if not active:
        return {"status": "no_personal_model_version", "target_version": target_version}

    current_version = active.get("active_version")
    chosen = target_version or active.get("previous_version")
    if not chosen:
        return {
            "status": "no_previous_version",
            "active_version": current_version,
        }

    ver_dir = base_dir / chosen
    pipe_path = ver_dir / "pipeline.joblib"
    man_path = ver_dir / "manifest.json"
    if not pipe_path.is_file() or not man_path.is_file():
        raise FileNotFoundError(f"Archived personal model version not found: {chosen}")

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if _sha256_file(pipe_path) != manifest.get("pipeline_sha256"):
        raise RuntimeError(f"Checksum mismatch for archived personal model: {chosen}")

    new_active = {
        "active_version": chosen,
        "previous_version": current_version if current_version != chosen else manifest.get("previous_version"),
        "manifest_path": f"{chosen}/manifest.json",
        "pipeline_path": f"{chosen}/pipeline.joblib",
        "history": active.get("history", []),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (base_dir / "active.json").write_text(json.dumps(new_active, indent=2), encoding="utf-8")
    get_personal_predictor().invalidate()

    rec = {
        "event": "rollback",
        "status": "rolled_back",
        "from_version": current_version,
        "to_version": chosen,
        "timestamp": datetime.now(DEFAULT_TZ).isoformat(),
    }
    append_jsonl(_eval_history_path(), rec)
    return rec
