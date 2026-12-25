"""
Phase 1 Exploratory Data Analysis (EDA) & cleaned split generator.

Reads ONLY the immutable snapshot at data/original/youtube_productivity.parquet,
never mutating it. Produces:
- data/processed/general_train.parquet
- data/processed/general_validation.parquet
- data/processed/general_test.parquet
- data/processed/eda_report.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_PARQUET = ROOT / "data" / "original" / "youtube_productivity.parquet"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_PATH = PROCESSED_DIR / "eda_report.json"

LABEL_NAMES = {
    0: "technical_education",
    1: "other_educational",
    2: "entertainment",
}

EXPECTED_COLUMNS = [
    "video_title",
    "video_description",
    "productivity_label",
    "video_id",
    "channel_id",
    "source_url",
    "license",
    "split",
]


def _length_stats(series: pd.Series) -> dict:
    s = series.fillna("").astype(str)
    char_lens = s.str.len()
    word_lens = s.str.split().str.len()
    return {
        "char_min": int(char_lens.min()),
        "char_median": float(char_lens.median()),
        "char_mean": round(float(char_lens.mean()), 2),
        "char_p95": float(char_lens.quantile(0.95)),
        "char_max": int(char_lens.max()),
        "word_min": int(word_lens.min()),
        "word_median": float(word_lens.median()),
        "word_mean": round(float(word_lens.mean()), 2),
        "word_p95": float(word_lens.quantile(0.95)),
        "word_max": int(word_lens.max()),
        "empty_count": int((s.str.strip() == "").sum()),
    }


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["video_title", "video_description", "video_id", "channel_id", "source_url", "license", "split"]:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()
    out["productivity_label"] = out["productivity_label"].astype(int)
    out["label_name"] = out["productivity_label"].map(LABEL_NAMES)
    return out


def run_eda() -> dict:
    if not ORIGINAL_PARQUET.exists():
        raise FileNotFoundError(
            f"Original dataset not found at {ORIGINAL_PARQUET}. Run download_dataset.py first."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(ORIGINAL_PARQUET)

    # Validate required columns flexibly while recording actual schema
    actual_cols = list(raw.columns)
    missing_values = {col: int(raw[col].isna().sum()) for col in actual_cols}
    dtypes = {col: str(raw[col].dtype) for col in actual_cols}

    # Check exact column duplicates & key duplicates
    dup_video_ids = int(raw.duplicated(subset=["video_id"]).sum()) if "video_id" in raw.columns else None
    dup_titles_raw = int(raw.duplicated(subset=["video_title"]).sum()) if "video_title" in raw.columns else None
    norm_titles = raw["video_title"].fillna("").astype(str).str.strip().str.lower()
    dup_titles_norm = int(norm_titles.duplicated().sum())

    # Label inconsistency check: same normalized title assigned >1 distinct label
    tmp = pd.DataFrame({"norm_title": norm_titles, "label": raw["productivity_label"]})
    inconsistent_titles = (
        tmp.groupby("norm_title")["label"].nunique().loc[lambda s: s > 1]
    )
    inconsistent_examples = []
    for title in list(inconsistent_titles.index[:10]):
        labels = sorted(int(x) for x in tmp.loc[tmp["norm_title"] == title, "label"].unique())
        inconsistent_examples.append({"title": title, "labels": labels})

    # Clean dataframe without discarding metadata (video_id, channel_id, source_url, license)
    df = _clean_frame(raw)

    # Cross-split leakage audit
    splits = sorted(df["split"].unique().tolist())
    channel_overlap = {}
    video_overlap = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            key = f"{a}_vs_{b}"
            ch_a = set(df.loc[df["split"] == a, "channel_id"]) - {""}
            ch_b = set(df.loc[df["split"] == b, "channel_id"]) - {""}
            vid_a = set(df.loc[df["split"] == a, "video_id"]) - {""}
            vid_b = set(df.loc[df["split"] == b, "video_id"]) - {""}
            channel_overlap[key] = len(ch_a & ch_b)
            video_overlap[key] = len(vid_a & vid_b)

    # Class distribution overall & per split
    class_dist_overall = {
        str(int(k)): int(v) for k, v in df["productivity_label"].value_counts().sort_index().items()
    }
    class_dist_by_split = {}
    for sp in splits:
        sub = df[df["split"] == sp]
        class_dist_by_split[sp] = {
            str(int(k)): int(v) for k, v in sub["productivity_label"].value_counts().sort_index().items()
        }

    # Channel distribution stats
    channel_counts = df["channel_id"].value_counts()
    channel_stats = {
        "unique_channels": int(channel_counts.shape[0]),
        "min_videos_per_channel": int(channel_counts.min()),
        "median_videos_per_channel": float(channel_counts.median()),
        "max_videos_per_channel": int(channel_counts.max()),
        "top_10_channels": {str(k): int(v) for k, v in channel_counts.head(10).items()},
    }

    # License distribution
    license_dist = (
        {str(k): int(v) for k, v in df["license"].value_counts().items()}
        if "license" in df.columns
        else {}
    )

    # Deduplicate only exact duplicate (split, video_id) if any while keeping first occurrence
    cleaned_rows_before = int(len(df))
    df_clean = df.drop_duplicates(subset=["split", "video_id"], keep="first").reset_index(drop=True)
    # Also filter any completely empty titles (record how many removed)
    empty_title_rows = int((df_clean["video_title"] == "").sum())
    df_clean = df_clean[df_clean["video_title"] != ""].reset_index(drop=True)

    # Sample examples per class (from train split only to avoid peeking at test)
    train_only = df_clean[df_clean["split"] == "train"]
    samples_by_class = {}
    for label_id, label_name in LABEL_NAMES.items():
        sub = train_only[train_only["productivity_label"] == label_id]
        samples_by_class[f"{label_id}_{label_name}"] = sub["video_title"].head(8).tolist()

    # Save cleaned split parquet files
    split_files = {}
    for sp in splits:
        out_path = PROCESSED_DIR / f"general_{sp}.parquet"
        sub = df_clean[df_clean["split"] == sp].reset_index(drop=True)
        sub.to_parquet(out_path, index=False)
        split_files[sp] = {
            "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "rows": int(len(sub)),
        }

    report = {
        "total_rows_raw": int(len(raw)),
        "total_rows_cleaned": int(len(df_clean)),
        "dropped_duplicate_split_video_ids": cleaned_rows_before - int(len(df_clean)) - empty_title_rows,
        "dropped_empty_titles": empty_title_rows,
        "columns": actual_cols,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "duplicate_video_ids_overall": dup_video_ids,
        "duplicate_titles_raw": dup_titles_raw,
        "duplicate_titles_normalized": dup_titles_norm,
        "inconsistent_label_title_count": int(len(inconsistent_titles)),
        "inconsistent_label_examples": inconsistent_examples,
        "cross_split_channel_overlap": channel_overlap,
        "cross_split_video_overlap": video_overlap,
        "class_distribution_overall": class_dist_overall,
        "class_distribution_by_split": class_dist_by_split,
        "title_length_stats": _length_stats(df_clean["video_title"]),
        "description_length_stats": _length_stats(df_clean["video_description"]),
        "channel_stats": channel_stats,
        "license_distribution": license_dist,
        "train_samples_by_class": samples_by_class,
        "split_files": split_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Wrote EDA report to {REPORT_PATH}")
    print(f"[OK] Split files: {split_files}")
    print(f"[OK] Cross-split channel overlap: {channel_overlap}")
    print(f"[OK] Cross-split video overlap: {video_overlap}")
    print(f"[OK] Class dist by split: {class_dist_by_split}")
    return report


if __name__ == "__main__":
    run_eda()
