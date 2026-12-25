"""
Download the official Hugging Face dataset once and store an immutable snapshot
in data/original/ along with CC BY 4.0 attribution metadata and SHA256 checksum.

Dataset: Rodrigo-Martin/productivity_enhancer_common_pile
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from datasets import load_dataset

DATASET_ID = "Rodrigo-Martin/productivity_enhancer_common_pile"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
DATASET_LICENSE = "CC BY 4.0"

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_DIR = ROOT / "data" / "original"
PARQUET_PATH = ORIGINAL_DIR / "youtube_productivity.parquet"
ATTRIBUTION_PATH = ORIGINAL_DIR / "attribution.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(force: bool = False) -> dict:
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)

    if PARQUET_PATH.exists() and ATTRIBUTION_PATH.exists() and not force:
        existing = json.loads(ATTRIBUTION_PATH.read_text(encoding="utf-8"))
        actual_hash = sha256_file(PARQUET_PATH)
        if actual_hash != existing.get("sha256"):
            raise RuntimeError(
                f"Immutable snapshot checksum mismatch for {PARQUET_PATH}! "
                f"Expected {existing.get('sha256')}, got {actual_hash}."
            )
        print(f"[SKIP] Immutable dataset already exists and matches SHA256: {PARQUET_PATH}")
        return existing

    print(f"[DOWNLOAD] Loading {DATASET_ID} from Hugging Face...")
    ds = load_dataset(DATASET_ID)

    frames = []
    split_counts: dict[str, int] = {}
    for split_name in ds.keys():
        df_split = ds[split_name].to_pandas()
        df_split["split"] = split_name
        split_counts[split_name] = int(len(df_split))
        frames.append(df_split)

    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_parquet(PARQUET_PATH, index=False)

    digest = sha256_file(PARQUET_PATH)
    attribution = {
        "dataset_id": DATASET_ID,
        "dataset_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "label_note": (
            "Labels are AI-generated weak labels derived from video_title only, "
            "not manually verified human ground truth."
        ),
        "label_map": {
            "0": "technical_education",
            "1": "other_educational",
            "2": "entertainment",
        },
        "total_rows": int(len(full_df)),
        "split_counts": split_counts,
        "columns": list(full_df.columns),
        "sha256": digest,
        "parquet_path": str(PARQUET_PATH.relative_to(ROOT)).replace("\\", "/"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    ATTRIBUTION_PATH.write_text(json.dumps(attribution, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(full_df)} rows to {PARQUET_PATH}")
    print(f"[OK] Split counts: {split_counts}")
    print(f"[OK] SHA256: {digest}")
    return attribution


if __name__ == "__main__":
    download_dataset()
