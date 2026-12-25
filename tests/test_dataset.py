import json
from pathlib import Path

import pandas as pd

from backend.ml.download_dataset import sha256_file

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_PARQUET = ROOT / "data" / "original" / "youtube_productivity.parquet"
ATTRIBUTION_JSON = ROOT / "data" / "original" / "attribution.json"
PROCESSED_DIR = ROOT / "data" / "processed"
EDA_REPORT = PROCESSED_DIR / "eda_report.json"


def test_original_dataset_immutable_and_checksum_matches():
    assert ORIGINAL_PARQUET.is_file(), "Original dataset snapshot missing"
    assert ATTRIBUTION_JSON.is_file(), "Attribution metadata missing"

    meta = json.loads(ATTRIBUTION_JSON.read_text(encoding="utf-8"))
    assert meta["license"] == "CC BY 4.0"
    assert meta["dataset_id"] == "Rodrigo-Martin/productivity_enhancer_common_pile"
    assert sha256_file(ORIGINAL_PARQUET) == meta["sha256"]


def test_expected_splits_and_metadata_preserved():
    assert EDA_REPORT.is_file(), "EDA report missing"
    report = json.loads(EDA_REPORT.read_text(encoding="utf-8"))

    for sp in ["train", "validation", "test"]:
        path = PROCESSED_DIR / f"general_{sp}.parquet"
        assert path.is_file(), f"Missing cleaned split: {path}"
        df = pd.read_parquet(path)
        assert len(df) > 0
        # Preserve attribution/provenance columns
        for col in [
            "video_title",
            "video_description",
            "productivity_label",
            "video_id",
            "channel_id",
            "source_url",
            "license",
            "split",
        ]:
            assert col in df.columns, f"Missing required column {col} in {sp}"
        assert set(df["productivity_label"].unique()).issubset({0, 1, 2})
        assert (df["video_title"].str.strip() != "").all()

    assert report["cross_split_video_overlap"] == {
        k: 0 for k in report["cross_split_video_overlap"]
    }, f"Cross-split video leakage detected: {report['cross_split_video_overlap']}"


def test_channel_separation_reported():
    report = json.loads(EDA_REPORT.read_text(encoding="utf-8"))
    assert "cross_split_channel_overlap" in report
    assert "class_distribution_by_split" in report
    assert len(report["class_distribution_overall"]) == 3
