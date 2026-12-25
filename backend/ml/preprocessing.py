"""
Text preprocessing utilities for the YouTube Productivity Classifier.

Design rule:
- Baseline uses video_title ONLY (matches how weak labels were generated).
- Description-augmented experiments are kept strictly separate.
- Metadata columns (channel_id, video_id, source_url, license) are NEVER
  included as predictive features to prevent shortcut learning / leakage.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
HASHTAG_SYMBOL_RE = re.compile(r"#(\w+)")

# Explicit denylist of metadata/leakage columns
FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {"channel_id", "video_id", "source_url", "license", "productivity_label", "label_name", "split"}
)


def clean_text(text: str | None) -> str:
    """Normalize unicode, remove URLs, strip '#' prefix while keeping tag word, collapse whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = URL_RE.sub(" ", value)
    value = HASHTAG_SYMBOL_RE.sub(r"\1", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def build_title_features(df: pd.DataFrame) -> list[str]:
    """Title-only feature builder (baseline matching weak-label generation)."""
    if "video_title" not in df.columns:
        raise ValueError("DataFrame must contain 'video_title' column")
    return [clean_text(t) for t in df["video_title"].tolist()]


def build_title_and_description_features(
    df: pd.DataFrame, max_desc_chars: int = 400
) -> list[str]:
    """
    Separate experiment feature builder combining cleaned title with truncated description.
    Title is weighted naturally by appearing first and separated cleanly.
    """
    if "video_title" not in df.columns or "video_description" not in df.columns:
        raise ValueError("DataFrame must contain 'video_title' and 'video_description' columns")
    titles = df["video_title"].tolist()
    descs = df["video_description"].tolist()
    combined: list[str] = []
    for title, desc in zip(titles, descs):
        t = clean_text(title)
        d = clean_text(desc)[:max_desc_chars]
        combined.append(f"{t} {d}".strip() if d else t)
    return combined


def clean_titles_batch(titles: Iterable[str]) -> list[str]:
    """Convenience helper for inference on a batch of titles."""
    return [clean_text(t) for t in titles]
