"""
Thread-safe append-only JSONL storage utility.

Never mutates or truncates historical lines. Gracefully skips malformed lines
on read so a partial write cannot crash analytics or API startup.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

_LOCK_MAP: dict[str, threading.Lock] = {}
_LOCK_MAP_GUARD = threading.Lock()


def _get_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCK_MAP_GUARD:
        lock = _LOCK_MAP.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCK_MAP[key] = lock
        return lock


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    lock = _get_lock(path)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lock = _get_lock(path)
    items: list[dict[str, Any]] = []
    with lock:
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    items.append(obj)
    return items


def count_jsonl(path: Path) -> int:
    return len(read_jsonl(path))
