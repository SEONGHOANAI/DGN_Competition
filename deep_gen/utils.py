"""Shared utility functions."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


def json_sanitize(value: object) -> object:
    """Convert common Python objects into JSON-serializable values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch when available."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        return


def read_json(path: Path) -> dict:
    """Read a JSON object from disk."""

    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return value


def write_json(path: Path, value: object) -> None:
    """Write JSON with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(json_sanitize(value), file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield JSON records from a JSONL file."""

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object line in {path}")
                yield item


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write JSON records to a JSONL file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            file.write("\n")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return a SHA256 hash for a file."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
