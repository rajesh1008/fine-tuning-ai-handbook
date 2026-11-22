"""Append-only registry of Juno candidates."""
from __future__ import annotations

import json
from pathlib import Path

from ops.common import REG


def reset(path: Path = REG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def append(record: dict, path: Path = REG) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def load(path: Path = REG) -> list[dict]:
    if not path.exists() or not path.read_text().strip():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
